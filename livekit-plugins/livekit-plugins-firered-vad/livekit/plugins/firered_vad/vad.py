from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from math import ceil, isfinite
from pathlib import Path
from threading import local
from time import monotonic, perf_counter
from collections.abc import Callable

import numpy as np
from livekit import rtc
from livekit.agents import vad
from vad_burn import FireRedVadModel, VadSegment

_SAMPLE_RATE = 16_000
_HOP = 160
_CHUNK_BYTES = 2 * _HOP * 2  # 20 ms of PCM16
_HOP_BYTES = _HOP * 2
_HOP_S = _HOP / _SAMPLE_RATE
_Batch = tuple[int, list[float], list[VadSegment]]


def _audio_frame(pcm: bytes) -> rtc.AudioFrame:
    return rtc.AudioFrame(pcm, _SAMPLE_RATE, 1, len(pcm) // 2)


class VAD(vad.VAD):
    """Run FireRed Stream-VAD using the model packaged with this plugin."""

    @classmethod
    def load(
        cls,
        *,
        model_dir: str | Path | None = None,
        min_speech_duration: float = 0.05,
        min_silence_duration: float = 0.55,
        prefix_padding_duration: float = 0.3,
        max_buffered_speech: float = 60.0,
        activation_threshold: float = 0.5,
    ) -> VAD:
        """Load local weights once. Prefer doing this in the AgentServer prewarm hook."""
        if not 0 < activation_threshold <= 1:
            raise ValueError("activation_threshold must be in (0, 1]")
        for name, seconds in (
            ("min_speech_duration", min_speech_duration),
            ("min_silence_duration", min_silence_duration),
            ("max_buffered_speech", max_buffered_speech),
        ):
            if not isfinite(seconds) or seconds <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not isfinite(prefix_padding_duration) or prefix_padding_duration < 0:
            raise ValueError("prefix_padding_duration must be finite and non-negative")
        if max_buffered_speech < min_speech_duration:
            raise ValueError("max_buffered_speech must cover min_speech_duration")

        path = (
            Path(model_dir)
            if model_dir is not None
            else Path(__file__).with_name("resources")
        )
        return cls(
            model=FireRedVadModel.from_pretrained(str(path)),
            min_speech_frames=ceil(min_speech_duration / _HOP_S),
            min_silence_frames=ceil(min_silence_duration / _HOP_S),
            prefix_frames=ceil(prefix_padding_duration / _HOP_S),
            max_frames=ceil(max_buffered_speech / _HOP_S),
            threshold=activation_threshold,
        )

    def __init__(
        self,
        *,
        model: FireRedVadModel,
        min_speech_frames: int,
        min_silence_frames: int,
        prefix_frames: int,
        max_frames: int,
        threshold: float,
    ) -> None:
        super().__init__(capabilities=vad.VADCapabilities(update_interval=_HOP_S))
        self._model = model
        self._min_speech_frames = min_speech_frames
        self._min_silence_frames = min_silence_frames
        self._prefix_frames = prefix_frames
        self._buffer_frames = max_frames + prefix_frames
        self._threshold = threshold

    @property
    def model(self) -> str:
        return "FireRedVAD Stream-VAD"

    @property
    def provider(self) -> str:
        return "FireRedTeam"

    # Optional per-stream observer, with monotonic arrival time of the speech onset.
    observe: Callable[[vad.VADEvent, float | None], None] | None = None

    def stream(self) -> VADStream:
        return _TimedStream(self) if self.observe is not None else VADStream(self)


class VADStream(vad.VADStream):
    def __init__(self, detector: VAD) -> None:
        self._detector = detector
        self._worker = local()
        self._input_rate = _SAMPLE_RATE
        self._resampler: rtc.AudioResampler | None = None
        self._input = bytearray()
        self._unscored = bytearray()
        self._history: deque[bytes] = deque(maxlen=detector._buffer_frames)
        self._sample_index = 0
        self._score_index = 0
        self._speech_start: int | None = None
        self._voiced = 0
        self._quiet = 0
        self._silent_samples = 0
        self._last_speech_end = 0
        super().__init__(vad=detector)

    def _infer(self, pcm: bytes | None) -> _Batch:
        # PyO3's streaming session is thread-bound. We construct and use it
        # on the stream's single worker and return only plain Python results.
        session = getattr(self._worker, "session", None)
        if session is None:
            session = self._worker.session = self._detector._model.new_session()
        if pcm is None:
            return session.finish_with_scores()
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
        return session.push_with_scores(samples.tolist(), _SAMPLE_RATE)

    def _append_frame(self, frame: rtc.AudioFrame) -> None:
        if self._input_rate != frame.sample_rate:
            self._drain_resampler()
            self._input_rate = frame.sample_rate
            if self._input_rate != _SAMPLE_RATE:
                self._resampler = rtc.AudioResampler(
                    self._input_rate,
                    _SAMPLE_RATE,
                    quality=rtc.AudioResamplerQuality.QUICK,
                )

        pcm = np.frombuffer(frame.data, dtype=np.int16)
        if frame.num_channels > 1:
            pcm = pcm.reshape(-1, frame.num_channels).mean(axis=1).astype(np.int16)
        if self._resampler is None:
            self._input.extend(pcm.tobytes())
        else:
            for resampled in self._resampler.push(bytearray(pcm.tobytes())):
                self._input.extend(resampled.data.cast("B"))

    def _drain_resampler(self) -> None:
        if self._resampler is not None:
            for resampled in self._resampler.flush():
                self._input.extend(resampled.data.cast("B"))
            self._resampler = None
        self._input_rate = _SAMPLE_RATE

    async def _feed(self, executor: ThreadPoolExecutor, *, final: bool = False) -> None:
        loop = asyncio.get_running_loop()
        while len(self._input) >= _CHUNK_BYTES or (final and self._input):
            pcm = bytes(self._input[:_CHUNK_BYTES])
            del self._input[:_CHUNK_BYTES]
            self._unscored.extend(pcm)
            started = perf_counter()
            batch = await loop.run_in_executor(executor, self._infer, pcm)
            self._process(batch, perf_counter() - started)
        if final:
            self._process(await loop.run_in_executor(executor, self._infer, None), 0.0)

    def _process(self, batch: _Batch, elapsed: float) -> None:
        first_frame, scores, _ = batch
        if first_frame != self._score_index or len(scores) * _HOP_BYTES > len(
            self._unscored
        ):
            raise RuntimeError("FireRed VAD returned misaligned frames")
        self._score_index += len(scores)
        for probability in scores:
            pcm = bytes(self._unscored[:_HOP_BYTES])
            del self._unscored[:_HOP_BYTES]
            self._sample_index += _HOP
            self._history.append(pcm)

            if probability >= self._detector._threshold:
                self._voiced += 1
                self._quiet = 0
            else:
                self._voiced = 0
                self._quiet += 1

            speaking = self._speech_start is not None
            if speaking:
                self._silent_samples = self._quiet * _HOP
                if self._voiced:
                    self._last_speech_end = self._sample_index
            self._emit(
                vad.VADEventType.INFERENCE_DONE,
                frames=[_audio_frame(pcm)],
                probability=probability,
                inference_duration=elapsed / len(scores),
                speaking=speaking,
            )
            if not speaking:
                self._start_or_trim()
            elif self._quiet >= self._detector._min_silence_frames:
                self._end_speech()

    def _start_or_trim(self) -> None:
        while len(self._history) > self._detector._prefix_frames + self._voiced:
            self._history.popleft()
        if self._voiced >= self._detector._min_speech_frames:
            self._speech_start = self._sample_index - self._voiced * _HOP
            self._last_speech_end = self._sample_index
            self._emit(
                vad.VADEventType.START_OF_SPEECH,
                frames=[_audio_frame(b"".join(self._history))],
                speaking=True,
            )

    def _end_speech(self) -> None:
        self._emit(
            vad.VADEventType.END_OF_SPEECH,
            frames=[_audio_frame(b"".join(self._history))],
            speaking=False,
        )
        self._speech_start = None
        self._silent_samples = 0
        while len(self._history) > self._detector._prefix_frames:
            self._history.popleft()

    def _emit(
        self,
        kind: vad.VADEventType,
        *,
        frames: list[rtc.AudioFrame],
        speaking: bool,
        probability: float = 0.0,
        inference_duration: float = 0.0,
    ) -> None:
        speech_duration = (
            0.0
            if self._speech_start is None
            else (self._last_speech_end - self._speech_start) / _SAMPLE_RATE
        )
        self._event_ch.send_nowait(
            vad.VADEvent(
                type=kind,
                samples_index=self._sample_index,
                timestamp=self._sample_index / _SAMPLE_RATE,
                speech_duration=speech_duration,
                silence_duration=self._silent_samples / _SAMPLE_RATE
                if self._speech_start is not None
                else self._quiet * _HOP_S,
                frames=frames,
                probability=probability,
                inference_duration=inference_duration,
                speaking=speaking,
                raw_accumulated_speech=self._voiced * _HOP_S,
                raw_accumulated_silence=self._quiet * _HOP_S,
            )
        )

    async def _flush(self, executor: ThreadPoolExecutor) -> None:
        self._drain_resampler()
        await self._feed(executor, final=True)
        tail = bytes(self._unscored)
        self._sample_index += len(tail) // 2
        if self._speech_start is not None:
            if tail:
                self._history.append(tail)
            if self._quiet:
                self._silent_samples = self._sample_index - self._last_speech_end
            else:
                self._last_speech_end = self._sample_index
            self._end_speech()
        self._unscored.clear()
        self._history.clear()
        self._score_index = self._voiced = self._quiet = 0

    async def _main_task(self) -> None:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="firered_vad")
        try:
            async for frame in self._input_ch:
                if isinstance(frame, rtc.AudioFrame):
                    self._append_frame(frame)
                    await self._feed(executor)
                else:
                    await self._flush(executor)
        finally:
            await asyncio.to_thread(executor.shutdown, cancel_futures=True)


class _TimedStream(VADStream):
    def __init__(self, detector):
        self.observe = detector.observe
        self.arrivals = deque(maxlen=256)
        self.elapsed = 0.0
        super().__init__(detector)

    def push_frame(self, frame):
        self.arrivals.append((self.elapsed, monotonic()))
        self.elapsed += frame.duration
        super().push_frame(frame)

    async def __anext__(self):
        event = await super().__anext__()
        frame_at = None
        if event.type == vad.VADEventType.START_OF_SPEECH:
            # 按样本时间匹配第一帧，包含插件分块、重采样和实际排队时间。
            start = event.timestamp - event.speech_duration
            frame_at = next(
                (at for pos, at in reversed(self.arrivals) if pos <= start + 1e-6), None
            )
        if event.speaking or event.type != vad.VADEventType.INFERENCE_DONE:
            self.observe(event, frame_at)
        return event
