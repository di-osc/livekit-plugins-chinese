"""DuplexJev barge-in as a LiveKit interruption detector.

Pass an instance as interruption.mode for native detection. The legacy install
helper and optional audio preservation use additional session hooks.
The detector shares the gateway and ``assistant_said`` with a ``TurnDetector``.
"""

from __future__ import annotations

import asyncio
import base64
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast
from uuid import uuid4
from weakref import WeakKeyDictionary, ref

import aiohttp
import numpy as np
from livekit import rtc
from livekit.agents import (
    AgentSession,
    APIConnectOptions,
    InterruptionOptions,
    inference,
    llm,
    vad,
)
from livekit.agents.inference import (
    AgentSpeechEndedEvent,
    AgentSpeechStartedEvent,
    InterruptionDataFrameType,
    OverlappingSpeechEvent,
    OverlapSpeechEndedEvent,
    OverlapSpeechStartedEvent,
)
from livekit.agents.inference.interruption import DEFAULT_INTERRUPTION_CONN_OPTIONS
from livekit.agents.voice.agent_activity import AgentActivity
from livekit.agents.voice.audio_recognition import (
    AudioRecognition,
    _EndOfTurnInfo,
    _TurnCompletion,
)

from .client import (
    BARGE_IN_QUESTION,
    SAMPLE_RATE,
    InvalidGatewayResponse,
    decision_answer,
    http_session,
    question_options,
    snippet,
    wav16k,
)
from .log import logger
from .turn_detector import (
    _BACKGROUND_MAX_PROBABILITY,
    TurnDecision,
    TurnDetector,
    TurnDetectorStream,
    _ClassifiedTurnEvent,
    _current_turn_id,
    _speech_evidence,
)

# The hosted gateway is one shot and often takes 2–3 s. Ask after a short
# overlap, then again once a second, instead of polling every 100 ms.
_MIN_OVERLAP_S = 0.3
_SHORT_OVERLAP_S = 0.15
# A "no" on a longer overlap must not be reported as a backchannel. LiveKit
# would drop that turn, clear the audio, and let the agent keep speaking.
_KEEP_TURN_S = 0.5
_RECHECK_S = 1.0
_MAX_REQUESTS = 3
_WINDOW_S = 3.0
_PREFIX_S = 0.3
_RING_S = 8.0


class InterruptionDetector(inference.InterruptionDetector):
    """Decide a real barge-in with DuplexJev's ``barge_in`` question.

    ``stream()`` speaks LiveKit's interruption protocol: ``push_frame``, async
    iteration of ``OverlappingSpeechEvent``, and ``aclose``.

    Args:
        turn_detector: Supplies the gateway, timeout, and conversation context.
        threshold: Minimum P(yes) for an interruption.
        options: Custom answer text keyed by yes and no.
        question_text: Override the prompt for the fixed yes/no question.
        lang: Gateway language code. Defaults to ``en``.
    """

    def __init__(
        self,
        turn_detector: TurnDetector | None = None,
        *,
        threshold: float = 0.5,
        question_text: str | None = None,
        options: Mapping[str, str] | None = None,
        lang: str = "en",
    ) -> None:
        super().__init__()
        turn_detector = turn_detector or TurnDetector()
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self._turn = turn_detector
        self._decide_url = turn_detector._decide_url
        self._headers = dict(turn_detector._headers)
        self._timeout = turn_detector._prediction_timeout
        self.threshold = threshold
        self._question = {
            **BARGE_IN_QUESTION,
            "text": BARGE_IN_QUESTION["text"]
            if question_text is None
            else question_text,
            "lang": lang,
        }
        if options is not None:
            self._question["options"] = question_options(("yes", "no"), options)

    @property
    def model(self) -> str:
        return "DuplexJev"

    @property
    def provider(self) -> str:
        return "duplexjev"

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_INTERRUPTION_CONN_OPTIONS
    ) -> InterruptionStream:
        """Use the shared turn detector's prediction deadline for each HTTP request."""
        return InterruptionStream(self)

    async def classify(
        self, pcm: np.ndarray, *, assistant_said: str | None = None
    ) -> tuple[float, str, float | None]:
        """Return ``(P(yes), answer, server_ms)``. Raises if the gateway fails."""
        payload: dict[str, Any] = {
            "audio_b64": base64.b64encode(wav16k(pcm)).decode(),
            "format": "wav",
            "lang": self._question["lang"],
            "questions": [self._question],
        }
        if assistant_said is None:
            assistant_said = self._turn.assistant_said
        if assistant_said:
            payload["assistant_said"] = assistant_said
        timeout = aiohttp.ClientTimeout(total=self._timeout)
        async with (
            http_session(self._turn._http_session) as session,
            session.post(
                self._decide_url, json=payload, headers=self._headers, timeout=timeout
            ) as resp,
        ):
            if resp.status != 200:
                raise aiohttp.ClientResponseError(
                    resp.request_info, resp.history, status=resp.status
                )
            data = await resp.json()
        answer, scores = decision_answer(data, self._question)
        yes_option = self._question["options"][0]
        if yes_option not in scores:
            raise InvalidGatewayResponse("missing yes probability for barge_in")
        server_ms = data.get("ms")
        return (
            scores[yes_option],
            answer["answer"],
            float(server_ms) if server_ms is not None else None,
        )


class _VADFallback(OverlappingSpeechEvent):
    """Signal that LiveKit should take over interruption detection."""


@dataclass
class _PendingOverlap:
    started_at: float
    done: asyncio.Future[None]
    deadline: float | None = None
    verdict: str | None = None
    eou_deadline: float | None = None

    def finish(self) -> None:
        if not self.done.done():
            self.done.set_result(None)


class InterruptionStream:
    def __init__(
        self,
        detector: InterruptionDetector,
        *,
        pending_overlap: Callable[[float], _PendingOverlap | None] | None = None,
    ) -> None:
        self._detector = detector
        self._stream_id = uuid4().hex
        self._pending_overlap = pending_overlap
        self._pending: _PendingOverlap | None = None
        self._in: asyncio.Queue[InterruptionDataFrameType | None] = asyncio.Queue()
        self._out: asyncio.Queue[OverlappingSpeechEvent | None] = asyncio.Queue()
        self._input_ended = False
        self._closed = False
        self._task = asyncio.create_task(self._run(), name="duplexjev_barge_in")

        self._chunks: list[np.ndarray] = []
        self._n = 0
        self._origin = 0
        self._in_rate: int | None = None
        self._resampler: rtc.AudioResampler | None = None

        self._agent = False
        self._overlap = False
        self._emitted = False
        self._end_pending = False
        self._gen = 0
        self._requests = 0
        self._inflight: asyncio.Task[None] | None = None
        self._negative: tuple[float, float | None, float] | None = None
        self._checked_end = 0
        self._started_at: float | None = None
        self._overlap_mark = 0
        self._overlap_end: int | None = None
        # the exchange this overlap belongs to, snapshotted when the overlap starts
        self._agent_said = ""
        self._user_said = ""

    def _context(self) -> dict[str, Any]:
        extra: dict[str, Any] = {
            "stream_id": self._stream_id,
            "overlap_started_at": self._started_at,
            "question": self._detector._question["text"],
            "question_lang": self._detector._question["lang"],
            "threshold": self._detector.threshold,
        }
        if self._agent_said:
            extra["agent_said"] = snippet(self._agent_said)
        if self._user_said:
            extra["user_said"] = self._user_said
        return extra

    def push_frame(self, frame: InterruptionDataFrameType) -> None:
        if self._input_ended or self._closed:
            raise RuntimeError("interruption stream input has ended")
        self._in.put_nowait(frame)

    def flush(self) -> None:
        self.push_frame(OverlapSpeechEndedEvent(ended_at=time.time()))

    def end_input(self) -> None:
        if not self._input_ended and not self._closed:
            self.flush()
            self._input_ended = True
            self._in.put_nowait(None)

    def __aiter__(self) -> InterruptionStream:
        return self

    async def __anext__(self) -> OverlappingSpeechEvent:
        if self._task.done() and self._out.empty():
            raise StopAsyncIteration
        event = await self._out.get()
        if event is None:
            raise StopAsyncIteration
        return event

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._gen += 1
        request = self._inflight
        self._cancel_request("stream_closed")
        if self._overlap and not self._emitted:
            self._log_decision("undecided", "stream_closed")
        if not self._task.done():
            self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        if request is not None:
            await asyncio.gather(request, return_exceptions=True)
        if self._pending is not None:
            self._pending.finish()
        self._out.put_nowait(None)

    async def _run(self) -> None:
        while True:
            frame = await self._in.get()
            if frame is None:
                while self._inflight is not None:
                    await self._inflight
                self._out.put_nowait(None)
                return
            self._handle(frame)

    def _handle(self, frame: InterruptionDataFrameType) -> None:
        if isinstance(frame, AgentSpeechStartedEvent):
            self._agent = True
            return
        if isinstance(frame, AgentSpeechEndedEvent):
            self._agent = False
            if self._overlap and not self._emitted:
                self._on_overlap_end(
                    OverlapSpeechEndedEvent(ended_at=time.time(), agent_ended=True)
                )
            return
        if isinstance(frame, OverlapSpeechStartedEvent):
            self._on_overlap_start(frame)
            return
        if isinstance(frame, OverlapSpeechEndedEvent):
            self._on_overlap_end(frame)
            return
        if isinstance(frame, rtc.AudioFrame):
            self._push_audio(frame)
            if self._agent and self._overlap:
                self._maybe_request()

    def _on_overlap_start(self, frame: OverlapSpeechStartedEvent) -> None:
        self._gen += 1
        self._cancel_request("superseded")
        if self._overlap and not self._emitted:
            self._log_decision("undecided", "superseded")
        self._overlap = True
        self._emitted = False
        self._end_pending = False
        self._requests = 0
        self._negative = None
        self._overlap_end = None
        self._started_at = frame.started_at
        if self._pending_overlap is not None:
            self._pending = self._pending_overlap(frame.started_at)
        self._agent_said = self._detector._turn.assistant_said
        self._user_said = snippet(self._detector._turn.last_user_transcript)
        back = int(max(0.0, frame.speech_duration) * SAMPLE_RATE)
        self._overlap_mark = max(self._origin, self._origin + self._n - back)
        self._maybe_request()

    def _on_overlap_end(self, frame: OverlapSpeechEndedEvent) -> None:
        if self._emitted or not self._overlap:
            self._overlap = False
            return
        if self._end_pending and not frame.agent_ended:
            return
        if frame.agent_ended:
            # The user already stopped during playout. A real verdict on that
            # segment can still settle the pending EOU after playout ends.
            if self._pending is not None and self._end_pending:
                return
            self._gen += 1
            self._overlap = False
            self._cancel_request("agent_ended")
            self._emit(False, 0.0, None, 0.0, agent_ended=True, reason="agent_ended")
            return
        if self._started_at is not None:
            # The VAD backdates its end past the trailing silence. Freeze this
            # boundary so subsequent frames cannot turn a short "no" into a long turn.
            spoken_samples = round(
                max(0.0, frame.ended_at - self._started_at) * SAMPLE_RATE
            )
            self._overlap_end = self._overlap_mark + min(
                spoken_samples, self._overlap_samples()
            )
        self._end_pending = True
        if self._inflight is None:
            self._finish_overlap()

    def _finish_overlap(self, deadline: float | None = None) -> None:
        # A negative prediction applies only to the snapshot it examined.
        end = self._overlap_mark + self._overlap_samples()
        if self._negative is not None and self._checked_end >= end:
            self._settle_no(*self._negative)
            return
        if self._overlap_samples() >= int(_SHORT_OVERLAP_S * SAMPLE_RATE):
            self._start_request(deadline)
            return
        self._emit(False, 0.0, None, 0.0, reason="too_short")

    def _maybe_request(self) -> None:
        if (
            self._emitted
            or not self._overlap
            or self._end_pending
            or self._inflight is not None
            or self._requests >= _MAX_REQUESTS
        ):
            return
        target = int((_MIN_OVERLAP_S + self._requests * _RECHECK_S) * SAMPLE_RATE)
        if self._overlap_samples() < target:
            return
        self._start_request()

    def _start_request(self, deadline: float | None = None) -> None:
        end = self._overlap_mark + self._overlap_samples()
        pcm = self._window(end)
        if len(pcm) == 0:
            if self._end_pending:
                self._emit(False, 0.0, None, 0.0, reason="empty_audio", fallback=True)
            return
        self._requests += 1
        self._negative = None
        self._checked_end = end
        if deadline is None:
            deadline = time.monotonic() + self._detector._timeout
        if self._pending is not None:
            if self._pending.eou_deadline is not None:
                deadline = min(deadline, self._pending.eou_deadline)
            self._pending.deadline = deadline
        gen = self._gen
        self._inflight = asyncio.create_task(
            self._decide(gen, pcm, self._agent_said, deadline),
            name="duplexjev_barge_in_request",
        )

    def _cancel_request(self, reason: str) -> None:
        task, self._inflight = self._inflight, None
        if task is not None and not task.done():
            logger.debug(
                "duplexjev interruption",
                extra={
                    "stream_id": self._stream_id,
                    "overlap_started_at": self._started_at,
                    "request_number": self._requests,
                    "outcome": "cancelled",
                    "reason": reason,
                },
            )
            task.cancel()

    async def _predict(
        self, pcm: np.ndarray, assistant_said: str
    ) -> tuple[float, str, float | None]:
        if (
            await _speech_evidence(self._detector._turn._background_vad, pcm)
            == "background"
        ):
            return 0.0, "no", None
        return await self._detector.classify(pcm, assistant_said=assistant_said)

    async def _decide(
        self, gen: int, pcm: np.ndarray, assistant_said: str, deadline: float
    ) -> None:
        started = time.perf_counter()
        try:
            probability, answer, server_ms = await asyncio.wait_for(
                self._predict(pcm, assistant_said), timeout=deadline - time.monotonic()
            )
            failed: Exception | None = None
        except asyncio.CancelledError:
            return
        except Exception as exc:
            probability, answer, server_ms = 0.0, "", None
            failed = exc
        if gen != self._gen or self._emitted:
            return
        if self._inflight is asyncio.current_task():
            self._inflight = None
        if self._pending is not None:
            self._pending.deadline = None
        elapsed = time.perf_counter() - started
        if failed is not None:
            reason = (
                "invalid_response"
                if isinstance(failed, InvalidGatewayResponse)
                else "request_timeout"
                if isinstance(failed, asyncio.TimeoutError)
                else "request_failed"
            )
            extra = {
                **self._context(),
                "request_number": self._requests,
                "outcome": "fallback",
                "reason": reason,
                "error_type": type(failed).__name__,
                "fallback_to": "vad",
            }
            if isinstance(failed, aiohttp.ClientResponseError):
                extra["http_status"] = failed.status
            logger.debug("duplexjev interruption", extra=extra)
            self._emit(False, 0.0, None, elapsed, reason=reason, fallback=True)
            return
        logger.debug(
            "duplexjev interruption",
            extra={
                "answer": answer,
                "probability": probability,
                "is_interruption": probability >= self._detector.threshold,
                "request_number": self._requests,
                "outcome": "predicted",
                **({} if server_ms is None else {"server_ms": server_ms}),
                **self._context(),
            },
        )
        if probability >= self._detector.threshold:
            self._emit(True, probability, server_ms, elapsed)
            return
        self._negative = (probability, server_ms, elapsed)
        if self._end_pending:
            self._finish_overlap(deadline)

    def _settle_no(
        self, probability: float, server_ms: float | None, elapsed: float
    ) -> None:
        if self._overlap_samples() >= int(_KEEP_TURN_S * SAMPLE_RATE):
            self._log_decision("keep_turn", "long_overlap", probability=probability)
            self._emitted = True
            self._overlap = False
            self._end_pending = False
            if self._pending is not None:
                self._pending.verdict = "long_no"
                self._pending.finish()
            return
        self._emit(False, probability, server_ms, elapsed)

    def _log_decision(
        self, decision: str, reason: str, *, probability: float | None = None
    ) -> None:
        overlap_s = round(self._overlap_samples() / SAMPLE_RATE, 3)
        summary: dict[str, Any] = {"decision": decision, "overlap_s": overlap_s}
        if probability is not None:
            summary["probability"] = round(probability, 3)
        if reason != "model":
            summary["reason"] = reason
        log = logger.warning if decision == "vad_fallback" else logger.info
        log("duplexjev interruption decision", extra=summary)

        logger.debug(
            "duplexjev interruption decision details",
            extra={
                "stream_id": self._stream_id,
                "overlap_started_at": self._started_at,
                "decision": decision,
                "reason": reason,
                "probability": probability,
                "num_requests": self._requests,
                "overlap_s": overlap_s,
            },
        )

    def _emit(
        self,
        is_interruption: bool,
        probability: float,
        server_ms: float | None,
        elapsed: float,
        *,
        agent_ended: bool = False,
        reason: str = "model",
        fallback: bool = False,
    ) -> None:
        if self._emitted:
            return
        decision = (
            "vad_fallback"
            if fallback
            else "undecided"
            if agent_ended
            else "interrupt"
            if is_interruption
            else "backchannel"
        )
        self._log_decision(
            decision, reason, probability=probability if reason == "model" else None
        )
        self._emitted = True
        self._overlap = False
        self._end_pending = False
        now = time.time()
        delay = 0.0 if self._started_at is None else max(0.0, now - self._started_at)
        if fallback and self._pending_overlap is None:
            self._detector.emit(
                "error",
                inference.InterruptionDetectionError(
                    label=self._detector.label,
                    error=RuntimeError(reason),
                    recoverable=False,
                ),
            )
            return
        event_type = _VADFallback if fallback else OverlappingSpeechEvent
        self._out.put_nowait(
            event_type(
                is_interruption=is_interruption,
                agent_ended=agent_ended,
                probability=probability,
                total_duration=elapsed,
                prediction_duration=0.0 if server_ms is None else server_ms / 1000.0,
                detection_delay=delay,
                overlap_started_at=self._started_at,
                detected_at=now,
                num_requests=self._requests,
            )
        )

    def _push_audio(self, frame: rtc.AudioFrame) -> None:
        pcm = np.frombuffer(frame.data, dtype=np.int16)
        if frame.num_channels > 1:
            pcm = pcm.reshape(-1, frame.num_channels).mean(axis=1).astype(np.int16)
        if frame.sample_rate != self._in_rate:
            self._in_rate = frame.sample_rate
            self._resampler = (
                rtc.AudioResampler(
                    frame.sample_rate,
                    SAMPLE_RATE,
                    num_channels=1,
                    quality=rtc.AudioResamplerQuality.QUICK,
                )
                if frame.sample_rate != SAMPLE_RATE
                else None
            )
        if self._resampler is None:
            self._append(pcm.copy())
            return
        mono = rtc.AudioFrame(pcm.tobytes(), frame.sample_rate, 1, len(pcm))
        for out in self._resampler.push(mono):
            self._append(np.frombuffer(out.data, dtype=np.int16).copy())

    def _append(self, pcm: np.ndarray) -> None:
        if not len(pcm):
            return
        self._chunks.append(pcm)
        self._n += len(pcm)
        limit = int(_RING_S * SAMPLE_RATE)
        while self._chunks and self._n - len(self._chunks[0]) >= limit:
            dropped = self._chunks.pop(0)
            self._n -= len(dropped)
            self._origin += len(dropped)

    def _overlap_samples(self) -> int:
        end = (
            self._overlap_end
            if self._overlap_end is not None
            else self._origin + self._n
        )
        return end - self._overlap_mark

    def _window(self, end: int) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, np.int16)
        pcm = np.concatenate(self._chunks)
        begin = max(
            self._overlap_mark - int(_PREFIX_S * SAMPLE_RATE),
            end - int(_WINDOW_S * SAMPLE_RATE),
        )
        begin = max(begin, self._origin)
        return pcm[begin - self._origin : max(0, end - self._origin)]


class _PreservingDetector:
    """An activity's DuplexJev detector and its current overlap."""

    def __init__(self, detector: InterruptionDetector) -> None:
        self.detector = detector
        self.overlap: _PendingOverlap | None = None

    def stream(self) -> InterruptionStream:
        return InterruptionStream(self.detector, pending_overlap=self.overlap_at)

    def overlap_at(self, started_at: float | None) -> _PendingOverlap | None:
        overlap = self.overlap
        return (
            overlap
            if overlap is not None and overlap.started_at == started_at
            else None
        )


@dataclass
class _SessionBinding:
    detector: InterruptionDetector
    preserve_backchannel_audio: bool
    warned: bool = False


@dataclass(frozen=True)
class _InterruptionConfig:
    detector: InterruptionDetector | None
    preserve_backchannel_audio: bool
    skip_reply_on_backchannel: bool


class _DuplexJevInterruptionOptions(InterruptionOptions):
    _duplexjev: _InterruptionConfig


@dataclass
class _StandaloneAudio:
    session: llm.RealtimeSession | None
    vad_input: object
    origin: float
    processed: float = 0.0
    sample_index: int = 0
    valid: bool = True
    start: float | None = None
    end: float | None = None
    playout_end: float | None = None
    quiet_playout_start: float | None = None
    audible: bool = False

    def observe_playout(self, ev: vad.VADEvent) -> None:
        if self.quiet_playout_start is None or not self.valid:
            return
        if ev.type == vad.VADEventType.START_OF_SPEECH:
            self.quiet_playout_start = None
        elif ev.type == vad.VADEventType.INFERENCE_DONE:
            if (
                ev.speaking
                or not 0 <= ev.probability < _BACKGROUND_MAX_PROBABILITY
                or ev.raw_accumulated_speech > 0
            ):
                self.quiet_playout_start = None
            elif not self.audible:
                self.audible = any(
                    np.any(
                        np.abs(np.frombuffer(f.data, np.int16).astype(np.int32)) > 100
                    )
                    for f in ev.frames
                )

    def finish_playout(self, position: float) -> None:
        start = self.quiet_playout_start
        self.quiet_playout_start = None
        if start is None or not self.valid or not self.audible:
            return
        # Keep boundary context for speech that VAD has not seen yet.
        end = min(position, self.origin + self.processed) - _PREFIX_S
        discard = getattr(self.session, "discard_audio_range", None)
        if start + _PREFIX_S < end and callable(discard):
            discard(start + _PREFIX_S, end)

    def observe(self, ev: vad.VADEvent) -> None:
        if not self.valid:
            return
        if ev.type == vad.VADEventType.INFERENCE_DONE:
            if ev.samples_index <= self.sample_index or not ev.frames:
                self.valid = False
                return
            self.sample_index = ev.samples_index
            self.processed += sum(frame.duration for frame in ev.frames)
        elif ev.samples_index != self.sample_index or self.sample_index == 0:
            self.valid = False
        elif ev.type == vad.VADEventType.START_OF_SPEECH:
            if self.start is None:
                self.start = self.origin + max(0.0, self.processed - ev.speech_duration)
            self.end = None
        elif ev.type == vad.VADEventType.END_OF_SPEECH:
            self.end = self.origin + self.processed - ev.silence_duration

    def reset_turn(self) -> None:
        self.start = self.end = None


_detector: InterruptionDetector | None = None
_session_bindings: WeakKeyDictionary[AgentSession, _SessionBinding] = (
    WeakKeyDictionary()
)
_standalone_audio: WeakKeyDictionary[AudioRecognition, _StandaloneAudio] = (
    WeakKeyDictionary()
)
_original_resolver = AgentActivity._resolve_interruption_detection
_original_on_start_of_speech = getattr(AgentActivity, "on_start_of_speech", None)
_original_on_overlap_speech = getattr(AgentActivity, "on_overlap_speech", None)
_original_on_backchannel_confirmed = getattr(
    AgentActivity, "on_backchannel_confirmed", None
)
_original_on_end_of_turn = getattr(AgentActivity, "on_end_of_turn", None)
_original_run_eou = getattr(AudioRecognition, "_run_eou_detection", None)
_original_clear_user_turn = getattr(AudioRecognition, "_clear_user_turn", None)
_original_push_audio = AudioRecognition._push_audio
_original_on_vad_event = AudioRecognition._on_vad_event
_original_on_end_of_agent_speech = AudioRecognition._on_end_of_agent_speech
_original_on_start_of_agent_speech = AudioRecognition._on_start_of_agent_speech
_preservation_hooks_available = all(
    callable(hook)
    for hook in (
        _original_on_start_of_speech,
        _original_on_overlap_speech,
        _original_on_backchannel_confirmed,
        _original_on_end_of_turn,
        _original_run_eou,
        _original_clear_user_turn,
    )
)


def interruption_options(
    *,
    detector: InterruptionDetector | None = None,
    preserve_backchannel_audio: bool = False,
    skip_reply_on_backchannel: bool = False,
    **options: Any,
) -> InterruptionOptions:
    """Configure DuplexJev under ``AgentSession.turn_handling["interruption"]``.

    By default the detector shares the session's DuplexJev TurnDetector, or uses
    the default gateway if the session has another turn detector. Extra keywords
    are LiveKit interruption options. Audio preservation is opt-in. Set
    ``skip_reply_on_backchannel`` to discard standalone user backchannels
    before committing audio in client-controlled realtime sessions.
    """
    _install_hooks(preserve_backchannel_audio)
    if skip_reply_on_backchannel:
        AgentActivity.on_end_of_turn = _on_end_of_turn  # type: ignore[method-assign]
        AudioRecognition._clear_user_turn = _clear_user_turn  # type: ignore[method-assign]
        AudioRecognition._push_audio = _push_audio  # type: ignore[method-assign]
        AudioRecognition._on_vad_event = _on_vad_event  # type: ignore[method-assign]
        AudioRecognition._on_end_of_agent_speech = _on_end_of_agent_speech  # type: ignore[method-assign]
    # LiveKit 1.9 preserves provider-specific keys when it applies defaults.
    return _DuplexJevInterruptionOptions(
        **options,
        _duplexjev=_InterruptionConfig(
            detector, preserve_backchannel_audio, skip_reply_on_backchannel
        ),
    )


def install(
    detector: InterruptionDetector | None = None,
    *,
    session: AgentSession | None = None,
    preserve_backchannel_audio: bool = False,
) -> None:
    """Install DuplexJev interruption detection before starting the session.

    With only a session, reuse its configured DuplexJev TurnDetector and attach
    it to conversation events. Pass a detector explicitly to customize
    interruption detection or to set the process default without a session.
    Audio preservation is opt-in for client-controlled realtime sessions.
    """
    global _detector
    turn = None
    if detector is None:
        turn = session.turn_detection if session is not None else None
        if not isinstance(turn, TurnDetector):
            raise ValueError(
                "Specify an interruption detector or configure a DuplexJev "
                "TurnDetector on the AgentSession"
            )
        detector = InterruptionDetector(turn)

    if session is None:
        if preserve_backchannel_audio:
            raise ValueError("preserve_backchannel_audio requires an AgentSession")
        _detector = detector
    else:
        if session._started or session._activity is not None:
            raise RuntimeError("install DuplexJev before starting the AgentSession")
        _bind_session(session, detector, preserve_backchannel_audio)
        if turn is not None:
            turn.attach(session)

    _install_hooks(preserve_backchannel_audio)


def _bind_session(
    session: AgentSession,
    detector: InterruptionDetector,
    preserve_backchannel_audio: bool,
) -> _SessionBinding:
    if session not in _session_bindings:
        session_ref = ref(session)

        def on_close(_event: Any) -> None:
            if (closed_session := session_ref()) is not None:
                _session_bindings.pop(closed_session, None)

        session.once("close", on_close)
    binding = _SessionBinding(detector, preserve_backchannel_audio)
    _session_bindings[session] = binding
    return binding


def _install_hooks(preserve_backchannel_audio: bool) -> None:
    AgentActivity._resolve_interruption_detection = _resolve_interruption_detection  # type: ignore[method-assign]
    if preserve_backchannel_audio and _preservation_hooks_available:
        AgentActivity.on_overlap_speech = _on_overlap_speech  # type: ignore[method-assign]
        AgentActivity.on_start_of_speech = _on_start_of_speech  # type: ignore[method-assign]
        AgentActivity.on_backchannel_confirmed = _on_backchannel_confirmed  # type: ignore[method-assign]
        AgentActivity.on_end_of_turn = _on_end_of_turn  # type: ignore[method-assign]
        AudioRecognition._run_eou_detection = _run_eou_detection  # type: ignore[method-assign]
        AudioRecognition._clear_user_turn = _clear_user_turn  # type: ignore[method-assign]


def _install_guarded_hooks() -> None:
    AgentActivity.on_end_of_turn = _on_end_of_turn  # type: ignore[method-assign]
    AudioRecognition._run_eou_detection = _run_eou_detection  # type: ignore[method-assign]
    AudioRecognition._clear_user_turn = _clear_user_turn  # type: ignore[method-assign]
    AudioRecognition._push_audio = _push_audio  # type: ignore[method-assign]
    AudioRecognition._on_vad_event = _on_vad_event  # type: ignore[method-assign]
    AudioRecognition._on_end_of_agent_speech = _on_end_of_agent_speech  # type: ignore[method-assign]
    AudioRecognition._on_start_of_agent_speech = _on_start_of_agent_speech  # type: ignore[method-assign]


def _guarded_stream(rec: AudioRecognition | None) -> TurnDetectorStream | None:
    if rec is None or rec._closing.is_set() or rec._stt is not None:
        return None
    stream = rec._turn_detector_stream
    if (
        isinstance(stream, TurnDetectorStream)
        and stream._detector.guarded
        and rec._vad_base_turn_detection
        and isinstance(rec._hooks, AgentActivity)
        and rec._hooks._rt_session is not None
        and not rec._hooks._rt_turn_detection_enabled
    ):
        return stream
    return None


def _resolve_interruption_detection(
    self: AgentActivity,
) -> _PreservingDetector | inference.InterruptionDetector | None:
    session = self._session
    if isinstance(
        self._agent.interruption_detection, inference.InterruptionDetector
    ) or isinstance(session.interruption_detection, inference.InterruptionDetector):
        return _original_resolver(self)
    if (
        session.interruption_detection == "vad"
        or self._agent.interruption_detection == "vad"
    ):
        return _original_resolver(self)
    binding = _session_bindings.get(session)
    if binding is None:
        options: Mapping[str, object] = session.options.interruption
        config = options.get("_duplexjev")
        if isinstance(config, _InterruptionConfig):
            detector = config.detector
            if detector is None:
                turn = session.turn_detection
                if not isinstance(turn, TurnDetector):
                    turn = TurnDetector()
                detector = InterruptionDetector(turn)
            binding = _bind_session(
                session, detector, config.preserve_backchannel_audio
            )
            detector._turn.attach(session)

    detector = binding.detector if binding is not None else _detector
    if detector is None:
        return _original_resolver(self)

    realtime = self.llm if isinstance(self.llm, llm.RealtimeModel) else None
    compatible = (
        not self._text_only
        and self.vad is not None
        and self.allow_interruptions
        and self._turn_detection not in ("manual", "realtime_llm")
        and (
            self.stt is not None
            if realtime is None
            else not self._rt_turn_detection_enabled
        )
    )
    if binding is not None and binding.preserve_backchannel_audio:
        if (
            _preservation_hooks_available
            and compatible
            and realtime is not None
            and self.stt is None
        ):
            return _PreservingDetector(detector)
        if not binding.warned:
            binding.warned = True
            logger.warning(
                "DuplexJev backchannel audio preservation requires a compatible "
                "client-controlled realtime session without external STT"
            )
    return detector if compatible else None


def _preserving_detector(
    recognition: AudioRecognition | None,
) -> _PreservingDetector | None:
    if recognition is None or recognition._closing.is_set():
        return None
    detector = recognition._interruption_detection
    return detector if isinstance(detector, _PreservingDetector) else None


def _on_start_of_speech(
    self: AgentActivity, ev: vad.VADEvent | None, speech_start_time: float
) -> None:
    recognition = self._audio_recognition
    detector = _preserving_detector(recognition)
    if detector is not None:
        detector.overlap = None
    _original_on_start_of_speech(self, ev, speech_start_time)
    if detector is not None and recognition is not None and recognition._overlap_open:
        detector.overlap = _PendingOverlap(
            speech_start_time, asyncio.get_running_loop().create_future()
        )


def _on_overlap_speech(self: AgentActivity, ev: OverlappingSpeechEvent) -> None:
    overlap = None
    detector = _preserving_detector(self._audio_recognition)
    if isinstance(self._interruption_detector, _PreservingDetector):
        if detector is not None:
            overlap = detector.overlap_at(ev.overlap_started_at)
        if overlap is None or overlap.done.done():
            logger.info(
                "duplexjev interruption ignored",
                extra={
                    "overlap_started_at": ev.overlap_started_at,
                    "is_interruption": ev.is_interruption,
                    "reason": "overlap_already_resolved",
                },
            )
            return

    if isinstance(ev, _VADFallback):
        self._fallback_to_vad_interruption()
    else:
        _original_on_overlap_speech(self, ev)
    if overlap is not None:
        overlap.verdict = (
            "interrupt"
            if ev.is_interruption and not isinstance(ev, _VADFallback)
            else None
        )
        overlap.finish()


def _on_backchannel_confirmed(self: AgentActivity) -> None:
    detector = _preserving_detector(self._audio_recognition)
    if detector is None or detector.overlap is None:
        _original_on_backchannel_confirmed(self)


def _skip_standalone_enabled(session: AgentSession) -> bool:
    config = session.options.interruption.get("_duplexjev")
    return isinstance(config, _InterruptionConfig) and config.skip_reply_on_backchannel


def _push_audio(
    self: AudioRecognition,
    frame: rtc.AudioFrame,
    *,
    stt_frame: rtc.AudioFrame | None = None,
) -> None:
    channel = self._vad_ch
    if channel is not None and (
        _skip_standalone_enabled(self._session) or _guarded_stream(self)
    ):
        if isinstance(activity := self._hooks, AgentActivity):
            session = activity._rt_session
            audio = _standalone_audio.get(self)
            if audio is None or audio.vad_input is not channel:
                position = getattr(session, "audio_input_position", None)
                # LiveKit sends the same frame to realtime just before VAD.
                # An unknown stream origin cannot be recovered midstream.
                origin = (
                    max(0.0, position - frame.duration)
                    if isinstance(position, float)
                    else 0.0
                )
                _standalone_audio[self] = _StandaloneAudio(
                    session,
                    channel,
                    origin,
                    valid=isinstance(position, float),
                    quiet_playout_start=origin
                    if self._agent_speaking and _guarded_stream(self)
                    else None,
                )
            elif audio.session is not session:
                audio.valid = False
    _original_push_audio(self, frame, stt_frame=stt_frame)


async def _on_vad_event(self: AudioRecognition, ev: vad.VADEvent) -> None:
    audio = _standalone_audio.get(self)
    if audio is not None and audio.vad_input is self._vad_ch:
        audio.observe(ev)
        audio.observe_playout(ev)
    await _original_on_vad_event(self, ev)


def _on_start_of_agent_speech(self: AudioRecognition, started_at: float) -> None:
    audio = _standalone_audio.get(self)
    if audio is not None and not self._agent_speaking and _guarded_stream(self):
        position = getattr(audio.session, "audio_input_position", None)
        audio.quiet_playout_start = (
            position if isinstance(position, float) and not self._speaking else None
        )
        audio.audible = False
    _original_on_start_of_agent_speech(self, started_at=started_at)


def _on_end_of_agent_speech(self: AudioRecognition, ended_at: float) -> None:
    audio = _standalone_audio.get(self)
    if audio is not None and self._agent_speaking:
        position = getattr(audio.session, "audio_input_position", None)
        if isinstance(position, float):
            audio.finish_playout(position)
            audio.playout_end = position
        else:
            audio.valid = False
    _original_on_end_of_agent_speech(self, ended_at=ended_at)


def _standalone_backchannel(
    activity: AgentActivity, info: _EndOfTurnInfo
) -> _ClassifiedTurnEvent | None:
    recognition = activity._audio_recognition
    if (
        not _skip_standalone_enabled(activity._session)
        or activity._rt_session is None
        or activity._rt_turn_detection_enabled
        or activity._scheduling_paused
        or activity._new_turns_blocked
        or info.skip_reply
        or info.backchannel_over_agent
        or info.completion is not None
        or recognition is None
        or recognition._closing.is_set()
        or recognition._overlap_in_current_turn
        or recognition._agent_speaking
        or recognition._speaking
        or recognition._end_of_turn_task is not asyncio.current_task()
    ):
        return None
    # Resumed speech, timeout and turn completion invalidate this future.
    # Fallback events do not carry a classification.
    prediction = recognition._turn_detector_prediction_fut
    if (
        prediction is None
        or not prediction.done()
        or prediction.cancelled()
        or prediction.exception() is not None
    ):
        return None
    event = prediction.result()
    if isinstance(event, _ClassifiedTurnEvent) and event.turn_class == "backchannel":
        return event
    return None


def _discard_standalone_audio(
    recognition: AudioRecognition,
    session: llm.RealtimeSession,
    *,
    allow_overlap: bool = False,
) -> bool:
    audio = _standalone_audio.get(recognition)
    if (
        audio is None
        or audio.session is not session
        or audio.vad_input is not recognition._vad_ch
        or not audio.valid
        or audio.start is None
        or audio.end is None
        or (
            not allow_overlap
            and audio.playout_end is not None
            and audio.start < audio.playout_end
        )
    ):
        return False
    discard = getattr(session, "discard_audio_range", None)
    return callable(discard) and discard(audio.start, audio.end)


def _reset_standalone_turn(recognition: AudioRecognition | None) -> None:
    if (
        recognition is not None
        and (audio := _standalone_audio.get(recognition)) is not None
    ):
        audio.reset_turn()


def _on_end_of_turn(self: AgentActivity, info: _EndOfTurnInfo) -> bool:
    recognition = self._audio_recognition
    detector = _preserving_detector(recognition)
    stream = _guarded_stream(recognition)
    if (
        stream is not None
        and recognition is not None
        and not info.skip_reply
        and info.completion is None
        and not self._new_turns_blocked
        and not self._scheduling_paused
        and not recognition._speaking
        and recognition._end_of_turn_task is asyncio.current_task()
    ):
        prediction = recognition._turn_detector_prediction_fut
        event = (
            prediction.result()
            if prediction and prediction.done() and not prediction.cancelled()
            else None
        )
        classified = isinstance(event, _ClassifiedTurnEvent)
        overlap = detector.overlap if detector is not None else None
        background = (
            classified
            and event.turn_class == "background"
            and not (overlap and overlap.verdict == "interrupt")
        )
        standalone = _standalone_backchannel(self, info)
        retained = overlap is not None and (
            info.backchannel_over_agent
            or (
                overlap.verdict == "long_no"
                and classified
                and event.turn_class == "backchannel"
            )
        )
        action = "commit"
        reason = stream.last_reason
        if background or standalone is not None:
            removed = _discard_standalone_audio(
                recognition, self._rt_session, allow_overlap=background
            )
            action = "skip_removed" if removed else "skip_retained"
        elif retained:
            action, reason = "skip_retained", "overlap_backchannel"
        if detector is not None:
            detector.overlap = None
        _reset_standalone_turn(recognition)
        decision = TurnDecision(
            stream.turn_id,
            action,
            reason,
            round(
                1000
                * max(
                    0.0, time.time() - (recognition._last_speaking_time or time.time())
                )
            ),
            stream.speech_confirmed,
        )
        stream._detector.events.emit("decision", self._session, decision)
        if action != "commit":
            return True
        token = _current_turn_id.set(stream.turn_id)
        try:
            return _original_on_end_of_turn(self, info)
        finally:
            _current_turn_id.reset(token)
    if detector is not None and (overlap := detector.overlap) is not None:
        detector.overlap = None
        if (
            info.backchannel_over_agent
            and not info.skip_reply
            and not self._scheduling_paused
            and not self._new_turns_blocked
        ):
            logger.info(
                "DuplexJev overlap backchannel retained",
                extra={"overlap_started_at": overlap.started_at},
            )
            _reset_standalone_turn(recognition)
            return True
    elif (
        recognition is not None
        and self._rt_session is not None
        and (event := _standalone_backchannel(self, info)) is not None
        and _discard_standalone_audio(recognition, self._rt_session)
    ):
        logger.info(
            "duplexjev standalone backchannel skipped",
            extra={"request_id": event.request_id, "turn_class": event.turn_class},
        )
        _reset_standalone_turn(recognition)
        # Finish recognition locally without committing this turn to the model.
        return True
    completed = _original_on_end_of_turn(self, info)
    _reset_standalone_turn(recognition)
    return completed


def _clear_user_turn(self: AudioRecognition) -> None:
    _reset_standalone_turn(self)
    if (detector := _preserving_detector(self)) is not None:
        detector.overlap = None
        self._overlap_in_current_turn = False
        self._turn_backchannel_over_agent = False
    _original_clear_user_turn(self)


def _run_eou_detection(
    self: AudioRecognition,
    chat_ctx: llm.ChatContext,
    *,
    trigger: Literal["vad", "stt", "manual"],
    skip_reply: bool = False,
    completion: _TurnCompletion | None = None,
) -> None:
    if (
        trigger == "vad"
        and not self._turn_detector_flushed
        and (stream := _guarded_stream(self)) is not None
    ):
        prediction = self._turn_detector_prediction_fut
        if (
            prediction is None
            or prediction.cancelled()
            or (prediction.done() and prediction.exception())
        ):
            self._turn_detector_prediction_fut = stream.predict(chat_ctx)
    detector = _preserving_detector(self)
    overlap = detector.overlap if detector is not None else None
    if trigger != "vad" or detector is None or overlap is None or overlap.done.done():
        _original_run_eou(
            self,
            chat_ctx,
            trigger=trigger,
            skip_reply=skip_reply,
            completion=completion,
        )
        return

    # The overlap-end sentinel may still be queued when the VAD calls EOU.
    # Bound the wait by the active inference deadline or one request budget.
    if overlap.eou_deadline is None:
        overlap.eou_deadline = (
            overlap.deadline
            if overlap.deadline is not None
            else time.monotonic() + detector.detector._timeout
        )
    deadline = overlap.eou_deadline

    async def wait_for_overlap() -> None:
        closing = asyncio.create_task(self._closing.wait())
        try:
            await asyncio.wait(
                (overlap.done, closing),
                timeout=max(0.0, deadline - time.monotonic()),
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            closing.cancel()
        if (
            self._closing.is_set()
            or self._end_of_turn_task is not asyncio.current_task()
            or detector.overlap is not overlap
        ):
            return
        if not overlap.done.done():
            detector.overlap = None
            logger.info(
                "duplexjev interruption wait expired",
                extra={
                    "overlap_started_at": overlap.started_at,
                    "action": "fallback_to_vad",
                },
            )
            # The EOU deadline can expire before the HTTP timeout reaches the stream.
            cast(AgentActivity, self._hooks)._fallback_to_vad_interruption()
        self._end_of_turn_task = None
        _original_run_eou(
            self,
            chat_ctx,
            trigger=trigger,
            skip_reply=skip_reply,
            completion=completion,
        )

    if self._end_of_turn_task is not None:
        self._end_of_turn_task.cancel()
    self._end_of_turn_task = asyncio.create_task(
        wait_for_overlap(), name="duplexjev_overlap_eou"
    )
