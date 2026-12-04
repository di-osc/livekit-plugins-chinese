"""DuplexJev audio turn detector for LiveKit Agents 1.9.

The detector reads the turn state from the user's audio. ``AgentSession`` pushes
every input frame into the stream, calls ``predict()`` after the VAD has seen a
short silence, and waits up to ``prediction_timeout`` for a ``TurnDetectionEvent``.

The stream uses LiveKit's speech lifecycle callbacks to mark user audio. The
last assistant message is taken from ``chat_ctx`` when present, otherwise from
``attach()`` / ``set_assistant_said()``.
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import os
import time
from dataclasses import dataclass
from typing import Any, Callable
from uuid import uuid4

import aiohttp
import numpy as np

from livekit import rtc
from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.agents.language import LanguageCode
from livekit.agents.llm import ChatContext
from livekit.agents.voice.turn import TurnDetectionEvent

from .client import (
    DEFAULT_URL,
    HOSTED_PREDICTION_TIMEOUT,
    InvalidGatewayResponse,
    SAMPLE_RATE,
    SELF_HOSTED_PREDICTION_TIMEOUT,
    TURN_CLASSES,
    TURN_QUESTION,
    assistant_text,
    decision_answer,
    http_session,
    snippet,
    trim_leading_silence,
    wav16k,
)
from .log import logger
from .version import __version__


@dataclass(kw_only=True)
class _ClassifiedTurnEvent(TurnDetectionEvent):
    turn_class: str
    request_id: int


class TurnDetector:
    """Audio end-of-turn detection through a DuplexJev ``/v1/decide`` gateway.

    Pass it as ``turn_handling={"turn_detection": TurnDetector(...)}``. The
    session still needs a VAD; LiveKit ignores a streaming turn detector without
    one. ``vad.min_silence_duration`` must be at least 0.25 seconds.

    Args:
        api_url: DuplexJev gateway base URL. Defaults to ``DUPLEXJEV_API_URL``
            or the hosted trial API.
        api_key: Bearer token when the gateway requires one. Also read from
            ``DUPLEXJEV_API_KEY``.
        unlikely_threshold: Below this P(finished) + P(backchannel), LiveKit
            waits ``max_delay`` instead of ``min_delay``.
        on_answers: Called with the answer dict after every successful prediction.
        window_s: Seconds of the current user turn sent with each request.
        trim_silence: Drop quiet audio before the user started talking.
        prediction_timeout: How long LiveKit waits before committing without a
            prediction. Defaults to 4 s for the hosted API and 1 s otherwise.
        fallback_probability: P(finished) reported when the gateway fails.
        http_session: ``aiohttp.ClientSession`` to reuse.
    """

    def __init__(
        self,
        *,
        api_url: str | None = None,
        api_key: str | None = None,
        unlikely_threshold: float = 0.5,
        on_answers: Callable[[dict[str, Any]], Any] | None = None,
        window_s: float = 8.0,
        trim_silence: bool = True,
        prediction_timeout: float | None = None,
        fallback_probability: float = 1.0,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        api_url = api_url or os.environ.get("DUPLEXJEV_API_URL") or DEFAULT_URL
        self._base_url = api_url.rstrip("/")
        self._decide_url = self._base_url + "/v1/decide"
        api_key = api_key or os.environ.get("DUPLEXJEV_API_KEY")
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._headers["X-DuplexJev-Client"] = (
            f"livekit-plugins-duplexjev-detectors/{__version__}"
        )
        self._unlikely_threshold = unlikely_threshold
        self._on_answers = on_answers
        self._window_s = window_s
        self._trim_silence = trim_silence
        if prediction_timeout is None:
            prediction_timeout = (
                HOSTED_PREDICTION_TIMEOUT
                if self._base_url == DEFAULT_URL
                else SELF_HOSTED_PREDICTION_TIMEOUT
            )
        self._prediction_timeout = prediction_timeout
        if self._base_url == DEFAULT_URL:
            logger.info(
                "Using the free DuplexJev trial API. For a live agent, serve the model "
                "behind `duplexjev gateway` and pass its URL."
            )
        self._fallback_probability = fallback_probability
        self._http_session = http_session

        self._model_name = "DuplexJev"
        self.last_answers: dict[str, Any] = {}
        self.last_server_ms: float | None = None
        self.last_turn_class: str | None = None
        self.assistant_said: str = ""
        self.last_user_transcript: str = ""

    def set_assistant_said(self, text: str | None) -> None:
        """What the agent said just before the user's current turn."""
        self.assistant_said = " ".join((text or "").split())[-300:]

    def set_user_transcript(self, text: str | None) -> None:
        """The user's most recent transcript, kept for logs and diagnostics."""
        self.last_user_transcript = " ".join((text or "").split())[-300:]

    def attach(self, session: Any) -> None:
        """Follow the conversation so requests and logs carry the surrounding text."""
        session.on("conversation_item_added", self._on_conversation_item)
        session.on("user_input_transcribed", self._on_user_transcript)

    def _on_conversation_item(self, ev: Any) -> None:
        item = getattr(ev, "item", None)
        role = getattr(item, "role", None)
        if role not in ("assistant", "user"):
            return
        text = getattr(item, "text_content", None)
        if callable(text):
            text = text()
        if not text:
            return
        if role == "assistant":
            self.set_assistant_said(text)
        else:
            self.set_user_transcript(text)

    def _on_user_transcript(self, ev: Any) -> None:
        text = getattr(ev, "transcript", None)
        if text:
            self.set_user_transcript(text)

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return "duplexjev"

    @property
    def questions(self) -> list[dict[str, Any]]:
        question = TURN_QUESTION["en"]
        return [{**question, "options": list(question["options"])}]

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> TurnDetectorStream:
        return TurnDetectorStream(detector=self, conn_options=conn_options)

    async def unlikely_threshold(self, language: LanguageCode | None) -> float | None:
        return self._unlikely_threshold

    async def backchannel_threshold(
        self, language: LanguageCode | None
    ) -> float | None:
        return None

    async def supports_language(self, language: LanguageCode | None) -> bool:
        return True


class TurnDetectorStream:
    """Per-session audio buffer and ``/v1/decide`` requests."""

    def __init__(
        self, *, detector: TurnDetector, conn_options: APIConnectOptions
    ) -> None:
        self._detector = detector
        self._conn_options = conn_options
        self._chunks: list[np.ndarray] = []
        self._n_samples = 0
        self._origin = 0
        self._turn_mark: int | None = None
        self._agent_speech_started_at: float | None = None
        self._agent_speech_ended_at: float | None = None
        self._user_speech_ended_at: float | None = None
        self._max_samples = int(max(detector._window_s, 1.0) * SAMPLE_RATE * 2)
        self._in_rate: int | None = None
        self._resampler: rtc.AudioResampler | None = None
        self._last_audio_at: float | None = None
        self._closed = False

        self._stream_id = uuid4().hex
        self._ids = itertools.count(1)
        self._request_id: int | None = None
        self._request_fut: asyncio.Future[TurnDetectionEvent] | None = None
        self._request_task: asyncio.Task[None] | None = None

        self.last_answers: dict[str, Any] = {}
        self.last_server_ms: float | None = None

    @property
    def model(self) -> str:
        return self._detector.model

    @property
    def provider(self) -> str:
        return self._detector.provider

    @property
    def is_fallback(self) -> bool:
        return False

    @property
    def prediction_timeout(self) -> float:
        return self._detector._prediction_timeout

    async def unlikely_threshold(self, language: LanguageCode | None) -> float | None:
        return await self._detector.unlikely_threshold(language)

    async def backchannel_threshold(
        self, language: LanguageCode | None
    ) -> float | None:
        return await self._detector.backchannel_threshold(language)

    async def supports_language(self, language: LanguageCode | None) -> bool:
        return await self._detector.supports_language(language)

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if self._closed:
            return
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
        else:
            mono = rtc.AudioFrame(pcm.tobytes(), frame.sample_rate, 1, len(pcm))
            for out in self._resampler.push(mono):
                self._append(np.frombuffer(out.data, dtype=np.int16).copy())
        self._last_audio_at = time.time()

    def _append(self, pcm: np.ndarray) -> None:
        if not len(pcm):
            return
        self._chunks.append(pcm)
        self._n_samples += len(pcm)
        while (
            self._chunks and self._n_samples - len(self._chunks[0]) >= self._max_samples
        ):
            dropped = self._chunks.pop(0)
            self._n_samples -= len(dropped)
            self._origin += len(dropped)

    def _window(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, np.int16)
        pcm = np.concatenate(self._chunks)
        end = self._origin + self._n_samples
        begin = end - int(self._detector._window_s * SAMPLE_RATE)
        if self._turn_mark is not None:
            begin = max(begin, self._turn_mark)
        begin = max(begin, self._origin)
        window = pcm[begin - self._origin :]
        return trim_leading_silence(window) if self._detector._trim_silence else window

    def _clear_audio(self) -> None:
        self._chunks = []
        self._n_samples = 0
        self._origin = 0
        self._turn_mark = None
        self._user_speech_ended_at = None
        self._in_rate = None
        self._resampler = None

    def on_start_of_agent_speech(self, started_at: float) -> None:
        self._agent_speech_started_at = started_at

    def on_end_of_agent_speech(self, ended_at: float) -> None:
        self._agent_speech_started_at = None
        self._agent_speech_ended_at = ended_at

    def on_end_of_user_speech(self, ended_at: float) -> None:
        self._user_speech_ended_at = ended_at

    def on_start_of_user_speech(self, started_at: float, *, new_turn: bool) -> None:
        """Start a new audio window if the agent spoke between user utterances."""
        if new_turn or self._agent_spoke_since_user_speech(started_at):
            self.on_start_of_turn(started_at)

    def _agent_spoke_since_user_speech(self, started_at: float) -> bool:
        user_ended_at = self._user_speech_ended_at
        if user_ended_at is None:
            return False
        agent_started_at = self._agent_speech_started_at
        if agent_started_at is not None and agent_started_at <= started_at:
            return True
        agent_ended_at = self._agent_speech_ended_at
        return agent_ended_at is not None and user_ended_at < agent_ended_at

    def on_start_of_turn(self, started_at: float) -> None:
        """Mark where the current user turn starts in the audio buffer."""
        elapsed = max(0.0, time.time() - started_at)
        end = self._origin + self._n_samples
        self._turn_mark = max(self._origin, end - int(elapsed * SAMPLE_RATE))

    def predict(
        self, chat_ctx: ChatContext | None = None
    ) -> asyncio.Future[TurnDetectionEvent]:
        """Send the current user turn and return the future prediction."""
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[TurnDetectionEvent] = loop.create_future()
        if self._closed:
            event = self._event(1.0)
            self._log_result(next(self._ids), event, "fallback", reason="stream_closed")
            fut.set_result(event)
            return fut
        said = assistant_text(chat_ctx) if chat_ctx is not None else ""
        if said:
            self._detector.set_assistant_said(said)
        else:
            said = self._detector.assistant_said
        self.cancel_inference(reason="superseded")
        pcm = self._window()
        request_id = next(self._ids)
        self._request_id, self._request_fut = request_id, fut
        if not len(pcm):
            self._resolve(
                request_id,
                self._event(self._detector._fallback_probability),
                "fallback",
                reason="empty_audio",
            )
            return fut
        self._request_task = asyncio.create_task(
            self._run(request_id, wav16k(pcm), self._last_audio_at, said),
            name="duplexjev_turn_predict",
        )
        return fut

    def cancel_inference(
        self, *, timed_out: bool = False, reason: str | None = None
    ) -> None:
        """Abandon the in-flight request."""
        task = self._request_task
        if (request_id := self._request_id) is not None:
            self._resolve(
                request_id,
                self._event(0.0),
                "timeout" if timed_out else "cancelled",
                reason="endpointing_timeout" if timed_out else reason or "cancelled",
            )
        if task is not None and not task.done():
            task.cancel()

    def flush(self, reason: str | None = None) -> None:
        """Forget the buffered audio and any in-flight request."""
        self.cancel_inference(reason=reason or "flush")
        self._clear_audio()

    def end_input(self) -> None:
        self.flush(reason="end_input")
        self._closed = True

    async def aclose(self) -> None:
        self.end_input()

    async def _run(
        self,
        request_id: int,
        wav: bytes,
        last_audio_at: float | None,
        assistant_said: str,
    ) -> None:
        det = self._detector
        payload: dict[str, Any] = {
            "audio_b64": base64.b64encode(wav).decode(),
            "format": "wav",
            "lang": "en",
            "questions": det.questions,
        }
        if assistant_said:
            payload["assistant_said"] = assistant_said
        try:
            async with (
                http_session(det._http_session) as session,
                session.post(
                    det._decide_url,
                    json=payload,
                    headers=det._headers,
                    timeout=aiohttp.ClientTimeout(total=self._conn_options.timeout),
                ) as resp,
            ):
                if resp.status != 200:
                    self._resolve(
                        request_id,
                        self._event(det._fallback_probability),
                        "fallback",
                        reason="http_error",
                        http_status=resp.status,
                    )
                    return
                data = await resp.json()
            question = TURN_QUESTION["en"]
            turn_answer, scores = decision_answer(data, question)
            probabilities = {
                label: scores.get(option, 0.0)
                for label, option in zip(TURN_CLASSES, question["options"])
            }
            # A short acknowledgement with nobody else talking also ends the turn.
            p_finished = min(
                1.0, probabilities["finished"] + probabilities["backchannel"]
            )
            turn_class = max(probabilities, key=probabilities.__getitem__)
            server_ms = data.get("ms")
            inference_duration = (
                float(server_ms) / 1000 if server_ms is not None else None
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._resolve(
                request_id,
                self._event(det._fallback_probability),
                "fallback",
                reason=(
                    "invalid_response"
                    if isinstance(exc, InvalidGatewayResponse)
                    else "request_timeout"
                    if isinstance(exc, asyncio.TimeoutError)
                    else "request_failed"
                ),
                error_type=type(exc).__name__,
            )
            return

        if request_id != self._request_id:
            return
        if data.get("model"):
            det._model_name = str(data["model"])
        now = time.time()
        answers = {"turn": turn_answer}
        self.last_answers = det.last_answers = answers
        self.last_server_ms = det.last_server_ms = server_ms
        det.last_turn_class = turn_class
        extra: dict[str, Any] = {
            "answer": turn_answer.get("answer"),
            "turn_class": turn_class,
            "probabilities": probabilities,
        }
        if det.last_user_transcript:
            extra["user_said"] = snippet(det.last_user_transcript)
        if server_ms is not None:
            extra["server_ms"] = server_ms
        event = _ClassifiedTurnEvent(
            type="eot_prediction",
            end_of_turn_probability=p_finished,
            last_speaking_time=now,
            detection_delay=now - last_audio_at if last_audio_at is not None else None,
            inference_duration=inference_duration,
            turn_class=turn_class,
            request_id=request_id,
        )
        self._resolve(request_id, event, "predicted", **extra)
        if det._on_answers is not None:
            try:
                det._on_answers(answers)
            except Exception as exc:
                logger.warning("on_answers callback raised: %s", exc)

    def _resolve(
        self, request_id: int, event: TurnDetectionEvent, outcome: str, **details: Any
    ) -> None:
        if request_id != self._request_id:
            return
        fut = self._request_fut
        self._request_id = self._request_fut = self._request_task = None
        self._log_result(request_id, event, outcome, **details)
        if fut is not None and not fut.done():
            fut.set_result(event)

    def _log_result(
        self, request_id: int, event: TurnDetectionEvent, outcome: str, **details: Any
    ) -> None:
        log = (
            logger.warning
            if "error_type" in details or "http_status" in details
            else logger.info
        )
        log(
            "duplexjev turn",
            extra={
                "stream_id": self._stream_id,
                "request_id": request_id,
                "question": TURN_QUESTION["en"]["text"],
                "outcome": outcome,
                "probability": event.end_of_turn_probability,
                "unlikely_threshold": self._detector._unlikely_threshold,
                **details,
            },
        )

    @staticmethod
    def _event(probability: float) -> TurnDetectionEvent:
        return TurnDetectionEvent(
            type="eot_prediction",
            end_of_turn_probability=probability,
            last_speaking_time=time.time(),
        )
