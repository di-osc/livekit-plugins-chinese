from __future__ import annotations

import array
import asyncio
import base64
import contextlib
import json
import math
import os
import time
import weakref
from collections.abc import AsyncIterable, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import aiohttp

from livekit import rtc
from livekit.agents import APIConnectionError, APIError, llm, utils
from livekit.agents.llm.delegation import DEFAULT_GRACE_PERIOD
from livekit.agents.metrics import LLMMetrics, RealtimeModelMetrics
from livekit.agents.metrics.base import Metadata
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)
from livekit.agents.utils import is_given

from ..log import logger
from ._base import _normalize_schema_value, _process_base_url

# Qwen-Audio-Live accepts 16-bit mono PCM at 16 kHz and returns 24 kHz.
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
NUM_CHANNELS: Literal[1] = 1
_FRAME_MS = 20
_SAMPLES_PER_FRAME = INPUT_SAMPLE_RATE * _FRAME_MS // 1000
# Keep at most this much audio that arrived before session.updated.
_BACKLOG_S = 4.0
# A caller pause, on the model's clock, that ends a turn the model has answered.
_MIN_SILENCE_MS = 800
# Without a model reply, the caller's own quiet audio ends the turn.
_FALLBACK_SILENCE_MS = 2000
# Subtitle pieces of one reply often arrive after its audio. Hold them, then publish
# the whole reply once. A shorter wait would store each piece as its own message.
_ASSISTANT_TRANSCRIPT_FLUSH_S = 1.0
# A typed ask produces no speech until some input audio exists on the session timeline.
_PRIME_INPUT_S = 0.2
_BARE_REPLY = "请现在用语音回复。"
# A task result that arrives while the foreground is still talking replaces the
# sentence in progress. Wait until that speech is quiet. Output continues as
# silence after the sentence, and those frames must not keep the result waiting.
_COMMENTARY_HOLD_S = _MIN_SILENCE_MS / 1000
_COMMENTARY_GRACE_S = 0.35
_SPEECH_RMS = 0.0006 * 1.8

DEFAULT_LIVE_URL = "wss://maas.qianwenaiapi.com/api-ws/v1/live"
DEFAULT_SERVICE = "qwen-audio-3.1-live"
DEFAULT_LIVE_MODEL = "qwen-audio-4.0-realtime-preview"
DEFAULT_LIVE_VOICE = "yunshu"

QwenAudioLiveModelName = Literal[
    "qwen-audio-4.0-realtime-preview",
    "qwen-audio-3.1-realtime-flash",
]
QwenAudioLiveVoice = Literal[
    "yunshu",
    "xiaoman",
    "wanfeng",
    "qingyou",
    "poxiao",
    "maiya",
    "wulong",
    "xuesong",
]
QwenAudioLiveDelegationMode = Literal["client", "responses"]

_LIVE_MODELS = frozenset(
    {"qwen-audio-4.0-realtime-preview", "qwen-audio-3.1-realtime-flash"}
)
_LIVE_VOICES = frozenset(
    {
        "yunshu",
        "xiaoman",
        "wanfeng",
        "qingyou",
        "poxiao",
        "maiya",
        "wulong",
        "xuesong",
    }
)


class QwenAudioLiveResponses(dict[str, Any]):
    """Backend Responses model used when ``delegation="responses"``.

    ``model`` is required. ``instructions`` is the backend task prompt.
    ``tools`` configures tools for the hosted backend. LiveKit agent tools run
    in the application and are declared on the foreground session.
    """

    def __init__(
        self,
        *,
        model: str,
        instructions: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("Qwen Audio Live responses model must be a non-empty string")
        payload: dict[str, Any] = {"model": model}
        if instructions is not None:
            payload["instructions"] = instructions
        if tools is not None:
            payload["tools"] = tools
        super().__init__(payload)


@dataclass
class QwenAudioLiveDelegation(llm.DelegationCreatedEvent):
    """A task the foreground model handed off.

    Client mode is work for the application. Answer it with
    :meth:`QwenAudioLiveSession.append_commentary`, passing this id. Responses
    mode is work the platform runs on the configured backend model.
    """

    mode: QwenAudioLiveDelegationMode = "client"
    pending_transcript: str = ""
    """Caller turn still open when the model delegated. It is not in the chat context yet."""
    summary: str = ""
    """Task summary from ``session.delegation.created``, when the service sends one."""
    context: dict[str, Any] | None = None
    supplements: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _LiveOptions:
    model: str
    voice: str
    service: str
    delegation: QwenAudioLiveDelegationMode
    responses: dict[str, Any]
    api_key: str
    base_url: str
    delegation_recovery: llm.DelegationDetectionOptions | None
    conn_options: APIConnectOptions


@dataclass
class _Speech:
    message_id: str
    started_at: float
    text: str = ""
    start_ms: float | None = None
    end_ms: float | None = None
    quiet_ms: float = 0.0
    delegated: bool = False


def _live_tool_schemas(tools: list[llm.Tool]) -> list[dict[str, Any]]:
    """Convert LiveKit tools to Qwen-Audio-Live's flat function schema."""
    supported = [
        tool for tool in tools if isinstance(tool, (llm.FunctionTool, llm.RawFunctionTool))
    ]
    if len(supported) != len(tools):
        logger.warning(
            "Qwen Audio Live ignores unsupported provider tools",
            extra={"unsupported_tool_count": len(tools) - len(supported)},
        )
    schemas = llm.ToolContext(supported).parse_function_tools(
        "openai.responses", strict=False
    )
    converted: list[dict[str, Any]] = []
    for schema in schemas:
        flat = dict(schema)
        function = flat.get("function")
        if isinstance(function, dict) and "name" not in flat:
            flat = {"type": "function", **function}
        parameters = flat.get("parameters")
        if isinstance(parameters, dict):
            flat["parameters"] = _normalize_schema_value(parameters)
        flat.pop("strict", None)
        converted.append(flat)
    return converted


def _resolve_recovery(
    config: bool | llm.DelegationDetectionOptions,
) -> llm.DelegationDetectionOptions | None:
    if config is False:
        return None
    options: llm.DelegationDetectionOptions = {} if config is True else dict(config)
    detector = options.get("detector") or llm.DelegationDetector()
    return llm.DelegationDetectionOptions(
        detector=detector,
        grace_period=options.get("grace_period", DEFAULT_GRACE_PERIOD),
    )


def _connection_error(message: str) -> APIConnectionError:
    return APIConnectionError(message)


class QwenAudioLive(llm.DuplexModel):
    """Qwen-Audio-Live full-duplex voice model.

    Pass it to ``AgentSession(llm=)``. The foreground model listens and speaks
    at the same time. Client delegation hands a task to the application;
    responses delegation runs it on a backend model. Audio sent to the service
    is 16 kHz mono PCM16, and audio it returns is 24 kHz mono PCM16.
    """

    def __init__(
        self,
        *,
        model: QwenAudioLiveModelName = DEFAULT_LIVE_MODEL,
        voice: QwenAudioLiveVoice | str = DEFAULT_LIVE_VOICE,
        delegation: QwenAudioLiveDelegationMode = "client",
        responses_options: NotGivenOr[QwenAudioLiveResponses | dict[str, Any]] = NOT_GIVEN,
        delegation_recovery: bool | llm.DelegationDetectionOptions = False,
        api_key: str | None = None,
        base_url: NotGivenOr[str] = NOT_GIVEN,
        service: str = DEFAULT_SERVICE,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        """Create a Qwen-Audio-Live duplex model.

        Args:
            model: Foreground voice model. ``qwen-audio-4.0-realtime-preview``
                is the duplex model. ``qwen-audio-3.1-realtime-flash`` is also
                accepted by the service.
            voice: System voice id. Defaults to ``yunshu``.
            delegation: ``client`` gives each delegated task to the application.
                ``responses`` runs it on ``responses_options``.
            responses_options: Backend model, instructions, and optional tools.
                Required when ``delegation`` is ``responses``.
            delegation_recovery: When the model transcribes a turn and does not
                delegate it, judge that turn and call :meth:`delegate` if it
                needed the backend. ``True`` uses
                :class:`~livekit.agents.llm.DelegationDetector`. Off by default.
            api_key: DashScope key. Falls back to ``DASHSCOPE_API_KEY``.
            base_url: WebSocket endpoint. The service id is added as the
                ``model`` query parameter.
            service: Service id in the WebSocket URL. Defaults to
                ``qwen-audio-3.1-live``.
            http_session: Optional shared ``aiohttp`` session.
            conn_options: Connect timeout and retry policy.

        Raises:
            ValueError: If the key, model, voice, or delegation configuration
                is invalid.
        """
        super().__init__(
            capabilities=llm.DuplexCapabilities(
                user_transcription=True,
                auto_tool_reply_generation=True,
                mutable_chat_context=True,
                mutable_instructions=True,
                mutable_tools=True,
            )
        )
        if model not in _LIVE_MODELS:
            choices = ", ".join(sorted(_LIVE_MODELS))
            raise ValueError(f"unsupported Qwen Audio Live model {model!r}; use {choices}")
        if not isinstance(voice, str) or voice not in _LIVE_VOICES:
            choices = ", ".join(sorted(_LIVE_VOICES))
            raise ValueError(f"unsupported Qwen Audio Live voice {voice!r}; use {choices}")
        if delegation not in {"client", "responses"}:
            raise ValueError("Qwen Audio Live delegation must be 'client' or 'responses'")
        responses: dict[str, Any] = {}
        if is_given(responses_options):
            responses = dict(responses_options)
        if delegation == "responses" and not str(responses.get("model") or "").strip():
            raise ValueError(
                "delegation='responses' requires responses_options with a backend model"
            )
        if delegation == "client" and responses:
            raise ValueError("responses_options is only valid when delegation='responses'")
        resolved_key = api_key or os.environ.get("DASHSCOPE_API_KEY")
        if not resolved_key:
            raise ValueError("Qwen Audio Live requires api_key or DASHSCOPE_API_KEY")
        if not service.strip():
            raise ValueError("Qwen Audio Live service must be a non-empty string")
        self._opts = _LiveOptions(
            model=model,
            voice=voice,
            service=service,
            delegation=delegation,
            responses=responses,
            api_key=resolved_key,
            base_url=base_url if is_given(base_url) else DEFAULT_LIVE_URL,
            delegation_recovery=_resolve_recovery(delegation_recovery),
            conn_options=conn_options,
        )
        self._http_session = http_session
        self._http_session_owned = False
        self._sessions: weakref.WeakSet[QwenAudioLiveSession] = weakref.WeakSet()

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Qianwen AI"

    def audio_gate(self) -> llm.FixedGate:
        """Keep one utterance open across pauses shorter than 800 ms."""
        return llm.FixedGate(0.0006, min_silence_duration=_MIN_SILENCE_MS / 1000)

    def session(self) -> QwenAudioLiveSession:
        sess = QwenAudioLiveSession(self)
        self._sessions.add(sess)
        return sess

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if self._http_session is None:
            try:
                self._http_session = utils.http_context.http_session()
            except RuntimeError:
                self._http_session = aiohttp.ClientSession()
                self._http_session_owned = True
        return self._http_session

    async def aclose(self) -> None:
        sessions = list(self._sessions)
        await asyncio.gather(*[session.aclose() for session in sessions])
        if self._http_session_owned and self._http_session is not None:
            await self._http_session.close()
            self._http_session = None


class QwenAudioLiveSession(
    llm.DuplexSession[Literal["qwen_server_event_received", "qwen_client_event_queued"]]
):
    """One Qwen-Audio-Live WebSocket, reached through ``Agent.duplex_session``.

    Extra events:

    * ``qwen_server_event_received``: raw server event.
    * ``qwen_client_event_queued``: raw client event.
    * ``delegation_created``: a :class:`QwenAudioLiveDelegation`.

    :meth:`append_commentary`, :meth:`append_thinking`, and
    :meth:`append_instructions` queue work and return without waiting.
    """

    def __init__(self, live_model: QwenAudioLive) -> None:
        super().__init__(live_model)
        self._live_model = live_model
        self._opts = live_model._opts
        self._tools = llm.ToolContext.empty()
        self._instructions: str | None = None
        self._history = llm.ChatContext.empty()
        self._audio_ch: utils.aio.Chan[llm.DuplexAudioFrame] = utils.aio.Chan()
        self._msg_ch: utils.aio.Chan[dict[str, Any]] = utils.aio.Chan()
        self._input_resampler: rtc.AudioResampler | None = None
        self._bstream = utils.audio.AudioByteStream(
            INPUT_SAMPLE_RATE,
            NUM_CHANNELS,
            samples_per_channel=_SAMPLES_PER_FRAME,
        )
        self._backlog = bytearray()
        self._send_ready = False
        self._session_created = asyncio.Event()
        self._session_updated = asyncio.Event()
        self._session_id: str | None = None
        self._speech: dict[Literal["user", "assistant"], _Speech] = {}
        self._reply_times: list[float] = []
        self._seen_event_ids: set[str] = set()
        self._foreground_calls: set[str] = set()
        self._backend_running: dict[str | None, set[str]] = {}
        self._backend_open_calls: set[str] = set()
        self._backend_response_pending = False
        self._open_client_delegations: set[str] = set()
        self._local_delegation_ids: set[str] = set()
        self._delegate_request_id: str | None = None
        self._delegation: tuple[str, float] | None = None
        self._startup_items: list[llm.ChatItem] = []
        self._asked_item_id: str | None = None
        self._assistant_flush: asyncio.TimerHandle | None = None
        self._last_output_wall = 0.0
        self._held_commentary: list[tuple[str, str]] = []
        self._held_since = 0.0
        self._commentary_release: asyncio.TimerHandle | None = None
        self._input_sent = False
        self._input_muted = False
        self._usage_seconds = 0.0
        self._retries = 0
        self._main_atask = asyncio.create_task(self._main_task(), name="QwenAudioLive._main")

    @property
    def session_id(self) -> str | None:
        """Service session id from ``session.updated``."""
        return self._session_id

    @property
    def audio_stream(self) -> AsyncIterable[llm.DuplexAudioFrame]:
        return self._audio_ch

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    @property
    def background_work_running(self) -> bool:
        return bool(
            self._open_client_delegations
            or self._backend_running
            or self._backend_open_calls
            or self._backend_response_pending
            or self._delegate_request_id
        )

    @property
    def _delegation_detection(self) -> llm.DelegationDetectionOptions | None:
        return self._opts.delegation_recovery

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if (speech := self._speech.get("user")) is not None:
            speech.quiet_ms += frame.duration * 1000
            if speech.quiet_ms >= _FALLBACK_SILENCE_MS:
                self._end_speech("user")
        for resampled in self._resample(frame):
            for chunk in self._bstream.write(resampled.data.tobytes()):
                self._emit_input_audio(chunk.data.tobytes())

    def push_video(self, frame: rtc.VideoFrame) -> None:
        del frame

    def append_commentary(self, text: str, *, delegation_id: str | None = None) -> None:
        """Give the foreground model something to say, in its own words.

        Under client delegation this answers a :class:`QwenAudioLiveDelegation`.
        The same id can be used again to continue that task. A result is held
        until the sentence already being spoken finishes, so it does not replace
        that sentence.
        """
        if delegation_id is not None:
            self._held_commentary.append((text, delegation_id))
            if self._held_since <= 0:
                self._held_since = time.time()
            self._arm_commentary_release()
            return
        self._send_commentary(text, None)

    def _send_commentary(self, text: str, delegation_id: str | None) -> None:
        if delegation_id is not None and text.strip():
            # The service can acknowledge a result without speaking it.
            text = f"请用语音向用户说明以下任务结果：\n{text}"
        self._append("session.commentary.append", text, delegation_id)
        if delegation_id is not None:
            self._open_client_delegations.discard(delegation_id)

    def _output_is_quiet(self) -> bool:
        if self._last_output_wall <= 0:
            return True
        return time.time() - self._last_output_wall >= _COMMENTARY_HOLD_S

    def _arm_commentary_release(self) -> None:
        self._cancel_commentary_release()
        if not self._held_commentary:
            return
        if self._output_is_quiet():
            delay = max(0.0, _COMMENTARY_GRACE_S - (time.time() - self._held_since))
        else:
            delay = max(0.0, _COMMENTARY_HOLD_S - (time.time() - self._last_output_wall))
        self._commentary_release = asyncio.get_running_loop().call_later(
            delay, self._release_commentary
        )

    def _cancel_commentary_release(self) -> None:
        if self._commentary_release is not None:
            self._commentary_release.cancel()
            self._commentary_release = None

    def _release_commentary(self, force: bool = False) -> None:
        self._cancel_commentary_release()
        if not self._held_commentary:
            return
        grace_done = time.time() - self._held_since >= _COMMENTARY_GRACE_S
        if not force and (not self._output_is_quiet() or not grace_done):
            self._arm_commentary_release()
            return
        pending = self._held_commentary
        self._held_commentary = []
        self._held_since = 0.0
        for text, delegation_id in pending:
            self._send_commentary(text, delegation_id)

    def append_thinking(self, text: str, *, delegation_id: str | None = None) -> None:
        """Report task progress. The foreground model does not read it aloud."""
        self._append("session.thinking.append", text, delegation_id)

    def append_instructions(self, text: str, *, delegation_id: str | None = None) -> None:
        """Ask the foreground model to collect a missing detail for this task.

        Without ``delegation_id``, the text is added to the session instructions.
        """
        if delegation_id is None:
            base = self._instructions or ""
            self._instructions = f"{base}\n{text}".strip()
            self._queue_session_update()
            return
        self._append("session.instruction.append", text, delegation_id)

    def mute_input(self) -> None:
        """Stop sending microphone audio. The session stays open."""
        self._input_muted = True
        self.send_event({"type": "session.input_audio.mute"})

    def unmute_input(self) -> None:
        self._input_muted = False
        self.send_event({"type": "session.input_audio.unmute"})

    def delegate(self, instructions: str | None = None) -> None:
        """Start a delegation for a turn the model did not delegate itself.

        Client mode emits ``delegation_created`` immediately, with
        ``source="manual"``. Responses mode asks the backend and emits the
        event when the service confirms it.
        """
        if not self._session_updated.is_set():
            raise llm.RealtimeError("Qwen Audio Live cannot delegate before the session is ready")
        if self._opts.delegation == "client":
            delegation_id = utils.shortuuid("lk_delegation_")
            self._local_delegation_ids.add(delegation_id)
            self._open_client_delegations.add(delegation_id)
            # The service never issued this id, so the note stays on the event
            # the application reads. A thinking append would be rejected.
            self._emit_delegation(
                delegation_id,
                source="manual",
                mode="client",
                summary=instructions or "",
            )
            return
        if self._delegate_request_id is not None:
            raise llm.RealtimeError("Qwen Audio Live is still waiting for the last delegate()")
        if self._backend_open_calls or any(self._backend_running.values()):
            raise llm.RealtimeError(
                "Qwen Audio Live cannot delegate while a function call is open"
            )
        if instructions:
            self.send_event(
                {
                    "type": "response.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": instructions}],
                    },
                }
            )
        self._delegate_request_id = utils.shortuuid("delegate_")
        self.send_event({"type": "response.create", "event_id": self._delegate_request_id})

    def send_event(self, event: dict[str, Any]) -> None:
        """Queue a client event. An ``event_id`` is added when missing."""
        event.setdefault("event_id", utils.shortuuid("evt_"))
        self.emit("qwen_client_event_queued", event)
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._msg_ch.send_nowait(event)

    async def aclose(self) -> None:
        if self._closing:
            return
        closed = await self._release_and_close()
        with contextlib.suppress(asyncio.CancelledError):
            await closed

    async def _release_and_close(self) -> asyncio.Future[None]:
        self._end_speech("assistant")
        self._release_commentary(force=True)
        await super().aclose()
        self._audio_ch.close()
        self._session_created.set()
        self._session_updated.set()
        self._msg_ch.close()
        return self._main_atask

    async def _update_instructions(self, instructions: str) -> None:
        self._instructions = instructions
        self._queue_session_update()

    async def _update_tools(self, tools: list[llm.Tool]) -> None:
        self._tools = llm.ToolContext(tools)
        self._queue_session_update()

    def _update_options(self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN) -> None:
        if is_given(tool_choice) and tool_choice not in (None, "auto"):
            logger.warning(
                "Qwen Audio Live chooses tools automatically; ignoring tool_choice",
                extra={"tool_choice": tool_choice},
            )

    async def _append_items(self, items: list[llm.ChatItem]) -> None:
        self._history.insert(items)
        if not self._send_ready:
            self._startup_items.extend(items)
            return
        self._send_items(items)

    def _generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> None:
        del tool_choice, tools
        # commentary.append is the caller's text, not a stage direction. The English
        # "speak now" wrapper is answered with silence, so LiveKit never hears a reply.
        self._prime_input_timeline()
        if is_given(instructions) and instructions.strip():
            self.append_commentary(instructions.strip())
            return
        newest = self._history.items[-1] if self._history.items else None
        typed = (
            newest.text_content
            if isinstance(newest, llm.ChatMessage)
            and newest.role == "user"
            and newest.transcript_confidence is None
            and newest.id != self._asked_item_id
            else None
        )
        self._asked_item_id = newest.id if newest is not None else None
        self.append_commentary(typed or _BARE_REPLY)

    def _prime_input_timeline(self) -> None:
        if self._input_sent or self._backlog:
            return
        silence = b"\x00\x00" * _SAMPLES_PER_FRAME
        frames = int(_PRIME_INPUT_S * 1000 / _FRAME_MS)
        for _ in range(frames):
            self._emit_input_audio(silence)

    def _session_update_event(self) -> dict[str, Any]:
        session: dict[str, Any] = {
            "model": self._opts.model,
            "modalities": ["text", "audio"],
            "voice": self._opts.voice,
            "input_audio_format": "pcm",
            "output_audio_format": "pcm",
            "turn_detection": {"type": "duplex"},
            "delegation": self._delegation_payload(),
        }
        if self._instructions:
            session["instructions"] = self._instructions
        tools = _live_tool_schemas(self._tools.flatten())
        if tools:
            # Hosted delegation may reject client-executed function results.
            # Foreground functions use the session's client tool channel.
            session["tools"] = tools
        return {"type": "session.update", "session": session}

    def _delegation_payload(self) -> dict[str, Any]:
        if self._opts.delegation == "client":
            return {"type": "client"}
        return {"type": "responses", "responses": dict(self._opts.responses)}

    def _queue_session_update(self) -> None:
        if self._send_ready:
            self.send_event(self._session_update_event())

    def _append(
        self,
        event_type: str,
        text: str,
        delegation_id: str | None,
    ) -> None:
        if delegation_id in self._local_delegation_ids:
            delegation_id = None
        event: dict[str, Any] = {"type": event_type, "content": text}
        if delegation_id is not None:
            event["delegation_id"] = delegation_id
        self.send_event(event)

    def _emit_input_audio(self, pcm: bytes) -> None:
        if not pcm:
            return
        self._input_sent = True
        if not self._send_ready:
            self._backlog.extend(pcm)
            extra = len(self._backlog) - int(_BACKLOG_S * INPUT_SAMPLE_RATE) * 2
            if extra > 0:
                if extra % 2:
                    extra += 1
                del self._backlog[:extra]
            return
        self.send_event(
            {
                "type": "session.input_audio.append",
                "audio": base64.b64encode(pcm).decode("ascii"),
            }
        )

    def _flush_backlog(self) -> None:
        pcm = bytes(self._backlog)
        self._backlog.clear()
        self._send_ready = True
        for offset in range(0, len(pcm), _SAMPLES_PER_FRAME * 2):
            self._emit_input_audio(pcm[offset : offset + _SAMPLES_PER_FRAME * 2])
        if self._startup_items:
            items = self._startup_items
            self._startup_items = []
            self._send_items(items)
        if self._input_muted:
            self.send_event({"type": "session.input_audio.mute"})

    def _send_items(self, items: list[llm.ChatItem]) -> None:
        backend_outputs: list[llm.FunctionCallOutput] = []
        for item in items:
            if isinstance(item, llm.ChatMessage) and item.role in {"system", "developer"}:
                if text := item.text_content:
                    self.append_instructions(text)
                continue
            if isinstance(item, llm.FunctionCallOutput):
                if item.call_id in self._foreground_calls:
                    self.send_event(
                        {
                            "type": "session.item.create",
                            "item": {
                                "type": "function_call_output",
                                "call_id": item.call_id,
                                "output": item.output or "",
                            },
                        }
                    )
                    self._foreground_calls.discard(item.call_id)
                    continue
                if item.call_id in self._backend_open_calls or any(
                    item.call_id in calls for calls in self._backend_running.values()
                ):
                    backend_outputs.append(item)
                continue
            if (
                isinstance(item, llm.ChatMessage)
                and item.role == "user"
                and (text := item.text_content)
            ):
                self.send_event(
                    {
                        "type": "session.item.create",
                        "item": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": text}],
                        },
                    }
                )
        for output in backend_outputs:
            self.send_event(
                {
                    "type": "response.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": output.call_id,
                        "output": output.output or "",
                    },
                }
            )
            self._backend_open_calls.discard(output.call_id)
            for calls in self._backend_running.values():
                calls.discard(output.call_id)
        if backend_outputs:
            self._backend_response_pending = True
            self._continue_response()

    def _continue_response(self) -> None:
        if self._backend_running or self._backend_open_calls or not self._backend_response_pending:
            return
        self._backend_response_pending = False
        self.send_event({"type": "response.create"})

    def _resample(self, frame: rtc.AudioFrame) -> Iterator[rtc.AudioFrame]:
        if self._input_resampler is not None and (
            frame.sample_rate != self._input_resampler._input_rate
        ):
            self._input_resampler = None
        if self._input_resampler is None and (
            frame.sample_rate != INPUT_SAMPLE_RATE or frame.num_channels != NUM_CHANNELS
        ):
            self._input_resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=INPUT_SAMPLE_RATE,
                num_channels=NUM_CHANNELS,
            )
        if self._input_resampler is not None:
            yield from self._input_resampler.push(frame)
        else:
            yield frame

    @utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        await self._configured.wait()
        if self._closing:
            return
        while not self._closing:
            try:
                ws = await self._connect()
                await self._run_ws(ws)
                self._retries = 0
            except APIError as error:
                if (
                    self._closing
                    or not error.retryable
                    or self._retries >= self._opts.conn_options.max_retry
                ):
                    if not self._closing:
                        logger.error(
                            "Qwen Audio Live connection failed",
                            extra={"error": str(error), "retryable": error.retryable},
                        )
                        self._emit_error(error, recoverable=False)
                    return
                self._retries += 1
                await asyncio.sleep(self._opts.conn_options.retry_interval)
            except Exception as error:
                if not self._closing:
                    logger.exception("Qwen Audio Live session stopped")
                    self._emit_error(error, recoverable=False)
                return
        self._audio_ch.close()

    async def _connect(self) -> aiohttp.ClientWebSocketResponse:
        url = _process_base_url(self._opts.base_url, self._opts.service)
        headers = {"Authorization": f"Bearer {self._opts.api_key}"}
        started = time.perf_counter()
        try:
            ws = await asyncio.wait_for(
                self._live_model._ensure_http_session().ws_connect(url=url, headers=headers),
                timeout=self._opts.conn_options.timeout,
            )
        except asyncio.TimeoutError as error:
            raise _connection_error("Qwen Audio Live connection timed out") from error
        except aiohttp.ClientError as error:
            raise _connection_error("Qwen Audio Live connection failed") from error
        self._report_connection_acquired(time.perf_counter() - started)
        return ws

    async def _run_ws(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self._session_created.clear()
        self._session_updated.clear()
        self._send_ready = False
        reconnecting = self._session_id is not None

        async def send_task() -> None:
            await self._session_created.wait()
            if self._closing:
                return
            update = self._session_update_event()
            update.setdefault("event_id", utils.shortuuid("evt_"))
            self.emit("qwen_client_event_queued", update)
            await self._send_direct(ws, update)
            await self._session_updated.wait()
            if self._closing:
                return
            self._flush_backlog()
            if reconnecting:
                self.emit("session_reconnected", llm.RealtimeSessionReconnectedEvent())
            async for event in self._msg_ch:
                await self._send_direct(ws, event)
                if self._closing:
                    break
            with contextlib.suppress(APIError):
                await self._send_direct(ws, {"type": "session.close"})

        async def recv_task() -> None:
            while True:
                try:
                    message = await ws.receive()
                except (aiohttp.ClientError, ConnectionError, OSError, RuntimeError) as error:
                    raise _connection_error("Qwen Audio Live receive failed") from error
                if message.type in {
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSING,
                }:
                    if self._closing:
                        return
                    raise _connection_error("Qwen Audio Live connection closed")
                if message.type == aiohttp.WSMsgType.ERROR:
                    raise _connection_error("Qwen Audio Live websocket failed")
                if message.type != aiohttp.WSMsgType.TEXT:
                    continue
                try:
                    event = json.loads(message.data)
                except json.JSONDecodeError:
                    logger.warning("Qwen Audio Live ignored a non-JSON event")
                    continue
                if not isinstance(event, dict):
                    continue
                self.emit("qwen_server_event_received", event)
                try:
                    self._handle_event(event)
                except APIError:
                    raise
                except Exception:
                    logger.exception(
                        "failed to handle Qwen Audio Live event",
                        extra={"event_type": event.get("type")},
                    )

        tasks = [
            asyncio.create_task(send_task(), name="QwenAudioLive.send"),
            asyncio.create_task(recv_task(), name="QwenAudioLive.recv"),
        ]
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if self._closing:
                return
            for task in done:
                task.result()
        finally:
            with contextlib.suppress(Exception):
                await ws.close()

    async def _send_direct(
        self, ws: aiohttp.ClientWebSocketResponse, event: dict[str, Any]
    ) -> None:
        event.setdefault("event_id", utils.shortuuid("evt_"))
        try:
            await ws.send_str(json.dumps(event))
        except (aiohttp.ClientError, ConnectionError, OSError, RuntimeError) as error:
            raise _connection_error("Qwen Audio Live send failed") from error

    def _handle_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        event_id = event.get("event_id")
        if (
            isinstance(event_id, str)
            and event_id
            and event_type not in {"session.created", "session.updated"}
        ):
            if event_id in self._seen_event_ids:
                return
            self._seen_event_ids.add(event_id)

        if event_type == "session.created":
            self._session_created.set()
        elif event_type == "session.updated":
            session = event.get("session")
            if isinstance(session, dict) and isinstance(session.get("id"), str):
                self._session_id = session["id"]
            # A server that skips session.created still has to unblock the first update.
            self._session_created.set()
            self._session_updated.set()
        elif event_type == "session.output_audio.delta":
            self._handle_output_audio(event)
        elif event_type == "session.output_transcript.delta":
            self._handle_transcript("assistant", event)
        elif event_type == "session.input_transcript.delta":
            self._handle_transcript("user", event)
        elif event_type == "session.delegation.created":
            self._handle_delegation(event)
        elif event_type == "session.event":
            self._handle_function_item(event.get("event"), backend=False, delegation_id=None)
        elif event_type == "response.event":
            self._handle_response_event(event)
        elif event_type == "session.usage.updated":
            self._handle_usage(event.get("usage"))
        elif event_type == "session.closed":
            self._handle_usage(event.get("usage"))
            if not self._closing:
                raise _connection_error(
                    f"Qwen Audio Live session closed: {event.get('reason') or 'unknown'}"
                )
        elif event_type == "error":
            self._handle_error(event.get("error") or {})

    def _handle_output_audio(self, event: dict[str, Any]) -> None:
        delta = event.get("delta")
        if not isinstance(delta, str) or not delta:
            return
        data = base64.b64decode(delta)
        if not data:
            return
        start_ms = event.get("start_ms")
        frame = llm.DuplexAudioFrame(
            frame=rtc.AudioFrame(
                data=data,
                sample_rate=OUTPUT_SAMPLE_RATE,
                num_channels=NUM_CHANNELS,
                samples_per_channel=len(data) // 2,
            ),
            start_ms=int(start_ms) if isinstance(start_ms, (int, float)) else None,
        )
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._audio_ch.send_nowait(frame)
        if _frame_rms(frame.frame) < _SPEECH_RMS:
            return
        self._last_output_wall = time.time()
        if self._held_commentary:
            self._arm_commentary_release()

    def _handle_transcript(
        self, role: Literal["user", "assistant"], event: dict[str, Any]
    ) -> None:
        delta = event.get("delta")
        if not isinstance(delta, str) or not delta:
            return
        start_ms = _optional_ms(event.get("start_ms"))
        end_ms = _optional_ms(event.get("end_ms"))
        speech = self._speech.get(role)
        ends = False
        if role == "user":
            if (
                speech is not None
                and (reply_time := self._turn_reply_time(speech)) is not None
                and start_ms is not None
                and start_ms > reply_time
            ):
                ends = speech.end_ms is not None and start_ms - speech.end_ms > _MIN_SILENCE_MS
                if not ends:
                    self._reply_times = [item for item in self._reply_times if item >= start_ms]
        else:
            user = self._speech.get("user")
            ends = (
                speech is not None
                and speech.end_ms is not None
                and start_ms is not None
                and (
                    start_ms - speech.end_ms > _MIN_SILENCE_MS
                    or (
                        user is not None
                        and user.start_ms is not None
                        and user.end_ms is not None
                        and speech.end_ms <= user.start_ms
                        and user.end_ms <= start_ms
                    )
                )
            )
        if ends:
            self._end_speech(role)
            speech = None
        if speech is None:
            speech = self._speech[role] = _Speech(
                message_id=utils.shortuuid("speech_"),
                started_at=time.time(),
                start_ms=start_ms,
                delegated=role == "user" and self.background_work_running,
            )
            if role == "assistant":
                self._reply_times.append(math.inf if start_ms is None else start_ms)
            elif start_ms is not None:
                self._reply_times = [item for item in self._reply_times if item > start_ms]
            self._history.insert(
                llm.ChatMessage(
                    id=speech.message_id,
                    role=role,
                    content=[""],
                    transcript_confidence=1.0 if role == "user" else None,
                )
            )
            if role == "user":
                self.emit("input_speech_started", llm.InputSpeechStartedEvent())
        if role == "assistant" and (user := self._speech.get("user")) is not None:
            if (
                user.end_ms is not None
                and start_ms is not None
                and start_ms - user.end_ms > _MIN_SILENCE_MS
                and self._turn_reply_time(user) is not None
            ):
                self._end_speech("user")
        speech.text += delta
        speech.quiet_ms = 0.0
        if end_ms is not None:
            speech.end_ms = max(speech.end_ms or 0, end_ms)
        if isinstance(message := self._history.get_by_id(speech.message_id), llm.ChatMessage):
            message.content = [speech.text]
        if role == "user":
            self.emit(
                "input_audio_transcription_completed",
                llm.InputTranscriptionCompleted(
                    item_id=speech.message_id,
                    transcript=speech.text,
                    is_final=False,
                    turn_started_at=speech.started_at,
                ),
            )
            return
        # One reply is many session.output_transcript.delta events. Publishing each
        # one with its own timestamp makes the duplex adapter store it as a separate
        # chat item once the audio has already played.
        self._schedule_assistant_flush()

    def _schedule_assistant_flush(self) -> None:
        self._cancel_assistant_flush()
        self._assistant_flush = asyncio.get_running_loop().call_later(
            _ASSISTANT_TRANSCRIPT_FLUSH_S, self._end_speech, "assistant"
        )

    def _cancel_assistant_flush(self) -> None:
        if self._assistant_flush is not None:
            self._assistant_flush.cancel()
            self._assistant_flush = None

    def _publish_assistant_transcript(self, speech: _Speech) -> None:
        if not speech.text:
            return
        self.emit(
            "transcript_delta",
            llm.DuplexOutputTranscriptDelta(
                text=speech.text,
                start_ms=int(speech.start_ms) if speech.start_ms is not None else None,
                end_ms=int(speech.end_ms) if speech.end_ms is not None else None,
            ),
        )

    def _turn_reply_time(self, user: _Speech) -> float | None:
        start_ms = user.start_ms
        return min(
            (item for item in self._reply_times if start_ms is None or item > start_ms),
            default=None,
        )

    def _end_speech(self, role: Literal["user", "assistant"]) -> None:
        if role == "assistant":
            self._cancel_assistant_flush()
        speech = self._speech.pop(role, None)
        if speech is None:
            return
        if role == "assistant":
            self._publish_assistant_transcript(speech)
            return
        if (reply_time := self._turn_reply_time(speech)) is not None:
            self._reply_times = [item for item in self._reply_times if reply_time < item < math.inf]
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=speech.message_id,
                transcript=speech.text,
                is_final=True,
                turn_started_at=speech.started_at,
                delegated=speech.delegated or self.background_work_running,
            ),
        )
        self.emit(
            "input_speech_stopped",
            llm.InputSpeechStoppedEvent(user_transcription_enabled=False),
        )

    def _handle_delegation(self, event: dict[str, Any]) -> None:
        delegation_id = event.get("delegation_id")
        nested = event.get("delegation")
        if not isinstance(delegation_id, str) and isinstance(nested, dict):
            delegation_id = nested.get("id")
        if not isinstance(delegation_id, str) or not delegation_id:
            logger.warning("Qwen Audio Live delegation has no id")
            return
        client_event_id = event.get("client_event_id")
        manual = (
            isinstance(client_event_id, str) and client_event_id == self._delegate_request_id
        )
        offset = _optional_ms(event.get("offset_ms"))
        if not manual:
            reply_time = math.inf if offset is None else offset
            self._reply_times.append(reply_time)
            self._delegation = (delegation_id, reply_time)
        if manual or (
            self._delegate_request_id is not None and not isinstance(client_event_id, str)
        ):
            self._delegate_request_id = None
        summary = event.get("summary") if isinstance(event.get("summary"), str) else ""
        context = event.get("context") if isinstance(event.get("context"), dict) else None
        supplements = event.get("supplements")
        mode: QwenAudioLiveDelegationMode = (
            "client" if self._opts.delegation == "client" else "responses"
        )
        if mode == "client" and not manual:
            self._open_client_delegations.add(delegation_id)
        self._emit_delegation(
            delegation_id,
            source="manual" if manual else "model",
            mode=mode,
            summary=summary,
            context=context,
            supplements=supplements if isinstance(supplements, list) else [],
        )

    def _emit_delegation(
        self,
        delegation_id: str,
        *,
        source: Literal["model", "manual"],
        mode: QwenAudioLiveDelegationMode,
        summary: str = "",
        context: dict[str, Any] | None = None,
        supplements: list[dict[str, Any]] | None = None,
    ) -> None:
        speech = self._speech.get("user")
        if speech is not None:
            speech.delegated = True
        self.emit(
            "delegation_created",
            QwenAudioLiveDelegation(
                id=delegation_id,
                source=source,
                mode=mode,
                pending_transcript=speech.text if speech is not None else "",
                summary=summary,
                context=context,
                supplements=list(supplements or []),
            ),
        )

    def _handle_response_event(self, envelope: dict[str, Any]) -> None:
        inner = envelope.get("event")
        if not isinstance(inner, dict):
            return
        delegation_id = envelope.get("delegation_id")
        if not isinstance(delegation_id, str):
            delegation_id = None
        kind = inner.get("type")
        if kind == "response.created":
            self._backend_running[delegation_id] = set()
            if envelope.get("client_event_id") == self._delegate_request_id:
                self._delegate_request_id = None
        elif kind == "response.output_item.done":
            self._handle_function_item(inner, backend=True, delegation_id=delegation_id)
        elif kind == "response.completed":
            response = inner.get("response") if isinstance(inner.get("response"), dict) else {}
            usage = response.get("usage") if isinstance(response.get("usage"), dict) else None
            if usage is not None:
                self.emit(
                    "metrics_collected",
                    LLMMetrics(
                        label=self._live_model.label,
                        request_id=str(response.get("id") or ""),
                        timestamp=time.time(),
                        duration=0,
                        ttft=-1,
                        cancelled=False,
                        prompt_tokens=int(usage.get("input_tokens") or 0),
                        completion_tokens=int(usage.get("output_tokens") or 0),
                        total_tokens=int(usage.get("total_tokens") or 0),
                        prompt_cached_tokens=0,
                        tokens_per_second=0,
                        metadata=Metadata(
                            model_name=str(
                                response.get("model")
                                or self._opts.responses.get("model")
                                or ""
                            ),
                            model_provider=self._live_model.provider,
                        ),
                    ),
                )
            calls = self._backend_running.pop(delegation_id, None)
            if calls:
                self._backend_open_calls |= calls
            self._continue_response()
        elif kind in {"response.failed", "response.incomplete"}:
            logger.warning(
                "Qwen Audio Live backend response did not complete",
                extra={"type": kind, "delegation_id": delegation_id},
            )
            self._backend_running.pop(delegation_id, None)
            self._continue_response()

    def _handle_function_item(
        self,
        event: object,
        *,
        backend: bool,
        delegation_id: str | None,
    ) -> None:
        if not isinstance(event, dict):
            return
        item = event.get("item") if isinstance(event.get("item"), dict) else event
        if not isinstance(item, dict) or item.get("type") != "function_call":
            return
        status = item.get("status")
        if isinstance(status, str) and status not in {"completed", "incomplete"}:
            return
        call_id = item.get("call_id")
        name = item.get("name")
        arguments = item.get("arguments", "{}")
        if not isinstance(call_id, str) or not isinstance(name, str) or not call_id or not name:
            return
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments, ensure_ascii=False)
        if backend:
            calls = self._backend_running.get(delegation_id)
            if calls is None:
                calls = self._backend_open_calls
            if call_id in calls:
                return
            calls.add(call_id)
            if (
                (user := self._speech.get("user")) is not None
                and self._delegation is not None
                and self._delegation[0] == delegation_id
                and (user.start_ms or 0) < self._delegation[1]
            ):
                self._delegation = None
                self._end_speech("user")
        else:
            if call_id in self._foreground_calls:
                return
            self._foreground_calls.add(call_id)
        fnc = llm.FunctionCall(
            id=item.get("id") if isinstance(item.get("id"), str) else utils.shortuuid("fc_"),
            call_id=call_id,
            name=name,
            arguments=arguments,
        )
        self._history.insert(fnc)
        self.emit("function_call", fnc)

    def _handle_usage(self, usage: object) -> None:
        if not isinstance(usage, dict):
            return
        seconds = usage.get("seconds")
        if not isinstance(seconds, (int, float)):
            return
        previous = self._usage_seconds
        self._usage_seconds = float(seconds)
        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                timestamp=time.time(),
                request_id=self._session_id or "",
                ttft=-1,
                duration=0,
                session_duration=max(0.0, self._usage_seconds - previous),
                cancelled=False,
                label=self._live_model.label,
                input_tokens=0,
                output_tokens=0,
                total_tokens=0,
                tokens_per_second=0,
                input_token_details=RealtimeModelMetrics.InputTokenDetails(),
                output_token_details=RealtimeModelMetrics.OutputTokenDetails(),
                metadata=Metadata(
                    model_name=self._live_model.model,
                    model_provider=self._live_model.provider,
                ),
            ),
        )

    def _handle_error(self, error: object) -> None:
        body = error if isinstance(error, dict) else {"message": str(error)}
        client_event_id = body.get("event_id") if isinstance(body, dict) else None
        if client_event_id == self._delegate_request_id:
            self._delegate_request_id = None
        logger.error("Qwen Audio Live returned an error", extra={"error": body})
        self._emit_error(
            APIError(
                message=str(body.get("message") or "Qwen Audio Live returned an error"),
                body=body,
                retryable=True,
            ),
            recoverable=True,
        )

    def _emit_error(self, error: Exception, recoverable: bool) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(),
                label=self._live_model.label,
                error=error,
                recoverable=recoverable,
            ),
        )


def _frame_rms(frame: rtc.AudioFrame) -> float:
    raw = frame.data
    count = len(raw) // 2
    if count == 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(bytes(raw[: count * 2]))
    acc = sum(sample * sample for sample in samples)
    return math.sqrt(acc / count) / 32768.0


def _optional_ms(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)
