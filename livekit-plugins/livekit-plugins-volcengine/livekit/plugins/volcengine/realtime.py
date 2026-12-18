from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import time
import uuid
import warnings
import weakref
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import aiohttp
from livekit import rtc
from livekit.agents import llm, utils, vad
from livekit.agents.metrics import RealtimeModelMetrics
from livekit.agents.metrics.base import Metadata
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    APIConnectOptions,
    NotGivenOr,
)

from ._duplex_interruption import DuplexInterruption
from .log import logger

if TYPE_CHECKING:
    from livekit.agents import AgentSession, SpeechCreatedEvent
    from livekit.agents.voice import SpeechHandle


_SEED_DUPLEX_MODEL = "1.2.6.1"
_PLAYOUT_FRAME_S = 0.02
_PLAYOUT_LEAD_S = 0.06
_TOKENS_PER_MILLION = 1_000_000
_INPUT_TEXT_PRICE_CNY = 10.0
_INPUT_AUDIO_PRICE_CNY = 80.0
_CACHED_INPUT_PRICE_CNY = 5.0
_OUTPUT_TEXT_PRICE_CNY = 80.0
_OUTPUT_AUDIO_PRICE_CNY = 300.0


def _clean_secret(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


@dataclass(frozen=True)
class RealtimeUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    input_text_tokens: int = 0
    input_audio_tokens: int = 0
    cached_input_text_tokens: int = 0
    cached_input_audio_tokens: int = 0
    output_text_tokens: int = 0
    output_audio_tokens: int = 0
    input_image_tokens: int = 0


def _token_count(data: dict[str, Any], *names: str) -> int:
    for name in names:
        value = data.get(name)
        if value is not None:
            return int(value or 0)
    return 0


def _parse_realtime_usage(data: dict[str, Any]) -> RealtimeUsage:
    input_details = (
        data.get("input_tokens_details") or data.get("input_token_details") or {}
    )
    output_details = (
        data.get("output_tokens_details") or data.get("output_token_details") or {}
    )
    cached_details = (
        input_details.get("cached_tokens_details")
        or input_details.get("cached_token_details")
        or data.get("cached_tokens_details")
        or {}
    )
    cached_text = _token_count(
        cached_details, "text_tokens", "cached_text_tokens"
    ) or _token_count(input_details, "cached_text_tokens")
    cached_audio = _token_count(
        cached_details, "audio_tokens", "cached_audio_tokens"
    ) or _token_count(input_details, "cached_audio_tokens")
    input_text = _token_count(input_details, "text_tokens", "input_text_tokens")
    input_audio = _token_count(input_details, "audio_tokens", "input_audio_tokens")
    output_text = _token_count(output_details, "text_tokens", "output_text_tokens")
    output_audio = _token_count(output_details, "audio_tokens", "output_audio_tokens")
    input_image = _token_count(input_details, "image_tokens", "video_tokens")
    input_tokens = (
        _token_count(data, "input_tokens") or input_text + input_audio + input_image
    )
    output_tokens = _token_count(data, "output_tokens") or output_text + output_audio
    return RealtimeUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=_token_count(data, "total_tokens") or input_tokens + output_tokens,
        input_text_tokens=input_text,
        input_audio_tokens=input_audio,
        cached_input_text_tokens=cached_text,
        cached_input_audio_tokens=cached_audio,
        output_text_tokens=output_text,
        output_audio_tokens=output_audio,
        input_image_tokens=input_image,
    )


def _estimate_realtime_cost_cny(usage: RealtimeUsage) -> float:
    uncached_text = max(0, usage.input_text_tokens - usage.cached_input_text_tokens)
    uncached_audio = max(0, usage.input_audio_tokens - usage.cached_input_audio_tokens)
    return (
        uncached_text * _INPUT_TEXT_PRICE_CNY
        + uncached_audio * _INPUT_AUDIO_PRICE_CNY
        + usage.cached_input_text_tokens * _CACHED_INPUT_PRICE_CNY
        + usage.cached_input_audio_tokens * _CACHED_INPUT_PRICE_CNY
        + usage.output_text_tokens * _OUTPUT_TEXT_PRICE_CNY
        + usage.output_audio_tokens * _OUTPUT_AUDIO_PRICE_CNY
    ) / _TOKENS_PER_MILLION


def _completed_transcript(event: dict[str, Any], accumulated: str = "") -> str:
    return str(event.get("transcript") or event.get("text") or accumulated)


@dataclass
class _SeedOptions:
    system_role: str
    conn_options: APIConnectOptions
    api_key: str | None = None
    opening: str | None = None
    speaker: str = "zh_female_vv_jupiter_bigtts"
    sample_rate: int = 24000
    num_channels: int = 1
    format: str = "pcm_s16le"
    audit_response: str | None = None

    @property
    def ws_url(self) -> str:
        raise NotImplementedError

    def get_ws_headers(self) -> dict[str, str]:
        raise NotImplementedError

    def get_session_extensions(self, dialog_id: str | None) -> dict:
        raise NotImplementedError


@dataclass
class _RealtimeOptions(_SeedOptions):
    app_id: str | None = None
    access_token: str | None = None
    bot_name: str = "豆包"
    opening: str | None = "你好啊，今天过得怎么样？"
    speaking_style: str = "你的说话风格简洁明了，语速适中，语调自然。"
    character_manifest: str | None = None
    end_smooth_window_ms: int = 500
    enable_volc_websearch: bool = False
    volc_websearch_type: Literal["web_summary", "web"] = "web_summary"
    volc_websearch_api_key: str | None = None
    volc_websearch_no_result_message: str = "抱歉，我找不到相关信息。"

    @property
    def ws_url(self) -> str:
        return "wss://openspeech.bytedance.com/api/v3/duplex/realtime/dialogue"

    def get_ws_headers(self) -> dict:
        connect_id = str(uuid.uuid4())
        headers = {
            "X-Api-Resource-Id": "volc.speech.dialog",
            "X-Api-Connect-Id": connect_id,
            "X-Api-Request-Id": connect_id,
        }
        if self.api_key:
            headers["X-Api-Key"] = self.api_key.strip()
            return headers
        if not self.app_id or not self.access_token:
            raise ValueError(
                "VOLCENGINE_REALTIME_API_KEY or app_id/access_token is required"
            )
        headers.update(
            {
                "X-Api-App-Id": self.app_id,
                "X-Api-Access-Key": self.access_token,
                "X-Api-App-Key": "PlgvMymc7f3tQnJ6",
            }
        )
        return headers

    def get_session_extensions(self, dialog_id: str | None) -> dict:
        dialog_extra = {
            "strict_audit": False,
            "enable_volc_websearch": self.enable_volc_websearch,
            "volc_websearch_type": self.volc_websearch_type,
            "volc_websearch_api_key": self.volc_websearch_api_key,
            "volc_websearch_no_result_message": self.volc_websearch_no_result_message,
        }
        if self.audit_response is not None:
            dialog_extra["audit_response"] = self.audit_response
        return {
            "asr": {
                "extra": {
                    "end_smooth_window_ms": self.end_smooth_window_ms,
                }
            },
            "tts": {
                "audio_config": {
                    "channel": self.num_channels,
                    "format": self.format,
                    "sample_rate": self.sample_rate,
                },
                "speaker": self.speaker,
            },
            "dialog": {
                "bot_name": self.bot_name,
                "system_role": self.system_role,
                "dialog_id": dialog_id or str(utils.shortuuid()),
                "speaking_style": self.speaking_style,
                "character_manifest": self.character_manifest,
                "extra": dialog_extra,
            },
        }


@dataclass
class _AudioPacer:
    """Follow the PCM timeline without bursting after a blocked write."""

    pending: int = 0
    backlog: float = 0.0
    sent: float = 0.0
    writes: deque[tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=500)
    )
    due: float = 0.0
    last_write: float | None = None

    def enqueue(self, now: float, duration: float) -> None:
        # A real pause in input starts a new timeline. A blocked sender with
        # frames still pending must keep the old one to work off its backlog.
        if not self.pending and (
            self.last_write is None or now - self.last_write > 2 * duration
        ):
            self.due = now
        self.pending += 1
        self.backlog += duration

    def delay(self, now: float, duration: float) -> float:
        # Recover at most 5 ms per 20 ms packet, even after a slow handshake.
        target = self.due
        if self.last_write is not None:
            target = max(target, self.last_write + duration * 0.75)
        return max(0.0, target - now)

    def written(self, now: float, duration: float) -> None:
        self.last_write = now
        self.due += duration
        self.pending -= 1
        self.backlog = max(0.0, self.backlog - duration) if self.pending else 0.0
        start = self.sent
        self.sent += duration
        self.writes.append((start, self.sent, now))


@dataclass
class _MessageGeneration:
    message_id: str
    text_ch: utils.aio.Chan[str]
    audio_ch: utils.aio.Chan[rtc.AudioFrame]
    response_id: str | None = None
    audio_discarded: bool = False

    def discard_audio(self) -> None:
        self.audio_discarded = True
        while not self.audio_ch.empty():
            self.audio_ch.recv_nowait()
        self.audio_ch.close()


@dataclass(frozen=True)
class _ReplyIds:
    response: str | None = None
    question: str | None = None

    def matches(self, other: _ReplyIds) -> bool:
        # One question can have multiple responses, e.g. after a tool call.
        return bool(
            (self.response and self.response == other.response)
            or (self.question and self.question == other.question)
        )

    def comparable(self, other: _ReplyIds) -> bool:
        return bool(
            (self.response and other.response) or (self.question and other.question)
        )


@dataclass
class _ResponseGeneration:
    message_ch: utils.aio.Chan[llm.MessageGeneration]
    function_ch: utils.aio.Chan[llm.FunctionCall]

    _created_timestamp: float
    """timestamp when the response was created"""
    _first_token_timestamp: float | None = None
    """timestamp when the first token was received"""
    received_audio: bool = False
    tool_call_ids: set[str] = field(default_factory=set)


class _SeedModel(llm.RealtimeModel):
    _opts: _SeedOptions
    _auth_help: str

    def __init__(
        self,
        opts: _SeedOptions,
        *,
        http_session: aiohttp.ClientSession | None,
        audio_output: bool,
        eager_tool_outputs: bool = False,
    ) -> None:
        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                message_truncation=False,
                turn_detection=True,
                user_transcription=True,
                auto_tool_reply_generation=True,
                audio_output=audio_output,
                manual_function_calls=True,
                supports_overlapping_speech=True,
                eager_tool_outputs=eager_tool_outputs,
            )
        )
        self._opts = opts
        self._http_session = http_session
        self._sessions = weakref.WeakSet[RealtimeSession]()
        self._agent_session: weakref.ReferenceType[AgentSession] | None = None
        self._local_speech: SpeechHandle | None = None

    def bind_agent_session(self, session: AgentSession) -> None:
        """Clear queued AgentSession audio on a provider barge-in.

        Bind before starting the AgentSession. Standalone RealtimeSession callers
        manage their own audio playback.
        """
        previous = self._agent_session() if self._agent_session else None
        if previous is session:
            return
        if previous is not None:
            previous.off("speech_created", self._on_speech_created)
        self._local_speech = None
        self._agent_session = weakref.ref(session)
        session.on("speech_created", self._on_speech_created)

    def _on_speech_created(self, event: SpeechCreatedEvent) -> None:
        if event.source == "say":
            # Audio such as a cached greeting plays outside the provider's generation.
            self._local_speech = event.speech_handle

    def release_tool_playout(self, speech: SpeechHandle, call_id: str) -> None:
        """Release the local response before awaiting a tool's AgentSession.say().

        Pass the speech handle and call ID from RunContext. Bind the AgentSession
        first with bind_agent_session(). The remote call stays open for its result.
        """
        if self._current_speech is not speech or speech.interrupted:
            return

        for session in self._sessions:
            if session._release_tool_playout(call_id):
                return

    @property
    def _current_speech(self) -> SpeechHandle | None:
        session = self._agent_session() if self._agent_session else None
        return session.current_speech if session is not None else None

    def on_playout_interrupted(self, speech: SpeechHandle, reason: str) -> None:
        """Override to record the provider event that stopped a local handle."""

    def _stop_interrupted_playout(
        self, interrupted: SpeechHandle | None, *, reason: str = "input_speech_started"
    ) -> bool:
        speech = self._current_speech
        if (
            speech is not None
            and (speech is interrupted or speech is self._local_speech)
            and speech.allow_interruptions
            and not speech.done()
            and not speech.interrupted
        ):
            # Interrupt only this local handle. The provider is already taking the new turn.
            speech.interrupt(source="audio_activity")
            self.on_playout_interrupted(speech, reason)
            logger.info(
                "Volcengine barge-in stopped local playout",
                extra={"speech_id": speech.id, "model": self.model, "reason": reason},
            )
            return True
        return False

    @property
    def provider(self) -> str:
        return "volcengine"

    def _ensure_http_session(self) -> aiohttp.ClientSession:
        if not self._http_session:
            self._http_session = utils.http_context.http_session()

        return self._http_session

    async def aclose(self) -> None:
        await asyncio.gather(*(session.aclose() for session in self._sessions))


class SeedDuplex(_SeedModel):
    """Doubao Realtime Voice 3.0 over the Volcengine full-duplex speech API."""

    _auth_help = (
        "请确认 API Key 已开通端到端实时语音（SeedDuplex）资源，"
        "或使用 VOLCENGINE_REALTIME_APP_ID / VOLCENGINE_REALTIME_ACCESS_TOKEN。"
    )

    def __init__(
        self,
        bot_name: str = "豆包",
        speaking_style: str = "你的说话风格简洁明了，语速适中，语调自然。",
        speaker: str = "zh_female_vv_jupiter_bigtts",
        opening: str | None = None,
        app_id: str | None = None,
        access_token: str | None = None,
        api_key: str | None = None,
        system_role: str | None = None,
        character_manifest: str | None = None,
        end_smooth_window_ms: int = 500,
        enable_volc_websearch: bool = False,
        volc_websearch_type: Literal["web_summary", "web"] = "web_summary",
        volc_websearch_api_key: str | None = None,
        volc_websearch_no_result_message: str = "抱歉，我找不到相关信息。",
        audio_output: bool = True,
        modalities: NotGivenOr[list[Literal["text", "audio"]]] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        *,
        eager_tool_outputs: bool = False,
        audit_response: str | None = None,
        interruption_vad: vad.VAD | None = None,
        min_interruption_duration: float = 0.16,
        message_truncation: bool = True,
    ) -> None:
        if min_interruption_duration < 0:
            raise ValueError("min_interruption_duration must be non-negative")
        self._interruption_vad = interruption_vad
        self._min_interruption_duration = min_interruption_duration
        if not utils.is_given(modalities):
            modalities = ["text", "audio"] if audio_output else ["text"]
        api_key = _clean_secret(
            api_key or os.environ.get("VOLCENGINE_REALTIME_API_KEY")
        )
        app_id = _clean_secret(app_id or os.environ.get("VOLCENGINE_REALTIME_APP_ID"))
        access_token = _clean_secret(
            access_token or os.environ.get("VOLCENGINE_REALTIME_ACCESS_TOKEN")
        )
        if api_key is None and (app_id is None or access_token is None):
            raise ValueError(
                "VOLCENGINE_REALTIME_API_KEY or VOLCENGINE_REALTIME_APP_ID/"
                "VOLCENGINE_REALTIME_ACCESS_TOKEN is required"
            )
        opts = _RealtimeOptions(
            app_id=app_id,
            access_token=access_token,
            api_key=api_key,
            bot_name=bot_name,
            system_role=system_role or "",
            speaker=speaker,
            opening=opening,
            speaking_style=speaking_style,
            character_manifest=character_manifest,
            end_smooth_window_ms=end_smooth_window_ms,
            audit_response=audit_response,
            enable_volc_websearch=enable_volc_websearch,
            volc_websearch_type=volc_websearch_type,
            volc_websearch_api_key=volc_websearch_api_key,
            volc_websearch_no_result_message=volc_websearch_no_result_message,
            conn_options=conn_options,
        )
        super().__init__(
            opts,
            http_session=http_session,
            audio_output="audio" in modalities,
            eager_tool_outputs=eager_tool_outputs,
        )
        self.capabilities.message_truncation = (
            message_truncation and self.capabilities.audio_output
        )

    @property
    def model(self) -> str:
        return _SEED_DUPLEX_MODEL

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        # LiveKit passes this keyword even though SeedDuplex owns turn detection.
        sess = self.create_session(turn_detection_disabled=turn_detection_disabled)
        self._sessions.add(sess)
        return sess

    def create_session(self, *, turn_detection_disabled: bool) -> RealtimeSession:
        """Session factory for subclasses. The model owns the returned connection."""
        return RealtimeSession(self, turn_detection_disabled=turn_detection_disabled)


class RealtimeModel(SeedDuplex):
    """Deprecated compatibility entry point for SeedDuplex."""

    def __init__(
        self,
        bot_name: str = "豆包",
        speaking_style: str = "你的说话风格简洁明了，语速适中，语调自然。",
        speaker: str = "zh_female_vv_jupiter_bigtts",
        opening: str | None = None,
        app_id: str | None = None,
        access_token: str | None = None,
        api_key: str | None = None,
        system_role: str | None = None,
        character_manifest: str | None = None,
        model: Literal["O", "SC"] = "O",
        end_smooth_window_ms: int = 500,
        enable_volc_websearch: bool = False,
        volc_websearch_type: Literal["web_summary", "web"] = "web_summary",
        volc_websearch_api_key: str | None = None,
        volc_websearch_no_result_message: str = "抱歉，我找不到相关信息。",
        rag_fn: Callable[[str], str] | None = None,
        audio_output: bool = True,
        modalities: NotGivenOr[list[Literal["text", "audio"]]] = NOT_GIVEN,
        http_session: aiohttp.ClientSession | None = None,
        max_session_duration: NotGivenOr[float | None] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        warnings.warn(
            "volcengine.RealtimeModel is deprecated. Use volcengine.SeedDuplex "
            "and omit model, rag_fn, and max_session_duration.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(
            bot_name=bot_name,
            speaking_style=speaking_style,
            speaker=speaker,
            opening=opening,
            app_id=app_id,
            access_token=access_token,
            api_key=api_key,
            system_role=system_role,
            character_manifest=character_manifest,
            end_smooth_window_ms=end_smooth_window_ms,
            enable_volc_websearch=enable_volc_websearch,
            volc_websearch_type=volc_websearch_type,
            volc_websearch_api_key=volc_websearch_api_key,
            volc_websearch_no_result_message=volc_websearch_no_result_message,
            audio_output=audio_output,
            modalities=modalities,
            http_session=http_session,
            conn_options=conn_options,
        )

    def update_options(
        self, *, max_session_duration: NotGivenOr[float | None] = NOT_GIVEN
    ) -> None:
        """Accept the former session limit for callers of the compatibility API."""


class RealtimeSession(llm.RealtimeSession):
    """Volcengine Realtime session with the SeedDuplex response lifecycle."""

    _close_ack_timeout: float | None = None
    _estimate_costs = True

    def __init__(
        self,
        realtime_model: _SeedModel,
        *,
        turn_detection_disabled: bool = False,
    ) -> None:
        super().__init__(realtime_model)
        self._realtime_model: _SeedModel = realtime_model
        # Keep a session-local copy for API compatibility and future provider
        # support. Volcengine currently has no turn_detection field to alter.
        self._opts = replace(realtime_model._opts)
        self._tools = llm.ToolContext.empty()
        self._msg_ch = utils.aio.Chan[rtc.AudioFrame | dict]()
        self._audio_pacer = _AudioPacer()
        self.server_ready = False
        self.retrieve_truncated_text = False
        self._voice_target: str | None = None
        self._input_resampler: rtc.AudioResampler | None = None
        self.session_id = str(uuid.uuid4())

        self._current_generation: _ResponseGeneration | None = None
        self._current_generation_event: llm.GenerationCreatedEvent | None = None
        self._current_item: _MessageGeneration | None = None
        self._playing_audio: tuple[SpeechHandle | None, _MessageGeneration] | None = (
            None
        )
        self._ended_during_audio: SpeechHandle | None = None
        self._speech_at_asr_start: SpeechHandle | None = None
        self._locally_interrupted_speech: SpeechHandle | None = None
        self._message_at_asr_start: str | None = None
        self._reply = _ReplyIds()
        self._audio_reply = _ReplyIds()
        self._replaced: deque[_ReplyIds] = deque(maxlen=8)
        self._duplex = (
            DuplexInterruption(
                self,
                detector=realtime_model._interruption_vad,
                min_duration=realtime_model._min_interruption_duration,
                truncate=realtime_model.capabilities.message_truncation,
            )
            if isinstance(realtime_model, SeedDuplex)
            and realtime_model.capabilities.audio_output
            else None
        )
        self._remote_chat_ctx = llm.remote_chat_context.RemoteChatContext()
        self._chat_ctx = llm.ChatContext.empty()

        # The duplex protocol recommends 20 ms packets (640 bytes at 16 kHz).
        self._bstream = utils.audio.AudioByteStream(
            16000,
            self._realtime_model._opts.num_channels,
            samples_per_channel=16000 // 50,
        )
        self._pushed_duration_s = 0.0
        self._audio_muted = False
        self._input_transcripts: dict[str, str] = {}
        self._sent_user_item_ids: set[str] = set()
        self._sent_tool_call_ids: set[str] = set()
        self._usage = RealtimeUsage()
        self._estimated_cost_cny = 0.0
        self._main_atask = asyncio.create_task(
            self._main_task(), name=f"{type(realtime_model).__name__}._main_task"
        )

    @property
    def uplink_backlog(self) -> float:
        """Seconds of queued PCM, including the current write."""
        return self._audio_pacer.backlog

    def audio_sent_at(self, position: float) -> float | None:
        """Monotonic time of the completed write containing this input position."""
        for start, end, stamp in reversed(self._audio_pacer.writes):
            if start < position - 1e-6 <= end:
                return stamp
        return None

    def mark_voice_start(self) -> None:
        """Capture the playout candidate when using an external voice detector."""
        playing = self._playing_audio
        self._voice_target = None
        if playing and self._duplex:
            speech, item = playing
            if (
                speech
                and speech is self._realtime_model._current_speech
                and speech.allow_interruptions
                and item.response_id
            ):
                self._voice_target = item.message_id

    def confirm_voice_interruption(self) -> None:
        """Interrupt only the reply still playing since mark_voice_start()."""
        target, self._voice_target = self._voice_target, None
        if (
            not target
            or not self._duplex
            or not self._playing_audio
            or self._msg_ch.closed
        ):
            return
        speech, item = self._playing_audio
        if (
            item.message_id != target
            or speech is None
            or speech is not self._realtime_model._current_speech
            or speech.interrupted
            or speech.done()
            or not speech.allow_interruptions
        ):
            return
        self._interrupt_local_playout(speech, reason="input_speech_started")
        if speech.interrupted:
            self._duplex.cancel(item)

    def append_assistant_message(self, message_id: str, text: str) -> None:
        """Append already played assistant audio as text without generating a reply."""
        if not text or self._msg_ch.closed or self._main_atask.done():
            return
        # SeedDuplex 1.2.6.1 单发 assistant 不入库。空 user 只在协议内
        # 与助手消息组成完整一轮，不能拆成两次发送或写进本地历史。
        self.send_event(
            {
                "type": "conversation.item.create",
                "event_id": utils.shortuuid("event_"),
                "items": [
                    {
                        "id": utils.shortuuid("item_"),
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": ""}],
                    },
                    {
                        "id": message_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "input_text", "text": text}],
                    },
                ],
            }
        )

    def send_event(self, event: rtc.AudioFrame | dict) -> None:
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._msg_ch.send_nowait(event)
            if isinstance(event, rtc.AudioFrame):
                self._audio_pacer.enqueue(time.monotonic(), event.duration)

    @property
    def usage(self) -> RealtimeUsage:
        return self._usage

    @property
    def estimated_cost_cny(self) -> float:
        return self._estimated_cost_cny

    def _send_json_event(self, event: dict) -> None:
        with contextlib.suppress(utils.aio.channel.ChanClosed):
            self._msg_ch.send_nowait(event)

    @utils.log_exceptions(logger=logger)
    async def _main_task(self) -> None:
        ws_conn = None
        try:
            ws_conn = await self._create_ws_conn()
            await self._run_ws(ws_conn)
        except Exception as e:
            self._emit_error(e, recoverable=False)
            raise
        finally:
            self.server_ready = False
            self._close_generation()
            try:
                if ws_conn is not None:
                    await ws_conn.close()
            finally:
                if self._duplex:
                    await self._duplex.aclose()

    async def _create_ws_conn(self) -> aiohttp.ClientWebSocketResponse:
        opts = self._opts
        try:
            return await asyncio.wait_for(
                self._realtime_model._ensure_http_session().ws_connect(
                    url=opts.ws_url,
                    headers=opts.get_ws_headers(),
                ),
                opts.conn_options.timeout,
            )
        except aiohttp.WSServerHandshakeError as exc:
            if exc.status in (401, 403):
                raise RuntimeError(
                    f"火山引擎 {type(self._realtime_model).__name__} 握手失败（{exc.status}）。"
                    f"{self._realtime_model._auth_help}"
                ) from exc
            raise

    @staticmethod
    async def _write_event(
        ws_conn: aiohttp.ClientWebSocketResponse, event: dict
    ) -> None:
        await ws_conn.send_str(
            json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        )

    def _on_session_ready(self, ws_conn: aiohttp.ClientWebSocketResponse) -> None:
        pass

    async def _run_ws(self, ws_conn: aiohttp.ClientWebSocketResponse) -> None:
        async def send(event: dict) -> None:
            await self._write_event(ws_conn, event)

        opts = self._opts
        # SeedDuplex can start the first turn before it applies session.update.
        tools = (
            self._tools.parse_function_tools("openai.responses")
            if isinstance(self._realtime_model, SeedDuplex)
            else []
        )
        await send(
            {
                "type": "session.create",
                "event_id": utils.shortuuid("event_"),
                "session": {
                    "id": self.session_id,
                    "model": self._realtime_model.model,
                    "instructions": opts.system_role or "",
                    **({"tools": tools} if tools else {}),
                    "audio": {
                        "input": {"format": {"type": "pcm", "rate": 16000}},
                        "output": {
                            "format": {"type": opts.format, "rate": 24000},
                            "voice": opts.speaker,
                        },
                    },
                },
                "extension": opts.get_session_extensions(self.session_id),
            }
        )

        async def wait_for_session() -> None:
            async for msg in ws_conn:
                if msg.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                    continue
                event = json.loads(msg.data)
                if event.get("type") == "session.created":
                    self.session_id = event.get("session", {}).get(
                        "id", self.session_id
                    )
                    return
                if event.get("type") == "error":
                    raise RuntimeError(event)
            raise llm.RealtimeError(
                f"{type(self._realtime_model).__name__} closed before session.created"
            )

        await asyncio.wait_for(wait_for_session(), opts.conn_options.timeout)

        if opts.opening:
            self._ensure_generation()
            await send(
                {
                    "type": "speech_text_buffer.commit",
                    "event_id": utils.shortuuid("event_"),
                    "text": opts.opening,
                }
            )

        self.server_ready = not self._msg_ch.closed
        self._on_session_ready(ws_conn)
        session_closed = asyncio.Event()

        async def recv_task() -> None:
            async for msg in ws_conn:
                if msg.type not in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                    continue
                event = json.loads(
                    msg.data.decode() if isinstance(msg.data, bytes) else msg.data
                )
                kind = event.get("type", "")
                if kind == "error":
                    if self._duplex and self._duplex.handle_error(event):
                        continue
                    raise RuntimeError(event)
                if kind == "session.closed" and self._close_ack_timeout is not None:
                    session_closed.set()
                    return
                if not self._accept_response_data(kind, event):
                    continue
                if kind in (
                    "conversation.item.input_audio_transcription.started",
                    "conversation.item.input_audio_transcription.completed",
                    "conversation.item.input_audio_transcription.failed",
                ):
                    self.emit("volcengine_turn_event", kind)
                if kind == "conversation.item.input_audio_transcription.started":
                    item_id = str(event.get("item_id") or utils.shortuuid("item_"))
                    self._input_transcripts[item_id] = ""
                    self._on_input_speech_started()
                    self.emit("input_speech_started", llm.InputSpeechStartedEvent())
                elif kind == "conversation.item.input_audio_transcription.delta":
                    item_id = str(event.get("item_id") or "")
                    if item_id:
                        self._input_transcripts[item_id] = self._input_transcripts.get(
                            item_id, ""
                        ) + str(event.get("delta") or "")
                elif kind == "conversation.item.input_audio_transcription.completed":
                    item_id = str(event.get("item_id") or utils.shortuuid("item_"))
                    transcript = _completed_transcript(
                        event,
                        self._input_transcripts.get(item_id, ""),
                    )
                    self._input_transcripts.pop(item_id, None)
                    logger.debug(
                        "Volcengine Realtime transcription completed",
                        extra={"item_id": item_id, "transcript": transcript},
                    )
                    self.emit(
                        "input_audio_transcription_completed",
                        llm.InputTranscriptionCompleted(
                            item_id=item_id,
                            transcript=transcript,
                            is_final=True,
                        ),
                    )
                    self.emit(
                        "input_speech_stopped",
                        llm.InputSpeechStoppedEvent(user_transcription_enabled=False),
                    )
                elif kind == "response.output_text.delta":
                    self._ensure_generation()
                    if self._current_generation._first_token_timestamp is None:
                        self._current_generation._first_token_timestamp = time.time()
                    # SeedDuplex can send trailing text after output_text.done.
                    # Close the text channel when the whole generation ends.
                    self._current_item.text_ch.send_nowait(event.get("delta", ""))
                elif kind == "response.output_audio.delta":
                    if not self._realtime_model.capabilities.audio_output:
                        continue
                    self._ensure_generation()
                    if self._current_generation._first_token_timestamp is None:
                        self._current_generation._first_token_timestamp = time.time()
                    data = base64.b64decode(event.get("delta", ""))
                    if data:
                        if (
                            not self._current_generation.received_audio
                            and not self._current_item.audio_discarded
                        ):
                            self.emit(
                                "volcengine_first_audio",
                                self._current_item.message_id,
                                self._current_generation_event.user_initiated,
                                self._current_item.message_id
                                == self._message_at_asr_start,
                            )
                        self._current_generation.received_audio = True
                        if self._duplex and self._reply.response:
                            self._duplex.remember(
                                self._current_item, self._reply.response
                            )
                    if not self._current_item.audio_discarded:
                        self._current_item.audio_ch.send_nowait(
                            rtc.AudioFrame(
                                data=data,
                                sample_rate=24000,
                                num_channels=1,
                                samples_per_channel=len(data) // 2,
                            )
                        )
                elif kind == "response.function_call_arguments.done":
                    self._on_function_calls(event)
                else:
                    self._handle_response_event(kind, event)

        async def send_task() -> None:
            async for item in self._msg_ch:
                if not isinstance(item, rtc.AudioFrame):
                    await send(item)
                    continue
                if self._msg_ch.closed:
                    continue

                delay = self._audio_pacer.delay(time.monotonic(), item.duration)
                if delay > 0:
                    await asyncio.sleep(delay)
                    if self._msg_ch.closed:
                        continue
                await send(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(item.data.tobytes()).decode("ascii"),
                    }
                )
                self._audio_pacer.written(time.monotonic(), item.duration)
            if self._close_ack_timeout is not None:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        session_closed.wait(), self._close_ack_timeout
                    )

        tasks = [asyncio.create_task(recv_task()), asyncio.create_task(send_task())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            await utils.aio.cancel_and_wait(*tasks)

    def _on_input_speech_started(self) -> None:
        self._message_at_asr_start = (
            self._current_item.message_id if self._current_item else None
        )
        interrupted = self._ended_during_audio
        self._ended_during_audio = None
        self._interrupt_local_playout(interrupted, reason="input_speech_started")
        speech = self._realtime_model._current_speech
        self._speech_at_asr_start = (
            speech if speech and not speech.interrupted else None
        )

    def _replace_duplex_reply(self, *, canceled: bool = False) -> None:
        generation = self._current_generation
        if generation is None:
            return
        # Finish the transcript before interrupting its audio. Otherwise a
        # new delta can reach a synchronizer already closed by the interrupt.
        self._close_generation(discard_audio=canceled or not generation.received_audio)
        if generation.received_audio:
            return  # Keep playing until the first audio of the replacement.
        speech = self._speech_at_asr_start
        if speech is not None and speech is self._realtime_model._current_speech:
            reason = "response_canceled" if canceled else "new_reply"
            self._interrupt_local_playout(speech, reason=reason)
            self._speech_at_asr_start = None

    def _accept_response_data(self, kind: str, event: dict[str, Any]) -> bool:
        if self._duplex and not self._duplex.accept(kind, event):
            return False
        if not kind.startswith("response."):
            return True

        ids = _ReplyIds(
            event.get("response_id") or (event.get("response") or {}).get("id"),
            event.get("question_id"),
        )
        same_reply = self._reply.matches(ids)
        # Audio can finish before the usage or cancellation for that reply
        # arrives. Never end an identifiable, different generation with it.
        terminal = kind in {
            "response.done",
            "response.output_audio.done",
            "response.canceled",
        }
        if not same_reply and (
            (terminal and self._reply.comparable(ids))
            or any(old.matches(ids) for old in self._replaced)
        ):
            if kind == "response.done":
                # Late billing belongs to the old reply, not the active stream.
                self._report_usage(event, generation=None)
            return False

        previous = (
            self._current_item is not None
            and self._current_item.message_id == self._message_at_asr_start
        )
        if kind == "response.canceled" and self._duplex and self._current_item:
            self._duplex.server_canceled(self._current_item)
        if previous and kind == "response.canceled":
            if self._reply.response or self._reply.question:
                self._replaced.append(self._reply)
            self.emit("volcengine_turn_event", kind)
            self._replace_duplex_reply(canceled=True)
            return False

        audio = kind == "response.output_audio.delta"
        audio_start = kind == "response.output_audio.started"
        if (
            audio or audio_start
        ) and not self._realtime_model.capabilities.audio_output:
            return True
        if kind == "response.function_call_arguments.done":
            if not event.get("items"):
                return True
        elif not audio_start and (
            not (audio or kind == "response.output_text.delta")
            or not event.get("delta")
        ):
            return True

        # Route the first text, tool or audio packet before writing any of it
        # to LiveKit. ASR alone may just be a backchannel.
        generation = self._current_generation
        speech = self._speech_at_asr_start
        if previous and generation is not None and not same_reply:
            if self._reply.comparable(ids):
                self._replaced.append(self._reply)
                self._replace_duplex_reply()
            elif (
                not generation.received_audio
                and speech is not None
                and speech is self._realtime_model._current_speech
            ):
                # No comparable IDs. Protect an unheard reply only if this
                # is the very handle that the next audio would interrupt.
                self._replace_duplex_reply()

        self._reply = _ReplyIds(
            ids.response or self._reply.response, ids.question or self._reply.question
        )
        if not audio:
            return True

        continuing = (
            self._current_generation and self._current_generation.received_audio
        )
        if not (
            continuing
            or (previous and same_reply)
            or self._reply.matches(self._audio_reply)
        ):
            speech = self._speech_at_asr_start
            self._speech_at_asr_start = None
            if speech is not None and speech is self._realtime_model._current_speech:
                self._interrupt_local_playout(speech, reason="new_reply_audio")
        self._audio_reply = self._reply
        return True

    def _on_function_calls(self, event: dict[str, Any]) -> None:
        self._ensure_generation()
        for item in event.get("items", []):
            call_id = str(item.get("call_id", ""))
            self._current_generation.tool_call_ids.add(call_id)
            self._current_generation.function_ch.send_nowait(
                llm.FunctionCall(
                    call_id=call_id,
                    name=str(item.get("name", "")),
                    arguments=str(item.get("arguments", "")),
                )
            )

    def _handle_response_event(self, kind: str, event: dict[str, Any]) -> None:
        if kind == "response.output_audio.done":
            self._close_generation()
        elif kind == "response.canceled":
            self._close_generation(discard_audio=True)
        elif kind == "conversation.item.input_audio_transcription.failed":
            self._speech_at_asr_start = None
            self._message_at_asr_start = None
        elif kind == "response.done":
            if self._current_generation and self._current_generation.received_audio:
                # SeedDuplex can end a response abruptly before reporting the next ASR start.
                self._ended_during_audio = self._realtime_model._current_speech
            self._handle_response_done(event)

    def _ensure_generation(
        self, *, user_initiated: bool = False
    ) -> llm.GenerationCreatedEvent:
        if self._current_generation is not None:
            assert self._current_generation_event is not None
            return self._current_generation_event
        generation = _ResponseGeneration(
            utils.aio.Chan(), utils.aio.Chan(), time.time()
        )
        self._current_generation = generation
        self._ended_during_audio = None
        generation_event = llm.GenerationCreatedEvent(
            message_stream=generation.message_ch,
            function_stream=generation.function_ch,
            user_initiated=user_initiated,
        )
        self._current_generation_event = generation_event
        self.emit("generation_created", generation_event)
        modalities = asyncio.Future[list[Literal["text", "audio"]]]()
        self._current_item = _MessageGeneration(
            utils.shortuuid(), utils.aio.Chan(), utils.aio.Chan()
        )
        if self._realtime_model.capabilities.audio_output:
            modalities.set_result(["audio", "text"])
        else:
            self._current_item.audio_ch.close()
            modalities.set_result(["text"])
        audio_stream: AsyncIterable[rtc.AudioFrame] = self._read_audio(
            self._current_item
        )
        if self._realtime_model._agent_session is not None:
            audio_stream = self._paced_audio(self._current_item)
        generation.message_ch.send_nowait(
            llm.MessageGeneration(
                message_id=self._current_item.message_id,
                text_stream=self._current_item.text_ch,
                audio_stream=audio_stream,
                modalities=modalities,
            )
        )
        return generation_event

    @staticmethod
    async def _read_audio(item: _MessageGeneration) -> AsyncIterator[rtc.AudioFrame]:
        # Retain the message while its audio can still be consumed or canceled.
        async for frame in item.audio_ch:
            yield frame

    async def _paced_audio(
        self, item: _MessageGeneration
    ) -> AsyncIterator[rtc.AudioFrame]:
        speech = self._realtime_model._current_speech
        playing = (speech, item)
        self._playing_audio = playing

        def forget_playout(_speech: SpeechHandle | None) -> None:
            if self._playing_audio is playing:
                self._playing_audio = None

        if speech is not None:
            # The last frames can still be playing when the audio iterator ends.
            speech.add_done_callback(forget_playout)

        loop = asyncio.get_running_loop()
        playout_end = loop.time()
        try:
            async for frame in item.audio_ch:
                block_size = round(frame.sample_rate * _PLAYOUT_FRAME_S)
                for start in range(0, frame.samples_per_channel, block_size):
                    end = min(start + block_size, frame.samples_per_channel)
                    duration = (end - start) / frame.sample_rate
                    # Let LiveKit buffer a little audio but retain bursts in this plugin.
                    delay = playout_end + duration - _PLAYOUT_LEAD_S - loop.time()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    if item.audio_discarded:
                        return
                    playout_end = max(playout_end, loop.time()) + duration
                    yield rtc.AudioFrame(
                        data=frame.data[
                            start * frame.num_channels : end * frame.num_channels
                        ],
                        sample_rate=frame.sample_rate,
                        num_channels=frame.num_channels,
                        samples_per_channel=end - start,
                    )
        finally:
            if speech is None:
                forget_playout(speech)
            item.discard_audio()

    def _interrupt_local_playout(
        self, interrupted: SpeechHandle | None, *, reason: str
    ) -> None:
        speech = self._realtime_model._current_speech
        if self._realtime_model._stop_interrupted_playout(interrupted, reason=reason):
            self._locally_interrupted_speech = speech
            self._discard_playing_audio(speech)

    def _discard_playing_audio(self, speech: SpeechHandle | None) -> None:
        playing = self._playing_audio
        if playing is not None and playing[0] is speech:
            playing[1].discard_audio()

    def _handle_response_done(self, event: dict[str, Any]) -> None:
        self._report_usage(event, self._current_generation)
        self._close_generation()

    def _report_usage(
        self, event: dict[str, Any], generation: _ResponseGeneration | None
    ) -> None:
        response = event.get("response") or event
        usage = _parse_realtime_usage(response.get("usage") or event.get("usage") or {})
        response_id = str(
            response.get("id")
            or event.get("response_id")
            or utils.shortuuid("response_")
        )
        created = generation._created_timestamp if generation else time.time()
        duration = max(time.time() - created, 1e-6)
        self._usage = RealtimeUsage(
            **{
                field: getattr(self._usage, field) + getattr(usage, field)
                for field in RealtimeUsage.__dataclass_fields__
            }
        )
        if self._estimate_costs:
            response_cost = _estimate_realtime_cost_cny(usage)
            self._estimated_cost_cny += response_cost
            logger.info(
                "Volcengine Realtime usage cost",
                extra={
                    "response_id": response_id,
                    **usage.__dict__,
                    "estimated_response_cost_cny": round(response_cost, 6),
                    "estimated_session_cost_cny": round(self._estimated_cost_cny, 6),
                    "pricing_basis": (
                        "Volcengine China public pay-as-you-go list price; free quota, "
                        "discounts and negotiated pricing excluded"
                    ),
                },
            )
        self.emit(
            "metrics_collected",
            RealtimeModelMetrics(
                request_id=response_id,
                timestamp=created,
                duration=duration,
                ttft=(
                    generation._first_token_timestamp - created
                    if generation and generation._first_token_timestamp is not None
                    else -1
                ),
                cancelled=False,
                label=self._realtime_model.label,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens,
                tokens_per_second=usage.output_tokens / duration if duration else 0.0,
                input_token_details=RealtimeModelMetrics.InputTokenDetails(
                    text_tokens=usage.input_text_tokens,
                    audio_tokens=usage.input_audio_tokens,
                    image_tokens=usage.input_image_tokens,
                ),
                output_token_details=RealtimeModelMetrics.OutputTokenDetails(
                    text_tokens=usage.output_text_tokens,
                    audio_tokens=usage.output_audio_tokens,
                    image_tokens=0,
                ),
                metadata=Metadata(
                    model_name=self._realtime_model.model,
                    model_provider=self._realtime_model.provider,
                ),
            ),
        )

    def _release_tool_playout(self, call_id: str) -> bool:
        generation = self._current_generation
        if not call_id or generation is None or call_id not in generation.tool_call_ids:
            return False

        self._close_generation()
        return True

    def _close_generation(self, *, discard_audio: bool = False) -> None:
        self._reply = _ReplyIds()
        if self._current_item is not None:
            self._current_item.text_ch.close()
            if discard_audio:
                self._current_item.discard_audio()
            else:
                self._current_item.audio_ch.close()
        if self._current_generation is not None:
            self._current_generation.message_ch.close()
            self._current_generation.function_ch.close()
        self._current_item = None
        self._current_generation = None
        self._current_generation_event = None

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._remote_chat_ctx.to_chat_ctx()

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools.copy()

    def update_options(
        self,
        *,
        tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN,
        voice: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        if utils.is_given(voice):
            self._opts.speaker = voice
            self._send_json_event(
                {
                    "type": "session.update",
                    "event_id": utils.shortuuid("event_"),
                    "session": {"audio": {"output": {"voice": voice}}},
                }
            )

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        self._set_tools(tools)

    def _set_tools(self, tools: list[llm.Tool]) -> None:
        self._tools = llm.ToolContext(tools)
        self._send_json_event(
            {
                "type": "session.update",
                "event_id": utils.shortuuid("event_"),
                "session": {
                    "tools": self._tools.parse_function_tools("openai.responses")
                },
            }
        )

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        self._chat_ctx = chat_ctx.copy()
        self._remote_chat_ctx = llm.remote_chat_context.RemoteChatContext()
        items = []
        tool_items = []
        tool_call_ids: set[str] = set()
        for item in chat_ctx.items:
            if item.type == "function_call_output":
                if (
                    item.call_id in self._sent_tool_call_ids
                    or item.call_id in tool_call_ids
                ):
                    continue
                tool_items.append(
                    {
                        "call_id": item.call_id,
                        "role": "tool",
                        "content": [{"type": "input_text", "text": item.output}],
                    }
                )
                tool_call_ids.add(item.call_id)
                continue
            if item.type != "message":
                continue
            role = item.role
            text = " ".join(part for part in item.content if isinstance(part, str))
            if text:
                item_id = str(item.id or utils.shortuuid("item_"))
                if (
                    role == "assistant"
                    and (not items or items[-1]["role"] != "user")
                    and isinstance(self._realtime_model, SeedDuplex)
                ):
                    # SeedDuplex ignores standalone assistant history. Pair a
                    # locally spoken line on the wire only, never in chat_ctx.
                    items.append(
                        {
                            "id": utils.shortuuid("item_"),
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": ""}],
                        }
                    )
                items.append(
                    {
                        "id": item_id,
                        "type": "message",
                        "role": role,
                        "content": [{"type": "input_text", "text": text}],
                    }
                )
                if role == "user":
                    self._sent_user_item_ids.add(item_id)
        if items:
            self._send_json_event(
                {
                    "type": "conversation.item.create",
                    "event_id": utils.shortuuid("event_"),
                    "items": items,
                }
            )
        if tool_items:
            self._send_json_event(
                {
                    "type": "conversation.item.create",
                    "event_id": utils.shortuuid("event_"),
                    "items": tool_items,
                }
            )
            self._sent_tool_call_ids.update(tool_call_ids)

    async def update_instructions(self, instructions: str) -> None:
        self._opts.system_role = instructions
        self._send_json_event(
            {
                "type": "session.update",
                "event_id": utils.shortuuid("event_"),
                "session": {"instructions": instructions},
            }
        )

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if self._duplex:
            # Let the local detector react before uplink resampling and batching.
            self._duplex.push_audio(frame)
        if self._audio_muted:
            self._audio_muted = False
            self._send_json_event(
                {
                    "type": "input_audio_unmute.commit",
                    "event_id": utils.shortuuid("event_"),
                }
            )
        for f in self._resample_audio(frame):
            data = f.data.tobytes()
            for nf in self._bstream.write(data):
                self.send_event(nf)
                self._pushed_duration_s += nf.duration

    def push_video(self, frame: rtc.VideoFrame) -> None:
        pass

    def commit_audio(self) -> None:
        if self._pushed_duration_s > 0.1:
            self._pushed_duration_s = 0
            self._send_json_event(
                {
                    "type": "input_audio_buffer.commit",
                    "event_id": utils.shortuuid("event_"),
                }
            )

    def clear_audio(self) -> None:
        self._pushed_duration_s = 0
        if not self._audio_muted:
            self._audio_muted = True
            self._send_json_event(
                {
                    "type": "input_audio_mute.commit",
                    "event_id": utils.shortuuid("event_"),
                }
            )

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        """使用 3.0 Realtime 文本事件请求一轮回复。"""
        self._speech_at_asr_start = None
        future = asyncio.get_running_loop().create_future()
        if utils.is_given(tools):
            self._set_tools(tools)
        text = instructions
        user_item_id: str | None = None
        if not utils.is_given(text):
            for item in reversed(self._chat_ctx.items):
                if item.type == "message" and item.role == "user" and item.text_content:
                    item_id = str(item.id or "")
                    if item_id and item_id in self._sent_user_item_ids:
                        continue
                    text = item.text_content
                    user_item_id = item_id or None
                    break
        if utils.is_given(text) and text:
            user_item_id = user_item_id or utils.shortuuid("item_")
            # speech_text_buffer.commit is a direct-TTS event; input_text must
            # be inserted as a user conversation item so the model answers it.
            self._send_json_event(
                {
                    "type": "conversation.item.create",
                    "event_id": utils.shortuuid("event_"),
                    "items": [
                        {
                            "id": user_item_id,
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": text}],
                        }
                    ],
                }
            )
            self._sent_user_item_ids.add(user_item_id)
        future.set_result(self._ensure_generation(user_initiated=True))
        return future

    def interrupt(self) -> None:
        # LiveKit may still be draining the old generation when it processes
        # our local interruption. A session-wide cancel would hit the new reply.
        speech = self._realtime_model._current_speech
        self._discard_playing_audio(speech)
        if speech is not None and speech is self._locally_interrupted_speech:
            return
        if self._duplex:
            if self._playing_audio:
                playing, item = self._playing_audio
                if playing is not speech or item is not self._current_item:
                    return
            elif speech is not None and speech is self._realtime_model._local_speech:
                return
            # Standalone callers can interrupt twice before the server ACK.
            if self._current_item is None:
                return
            if self._current_item.response_id:
                self._duplex.cancel(self._current_item)
                return
        self._send_json_event(
            {"type": "response.cancel", "event_id": utils.shortuuid("event_")}
        )

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list[Literal["text", "audio"]],
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        """Align the provider's audio history with the actual playout position."""
        if self._duplex and "audio" in modalities:
            # Agents 1.9.5 also calls truncate on a fully played duplex reply
            # when a user turn overlapped it. Only cut interrupted playout.
            if self._playing_audio is not None:
                speech, item = self._playing_audio
                if (
                    item.message_id == message_id
                    and speech is not None
                    and not speech.interrupted
                ):
                    return
            self._duplex.truncate(message_id, audio_end_ms)

    async def aclose(self) -> None:
        self.server_ready = False
        self._send_json_event(
            {"type": "session.close", "event_id": utils.shortuuid("event_")}
        )
        self._msg_ch.close()
        await self._main_atask

    def _resample_audio(self, frame: rtc.AudioFrame) -> Iterator[rtc.AudioFrame]:
        if self._input_resampler:
            if frame.sample_rate != self._input_resampler._input_rate:
                # input audio changed to a different sample rate
                self._input_resampler = None

        if self._input_resampler is None and (
            frame.sample_rate != 16000
            or frame.num_channels != self._realtime_model._opts.num_channels
        ):
            self._input_resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=16000,
                num_channels=self._realtime_model._opts.num_channels,
            )

        if self._input_resampler:
            # TODO(long): flush the resampler when the input source is changed
            yield from self._input_resampler.push(frame)
        else:
            yield frame

    def _emit_error(self, error: Exception, recoverable: bool) -> None:
        self.emit(
            "error",
            llm.RealtimeModelError(
                timestamp=time.time(),
                label=self._realtime_model._label,
                error=error,
                recoverable=recoverable,
            ),
        )
