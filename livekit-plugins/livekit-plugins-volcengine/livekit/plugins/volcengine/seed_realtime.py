from __future__ import annotations

import asyncio
import base64
import os
import weakref
from typing import Any

import aiohttp
import av
import numpy as np
from livekit import rtc
from livekit.agents import llm, utils
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

from .log import logger
from .realtime import (
    RealtimeSession,
    _clean_secret,
    _MessageGeneration,
    _SeedModel,
    _SeedOptions,
)

_VIDEO_FPS = 2
_MAX_JPEG_BYTES = 100_000
_AUDIO_IDLE_TIMEOUT = 0.5


class _SeedRealtimeOptions(_SeedOptions):
    @property
    def ws_url(self) -> str:
        return "wss://openspeech.bytedance.com/api/v3/realtime"

    def get_ws_headers(self) -> dict[str, str]:
        assert self.api_key is not None
        return {"X-Api-Key": self.api_key}

    def get_session_extensions(self, dialog_id: str | None) -> dict:
        extensions = {"video": {"frame_format": "JPEG", "frame_rate": _VIDEO_FPS}}
        if self.audit_response is not None:
            extensions["dialog"] = {"extra": {"audit_response": self.audit_response}}
        return extensions


class SeedRealtime(_SeedModel):
    """Doubao Seed-Realtime 1.0 with audio and LiveKit video frame input."""

    _auth_help = "请确认 VOLCENGINE_REALTIME_API_KEY 已开通 Seed-Realtime 音视频服务。"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        speaker: str = "zh_female_vv_jupiter_bigtts",
        system_role: str | None = None,
        opening: str | None = None,
        audit_response: str | None = None,
        http_session: aiohttp.ClientSession | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> None:
        api_key = _clean_secret(
            api_key or os.environ.get("VOLCENGINE_REALTIME_API_KEY")
        )
        if api_key is None:
            raise ValueError("VOLCENGINE_REALTIME_API_KEY is required for SeedRealtime")
        super().__init__(
            _SeedRealtimeOptions(
                api_key=api_key,
                speaker=speaker,
                system_role=system_role or "",
                opening=opening,
                audit_response=audit_response,
                conn_options=conn_options,
            ),
            http_session=http_session,
            audio_output=True,
        )

    @property
    def model(self) -> str:
        return "1.3.0.0"

    def session(self, *, turn_detection_disabled: bool = False) -> RealtimeSession:
        session = _SeedRealtimeSession(
            self, turn_detection_disabled=turn_detection_disabled
        )
        self._sessions.add(session)
        return session


def _encode_jpeg(frame: rtc.VideoFrame) -> bytes | None:
    if frame.type == rtc.VideoBufferType.RGB24:
        pixel_format, channels = "rgb24", 3
    else:
        if frame.type != rtc.VideoBufferType.RGBA:
            try:
                frame = frame.convert(rtc.VideoBufferType.RGBA)
            except Exception as exc:
                raise ValueError("unsupported LiveKit video frame") from exc
        pixel_format, channels = "rgba", 4
    pixels = np.frombuffer(frame.data, dtype=np.uint8).reshape(
        frame.height, frame.width, channels
    )
    image = av.VideoFrame.from_ndarray(pixels, format=pixel_format)
    short_edge, long_edge = sorted((frame.width, frame.height))
    scale = min(1.0, 720 / short_edge, 1280 / long_edge)
    for size in (scale, scale / 2):
        width = max(2, int(frame.width * size) // 2 * 2)
        height = max(2, int(frame.height * size) // 2 * 2)
        resized = image.reformat(width=width, height=height, format="yuvj420p")
        for quality in (8, 15, 31):
            codec = av.CodecContext.create("mjpeg", "w")
            codec.width = width
            codec.height = height
            codec.pix_fmt = "yuvj420p"
            codec.options = {"qscale": str(quality)}
            packets = codec.encode(resized) + codec.encode(None)
            jpeg = b"".join(bytes(packet) for packet in packets)
            if jpeg and len(jpeg) <= _MAX_JPEG_BYTES:
                return jpeg
    return None


class _SeedRealtimeSession(RealtimeSession):
    _close_ack_timeout = 3.0
    _estimate_costs = False

    def __init__(self, model: SeedRealtime, *, turn_detection_disabled: bool) -> None:
        self._loop = asyncio.get_running_loop()
        self._last_audio_at = self._loop.time()
        self._audio_idle_timer: asyncio.TimerHandle | None = None
        self._last_video_at = float("-inf")
        self._video_ws: aiohttp.ClientWebSocketResponse | None = None
        self._video_task: asyncio.Task[None] | None = None
        self._response_started = False
        self._response_id: str | None = None
        self._response_audio: weakref.WeakValueDictionary[str, _MessageGeneration] = (
            weakref.WeakValueDictionary()
        )
        super().__init__(model, turn_detection_disabled=turn_detection_disabled)

    def _on_session_ready(self, ws_conn: aiohttp.ClientWebSocketResponse) -> None:
        if self._msg_ch.closed:
            return
        self._video_ws = ws_conn
        if self._audio_idle_timer is None:
            self._check_audio_idle()

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if self._msg_ch.closed:
            return
        self._last_audio_at = self._loop.time()
        if self._audio_idle_timer is None:
            self._check_audio_idle()
        if frame.num_channels != 1:
            pcm = np.frombuffer(frame.data, dtype=np.int16)
            mono = pcm.reshape(-1, frame.num_channels).mean(axis=1).astype(np.int16)
            frame = rtc.AudioFrame(
                mono.tobytes(), frame.sample_rate, 1, frame.samples_per_channel
            )
        super().push_audio(frame)

    def _check_audio_idle(self) -> None:
        self._audio_idle_timer = None
        remaining = _AUDIO_IDLE_TIMEOUT - (self._loop.time() - self._last_audio_at)
        if remaining > 0:
            self._audio_idle_timer = self._loop.call_later(
                remaining, self._check_audio_idle
            )
        else:
            self.clear_audio()

    def clear_audio(self) -> None:
        self._bstream.flush()
        self._input_resampler = None
        super().clear_audio()

    def push_video(self, frame: rtc.VideoFrame) -> None:
        ws = self._video_ws
        if (
            ws is None
            or self._msg_ch.closed
            or (self._video_task is not None and not self._video_task.done())
            or self._loop.time() - self._last_video_at < 1 / _VIDEO_FPS
        ):
            return
        self._last_video_at = self._loop.time()
        self._video_task = asyncio.create_task(self._send_video(ws, frame))

    async def _send_video(
        self, ws: aiohttp.ClientWebSocketResponse, frame: rtc.VideoFrame
    ) -> None:
        try:
            jpeg = await asyncio.to_thread(_encode_jpeg, frame)
        except (av.FFmpegError, ValueError):
            logger.warning("SeedRealtime could not encode a video frame", exc_info=True)
            return
        if jpeg is None:
            return
        self._last_video_at = self._loop.time()
        try:
            await self._write_event(
                ws,
                {
                    "type": "input_image_buffer.append",
                    "event_id": utils.shortuuid("event_"),
                    "image": base64.b64encode(jpeg).decode("ascii"),
                },
            )
        except (aiohttp.ClientError, OSError, RuntimeError):
            logger.debug("SeedRealtime could not send a video frame", exc_info=True)

    def _on_input_speech_started(self) -> None:
        # ASR still feeds LiveKit's transcription and speaking state.
        # Only response.canceled can interrupt the server's playout.
        pass

    @staticmethod
    def _event_response_id(event: dict[str, Any]) -> str | None:
        return event.get("response_id") or (event.get("response") or {}).get("id")

    def _accept_response_data(self, kind: str, event: dict[str, Any]) -> bool:
        if (
            kind
            in {
                "response.output_text.delta",
                "response.output_audio.delta",
                "response.function_call_arguments.done",
            }
            and not self._response_started
        ):
            return False
        if kind.startswith("response.") and kind not in {
            "response.created",
            "response.canceled",
        }:
            response_id = self._event_response_id(event)
            if self._response_id and response_id and response_id != self._response_id:
                return False
        return True

    def _ensure_generation(
        self, *, user_initiated: bool = False
    ) -> llm.GenerationCreatedEvent:
        generation = super()._ensure_generation(user_initiated=user_initiated)
        item = self._current_item
        if item is not None and item.response_id != self._response_id:
            item.response_id = self._response_id
            if item.response_id is not None:
                self._response_audio[item.message_id] = item
        return generation

    def _on_function_calls(self, event: dict[str, Any]) -> None:
        super()._on_function_calls(event)
        # The provider waits for the whole tool batch. End the local generation
        # so LiveKit can send the results while the server response stays open.
        self._close_generation()

    def _handle_response_event(self, kind: str, event: dict[str, Any]) -> None:
        if kind == "response.created":
            self._response_started = True
            self._response_id = self._event_response_id(event)
            self._ensure_generation()
        elif kind == "response.canceled":
            self._cancel_response(self._event_response_id(event))
        elif kind == "response.done":
            self._response_started = False
            self._response_id = None
            self._handle_response_done(event)
        elif kind == "conversation.item.input_audio_transcription.failed":
            self._input_transcripts.pop(str(event.get("item_id") or ""), None)
            self.emit(
                "input_speech_stopped",
                llm.InputSpeechStoppedEvent(user_transcription_enabled=False),
            )

    def _cancel_response(self, response_id: str | None) -> None:
        # The provider may be generating a different reply from the one playing.
        playing = self._playing_audio
        target_id = response_id or self._response_id
        if target_id:
            # A finished response can still be queued behind earlier speech.
            for item in list(self._response_audio.values()):
                if item.response_id == target_id and (
                    playing is None or item is not playing[1]
                ):
                    item.discard_audio()

        cancels_generation = (
            self._response_started or self._current_generation is not None
        ) and (
            not response_id or not self._response_id or response_id == self._response_id
        )
        if cancels_generation:
            self._close_generation(discard_audio=True)
            self._response_started = False
            self._response_id = None

        if playing is not None and playing[0] is self._realtime_model._current_speech:
            speech, item = playing
            if (
                not response_id
                or response_id == item.response_id
                or (item.response_id is None and cancels_generation)
            ):
                self._interrupt_local_playout(speech, reason="response_canceled")
        elif cancels_generation:
            # A cached greeting can play without a provider audio stream.
            self._interrupt_local_playout(None, reason="response_canceled")

    def _stop_media(self) -> None:
        self._video_ws = None
        if self._audio_idle_timer is not None:
            self._audio_idle_timer.cancel()
            self._audio_idle_timer = None
        if self._video_task is not None:
            self._video_task.cancel()

    async def _main_task(self) -> None:
        try:
            await super()._main_task()
        finally:
            self._stop_media()
            if self._video_task is not None:
                await utils.aio.cancel_and_wait(self._video_task)

    async def aclose(self) -> None:
        self._stop_media()
        await super().aclose()
