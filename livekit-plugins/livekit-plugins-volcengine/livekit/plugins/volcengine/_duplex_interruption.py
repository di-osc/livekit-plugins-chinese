"""SeedDuplex interruption state, scoped to one voice connection."""

from __future__ import annotations

import asyncio
from collections import deque
from typing import TYPE_CHECKING, Any

from livekit.agents import utils, vad

from .log import logger

if TYPE_CHECKING:
    from livekit import rtc

    from .realtime import RealtimeSession, _MessageGeneration


class DuplexInterruption:
    def __init__(
        self,
        session: RealtimeSession,
        *,
        detector: vad.VAD | None,
        min_duration: float,
        truncate: bool,
    ) -> None:
        self._session = session
        self._detector = detector
        self._min_duration = min_duration
        self._stream: vad.VADStream | None = None
        self._task: asyncio.Task[None] | None = None
        self._input_duration = 0.0
        # Generation can finish well before playback. Keep only IDs, not PCM.
        self._responses: dict[str, str] = {}
        self._cut_ids: dict[str, str] = {}
        self._cut_requests: dict[str, str] = {}
        self._retrieving: set[str] = set()
        self._truncate = truncate
        self._requests: deque[str] = deque(maxlen=16)
        self._retired: deque[str] = deque(maxlen=16)
        self._awaiting_ack: str | None = None
        self._draining: str | None = None
        self._unfinished: str | None = None
        self._end_ms: int | None = None
        self._discard_tail = False
        self._saw_audio_start = False

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        if (
            self._detector is None
            or self._session._realtime_model._agent_session is None
        ):
            return
        if self._task is not None and self._task.done():
            return
        try:
            if self._stream is None:
                self._stream = self._detector.stream()
                self._task = asyncio.create_task(self._monitor(self._stream))
            self._stream.push_frame(frame)
            self._input_duration += frame.duration
        except Exception:
            # A failed optional detector must not break the microphone uplink.
            self._detector = None
            if self._task:
                self._task.cancel()
            logger.warning(
                "SeedDuplex local interruption detector failed", exc_info=True
            )

    async def _monitor(self, stream: vad.VADStream) -> None:
        session = self._session
        candidate = None
        try:
            async for ev in stream:
                if ev.type == vad.VADEventType.START_OF_SPEECH:
                    # Late detection or a tool awaiting audio must not arm an
                    # interruption for a reply that had not started playing.
                    playing = session._playing_audio
                    candidate = (
                        playing
                        if playing
                        and playing[1].response_id
                        and self._input_duration - ev.timestamp <= 0.2
                        else None
                    )
                elif ev.type == vad.VADEventType.END_OF_SPEECH:
                    candidate = None
                elif ev.type != vad.VADEventType.INFERENCE_DONE or ev.probability < 0.2:
                    # Speech duration can include the VAD's trailing silence.
                    continue
                if candidate is None or ev.speech_duration < self._min_duration:
                    continue
                playing, candidate = candidate, None
                if (
                    playing is not session._playing_audio
                    or self._input_duration - ev.timestamp > 0.2
                ):
                    continue
                speech, item = playing
                if (
                    speech is None
                    or speech is not session._realtime_model._current_speech
                    or not item.response_id
                    or not speech.allow_interruptions
                    or speech.interrupted
                    or speech.done()
                ):
                    continue
                session._interrupt_local_playout(speech, reason="local_vad")
                if speech.interrupted:
                    self.cancel(item)
        except Exception:
            logger.warning(
                "SeedDuplex local interruption detector failed", exc_info=True
            )

    async def aclose(self) -> None:
        self._detector = None
        if self._task:
            await utils.aio.cancel_and_wait(self._task)
        if self._stream:
            await self._stream.aclose()

    def remember(self, item: _MessageGeneration, response_id: str) -> None:
        if item.response_id is not None:
            return
        item.response_id = response_id
        if self._truncate:
            if self._unfinished != response_id:
                self._finish_response()
                self._unfinished = response_id
            self._responses[item.message_id] = response_id
            if len(self._responses) > 16:
                self._responses.pop(next(iter(self._responses)))

    def server_canceled(self, item: _MessageGeneration) -> None:
        # The server can cancel without a preceding client request. Keep the
        # same tail filter, but do not wait for a second cancellation ACK.
        if item.response_id and item.response_id not in self._retired:
            self._retired.append(item.response_id)
            self._draining = item.response_id
            self._discard_tail = True

    def cancel(self, item: _MessageGeneration) -> None:
        session = self._session
        remote = item.response_id
        if not remote or remote in self._retired or session._msg_ch.closed:
            return
        self._retired.append(remote)
        # response.cancel is session-wide. Never cancel a replacement while
        # LiveKit is draining the already generated audio of an older reply.
        if item is not session._current_item or session._reply.response != remote:
            if session._current_item is None and not session._reply.response:
                self._discard_tail = True
            return
        self._draining = remote
        self._discard_tail = True
        session._close_generation(discard_audio=True)
        if item.message_id == session._message_at_asr_start:
            return  # The provider is already processing the next turn.
        self._awaiting_ack = remote
        session._send_json_event(
            {"type": "response.cancel", "event_id": utils.shortuuid("event_")}
        )

    def truncate(self, message_id: str, end_ms: int) -> None:
        if not self._truncate or end_ms <= 0:
            return
        remote = self._responses.pop(message_id, None)
        if not remote:
            return
        if self._session.retrieve_truncated_text:
            self._cut_ids[remote] = message_id
            if len(self._cut_ids) > 2:
                expired = next(iter(self._cut_ids))
                self._cut_ids.pop(expired)
                self._retrieving.discard(expired)
        if remote == self._unfinished:
            # A canceled ACK does not mean that the final history was written.
            # A truncate sent too early can be acknowledged and then overwritten.
            self._end_ms = end_ms
        else:
            self._send_truncate(remote, end_ms)

    def _finish_response(self) -> None:
        remote, self._unfinished = self._unfinished, None
        end_ms, self._end_ms = self._end_ms, None
        if remote and end_ms and self._truncate:
            self._send_truncate(remote, end_ms)

    def _send_truncate(self, remote: str, end_ms: int) -> None:
        event_id = utils.shortuuid("event_")
        self._requests.append(event_id)
        if remote in self._cut_ids:
            self._cut_requests[event_id] = remote
            if len(self._cut_requests) > 16:
                self._cut_requests.pop(next(iter(self._cut_requests)))
        self._session._send_json_event(
            {
                "type": "conversation.item.truncate",
                "event_id": event_id,
                "item_id": remote,
                "content_index": 0,
                "audio_end_ms": end_ms,
            }
        )

    def handle_error(self, event: dict[str, Any]) -> bool:
        error = event.get("error")
        request = error.get("event_id") if isinstance(error, dict) else None
        request = request or event.get("event_id")
        if request not in self._requests:
            return False
        self._requests.remove(request)
        self._cut_requests.pop(request, None)
        self._truncate = False
        logger.warning(
            "SeedDuplex rejected history truncation, disabling it for this session"
        )
        return True

    def accept(self, kind: str, event: dict[str, Any]) -> bool:
        if kind == "conversation.item.retrieved":
            for row in event.get("items") or []:
                remote = row.get("id")
                if remote in self._retrieving and row.get("role") == "assistant":
                    self._retrieving.remove(remote)
                    message_id = self._cut_ids.pop(remote)
                    text = "".join(
                        p.get("text") or "" for p in row.get("content") or []
                    )
                    if text:
                        self._session.emit(
                            "volcengine_truncated_text", message_id, text
                        )
        if kind == "conversation.item.truncated" and self._requests:
            request = event.get("event_id")
            if request in self._requests:
                self._requests.remove(request)
            else:
                request = self._requests.popleft()
            remote = self._cut_requests.pop(request, None)
            if remote is not None and remote in self._cut_ids:
                self._retrieving.add(remote)
                self._session._send_json_event(
                    {
                        "type": "conversation.item.retrieve",
                        "event_id": utils.shortuuid("event_"),
                        "items": [{"id": remote}],
                    }
                )
        if kind == "conversation.item.input_audio_transcription.started":
            if self._draining or self._session._current_item is None:
                self._draining = None
                self._finish_response()
        if kind == "response.output_audio.started":
            self._saw_audio_start = True
        if not kind.startswith("response."):
            return True
        remote = event.get("response_id") or (event.get("response") or {}).get("id")
        if kind == "response.done" and (not remote or remote == self._unfinished):
            self._finish_response()
        if not self._retired:
            return True
        if (
            kind == "response.canceled"
            and self._awaiting_ack
            and (not remote or remote == self._awaiting_ack)
        ):
            self._awaiting_ack = None
            return False
        if (
            kind == "response.done"
            and self._draining
            and (not remote or remote == self._draining)
        ):
            self._draining = None
            self._session._report_usage(event, generation=None)
            return False
        if remote in self._retired:
            if kind == "response.done":
                self._session._report_usage(event, generation=None)
            return False
        if (
            self._draining
            and remote
            and kind
            in ("response.output_text.delta", "response.function_call_arguments.done")
        ):
            self._draining = None
            self._finish_response()
        if self._discard_tail:
            # Text for the next reply may precede anonymous audio from the
            # canceled one. Only fall back to the text ID on connections
            # that have never signaled the start of an audio stream.
            if kind == "response.output_audio.started" or (
                kind == "response.output_audio.delta"
                and (
                    remote
                    or (not self._saw_audio_start and self._session._reply.response)
                )
            ):
                self._draining = None
                self._finish_response()
                self._discard_tail = False
            elif kind in (
                "response.output_audio.delta",
                "response.output_audio.done",
            ) or (
                self._draining
                and not remote
                and kind
                in (
                    "response.output_text.delta",
                    "response.function_call_arguments.done",
                )
            ):
                return False
        return True
