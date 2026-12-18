"""在首次交互前为千问异步预热，本地或服务端检测到首句后不再切换。

预热期间原连接持续收音。只转发当前连接的事件，在口头禅播放时延后可能触发打断的开口通知。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import AsyncIterable, Callable
from functools import partial
from typing import Protocol, get_args

from aiohttp.helpers import ceil_timeout
from livekit import rtc
from livekit.agents import AgentSession, APIError, llm
from livekit.agents.llm.realtime import EventTypes
from livekit.agents.voice import SpeechHandle

from . import QwenAudioRealtime, RealtimeSession


class AudioObserver(Protocol):
    def push(self, frame: rtc.AudioFrame) -> None: ...
    def observe(self, event: dict) -> None: ...
    async def aclose(self) -> None: ...


logger = logging.getLogger(__name__)
_WARMUP_TIMEOUT_S = 5.0
_PREROLL_S = 1.0
_EVENTS = (
    *get_args(EventTypes),
    "aliyun_client_event_queued",
    "aliyun_server_event_received",
)


async def _prime(
    session: RealtimeSession, on_usage: Callable[[str | None], None]
) -> None:
    """仅操作全新的备用会话，等待生成结束和全部临时条目的删除回执。"""
    done = asyncio.get_running_loop().create_future()
    deleted = asyncio.Event()
    pending: set[str] = set()
    has_audio = False

    @session.on("aliyun_server_event_received")
    def receive(event: dict) -> None:
        nonlocal has_audio
        kind = event.get("type")
        if kind == "response.audio.delta" and event.get("delta"):
            has_audio = True
        elif kind == "response.done" and not done.done():
            response = event.get("response") or {}
            on_usage(response.get("id"))
            done.set_result(response)
        elif kind == "conversation.item.deleted":
            pending.discard(event.get("item_id"))
            if not pending:
                deleted.set()

    try:
        generation = await session.generate_reply(
            instructions="只回一个字「好」，不说别的。"
        )
        response = await done
        items = session.chat_ctx.items
        if (
            response.get("id") != generation.response_id
            or response.get("status") != "completed"
            or not has_audio
            or [getattr(item, "role", None) for item in items] != ["user", "assistant"]
        ):
            raise RuntimeError("千问预热响应不完整")
        pending.update(item.id for item in items)
        await session.update_chat_ctx(llm.ChatContext.empty())
        await deleted.wait()
        if pending or session.chat_ctx.items or session.has_active_generation:
            raise RuntimeError("千问预热上下文未清理")
    finally:
        session.off("aliyun_server_event_received", receive)


class WarmupModel(llm.RealtimeModel):
    """保留百炼原生模型的配置和能力，每次唤醒单独管理连接。"""

    def __init__(self, native: QwenAudioRealtime) -> None:
        super().__init__(capabilities=native.capabilities)
        self.native = native

    @property
    def model(self) -> str:
        return self.native.model

    @property
    def provider(self) -> str:
        return self.native.provider

    def session(self, *, turn_detection_disabled: bool = False) -> llm.RealtimeSession:
        if turn_detection_disabled:
            return self.native.session(turn_detection_disabled=True)
        return WarmupSession(self.native)

    async def aclose(self) -> None:
        await self.native.aclose()


class WarmupSession(llm.RealtimeSession[str]):
    """对 LiveKit 保持同一个会话，只有第一次用户交互前允许切换一次连接。"""

    def __init__(self, model: QwenAudioRealtime) -> None:
        super().__init__(model)
        self._model = model
        self._active = model.session()
        self._owner: AgentSession | None = None
        self._pending_start: llm.InputSpeechStartedEvent | None = None
        self._instructions = ""
        self._timing: AudioObserver | None = None
        self._started = False
        self._task: asyncio.Task[None] | None = None
        self._warming = False
        self._recent: deque[rtc.AudioFrame] = deque()
        self._recent_s = 0.0
        self._skip_reason = "session_changed"
        self._forwarders = {name: partial(self._forward, name) for name in _EVENTS}
        for name, forward in self._forwarders.items():
            self._active.on(name, forward)

    def start(
        self,
        *,
        warmup: bool,
        owner: AgentSession | None = None,
        observer: AudioObserver | None = None,
        on_usage: Callable[[str | None], None] | None = None,
        on_stage: Callable[[str], None] | None = None,
    ) -> None:
        """Agent 已完成指令和工具配置，后台工作不阻塞欢迎语或输入。"""
        if self._started:
            return
        self._started = True
        self._owner = owner
        self._timing = observer
        if warmup and not self.chat_ctx.items and self._instructions:
            self._warming = True
            self._task = asyncio.create_task(
                self._prepare(on_stage or logger.debug, on_usage or (lambda _: None)),
                name="aliyun-qwen-warmup",
            )

    def _forward(self, name: str, event) -> None:
        if name in ("input_speech_started", "generation_created", "remote_item_added"):
            self._keep_active("server_turn")
        # LiveKit 收到开口事件会立即打断当前播放。只延后这一通知，
        # 百炼的收音、转写、话轮提交与回复仍实时转发。
        if name == "input_speech_started" and self._owner is not None:
            speech = self._owner.current_speech
            if (
                speech is not None
                and not speech.allow_interruptions
                and not speech.done()
            ):
                self._pending_start = event
                speech.add_done_callback(self._on_playout_done)
                return
        elif name == "input_speech_stopped":
            self._pending_start = None
        if name == "aliyun_server_event_received":
            if event.get("type") in (
                "input_audio_buffer.speech_started",
                "input_audio_buffer.committed",
                "input_audio_buffer.speech_stopped",
            ):
                self._keep_active("server_turn")
            if self._timing is not None:
                self._timing.observe(event)
        self.emit(name, event)

    def _on_playout_done(self, speech: SpeechHandle) -> None:
        # 用户仍在说话才通知 LiveKit，避免已结束的插话打断排队的回复。
        event, self._pending_start = self._pending_start, None
        if event is not None and not speech.interrupted:
            self.emit("input_speech_started", event)

    def notify_local_voice(self) -> None:
        # 服务端开口事件可能晚数百毫秒。即便缓存能覆盖句首，中途给刚清空
        # 上下文的连接突发补帧仍可能漏掉整句话。让已实时收音的原连接处理。
        self._keep_active("local_voice")

    def _keep_active(self, reason: str = "session_changed") -> None:
        if self._warming and self._task is not None:
            self._skip_reason = reason
            self._warming = False
            self._recent.clear()
            self._task.cancel()

    async def _prepare(
        self, stage: Callable[[str], None], on_usage: Callable[[str | None], None]
    ) -> None:
        start = time.monotonic()
        unused = None
        result = "failed"
        try:
            stage("qwen_warmup_started")
            async with ceil_timeout(_WARMUP_TIMEOUT_S, ceil_threshold=float("inf")):
                # 音色必须在首次 session.update 前确定，沿用当前会话的独立配置。
                unused = self._model._new_session(self._active._opts)
                await unused.update_instructions(self._instructions)
                await unused.update_tools(self.tools.flatten())
                # 预热连接尚未成为主连接。只转发用量，不将临时响应交给播放和对话记录。
                report = partial(self.emit, "aliyun_warmup_metrics")
                unused.on("metrics_collected", report)
                try:
                    await _prime(unused, on_usage)
                finally:
                    unused.off("metrics_collected", report)
                if (
                    not self._warming
                    or self.chat_ctx.items
                    or self._active.has_active_generation
                ):
                    result = "skipped"
                    return
                # 按原顺序补齐句首。切换过程不让出事件循环，旧连接的迟到事件不再转发。
                for frame in self._recent:
                    unused.push_audio(frame)
                for name, forward in self._forwarders.items():
                    self._active.off(name, forward)
                    unused.on(name, forward)
                self._active, unused = unused, self._active
                result = "ready"
        except asyncio.CancelledError:
            result = "skipped"
            raise
        except asyncio.TimeoutError:
            result = "timeout"
        except (APIError, llm.RealtimeError, RuntimeError, OSError, ValueError) as exc:
            logger.warning("qwen_warmup_failed error=%s", type(exc).__name__)
        finally:
            self._warming = False
            self._recent.clear()
            reason = f" reason={self._skip_reason}" if result == "skipped" else ""
            try:
                stage(
                    f"qwen_warmup result={result} elapsed_ms={(time.monotonic() - start) * 1000:.0f}{reason}"
                )
            finally:
                if unused is not None:
                    await unused.aclose()

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        self._active.push_audio(frame)
        if self._warming:
            # console 和板端都可能成批送帧，按音频时长而非墙钟时间限制补发量。
            self._recent.append(frame)
            self._recent_s += frame.duration
            while self._recent_s - self._recent[0].duration >= _PREROLL_S:
                self._recent_s -= self._recent.popleft().duration
        if self._timing is not None:
            self._timing.push(frame)

    async def aclose(self) -> None:
        self._pending_start = None
        self._owner = None
        self._keep_active("closed")
        tasks = [self._active.aclose()]
        if self._timing is not None:
            tasks.append(self._timing.aclose())
        if self._task is not None:
            tasks.append(self._task)
        await asyncio.gather(*tasks, return_exceptions=True)

    @property
    def server_ready(self) -> bool:
        # 切换预热连接后，以实际收音的会话为准。
        return (
            self._active._server_session_updated.is_set() and not self._active._closing
        )

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._active.chat_ctx

    @property
    def tools(self) -> llm.ToolContext:
        return self._active.tools

    async def update_instructions(self, instructions: str) -> None:
        self._keep_active()
        self._instructions = instructions
        await self._active.update_instructions(instructions)

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        self._keep_active()
        await self._active.update_chat_ctx(chat_ctx)

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        self._keep_active()
        await self._active.update_tools(tools)

    def update_options(self, **kwargs) -> None:
        self._keep_active()
        self._active.update_options(**kwargs)

    def generate_reply(self, **kwargs) -> asyncio.Future[llm.GenerationCreatedEvent]:
        self._keep_active()
        return self._active.generate_reply(**kwargs)

    def say(
        self, text: str | AsyncIterable[str]
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        self._keep_active()
        return self._active.say(text)

    def interrupt(self) -> None:
        self._keep_active()
        self._active.interrupt()

    def truncate(self, **kwargs) -> None:
        self._active.truncate(**kwargs)

    def push_video(self, frame: rtc.VideoFrame) -> None:
        self._active.push_video(frame)

    def commit_audio(self) -> None:
        self._keep_active()
        self._active.commit_audio()

    def clear_audio(self) -> None:
        self._keep_active()
        self._active.clear_audio()
