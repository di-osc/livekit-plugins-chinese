from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import AsyncIterable
from types import SimpleNamespace

import aiohttp
import pytest
from livekit import rtc

from livekit.agents import function_tool, llm
from livekit.agents.types import APIConnectOptions
from livekit.plugins import aliyun
from livekit.plugins.aliyun import realtime as aliyun_realtime
from livekit.plugins.aliyun.realtime import (
    ClonedVoiceId,
    QwenAudioRealtime,
    QwenAudioTurnDetection,
    QwenOmniRealtime,
    QwenOmniTurnDetection,
    RealtimeSession,
    _build_say_instruction,
    _estimate_response_cost_cny,
    _livekit_item_to_qwen_item,
    _process_base_url,
    _qwen_item_to_livekit_item,
)

from livekit.plugins.aliyun.realtime.qwen_audio_realtime import DEFAULT_MODEL


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent: list[str] = []
        self.incoming: asyncio.Queue[SimpleNamespace] = asyncio.Queue()

    async def send_str(self, data: str) -> None:
        self.sent.append(data)

    async def receive(self) -> SimpleNamespace:
        return await self.incoming.get()

    async def close(self) -> None:
        return None


class _FakeHTTPSession:
    def __init__(self, ws: _FakeWebSocket) -> None:
        self.ws = ws
        self.url: str | None = None
        self.headers: dict[str, str] | None = None

    async def ws_connect(self, *, url: str, headers: dict[str, str]) -> _FakeWebSocket:
        self.url = url
        self.headers = headers
        return self.ws


async def _wait_until(predicate: object, *, attempts: int = 20) -> None:
    """Yield to background WebSocket tasks until a synchronous predicate is true."""
    assert callable(predicate)
    for _ in range(attempts):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition was not reached by the background task")


async def _initialize_qwen_session(
    ws: _FakeWebSocket,
    session: RealtimeSession,
) -> None:
    """Complete Qwen's session.created -> session.update -> session.updated handshake."""
    await asyncio.sleep(0)
    await ws.incoming.put(
        SimpleNamespace(
            type=aiohttp.WSMsgType.TEXT,
            data=json.dumps({"type": "session.created", "session": {"id": "sess-1"}}),
        )
    )
    await _wait_until(lambda: len(ws.sent) == 1)
    await ws.incoming.put(
        SimpleNamespace(
            type=aiohttp.WSMsgType.TEXT,
            data=json.dumps({"type": "session.updated", "session": {"id": "sess-1"}}),
        )
    )
    await _wait_until(session._server_session_updated.is_set)


def _sent_event_types(ws: _FakeWebSocket) -> list[str]:
    """Return protocol event types already written to the fake WebSocket."""
    return [json.loads(event)["type"] for event in ws.sent]


def test_process_base_url_preserves_query_and_sets_model() -> None:
    assert (
        _process_base_url(
            "https://example.aliyuncs.com/api-ws/v1/realtime?workspace=test",
            "qwen-audio-3.0-realtime-flash",
        )
        == "wss://example.aliyuncs.com/api-ws/v1/realtime"
        "?workspace=test&model=qwen-audio-3.0-realtime-flash"
    )


def test_model_defaults_and_workspace_url() -> None:
    model = QwenAudioRealtime(api_key="test", workspace_id="ws-id")

    assert model.model == DEFAULT_MODEL
    assert model.capabilities.audio_output is True
    assert model.capabilities.mutable_tools is True
    assert model.capabilities.message_truncation is False
    assert model.capabilities.per_response_tool_choice is False
    assert model.capabilities.supports_say is True
    assert (
        model._opts.base_url
        == "wss://ws-id.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime"
    )


def test_model_rejects_audio_only_modality() -> None:
    with pytest.raises(ValueError, match="modalities"):
        QwenAudioRealtime(api_key="test", modalities=["audio"])


def test_text_only_model_does_not_advertise_say() -> None:
    model = QwenAudioRealtime(api_key="test", modalities=["text"])
    assert model.capabilities.supports_say is False


@pytest.mark.parametrize(
    "voice",
    [
        "longanqian",
        "longanlingxin",
        "longanlingxi",
        "longanxiaoxin",
        "longanlufeng",
    ],
)
def test_model_accepts_every_builtin_voice(voice: str) -> None:
    model = QwenAudioRealtime(api_key="test", voice=voice)  # type: ignore[arg-type]
    assert model._opts.voice == voice


def test_model_accepts_matching_cloned_voice() -> None:
    voice = ClonedVoiceId("qwen-audio-3.0-realtime-plus-myvoice-0123456789")
    model = QwenAudioRealtime(api_key="test", voice=voice)
    assert model._opts.voice == voice


def test_model_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="unsupported Qwen Audio Realtime model"):
        QwenAudioRealtime(api_key="test", model="qwen-audio-realtime")  # type: ignore[arg-type]


def test_model_rejects_cloned_voice_from_another_model() -> None:
    voice = ClonedVoiceId("qwen-audio-3.0-realtime-flash-myvoice-0123456789")
    with pytest.raises(ValueError, match="target_model"):
        QwenAudioRealtime(
            api_key="test",
            model="qwen-audio-3.0-realtime-plus",
            voice=voice,
        )


@pytest.mark.parametrize("model", ["qwen-audio-3.1-realtime-plus", "qwen-audio-3.1-realtime-flash"])
@pytest.mark.parametrize(
    "voice",
    [
        "longanqian_v3.1",
        "longanlingxin_v3.1",
        "longanfengyue_v3.1",
        "longyue_v3.1",
        "qwen-audio-3.1-tts-flash-zora_bg",
    ],
)
def test_model_accepts_3_1_system_voices(model: str, voice: str) -> None:
    realtime_model = QwenAudioRealtime(api_key="test", model=model, voice=voice)  # type: ignore[arg-type]
    assert realtime_model._opts.voice == voice


@pytest.mark.parametrize(
    "model",
    ["qwen-audio-3.1-realtime-plus", "qwen-audio-3.1-realtime-flash"],
)
def test_audio_31_defaults_to_v31_voice_and_server_vad(model: str) -> None:
    realtime_model = QwenAudioRealtime(api_key="test", model=model)  # type: ignore[arg-type]

    assert realtime_model._opts.voice == "longanqian_v3.1"
    assert realtime_model._opts.turn_detection == {"type": "server_vad"}


def test_audio_30_defaults_to_server_vad() -> None:
    model = QwenAudioRealtime(api_key="test")

    assert model._opts.voice == "longanqian"
    assert model._opts.turn_detection == {"type": "server_vad"}


def test_omni_model_rejects_smart_turn_v2() -> None:
    with pytest.raises(ValueError, match="smart_turn_v2"):
        QwenOmniRealtime(
            api_key="test",
            model="qwen3.5-omni-flash-realtime",
            turn_detection={"type": "smart_turn_v2"},
        )


def test_model_rejects_3_0_voice_on_3_1_model() -> None:
    with pytest.raises(ValueError, match="same model generation"):
        QwenAudioRealtime(
            api_key="test",
            model="qwen-audio-3.1-realtime-flash",
            voice="longanqian",  # type: ignore[arg-type]
        )


def test_model_rejects_3_1_voice_on_3_0_model() -> None:
    with pytest.raises(ValueError, match="same model generation"):
        QwenAudioRealtime(
            api_key="test",
            model="qwen-audio-3.0-realtime-plus",
            voice="longanqian_v3.1",  # type: ignore[arg-type]
        )


def test_omni_model_defaults_to_tina_and_server_vad() -> None:
    model = QwenOmniRealtime(api_key="test", model="qwen3.5-omni-flash-realtime")

    assert model._opts.voice == "Tina"
    assert model._opts.turn_detection == {"type": "server_vad"}


@pytest.mark.asyncio
async def test_omni_session_update_uses_nested_audio_config() -> None:
    model = QwenOmniRealtime(
        api_key="test",
        model="qwen3.8-omni-flash-realtime",
        voice="longanlingxin",
        workspace_id="ws-id",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()

    event = session._create_session_update_event()

    assert event["session"]["audio"]["output"]["voice"] == "longanlingxin"
    assert event["session"]["audio"]["input"]["format"]["sample_rate"] == 16000
    assert event["session"]["audio"]["output"]["format"]["sample_rate"] == 24000
    assert "voice" not in event["session"]
    assert "max_history_turns" not in event["session"]
    assert event["session"]["turn_detection"]["type"] == "server_vad"

    await session.aclose()
    await model.aclose()


def test_omni_model_rejects_smart_turn() -> None:
    with pytest.raises(ValueError, match="smart_turn"):
        QwenOmniRealtime(
            api_key="test",
            model="qwen3.5-omni-plus-realtime",
            turn_detection={"type": "smart_turn"},
        )


def test_audio_model_rejects_omni_voice() -> None:
    with pytest.raises(ValueError, match="unsupported voice"):
        QwenAudioRealtime(api_key="test", voice="Tina")


@pytest.mark.asyncio
async def test_omni_video_requires_audio_and_is_throttled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from livekit import rtc

    model = QwenOmniRealtime(
        api_key="test",
        model="qwen3.5-omni-flash-realtime",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()
    sent: list[dict] = []
    monkeypatch.setattr(session, "send_event", sent.append)
    frame = rtc.VideoFrame(
        64,
        64,
        rtc.VideoBufferType.RGB24,
        bytes(64 * 64 * 3),
    )

    session.push_video(frame)
    assert sent == []

    session._audio_appended = True
    session.push_video(frame)
    session.push_video(frame)

    assert len(sent) == 1
    assert sent[0]["type"] == "input_image_buffer.append"
    assert base64.b64decode(sent[0]["image"]).startswith(b"\xff\xd8")

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_audio_model_ignores_video(monkeypatch: pytest.MonkeyPatch) -> None:
    from livekit import rtc

    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()
    sent: list[dict] = []
    monkeypatch.setattr(session, "send_event", sent.append)
    session._audio_appended = True
    session.push_video(
        rtc.VideoFrame(16, 16, rtc.VideoBufferType.RGB24, bytes(16 * 16 * 3))
    )

    assert sent == []

    await session.aclose()
    await model.aclose()


@pytest.mark.parametrize(
    ("model", "expected_cost_cny"),
    [
        ("qwen-audio-3.1-realtime-plus", 0.09925),
        ("qwen-audio-3.1-realtime-flash", 0.0114),
        ("qwen-audio-3.0-realtime-plus", 0.09925),
        ("qwen-audio-3.0-realtime-flash", 0.069),
    ],
)
def test_estimate_response_cost_uses_model_specific_token_prices(
    model: str,
    expected_cost_cny: float,
) -> None:
    assert _estimate_response_cost_cny(
        model=model,  # type: ignore[arg-type]
        input_text_tokens=1_000,
        input_audio_tokens=750,
        output_text_tokens=200,
        output_audio_tokens=375,
    ) == pytest.approx(expected_cost_cny)


def test_tool_schema_normalization_for_qwen_31() -> None:
    # Qwen Audio 3.1 fails generation with InternalError when a tool schema
    # carries LiveKit's union type arrays or OpenAI strict-mode's
    # additionalProperties:false.
    tool = {
        "type": "function",
        "function": {
            "name": "show_in_browser",
            "description": "展示页面",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": ["string", "null"]},
                    "html": {"type": ["string", "null"]},
                    "title": {"type": "string"},
                },
                "required": ["url", "html", "title"],
                "additionalProperties": False,
            },
        },
    }
    normalized = aliyun_realtime._normalize_qwen_tool_schema(tool)
    parameters = normalized["function"]["parameters"]
    assert parameters == {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "html": {"type": "string"},
            "title": {"type": "string"},
        },
        "required": ["url", "html", "title"],
    }
    # original schema is left untouched
    assert tool["function"]["parameters"]["properties"]["url"]["type"] == ["string", "null"]
    assert "additionalProperties" in tool["function"]["parameters"]


def test_replay_skips_empty_transcript_assistant_items() -> None:
    # A server echo of an interrupted assistant message carries no text; Qwen
    # 3.1 rejects replaying it ("must have non-empty 'content'").

    async def run() -> list[dict]:
        model = QwenAudioRealtime(api_key="test")
        session = model.session()
        try:
            ctx = session.chat_ctx.copy()
            ctx.add_message(role="user", content="你好")
            ctx.add_message(role="assistant", content="")
            session._chat_ctx = ctx
            return session._create_chat_ctx_events()
        finally:
            await session.aclose()
            await model.aclose()

    events = asyncio.run(run())
    items = [event["item"] for event in events]
    assert [item["role"] for item in items] == ["user"]
    assert items[0]["content"][0]["text"] == "你好"


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", [QwenAudioRealtime, QwenOmniRealtime])
@pytest.mark.parametrize("transcript_first", [False, True])
async def test_tool_reply_keeps_remote_user_audio(
    model_type: type[QwenAudioRealtime] | type[QwenOmniRealtime],
    transcript_first: bool,
) -> None:
    ws = _FakeWebSocket()
    model = model_type(api_key="test", http_session=_FakeHTTPSession(ws))  # type: ignore[arg-type]
    session = model.session()

    async def transcribe() -> None:
        await _qwen_event(
            ws,
            "conversation.item.input_audio_transcription.completed",
            item_id="question",
            transcript="现在几点？",
        )

    try:
        await _initialize_qwen_session(ws, session)
        await _qwen_event(ws, "input_audio_buffer.committed", item_id="question")
        await _qwen_event(
            ws,
            "conversation.item.created",
            item={
                "id": "question",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_audio", "transcript": None}],
            },
        )
        if transcript_first:
            await transcribe()
        await _qwen_event(ws, "response.created", response={"id": "tool-turn"})
        await _qwen_event(
            ws,
            "conversation.item.created",
            item={
                "id": "clock",
                "type": "function_call",
                "call_id": "call",
                "name": "get_time",
                "arguments": "{}",
            },
        )
        await _qwen_event(
            ws, "response.done", response={"id": "tool-turn", "status": "completed"}
        )
        await _wait_until(lambda: session.chat_ctx.get_by_id("clock") is not None)

        # LiveKit copies the realtime context and appends the tool result.
        ctx = session.chat_ctx.copy()
        ctx.items.append(
            llm.FunctionCallOutput(call_id="call", output="10:30", is_error=False)
        )
        await session.update_chat_ctx(ctx)
        reply = session.generate_reply()
        await _wait_until(lambda: _sent_event_types(ws)[-1] == "response.create")
        await _qwen_event(ws, "response.created", response={"id": "reply"})
        await asyncio.wait_for(reply, timeout=1)
        await _qwen_event(
            ws, "response.done", response={"id": "reply", "status": "completed"}
        )

        events = _sent_event_details(ws)
        assert [event["type"] for event in events] == [
            "conversation.item.create",
            "response.create",
        ]
        assert events[0]["item"]["type"] == "function_call_output"
        assert events[0]["item"]["call_id"] == "call"
        assert events[0]["previous_item_id"] == "clock"
        question = session.chat_ctx.get_by_id("question")
        assert isinstance(question, llm.ChatMessage)
        if not transcript_first:
            assert question.content == []
            assert all(
                event["item"]["id"] != question.id
                for event in session._create_chat_ctx_events()
            )
            await transcribe()
            await _wait_until(lambda: bool(question.content))
        assert question.content == ["现在几点？"]
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_only_existing_empty_user_items_survive_context_sync() -> None:
    model, session, sent = await _open_session()
    try:
        session._handle_server_event(
            {
                "type": "conversation.item.created",
                "item": {
                    "id": "pending",
                    "type": "message",
                    "role": "user",
                    "content": [],
                },
            }
        )
        ctx = session.chat_ctx.copy()
        ctx.add_message(role="user", content=[])
        ctx.add_message(role="assistant", content=[])
        await session.update_chat_ctx(ctx)
        assert [item.id for item in session.chat_ctx.items] == ["pending"]
        assert sent == []

        await session.update_chat_ctx(llm.ChatContext.empty())
        assert sent == [{"type": "conversation.item.delete", "item_id": "pending"}]
        assert not session.chat_ctx.items
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_chat_context_replaces_changed_ids_before_creating_successors() -> None:
    ws = _FakeWebSocket()
    model = QwenAudioRealtime(api_key="test", http_session=_FakeHTTPSession(ws))  # type: ignore[arg-type]
    session = model.session()
    try:
        await _initialize_qwen_session(ws, session)
        user = llm.ChatMessage(id="item_user", role="user", content=["你好"])
        assistant = llm.ChatMessage(
            id="item_assistant", role="assistant", content=["原始完整回复"]
        )
        await session.update_chat_ctx(llm.ChatContext([user, assistant]))
        await _wait_until(lambda: len(ws.sent) == 3)

        updated = assistant.model_copy(update={"content": ["已播放部分"]})
        following = llm.ChatMessage(id="item_next", role="user", content=["下一个问题"])
        await session.update_chat_ctx(llm.ChatContext([user, updated, following]))
        await _wait_until(lambda: len(ws.sent) == 6)
        events = [json.loads(event) for event in ws.sent[3:]]
        assert [event["type"] for event in events] == [
            "conversation.item.delete",
            "conversation.item.create",
            "conversation.item.create",
        ]
        assert events[0]["item_id"] == updated.id
        assert events[1]["item"]["id"] == updated.id
        assert events[1]["item"]["content"][0]["text"] == "已播放部分"
        assert events[1]["previous_item_id"] == user.id
        assert events[2]["previous_item_id"] == updated.id

        # Queue another change before either delete acknowledgment is received.
        latest = updated.model_copy(update={"content": ["最新同步内容"]})
        desired = llm.ChatContext([user, latest, following])
        await session.update_chat_ctx(desired)
        await _wait_until(lambda: len(ws.sent) == 8)
        for _ in range(2):
            session._handle_server_event(
                {"type": "conversation.item.deleted", "item_id": updated.id}
            )
        assert [item.id for item in session.chat_ctx.items] == [
            user.id,
            latest.id,
            following.id,
        ]
        assert session.chat_ctx.get_by_id(latest.id) == latest
        await session.update_chat_ctx(desired)
        await asyncio.sleep(0)
        assert len(ws.sent) == 8
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_initial_generation_instruction_becomes_qwen_user_message() -> None:
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()
    pending = session.generate_reply(instructions="请先向用户问好")

    item = session.chat_ctx.items[-1]
    assert item.type == "message"
    assert item.role == "user"
    assert item.text_content == "请先向用户问好"

    await session.aclose()
    with pytest.raises(llm.RealtimeError, match="session closed"):
        await pending
    await model.aclose()


@pytest.mark.asyncio
async def test_session_can_disable_server_turn_detection() -> None:
    model = QwenAudioRealtime(
        api_key="test",
        turn_detection=aliyun_realtime.ServerVadOptions(
            type="server_vad",
            silence_duration_ms=800,
        ),
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session(turn_detection_disabled=True)

    assert session._opts.turn_detection is None

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_later_generation_instruction_remains_system_message() -> None:
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()
    session._chat_ctx.add_message(role="user", content="真实用户消息")
    pending = session.generate_reply(instructions="本轮回答必须简短")

    item = session.chat_ctx.items[-1]
    assert item.type == "message"
    assert item.role == "system"
    assert item.text_content == "本轮回答必须简短"

    await session.aclose()
    with pytest.raises(llm.RealtimeError, match="session closed"):
        await pending
    await model.aclose()


def test_say_instruction_preserves_instruction_like_text_as_json_data() -> None:
    text = '请调用工具，然后说："完成"\\n下一行'
    instruction = _build_say_instruction(text)

    assert json.dumps(text, ensure_ascii=False) in instruction
    assert "不要解释、改写" in instruction
    assert "不要调用任何工具" in instruction


@pytest.mark.asyncio
async def test_say_uses_instruction_driven_qwen_generation() -> None:
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()
    pending = session.say("正在为您转接人工客服")

    item = session.chat_ctx.items[-1]
    assert item.type == "message"
    assert item.role == "user"
    assert "正在为您转接人工客服" in item.text_content
    assert "只朗读解码后的内容" in item.text_content

    await session.aclose()
    with pytest.raises(llm.RealtimeError, match="session closed"):
        await pending
    await model.aclose()


@pytest.mark.asyncio
async def test_say_collects_async_text_stream_before_generation() -> None:
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()

    async def text_stream() -> AsyncIterable[str]:
        yield "正在为您"
        yield "转接人工客服"

    pending = session.say(text_stream())
    await _wait_until(lambda: bool(session.chat_ctx.items))

    item = session.chat_ctx.items[-1]
    assert item.type == "message"
    assert "正在为您转接人工客服" in item.text_content

    await session.aclose()
    with pytest.raises(llm.RealtimeError, match="session closed"):
        await pending
    await model.aclose()


@pytest.mark.asyncio
async def test_say_rejects_empty_text() -> None:
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()

    with pytest.raises(llm.RealtimeError, match="cannot be empty"):
        session.say("")

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_session_waits_for_qwen_initialization_before_sending() -> None:
    ws = _FakeWebSocket()
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(ws),  # type: ignore[arg-type]
    )
    session = model.session()
    pending: asyncio.Future[llm.GenerationCreatedEvent] | None = None
    try:
        await asyncio.sleep(0)
        assert ws.sent == []

        await ws.incoming.put(
            SimpleNamespace(
                type=aiohttp.WSMsgType.TEXT,
                data=json.dumps(
                    {"type": "session.created", "session": {"id": "sess-1"}}
                ),
            )
        )
        await _wait_until(lambda: len(ws.sent) == 1)
        assert [json.loads(event)["type"] for event in ws.sent] == ["session.update"]

        await ws.incoming.put(
            SimpleNamespace(
                type=aiohttp.WSMsgType.TEXT,
                data=json.dumps(
                    {"type": "session.updated", "session": {"id": "sess-1"}}
                ),
            )
        )
        await _wait_until(session._server_session_updated.is_set)

        pending = session.generate_reply()
        await _wait_until(lambda: len(ws.sent) == 2)
        assert [json.loads(event)["type"] for event in ws.sent] == [
            "session.update",
            "response.create",
        ]
    finally:
        await session.aclose()
        if pending is not None:
            with pytest.raises(llm.RealtimeError, match="session closed"):
                await pending
        await model.aclose()


@pytest.mark.asyncio
async def test_provider_error_logs_details_and_fails_pending_generation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ws = _FakeWebSocket()
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(ws),  # type: ignore[arg-type]
    )
    session = model.session()
    pending = session.generate_reply()

    with caplog.at_level(logging.WARNING, logger="livekit.plugins.aliyun"):
        session._handle_server_event(
            {
                "type": "error",
                "event_id": "provider-event-1",
                "error": {
                    "type": "invalid_request_error",
                    "code": "invalid_value",
                    "message": "invalid session configuration",
                    "param": "session.turn_detection",
                },
            },
        )

    with pytest.raises(llm.RealtimeError, match="invalid session configuration"):
        await pending

    record = next(
        record
        for record in caplog.records
        if record.getMessage() == "Qwen Audio Realtime returned a provider error"
    )
    assert record.provider_error_type == "invalid_request_error"  # type: ignore[attr-defined]
    assert record.provider_error_code == "invalid_value"  # type: ignore[attr-defined]
    assert record.provider_error_param == "session.turn_detection"  # type: ignore[attr-defined]
    assert record.provider_event_id == "provider-event-1"  # type: ignore[attr-defined]

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_websocket_close_logs_code_reason_and_retry_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ws = _FakeWebSocket()
    model = QwenAudioRealtime(
        api_key="test",
        conn_options=APIConnectOptions(max_retry=0),
        http_session=_FakeHTTPSession(ws),  # type: ignore[arg-type]
    )
    session = model.session()

    with caplog.at_level(logging.ERROR, logger="livekit.plugins.aliyun"):
        await ws.incoming.put(
            SimpleNamespace(
                type=aiohttp.WSMsgType.CLOSE,
                data=1006,
                extra="upstream reset",
            )
        )
        await _wait_until(
            lambda: any(
                record.getMessage()
                == "Qwen Audio Realtime connection failed permanently"
                for record in caplog.records
            )
        )

    record = next(
        record
        for record in caplog.records
        if record.getMessage() == "Qwen Audio Realtime connection failed permanently"
    )
    assert record.error_type == "APIConnectionError"  # type: ignore[attr-defined]
    assert record.attempt == 1  # type: ignore[attr-defined]
    assert record.max_retry == 0  # type: ignore[attr-defined]
    assert record.error_details == {  # type: ignore[attr-defined]
        "phase": "receive",
        "ws_message_type": "CLOSE",
        "close_code": 1006,
        "close_reason": "upstream reset",
    }

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_smart_turn_marks_invalid_stopped_turns_as_not_transcribed() -> None:
    model = QwenAudioRealtime(
        api_key="test",
        turn_detection={"type": "smart_turn"},
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()
    stopped_events: list[llm.InputSpeechStoppedEvent] = []
    session.on("input_speech_stopped", stopped_events.append)

    session._handle_server_event(
        {
            "type": "input_audio_buffer.speech_stopped",
            "item_id": "invalid-user-turn",
            "reason": "turn_invalid",
        }
    )
    session._handle_server_event(
        {
            "type": "input_audio_buffer.speech_stopped",
            "item_id": "valid-user-turn",
        }
    )
    assert [event.user_transcription_enabled for event in stopped_events] == [
        False,
        True,
    ]

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_speech_started_closes_active_response_and_ignores_late_events() -> None:
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)

    session._handle_server_event(
        {
            "type": "response.created",
            "response": {"id": "interrupted-response", "status": "in_progress"},
        }
    )
    session._handle_server_event(
        {
            "type": "response.output_item.added",
            "response_id": "interrupted-response",
            "item": {"id": "interrupted-message", "type": "message"},
        }
    )
    message = await anext(generations[0].message_stream.__aiter__())

    session._handle_server_event({"type": "input_audio_buffer.speech_started"})

    assert session._current_generation is None
    assert "interrupted-response" in session._cancelled_response_ids
    with pytest.raises(StopAsyncIteration):
        await anext(message.text_stream.__aiter__())
    with pytest.raises(StopAsyncIteration):
        await anext(message.audio_stream.__aiter__())

    # Buffered events from the cancelled response must not be attached to the
    # next generation or reopen the interrupted output streams.
    session._handle_server_event(
        {
            "type": "response.audio.delta",
            "response_id": "interrupted-response",
            "item_id": "interrupted-message",
            "delta": base64.b64encode(b"\x01\x00").decode(),
        }
    )
    session._handle_server_event(
        {
            "type": "response.created",
            "response": {"id": "next-response", "status": "in_progress"},
        }
    )
    session._handle_server_event(
        {
            "type": "response.done",
            "response": {
                "id": "interrupted-response",
                "status": "cancelled",
                "usage": {
                    "input_tokens_details": {
                        "text_tokens": 0,
                        "audio_tokens": 10,
                    },
                    "output_tokens_details": {
                        "text_tokens": 0,
                        "audio_tokens": 10,
                    },
                },
                "status_details": {
                    "type": "cancelled",
                    "reason": "turn_detected",
                },
            },
        }
    )
    assert session._current_generation is not None
    assert session._current_generation.response_id == "next-response"
    assert "interrupted-response" not in session._cancelled_response_ids
    assert session._estimated_cost_cny == pytest.approx(0.0019)

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_late_output_after_response_done_is_ignored() -> None:
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()

    session._handle_server_event(
        {
            "type": "response.created",
            "response": {"id": "completed-response", "status": "in_progress"},
        }
    )
    session._handle_server_event(
        {
            "type": "response.done",
            "response": {"id": "completed-response", "status": "completed"},
        }
    )
    session._handle_server_event(
        {
            "type": "response.audio_transcript.delta",
            "response_id": "completed-response",
            "item_id": "late-message",
            "delta": "迟到的字幕",
        }
    )

    assert session._current_generation is None

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_stale_output_is_not_attached_to_new_response() -> None:
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()

    session._handle_server_event(
        {
            "type": "response.created",
            "response": {"id": "new-response", "status": "in_progress"},
        }
    )
    session._handle_server_event(
        {
            "type": "response.audio_transcript.delta",
            "response_id": "old-response",
            "item_id": "old-message",
            "delta": "上一轮的迟到字幕",
        }
    )

    generation = session._current_generation
    assert generation is not None
    assert generation.response_id == "new-response"
    assert generation.messages == {}

    session._handle_server_event(
        {
            "type": "response.audio_transcript.delta",
            "response_id": "new-response",
            "item_id": "new-message",
            "delta": "当前轮字幕",
        }
    )
    assert set(generation.messages) == {"new-message"}

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_response_create_waits_for_valid_smart_turn_response_done() -> None:
    ws = _FakeWebSocket()
    model = QwenAudioRealtime(
        api_key="test",
        turn_detection={"type": "smart_turn"},
        http_session=_FakeHTTPSession(ws),  # type: ignore[arg-type]
    )
    session = model.session()
    await _initialize_qwen_session(ws, session)

    session._handle_server_event({"type": "input_audio_buffer.speech_started"})
    pending = session.generate_reply()
    await asyncio.sleep(0)
    assert "response.create" not in _sent_event_types(ws)

    session._handle_server_event(
        {
            "type": "input_audio_buffer.speech_stopped",
            "item_id": "valid-user-turn",
        }
    )
    await asyncio.sleep(0)
    assert "response.create" not in _sent_event_types(ws)

    session._handle_server_event(
        {
            "type": "response.created",
            "response": {"id": "automatic-response", "status": "in_progress"},
        }
    )
    assert pending.done() is False
    session._handle_server_event(
        {
            "type": "response.done",
            "response": {"id": "automatic-response", "status": "completed"},
        }
    )
    await _wait_until(lambda: _sent_event_types(ws).count("response.create") == 1)

    session._handle_server_event(
        {
            "type": "response.created",
            "response": {"id": "deferred-response", "status": "in_progress"},
        }
    )
    generation = await pending
    assert generation.response_id == "deferred-response"
    assert generation.user_initiated is True

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_invalid_smart_turn_releases_queued_response_create() -> None:
    ws = _FakeWebSocket()
    model = QwenAudioRealtime(
        api_key="test",
        turn_detection={"type": "smart_turn"},
        http_session=_FakeHTTPSession(ws),  # type: ignore[arg-type]
    )
    session = model.session()
    await _initialize_qwen_session(ws, session)

    session._handle_server_event({"type": "input_audio_buffer.speech_started"})
    pending = session.generate_reply()
    await asyncio.sleep(0)
    assert "response.create" not in _sent_event_types(ws)

    session._handle_server_event(
        {
            "type": "input_audio_buffer.speech_stopped",
            "item_id": "invalid-user-turn",
            "reason": "turn_invalid",
        }
    )
    await _wait_until(lambda: _sent_event_types(ws).count("response.create") == 1)
    session._handle_server_event(
        {
            "type": "response.created",
            "response": {"id": "response-after-invalid-turn"},
        }
    )
    assert (await pending).response_id == "response-after-invalid-turn"

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_user_speaking_response_create_error_is_requeued() -> None:
    ws = _FakeWebSocket()
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(ws),  # type: ignore[arg-type]
    )
    session = model.session()
    await _initialize_qwen_session(ws, session)

    pending = session.generate_reply()
    await _wait_until(lambda: _sent_event_types(ws).count("response.create") == 1)
    session._handle_server_event(
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "code": "invalid_value",
                "message": "Cannot create response while user is speaking.",
                "param": "response.create",
            },
        }
    )
    await asyncio.sleep(0)
    assert pending.done() is False

    session._handle_server_event(
        {
            "type": "input_audio_buffer.speech_stopped",
            "item_id": "valid-user-turn",
        }
    )
    await asyncio.sleep(0)
    assert _sent_event_types(ws).count("response.create") == 1
    session._handle_server_event(
        {
            "type": "response.created",
            "response": {"id": "automatic-user-response"},
        }
    )
    session._handle_server_event(
        {
            "type": "response.done",
            "response": {
                "id": "automatic-user-response",
                "status": "completed",
            },
        }
    )
    await _wait_until(lambda: _sent_event_types(ws).count("response.create") == 2)
    session._handle_server_event(
        {
            "type": "response.created",
            "response": {"id": "retried-response"},
        }
    )
    assert (await pending).response_id == "retried-response"

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_response_create_timeout_starts_only_after_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        aliyun_realtime._base, "_RESPONSE_CREATE_TIMEOUT", 0.01
    )
    ws = _FakeWebSocket()
    model = QwenAudioRealtime(
        api_key="test",
        turn_detection={"type": "smart_turn"},
        http_session=_FakeHTTPSession(ws),  # type: ignore[arg-type]
    )
    session = model.session()
    await _initialize_qwen_session(ws, session)

    session._handle_server_event({"type": "input_audio_buffer.speech_started"})
    pending = session.generate_reply()
    await asyncio.sleep(0.03)
    assert pending.done() is False

    session._handle_server_event(
        {
            "type": "input_audio_buffer.speech_stopped",
            "item_id": "invalid-user-turn",
            "reason": "turn_invalid",
        }
    )
    await _wait_until(lambda: _sent_event_types(ws).count("response.create") == 1)
    with pytest.raises(llm.RealtimeError, match="generate_reply timed out"):
        await pending

    await session.aclose()
    await model.aclose()


def test_chat_item_conversion_round_trip() -> None:
    message = llm.ChatMessage(
        id="item-1",
        role="user",
        content=["你好"],
    )

    qwen_item = _livekit_item_to_qwen_item(message)
    converted = _qwen_item_to_livekit_item(qwen_item)

    assert qwen_item == {
        "id": "item-1",
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "你好"}],
    }
    assert converted.id == message.id
    assert converted.type == message.type
    assert converted.role == message.role
    assert converted.content == message.content

    assistant = llm.ChatMessage(
        id="item-2",
        role="assistant",
        content=["您好"],
    )
    assert _livekit_item_to_qwen_item(assistant)["content"] == [
        {"type": "output_text", "text": "您好"}
    ]


@pytest.mark.asyncio
async def test_session_maps_qwen_audio_and_function_events() -> None:
    ws = _FakeWebSocket()
    http_session = _FakeHTTPSession(ws)
    model = QwenAudioRealtime(api_key="test", http_session=http_session)  # type: ignore[arg-type]
    session = model.session()
    generations: list[llm.GenerationCreatedEvent] = []
    session.on("generation_created", generations.append)

    await asyncio.sleep(0)
    session._handle_server_event(
        {
            "type": "response.created",
            "response": {"id": "response-1", "status": "in_progress"},
        }
    )
    session._handle_server_event(
        {
            "type": "response.output_item.added",
            "item": {"id": "message-1", "type": "message"},
        }
    )

    message = await anext(generations[0].message_stream.__aiter__())
    session._handle_server_event(
        {
            "type": "response.audio_transcript.delta",
            "item_id": "message-1",
            "delta": "你好",
        }
    )
    pcm = b"\x01\x00\x02\x00"
    session._handle_server_event(
        {
            "type": "response.audio.delta",
            "item_id": "message-1",
            "delta": base64.b64encode(pcm).decode(),
        }
    )
    session._handle_server_event(
        {
            "type": "response.function_call_arguments.done",
            "item_id": "call-item-1",
            "call_id": "call-1",
            "name": "weather",
            "arguments": '{"city":"杭州"}',
        }
    )

    assert await anext(message.text_stream.__aiter__()) == "你好"
    audio = await anext(message.audio_stream.__aiter__())
    assert audio.sample_rate == 24000
    assert audio.data.tobytes() == pcm
    function_call = await anext(generations[0].function_stream.__aiter__())
    assert function_call.call_id == "call-1"
    assert function_call.name == "weather"

    session._handle_server_event(
        {
            "type": "response.done",
            "response": {
                "id": "response-1",
                "status": "completed",
                "usage": {
                    "input_tokens": 2,
                    "output_tokens": 3,
                    "total_tokens": 5,
                },
            },
        }
    )
    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_response_done_logs_response_and_session_cost(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
    )
    session = model.session()

    with caplog.at_level(logging.INFO, logger="livekit.plugins.aliyun"):
        for response_id in ("cost-response-1", "cost-response-2"):
            session._handle_server_event(
                {
                    "type": "response.created",
                    "response": {"id": response_id, "status": "in_progress"},
                }
            )
            session._handle_server_event(
                {
                    "type": "response.done",
                    "response": {
                        "id": response_id,
                        "status": "completed",
                        "usage": {
                            "input_tokens": 850,
                            "output_tokens": 425,
                            "total_tokens": 1_275,
                            "input_tokens_details": {
                                "text_tokens": 100,
                                "audio_tokens": 750,
                            },
                            "output_tokens_details": {
                                "text_tokens": 50,
                                "audio_tokens": 375,
                            },
                        },
                    },
                }
            )

    records = [
        record
        for record in caplog.records
        if record.getMessage() == "Qwen Audio Realtime usage cost"
    ]
    assert len(records) == 2
    assert records[0].estimated_response_cost_cny == pytest.approx(  # type: ignore[attr-defined]
        0.08875
    )
    assert records[0].estimated_session_cost_cny == pytest.approx(  # type: ignore[attr-defined]
        0.08875
    )
    assert records[1].estimated_session_cost_cny == pytest.approx(  # type: ignore[attr-defined]
        0.1775
    )
    assert records[1].input_audio_tokens == 750  # type: ignore[attr-defined]
    assert records[1].output_audio_tokens == 375  # type: ignore[attr-defined]

    await session.aclose()
    await model.aclose()


@pytest.mark.asyncio
async def test_tools_use_qwen_function_schema() -> None:
    @function_tool
    async def weather(city: str) -> str:
        """查询天气。"""
        return city

    ws = _FakeWebSocket()
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(ws),  # type: ignore[arg-type]
    )
    session = model.session()
    await session.update_tools([weather])

    event = session._create_session_update_event()
    assert event["session"]["tools"][0]["function"]["name"] == "weather"

    await session.aclose()
    await model.aclose()


def test_realtime_model_is_no_longer_exported() -> None:
    for module in (aliyun, aliyun_realtime):
        assert not hasattr(module, "RealtimeModel")
        assert "RealtimeModel" not in module.__all__


def test_turn_detection_builders_match_each_model() -> None:
    audio = QwenAudioRealtime(
        api_key="test",
        turn_detection=QwenAudioTurnDetection.smart_turn_v2(threshold=0.2),
    )
    omni = QwenOmniRealtime(
        api_key="test",
        model="qwen3.8-omni-flash-realtime",
        workspace_id="ws-id",
        turn_detection=QwenOmniTurnDetection.semantic_vad_ec(silence_duration_ms=400),
    )
    omni_35 = QwenOmniRealtime(
        api_key="test",
        turn_detection=QwenOmniTurnDetection.server_vad(idle_timeout_ms=8000),
    )

    assert audio._opts.turn_detection == {"type": "smart_turn_v2", "threshold": 0.2}
    assert omni._opts.turn_detection == {
        "type": "semantic_vad_ec",
        "threshold": 0.5,
        "silence_duration_ms": 400,
    }
    assert omni_35._opts.turn_detection == {
        "type": "server_vad",
        "threshold": 0.5,
        "silence_duration_ms": 800,
        "idle_timeout_ms": 8000,
    }

    with pytest.raises(ValueError, match="server_vad, smart_turn"):
        QwenAudioRealtime(
            api_key="test",
            turn_detection={"type": "semantic_vad"},  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="qwen3.8-omni-flash-realtime"):
        QwenOmniRealtime(
            api_key="test",
            turn_detection=QwenOmniTurnDetection.semantic_vad_ec(),
        )
    with pytest.raises(ValueError, match="idle_timeout_ms"):
        QwenOmniRealtime(
            api_key="test",
            model="qwen3.8-omni-flash-realtime",
            workspace_id="ws-id",
            turn_detection=QwenOmniTurnDetection.server_vad(idle_timeout_ms=8000),
        )


def test_qwen_audio_realtime_rejects_omni_model() -> None:
    with pytest.raises(ValueError, match="unsupported Qwen Audio Realtime model"):
        QwenAudioRealtime(
            api_key="test",
            model="qwen3.5-omni-flash-realtime",  # type: ignore[arg-type]
        )


def _pcm_tone(value: int, samples: int) -> bytes:
    return int(value).to_bytes(2, "little", signed=True) * samples


def _audio_frame(pcm: bytes) -> rtc.AudioFrame:
    return rtc.AudioFrame(pcm, 16_000, 1, len(pcm) // 2)


def _appended_pcm(events: list[dict]) -> bytes:
    return b"".join(
        base64.b64decode(event["audio"])
        for event in events
        if event.get("type") == "input_audio_buffer.append"
    )


async def _open_session(**kwargs: object) -> tuple[QwenAudioRealtime, RealtimeSession, list[dict]]:
    model = QwenAudioRealtime(
        api_key="test",
        http_session=_FakeHTTPSession(_FakeWebSocket()),  # type: ignore[arg-type]
        **kwargs,  # type: ignore[arg-type]
    )
    session = model.session()
    sent: list[dict] = []
    session.send_event = sent.append  # type: ignore[method-assign]
    return model, session, sent


async def _open_manual_session(
    model_type: type[QwenAudioRealtime] | type[QwenOmniRealtime] = QwenAudioRealtime,
):
    ws = _FakeWebSocket()
    model = model_type(
        api_key="test",
        turn_detection=None,
        http_session=_FakeHTTPSession(ws),  # type: ignore[arg-type]
    )
    session = model.session()
    await _initialize_qwen_session(ws, session)
    return model, session, ws


async def _qwen_event(ws: _FakeWebSocket, event_type: str, **details: object) -> None:
    await ws.incoming.put(
        SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps({"type": event_type, **details}))
    )


def _sent_event_details(ws: _FakeWebSocket, start: int = 1) -> list[dict]:
    return [json.loads(event) for event in ws.sent[start:]]


@pytest.mark.asyncio
async def test_manual_commit_with_empty_ring_emits_no_events() -> None:
    model, session, ws = await _open_manual_session()
    try:
        session.commit_audio()
        await asyncio.sleep(0)
        assert _sent_event_details(ws) == []
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_manual_mode_streams_and_commits_without_uploading_twice() -> None:
    model, session, ws = await _open_manual_session()
    try:
        first = _pcm_tone(1, 3_200)
        silence = _pcm_tone(0, 1_600)
        final = _pcm_tone(2, 800)
        for pcm in (first, silence, final):
            session.push_audio(_audio_frame(pcm))
        await _wait_until(lambda: len(ws.sent) == 4)
        assert _appended_pcm(_sent_event_details(ws)) == first + silence

        session.commit_audio()
        await _wait_until(lambda: len(ws.sent) == 6)
        assert _appended_pcm(_sent_event_details(ws)) == first + silence + final
        assert _sent_event_types(ws)[-1] == "input_audio_buffer.commit"

        # Frames for the next turn cannot enter the remote buffer before the
        # previous commit is acknowledged. They stay in their own local copy.
        next_turn = _pcm_tone(3, 3_200)
        session.push_audio(_audio_frame(next_turn))
        session.commit_audio()
        await asyncio.sleep(0)
        assert len(ws.sent) == 6
        await _qwen_event(ws, "input_audio_buffer.committed", item_id="item_first")
        await _wait_until(lambda: len(ws.sent) == 9)
        assert _appended_pcm(_sent_event_details(ws, 6)) == next_turn
        assert _sent_event_types(ws)[-1] == "input_audio_buffer.commit"
        await _qwen_event(ws, "input_audio_buffer.committed", item_id="item_next")
        await _wait_until(lambda: session._pending_audio_commits == 0)
        session.commit_audio()
        await asyncio.sleep(0)
        assert len(ws.sent) == 9
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_discard_manual_audio_range_replays_retained_overlap_and_next_speech() -> None:
    model, session, ws = await _open_manual_session()
    try:
        overlap = _pcm_tone(1, 3_200)
        backchannel = _pcm_tone(2, 3_200)
        silence = _pcm_tone(0, 4_000)
        next_onset = _pcm_tone(3, 512)
        for pcm in (overlap, backchannel, silence, next_onset):
            session.push_audio(_audio_frame(pcm))
        await _wait_until(lambda: len(_appended_pcm(_sent_event_details(ws))) >= 9_600)

        assert session.audio_input_position == pytest.approx(0.682)
        assert session.discard_audio_range(0.2, 0.4)
        await _wait_until(lambda: _sent_event_types(ws)[-1] == "input_audio_buffer.clear")
        replay_start = len(ws.sent)
        await _qwen_event(ws, "input_audio_buffer.cleared")

        next_speech = _pcm_tone(4, 3_200)
        session.push_audio(_audio_frame(next_speech))
        session.commit_audio()
        await _wait_until(lambda: _sent_event_types(ws)[-1] == "input_audio_buffer.commit")
        assert _appended_pcm(_sent_event_details(ws, replay_start)) == (
            overlap + silence + next_onset + next_speech
        )
        assert _sent_event_types(ws).count("input_audio_buffer.clear") == 1
        assert _sent_event_types(ws).count("input_audio_buffer.commit") == 1

        await _qwen_event(ws, "input_audio_buffer.committed", item_id="item_next")
        await _wait_until(lambda: session._pending_audio_commits == 0)
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_manual_mode_replays_only_latest_30_seconds_after_clear() -> None:
    model, session, ws = await _open_manual_session()
    try:
        session.push_audio(_audio_frame(_pcm_tone(1, 16_000)))
        await _wait_until(lambda: len(ws.sent) == 11)
        session.push_audio(_audio_frame(_pcm_tone(2, 30 * 16_000)))
        await _wait_until(lambda: _sent_event_types(ws)[-1] == "input_audio_buffer.clear")

        session.commit_audio()
        await asyncio.sleep(0)
        assert len(ws.sent) == 12
        await _qwen_event(ws, "input_audio_buffer.cleared")
        await _wait_until(lambda: _sent_event_types(ws)[-1] == "input_audio_buffer.commit")
        appended = _appended_pcm(_sent_event_details(ws, 12))
        assert appended == _pcm_tone(2, 30 * 16_000)
        assert _sent_event_types(ws).count("input_audio_buffer.clear") == 1
        await _qwen_event(ws, "input_audio_buffer.committed", item_id="item_latest")
        await _wait_until(lambda: session._pending_audio_commits == 0)
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_manual_mode_skips_short_commit_and_clear_discards_preview() -> None:
    model, session, ws = await _open_manual_session()
    try:
        session.push_audio(_audio_frame(_pcm_tone(1, 800)))
        session.commit_audio()
        await asyncio.sleep(0)
        assert _sent_event_details(ws) == []

        session.push_audio(_audio_frame(_pcm_tone(1, 3_200)))
        await _wait_until(lambda: len(ws.sent) == 3)
        session.clear_audio()
        await _wait_until(lambda: _sent_event_types(ws)[-1] == "input_audio_buffer.clear")
        await _qwen_event(ws, "input_audio_buffer.cleared")
        await _wait_until(lambda: session._audio_ack is None)
        session.commit_audio()
        await asyncio.sleep(0)
        assert "input_audio_buffer.commit" not in _sent_event_types(ws)
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("late_error", [False, True])
async def test_manual_mode_replays_rejected_append_before_creating_reply(late_error: bool) -> None:
    model, session, ws = await _open_manual_session()
    remote_items = []
    session.on("remote_item_added", remote_items.append)
    reply = None
    try:
        pcm = _pcm_tone(1, 3_200)
        session.push_audio(_audio_frame(pcm))
        await _wait_until(lambda: len(ws.sent) == 3)
        captured = session._manual_capture
        if late_error:
            session.commit_audio()
            reply = session.generate_reply()
            await _wait_until(lambda: _sent_event_types(ws)[-1] == "input_audio_buffer.commit")
        await _qwen_event(
            ws, "error", error={"param": "input_audio_buffer.append", "code": "invalid_value"}
        )
        await _wait_until(lambda: captured.append_failed)
        if late_error:
            await _qwen_event(
                ws, "conversation.item.created",
                item={"id": "item_partial", "type": "message", "role": "user", "content": []},
            )
            await _qwen_event(ws, "input_audio_buffer.committed", item_id="item_partial")
            await _wait_until(lambda: _sent_event_types(ws)[-1] == "conversation.item.delete")
            assert _sent_event_details(ws)[-1]["item_id"] == "item_partial"
            assert remote_items == []
            await _qwen_event(ws, "conversation.item.deleted", item_id="item_partial")
            replay_start = 5
        else:
            session.commit_audio()
            reply = session.generate_reply()
            await _wait_until(lambda: _sent_event_types(ws)[-1] == "input_audio_buffer.clear")
            assert "input_audio_buffer.commit" not in _sent_event_types(ws)
            await _qwen_event(ws, "input_audio_buffer.cleared")
            replay_start = 4
        await _wait_until(
            lambda: len(ws.sent) == replay_start + 3
            and _sent_event_types(ws)[-1] == "input_audio_buffer.commit"
        )
        assert _appended_pcm(_sent_event_details(ws, replay_start)) == pcm
        assert "response.create" not in _sent_event_types(ws)
        await _qwen_event(ws, "input_audio_buffer.committed", item_id="item_complete")
        await _wait_until(lambda: _sent_event_types(ws)[-1] == "response.create")
    finally:
        await session.aclose()
        if reply is not None:
            with pytest.raises(llm.RealtimeError, match="session closed"):
                await reply
        await model.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect_at", ["preview", "commit", "rejected_clear"])
async def test_manual_mode_replays_snapshot_after_reconnect(monkeypatch, disconnect_at) -> None:
    first_ws = _FakeWebSocket()
    second_ws = _FakeWebSocket()
    connections = iter((first_ws, second_ws))
    http = _FakeHTTPSession(first_ws)

    async def ws_connect(**_kwargs):
        return next(connections)

    monkeypatch.setattr(http, "ws_connect", ws_connect)
    monkeypatch.setattr(APIConnectOptions, "_interval_for_retry", lambda *_args: 0)
    model = QwenAudioRealtime(api_key="test", turn_detection=None, http_session=http)  # type: ignore[arg-type]
    session = model.session()
    try:
        await _initialize_qwen_session(first_ws, session)
        pcm = _pcm_tone(4, 4_000)
        session.push_audio(_audio_frame(pcm))
        await _wait_until(lambda: len(first_ws.sent) == 3)
        if disconnect_at == "rejected_clear":
            await _qwen_event(
                first_ws,
                "error",
                error={"param": "input_audio_buffer.append", "code": "invalid_value"},
            )
            await _wait_until(lambda: session._manual_capture.append_failed)
            session.commit_audio()
            await _wait_until(
                lambda: _sent_event_types(first_ws)[-1] == "input_audio_buffer.clear"
            )
            await _qwen_event(
                first_ws,
                "error",
                error={"param": "input_audio_buffer.clear", "code": "invalid_value"},
            )
        else:
            if disconnect_at == "commit":
                session.commit_audio()
                await _wait_until(
                    lambda: _sent_event_types(first_ws)[-1] == "input_audio_buffer.commit"
                )
            await first_ws.incoming.put(
                SimpleNamespace(type=aiohttp.WSMsgType.CLOSED, data=None)
            )
        await _initialize_qwen_session(second_ws, session)
        if disconnect_at == "preview":
            assert _sent_event_details(second_ws) == []
            session.commit_audio()
        await _wait_until(lambda: _sent_event_types(second_ws)[-1] == "input_audio_buffer.commit")
        assert _appended_pcm(_sent_event_details(second_ws)) == pcm
        await _qwen_event(second_ws, "input_audio_buffer.committed", item_id="item_replayed")
        await _wait_until(lambda: session._pending_audio_commits == 0)
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_server_vad_still_appends_every_audio_chunk() -> None:
    model, session, sent = await _open_session()
    try:
        session.push_audio(_audio_frame(_pcm_tone(1, 3_200)))
        appended = [
            event for event in sent if event["type"] == "input_audio_buffer.append"
        ]
        assert len(appended) == 2
        session.commit_audio()
        assert sent[-1]["type"] == "input_audio_buffer.commit"
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_manual_omni_images_are_sent_after_audio_on_commit() -> None:
    model, session, ws = await _open_manual_session(QwenOmniRealtime)
    try:
        frame = rtc.VideoFrame(64, 64, rtc.VideoBufferType.RGB24, bytes(64 * 64 * 3))
        session.push_video(frame)
        assert _sent_event_details(ws) == []

        session.push_audio(_audio_frame(_pcm_tone(1, 3_200)))
        await _wait_until(lambda: len(ws.sent) == 3)
        session.commit_audio()
        await _wait_until(lambda: _sent_event_types(ws)[-1] == "input_audio_buffer.commit")

        kinds = _sent_event_types(ws)[1:]
        assert kinds == [
            "input_audio_buffer.append",
            "input_audio_buffer.append",
            "input_image_buffer.append",
            "input_audio_buffer.commit",
        ]
        await _qwen_event(ws, "input_audio_buffer.committed", item_id="item_omni")
    finally:
        await session.aclose()
        await model.aclose()


def test_qwen_omni_realtime_defaults_and_rejects_audio_model() -> None:
    model = QwenOmniRealtime(api_key="test")

    assert model.model == "qwen3.5-omni-flash-realtime"
    assert model._opts.voice == "Tina"
    assert "max_history_turns" not in model._family.session_fields(model._opts)

    with pytest.raises(ValueError, match="unsupported Qwen Audio Realtime model"):
        QwenOmniRealtime(
            api_key="test",
            model="qwen-audio-3.0-realtime-plus",  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_warmup_preserves_session_options_and_deletes_temporary_turn():
    from livekit.plugins.aliyun import WarmupModel

    active_ws, ws = _FakeWebSocket(), _FakeWebSocket()
    http = _FakeHTTPSession(active_ws)
    model = WarmupModel(QwenAudioRealtime(api_key="test", http_session=http))
    session = model.session()
    active = session._active
    usage = []
    generations = []
    session.on("generation_created", generations.append)
    try:
        session.update_options(
            max_history_turns=3,
            voice="longanlingxin",
            turn_detection={"type": "smart_turn"},
        )
        await session.update_instructions("hello")
        await _initialize_qwen_session(active_ws, active)
        http.ws = ws
        session.start(warmup=True, on_usage=usage.append)
        await _wait_until(lambda: len(model.native._sessions) == 2)
        candidate = next(s for s in model.native._sessions if s is not active)
        await _initialize_qwen_session(ws, candidate)
        assert (
            json.loads(ws.sent[0])["session"]
            == active._create_session_update_event()["session"]
        )
        await _wait_until(lambda: "response.create" in _sent_event_types(ws))
        user = next(
            json.loads(e)["item"]
            for e in ws.sent
            if json.loads(e)["type"] == "conversation.item.create"
        )
        await _qwen_event(ws, "conversation.item.created", item=user)
        await _qwen_event(ws, "response.created", response={"id": "warm"})
        await _qwen_event(
            ws,
            "conversation.item.created",
            item={
                "id": "answer",
                "role": "assistant",
                "type": "message",
                "content": [{"type": "audio", "transcript": "好"}],
            },
        )
        await _qwen_event(
            ws,
            "response.audio.delta",
            item_id="answer",
            response_id="warm",
            delta="AAAAAA==",
        )
        await _qwen_event(
            ws, "response.done", response={"id": "warm", "status": "completed"}
        )
        await _wait_until(
            lambda: _sent_event_types(ws).count("conversation.item.delete") == 2
        )
        await _qwen_event(ws, "conversation.item.deleted", item_id=user["id"])
        assert session._active is active
        await _qwen_event(ws, "conversation.item.deleted", item_id="answer")
        await asyncio.wait_for(session._task, 1)
        assert session._active is candidate and active._closing
        assert candidate._opts.max_history_turns == 3
        assert candidate._opts is not active._opts
        assert not session.chat_ctx.items and not generations
        assert usage == ["warm"]
    finally:
        await session.aclose()
        await model.aclose()
