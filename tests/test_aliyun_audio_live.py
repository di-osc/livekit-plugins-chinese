from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace

import aiohttp
import pytest
from livekit import rtc
from livekit.agents import function_tool, llm

from livekit.plugins.aliyun.realtime.qwen_audio_live import (
    QwenAudioLive,
    QwenAudioLiveDelegation,
    QwenAudioLiveResponses,
    _COMMENTARY_GRACE_S,
)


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


def _text(data: str) -> SimpleNamespace:
    return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=data)


async def _wait_until(predicate: object, *, attempts: int = 50) -> None:
    assert callable(predicate)
    for _ in range(attempts):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition was not reached")


def _sent(ws: _FakeWebSocket) -> list[dict]:
    return [json.loads(payload) for payload in ws.sent]


async def _open_session(
    *,
    delegation: str = "client",
    responses: QwenAudioLiveResponses | None = None,
    instructions: str = "担任门店客服。",
) -> tuple[QwenAudioLive, object, _FakeWebSocket, _FakeHTTPSession]:
    ws = _FakeWebSocket()
    http = _FakeHTTPSession(ws)
    kwargs: dict = {
        "api_key": "test-key",
        "http_session": http,
        "delegation": delegation,
    }
    if responses is not None:
        kwargs["responses_options"] = responses
    model = QwenAudioLive(**kwargs)
    session = model.session()
    await session._update_session(instructions=instructions)
    await ws.incoming.put(_text(json.dumps({"type": "session.created", "event_id": "created"})))
    await _wait_until(lambda: any(event.get("type") == "session.update" for event in _sent(ws)))
    await ws.incoming.put(
        _text(
            json.dumps(
                {
                    "type": "session.updated",
                    "event_id": "updated",
                    "session": {"id": "sess_demo", "model": model.model},
                }
            )
        )
    )
    await _wait_until(lambda: session._send_ready)
    return model, session, ws, http


def test_rejects_missing_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        QwenAudioLive()


def test_rejects_unknown_voice_and_responses_shape() -> None:
    with pytest.raises(ValueError, match="voice"):
        QwenAudioLive(api_key="test", voice="marin")
    with pytest.raises(ValueError, match="backend model"):
        QwenAudioLive(api_key="test", delegation="responses")
    with pytest.raises(ValueError, match="responses_options"):
        QwenAudioLive(
            api_key="test",
            responses_options=QwenAudioLiveResponses(model="qwen4-max"),
        )


@pytest.mark.asyncio
async def test_session_update_uses_duplex_client_delegation() -> None:
    model, session, ws, http = await _open_session()
    try:
        update = next(event for event in _sent(ws) if event["type"] == "session.update")
        assert update["session"] == {
            "model": "qwen-audio-4.0-realtime-preview",
            "modalities": ["text", "audio"],
            "voice": "yunshu",
            "input_audio_format": "pcm",
            "output_audio_format": "pcm",
            "turn_detection": {"type": "duplex"},
            "delegation": {"type": "client"},
            "instructions": "担任门店客服。",
        }
        assert http.url is not None
        assert "model=qwen-audio-3.1-live" in http.url
        assert http.headers == {"Authorization": "Bearer test-key"}
        assert model.provider == "Qianwen AI"
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_audio_is_appended_after_session_updated() -> None:
    model, session, ws, _http = await _open_session()
    try:
        sent_before = len(ws.sent)
        session.push_audio(
            rtc.AudioFrame(
                data=b"\x01\x00" * 320,
                sample_rate=16000,
                num_channels=1,
                samples_per_channel=320,
            )
        )
        await _wait_until(lambda: len(ws.sent) > sent_before)
        event = _sent(ws)[-1]
        assert event["type"] == "session.input_audio.append"
        assert base64.b64decode(event["audio"]) == b"\x01\x00" * 320
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_generate_reply_sends_the_instruction_as_user_text() -> None:
    model, session, ws, _http = await _open_session()
    try:
        sent_before = len(ws.sent)
        session._generate_reply(instructions="请先用中文向用户问好。")
        await _wait_until(
            lambda: any(event.get("type") == "session.commentary.append" for event in _sent(ws))
        )
        fresh = _sent(ws)[sent_before:]
        audio = [event for event in fresh if event["type"] == "session.input_audio.append"]
        commentary = next(event for event in fresh if event["type"] == "session.commentary.append")
        assert audio
        assert audio[0]["audio"]
        assert commentary["content"] == "请先用中文向用户问好。"
        assert "delegation_id" not in commentary
        assert fresh.index(commentary) > fresh.index(audio[0])
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_output_audio_and_transcript_are_duplex_events() -> None:
    model, session, _ws, _http = await _open_session()
    transcripts: list[llm.DuplexOutputTranscriptDelta] = []
    session.on("transcript_delta", transcripts.append)
    try:
        pcm = b"\x02\x00\x03\x00"
        session._handle_event(
            {
                "type": "session.output_audio.delta",
                "event_id": "audio-1",
                "delta": base64.b64encode(pcm).decode(),
                "start_ms": 5400,
                "end_ms": 5420,
            }
        )
        session._handle_event(
            {
                "type": "session.output_transcript.delta",
                "event_id": "text-1",
                "delta": "库存",
                "start_ms": 5400,
                "end_ms": 5400,
            }
        )
        session._handle_event(
            {
                "type": "session.output_transcript.delta",
                "event_id": "text-2",
                "delta": "还有七把。",
                "start_ms": 5600,
                "end_ms": 5600,
            }
        )
        frame = await session._audio_ch.recv()
        assert frame.start_ms == 5400
        assert frame.frame.sample_rate == 24000
        assert frame.frame.data.tobytes() == pcm
        assert transcripts == []
        session._end_speech("assistant")
        assert len(transcripts) == 1
        assert transcripts[0].text == "库存还有七把。"
        assert transcripts[0].start_ms == 5400
        assert transcripts[0].end_ms == 5600
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_caller_turn_ends_when_the_model_replies() -> None:
    model, session, _ws, _http = await _open_session()
    finals: list[llm.InputTranscriptionCompleted] = []
    session.on(
        "input_audio_transcription_completed",
        lambda ev: finals.append(ev) if ev.is_final else None,
    )
    try:
        session._handle_event(
            {
                "type": "session.input_transcript.delta",
                "event_id": "in-1",
                "delta": "你好",
                "start_ms": 0,
                "end_ms": 200,
            }
        )
        session._handle_event(
            {
                "type": "session.input_transcript.delta",
                "event_id": "in-2",
                "delta": "世界",
                "start_ms": 200,
                "end_ms": 400,
            }
        )
        session._handle_event(
            {
                "type": "session.output_transcript.delta",
                "event_id": "out-1",
                "delta": "在的。",
                "start_ms": 1500,
                "end_ms": 1700,
            }
        )
        assert [event.transcript for event in finals] == ["你好世界"]
        assert finals[0].delegated is False
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_client_delegation_is_answered_with_commentary() -> None:
    model, session, _ws, _http = await _open_session()
    delegations: list[QwenAudioLiveDelegation] = []
    queued: list[dict] = []
    session.on("delegation_created", delegations.append)
    session.on("qwen_client_event_queued", queued.append)
    try:
        session._handle_event(
            {
                "type": "session.input_transcript.delta",
                "event_id": "in-1",
                "delta": "查一下雨伞库存。",
                "start_ms": 900,
                "end_ms": 3600,
            }
        )
        session._handle_event(
            {
                "type": "session.delegation.created",
                "event_id": "deleg-1",
                "offset_ms": 3600,
                "delegation_id": "task_stock",
                "summary": "查询雨伞库存。",
                "context": {"summary": "查询雨伞库存。", "messages": []},
            }
        )
        assert session.background_work_running is True
        assert delegations[0].id == "task_stock"
        assert delegations[0].mode == "client"
        assert delegations[0].source == "model"
        assert delegations[0].pending_transcript == "查一下雨伞库存。"
        assert delegations[0].summary == "查询雨伞库存。"

        session.append_commentary("黑色折叠伞还有七把。", delegation_id="task_stock")
        assert not any(event["type"] == "session.commentary.append" for event in queued)
        assert session.background_work_running is True
        session._held_since -= _COMMENTARY_GRACE_S
        session._release_commentary()
        commentary = next(event for event in queued if event["type"] == "session.commentary.append")
        assert commentary["delegation_id"] == "task_stock"
        expected = "请用语音向用户说明以下任务结果：\n黑色折叠伞还有七把。"
        assert commentary["content"] == expected
        assert session.background_work_running is False

        session._handle_event(
            {
                "type": "session.output_audio.delta",
                "event_id": "audio-hold",
                "delta": base64.b64encode(b"\xff\x0f" * 480).decode(),
                "start_ms": 4000,
            }
        )
        session.append_commentary("明天北京晴。", delegation_id="task_stock")
        session._held_since -= _COMMENTARY_GRACE_S
        session._release_commentary()
        assert [event["content"] for event in queued if event["type"] == "session.commentary.append"] == [
            expected
        ]

        # The same server event is not handled twice.
        session._handle_event(
            {
                "type": "session.delegation.created",
                "event_id": "deleg-1",
                "delegation_id": "task_stock",
                "summary": "查询雨伞库存。",
            }
        )
        assert len(delegations) == 1
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_silence_after_a_sentence_does_not_keep_the_result_waiting() -> None:
    model, session, _ws, _http = await _open_session()
    queued: list[dict] = []
    session.on("qwen_client_event_queued", queued.append)
    try:
        session._handle_event(
            {
                "type": "session.output_audio.delta",
                "event_id": "audio-silence",
                "delta": base64.b64encode(b"\x02\x00" * 480).decode(),
                "start_ms": 4000,
            }
        )
        session.append_commentary("明天北京晴。", delegation_id="task_weather")
        session._held_since -= _COMMENTARY_GRACE_S
        session._release_commentary()
        assert [event["content"] for event in queued if event["type"] == "session.commentary.append"] == [
            "请用语音向用户说明以下任务结果：\n明天北京晴。"
        ]
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_manual_delegate_emits_a_local_client_task() -> None:
    model, session, _ws, _http = await _open_session()
    delegations: list[QwenAudioLiveDelegation] = []
    session.on("delegation_created", delegations.append)
    try:
        session.delegate("用户是在模型说话时回答的。")
        assert delegations[0].source == "manual"
        assert delegations[0].mode == "client"
        assert delegations[0].summary == "用户是在模型说话时回答的。"
        assert session.background_work_running is True
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("delegation", ["client", "responses"])
async def test_foreground_tool_call_returns_on_the_session_channel(delegation: str) -> None:
    @function_tool
    async def lookup_stock(item: str) -> str:
        """查询指定商品的库存数量。"""
        return item

    responses = QwenAudioLiveResponses(model="qwen4-max") if delegation == "responses" else None
    model, session, _ws, _http = await _open_session(delegation=delegation, responses=responses)
    calls: list[llm.FunctionCall] = []
    queued: list[dict] = []
    session.on("function_call", calls.append)
    session.on("qwen_client_event_queued", queued.append)
    try:
        await session._update_tools([lookup_stock])
        config = session._session_update_event()["session"]
        tool = config["tools"][0]
        assert tool["type"] == "function"
        assert tool["name"] == "lookup_stock"
        assert "additionalProperties" not in json.dumps(tool)
        if delegation == "responses":
            assert "tools" not in config["delegation"]["responses"]

        session._handle_event(
            {
                "type": "session.event",
                "event_id": "tool-1",
                "event": {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "function_call",
                        "name": "lookup_stock",
                        "call_id": "call_stock",
                        "arguments": '{"item":"雨伞"}',
                        "id": "item_stock",
                        "status": "completed",
                    },
                },
            }
        )
        assert calls[0].name == "lookup_stock"
        assert calls[0].call_id == "call_stock"

        ctx = llm.ChatContext.empty()
        ctx.items.append(
            llm.FunctionCallOutput(
                name="lookup_stock",
                call_id="call_stock",
                output='{"stock":7}',
                is_error=False,
            )
        )
        await session._append_items(ctx.items)
        result = next(event for event in queued if event["type"] == "session.item.create")
        assert result["item"]["type"] == "function_call_output"
        assert result["item"]["call_id"] == "call_stock"
        assert result["item"]["output"] == '{"stock":7}'
        assert not any(event["type"] == "response.create" for event in queued)
    finally:
        await session.aclose()
        await model.aclose()


@pytest.mark.asyncio
async def test_responses_delegation_runs_backend_tools() -> None:
    @function_tool
    async def total(price: int, count: int) -> str:
        """计算总价。"""
        return str(price * count)

    backend_tools = [{"type": "function", "name": "total"}]
    model, session, ws, _http = await _open_session(
        delegation="responses",
        responses=QwenAudioLiveResponses(
            model="qwen4-max",
            instructions="根据单价和数量计算总价。",
            tools=backend_tools,
        ),
    )
    calls: list[llm.FunctionCall] = []
    queued: list[dict] = []
    session.on("function_call", calls.append)
    session.on("qwen_client_event_queued", queued.append)
    try:
        update = next(event for event in _sent(ws) if event["type"] == "session.update")
        assert update["session"]["delegation"]["type"] == "responses"
        assert update["session"]["delegation"]["responses"]["model"] == "qwen4-max"
        assert "计算总价" in update["session"]["delegation"]["responses"]["instructions"]

        await session._update_tools([total])
        refreshed = session._session_update_event()["session"]["delegation"]["responses"]
        assert refreshed["tools"] == backend_tools

        session._handle_event(
            {
                "type": "response.event",
                "event_id": "backend-1",
                "delegation_id": "task_price",
                "event": {"type": "response.created", "response": {"id": "resp_1"}},
            }
        )
        session._handle_event(
            {
                "type": "response.event",
                "event_id": "backend-2",
                "delegation_id": "task_price",
                "event": {
                    "type": "response.output_item.done",
                    "item": {
                        "type": "function_call",
                        "name": "total",
                        "call_id": "call_price",
                        "arguments": '{"price":327,"count":13}',
                        "status": "completed",
                    },
                },
            }
        )
        assert calls[0].call_id == "call_price"
        ctx = llm.ChatContext.empty()
        ctx.items.append(
            llm.FunctionCallOutput(
                name="total", call_id="call_price", output="4251", is_error=False
            )
        )
        await session._append_items(ctx.items)
        session._handle_event(
            {
                "type": "response.event",
                "event_id": "backend-3",
                "delegation_id": "task_price",
                "event": {
                    "type": "response.completed",
                    "response": {"id": "resp_1", "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}},
                },
            }
        )
        kinds = [event["type"] for event in queued]
        assert "response.item.create" in kinds
        assert "response.create" in kinds
        output = next(event for event in queued if event["type"] == "response.item.create")
        assert output["item"]["output"] == "4251"
    finally:
        await session.aclose()
        await model.aclose()
