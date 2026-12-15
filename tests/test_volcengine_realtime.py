import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
from livekit.agents import Agent, AgentSession, llm
from livekit.agents.voice.agent_activity import AgentActivity

from livekit.plugins import volcengine
from livekit.plugins.volcengine.realtime import (
    _AudioPacer,
    _RealtimeOptions,
    _completed_transcript,
    _estimate_realtime_cost_cny,
    _parse_realtime_usage,
    RealtimeSession,
)


def test_audio_pacer_recovers_jitter_and_write_stalls_without_bursts():
    pacer = _AudioPacer()
    now = 0.0
    previous = -1.0
    # Seven minutes of 100 ms input batches, each split into five 20 ms frames.
    for index in range(21_000):
        if index % 5 == 0:
            now = max(now, index * 0.02)
            for _ in range(5):
                pacer.enqueue(now, 0.02)
        now += pacer.delay(now, 0.02)
        if index % 20 == 0:
            now += 0.005
        if index == 5000:
            now += 0.25
        assert now - previous >= 0.015 - 1e-8
        if index == 8000:
            now += 0.12  # Blocked WebSocket write.
        pacer.written(now, 0.02)
        previous = now
        if (index + 1) % 3000 == 0:
            assert now == pytest.approx(index * 0.02, abs=0.005)

    now += 5
    pacer.enqueue(now, 0.02)
    pacer.enqueue(now, 0.02)
    assert pacer.delay(now, 0.02) == 0
    pacer.written(now, 0.02)
    assert pacer.delay(now, 0.02) == pytest.approx(0.02)


def test_volcengine_realtime_uses_duplex_v3_endpoint() -> None:
    model = volcengine.SeedDuplex(api_key="api-key")

    assert model._opts.ws_url == (
        "wss://openspeech.bytedance.com/api/v3/duplex/realtime/dialogue"
    )
    headers = model._opts.get_ws_headers()
    assert headers["X-Api-Key"] == "api-key"
    assert headers["X-Api-Resource-Id"] == "volc.speech.dialog"
    assert headers["X-Api-Connect-Id"]
    assert headers["X-Api-Request-Id"] == headers["X-Api-Connect-Id"]
    assert "X-Api-App-Id" not in headers
    assert model.model == "1.2.6.1"
    assert model.provider == "volcengine"


def test_volcengine_realtime_strips_api_key_whitespace() -> None:
    model = volcengine.SeedDuplex(api_key="  api-key  \n")

    assert model._opts.api_key == "api-key"
    assert model._opts.get_ws_headers()["X-Api-Key"] == "api-key"


def test_volcengine_realtime_legacy_auth_remains_supported() -> None:
    opts = _RealtimeOptions(
        app_id="app",
        access_token="token",
        api_key=None,
        bot_name="bot",
        system_role="system",
        conn_options=object(),  # type: ignore[arg-type]
    )

    headers = opts.get_ws_headers()
    assert headers["X-Api-App-Id"] == "app"
    assert headers["X-Api-Access-Key"] == "token"
    assert headers["X-Api-Resource-Id"] == "volc.speech.dialog"
    assert headers["X-Api-App-Key"] == "PlgvMymc7f3tQnJ6"
    assert headers["X-Api-Request-Id"] == headers["X-Api-Connect-Id"]


def test_volcengine_realtime_session_config_is_v3_duplex() -> None:
    model = volcengine.SeedDuplex(api_key="api-key", system_role="be concise")
    opts = model._opts

    assert opts.format == "pcm_s16le"
    extensions = opts.get_session_extensions("dialog")
    assert extensions["dialog"]["dialog_id"] == "dialog"
    assert "audit_response" not in extensions["dialog"]["extra"]
    assert extensions["tts"]["audio_config"] == {
        "channel": 1,
        "format": "pcm_s16le",
        "sample_rate": 24000,
    }


def test_volcengine_realtime_model_exports() -> None:
    assert {"SeedDuplex", "SeedRealtime", "RealtimeModel"} <= set(volcengine.__all__)
    with pytest.warns(DeprecationWarning, match="SeedDuplex"):
        model = volcengine.RealtimeModel(
            api_key="api-key", model="SC", max_session_duration=10.0
        )
    assert isinstance(model, volcengine.SeedDuplex)
    assert model.model == "1.2.6.1"
    assert model.update_options(max_session_duration=30.0) is None


def test_seed_duplex_does_not_log_search_credentials(caplog) -> None:
    with caplog.at_level(logging.INFO):
        volcengine.SeedDuplex(
            api_key="api-key",
            enable_volc_websearch=True,
            volc_websearch_api_key="search-key-that-must-stay-private",
        )
    assert "search-key-that-must-stay-private" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_output", [False, True])
async def test_seed_duplex_wire_model_and_canceled_response(audio_output: bool) -> None:
    incoming: asyncio.Queue[dict] = asyncio.Queue()
    generations: asyncio.Queue[llm.GenerationCreatedEvent] = asyncio.Queue()
    request_sent = asyncio.Event()
    sent: list[dict] = []

    class WebSocket:
        async def send_str(self, data: str) -> None:
            sent.append(json.loads(data))
            request_sent.set()

        async def __aiter__(self):
            while True:
                yield SimpleNamespace(
                    type=aiohttp.WSMsgType.TEXT, data=json.dumps(await incoming.get())
                )

        close = AsyncMock()

    ws = WebSocket()
    http_session = SimpleNamespace(ws_connect=AsyncMock(return_value=ws))
    audit_response = "这个问题，咱们换个话题吧。"
    model = volcengine.SeedDuplex(
        api_key="api-key",
        http_session=http_session,
        audio_output=audio_output,
        audit_response=audit_response,
    )
    assert model.capabilities.audio_output is audio_output
    session = model.session()
    session.on("generation_created", generations.put_nowait)
    try:
        await asyncio.wait_for(request_sent.wait(), 1)
        assert sent[0]["type"] == "session.create"
        assert sent[0]["session"]["model"] == "1.2.6.1"
        dialog_extra = sent[0]["extension"]["dialog"]["extra"]
        assert dialog_extra["audit_response"] == audit_response
        assert dialog_extra["strict_audit"] is False
        incoming.put_nowait({"type": "session.created", "session": {"id": "session"}})
        incoming.put_nowait({"type": "response.output_audio.delta", "delta": "AAA="})
        incoming.put_nowait({"type": "response.output_text.delta", "delta": "first"})
        incoming.put_nowait({"type": "response.output_text.done"})
        incoming.put_nowait({"type": "response.output_text.delta", "delta": " tail"})
        incoming.put_nowait({"type": "response.canceled"})
        incoming.put_nowait({"type": "response.output_text.delta", "delta": "second"})
        incoming.put_nowait({"type": "response.done"})

        for text_deltas in (["first", " tail"], ["second"]):
            generation = await asyncio.wait_for(generations.get(), 1)
            assert not generation.user_initiated
            [message] = [item async for item in generation.message_stream]
            assert [delta async for delta in message.text_stream] == text_deltas
            assert [frame async for frame in message.audio_stream] == []
    finally:
        await asyncio.wait_for(model.aclose(), 1)
    assert sent[-1]["type"] == "session.close"
    ws.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_seed_duplex_asr_start_does_not_interrupt_playout() -> None:
    model = volcengine.SeedDuplex(api_key="api-key")
    session = AgentSession(llm=model)
    activity = AgentActivity(Agent(instructions="test"), session)
    activity.interrupt = Mock()

    activity._on_input_speech_started(llm.InputSpeechStartedEvent())

    assert session.user_state == "speaking"
    activity.interrupt.assert_not_called()


@pytest.mark.asyncio
async def test_seed_duplex_sends_tool_results_once_in_a_batch() -> None:
    model = volcengine.SeedDuplex(api_key="api-key")
    assert model.capabilities.auto_tool_reply_generation
    session = object.__new__(RealtimeSession)
    session._sent_user_item_ids = set()
    session._sent_tool_call_ids = set()
    events: list[dict] = []
    session._send_json_event = events.append

    @llm.function_tool
    async def check(value: str) -> str:
        """Check a value."""
        return value

    await session.update_tools([check])
    first = llm.FunctionCallOutput(call_id="call_1", output="done", is_error=False)
    second = llm.FunctionCallOutput(call_id="call_2", output="failed", is_error=True)
    ctx = llm.ChatContext(items=[first, second, first])

    await session.update_chat_ctx(ctx)
    await session.update_chat_ctx(ctx.copy())

    [config, event] = events
    [tool] = config["session"]["tools"]
    assert tool["type"] == "function"
    assert tool["name"] == "check"
    assert tool["parameters"]["properties"]["value"]["type"] == "string"
    assert event["type"] == "conversation.item.create"
    assert event["items"] == [
        {
            "call_id": "call_1",
            "role": "tool",
            "content": [{"type": "input_text", "text": "done"}],
        },
        {
            "call_id": "call_2",
            "role": "tool",
            "content": [{"type": "input_text", "text": "failed"}],
        },
    ]


def test_volcengine_realtime_parses_usage_and_estimates_cost() -> None:
    usage = _parse_realtime_usage(
        {
            "input_tokens": 300,
            "output_tokens": 150,
            "total_tokens": 450,
            "input_tokens_details": {
                "text_tokens": 100,
                "audio_tokens": 200,
                "cached_tokens_details": {
                    "text_tokens": 20,
                    "audio_tokens": 50,
                },
            },
            "output_tokens_details": {
                "text_tokens": 50,
                "audio_tokens": 100,
            },
        }
    )

    assert usage.input_tokens == 300
    assert usage.output_tokens == 150
    assert usage.total_tokens == 450
    assert usage.cached_input_text_tokens == 20
    assert usage.cached_input_audio_tokens == 50
    assert _estimate_realtime_cost_cny(usage) == pytest.approx(0.04715)


def test_volcengine_realtime_supports_singular_usage_detail_aliases() -> None:
    usage = _parse_realtime_usage(
        {
            "input_token_details": {
                "text_tokens": 10,
                "audio_tokens": 20,
                "cached_text_tokens": 2,
                "cached_audio_tokens": 3,
            },
            "output_token_details": {"text_tokens": 4, "audio_tokens": 5},
        }
    )

    assert usage.input_tokens == 30
    assert usage.output_tokens == 9
    assert usage.total_tokens == 39


@pytest.mark.asyncio
async def test_volcengine_realtime_text_input_is_a_user_message() -> None:
    session = object.__new__(RealtimeSession)
    session._tools = llm.ToolContext.empty()
    session._chat_ctx = llm.ChatContext.empty()
    session._sent_user_item_ids = set()
    events: list[dict] = []
    session._send_json_event = events.append
    session._ensure_generation = Mock(return_value=object())

    session.generate_reply(instructions="今天天气怎么样")
    session._ensure_generation.assert_called_once_with(user_initiated=True)

    assert events[0]["type"] == "conversation.item.create"
    item = events[0]["items"][0]
    assert item["role"] == "user"
    assert item["content"] == [{"type": "input_text", "text": "今天天气怎么样"}]


@pytest.mark.parametrize(
    ("event", "accumulated", "expected"),
    [
        ({"transcript": "你好"}, "", "你好"),
        ({"text": "火山引擎"}, "", "火山引擎"),
        ({}, "增量识别结果", "增量识别结果"),
    ],
)
def test_volcengine_realtime_extracts_completed_transcript(
    event: dict, accumulated: str, expected: str
) -> None:
    assert _completed_transcript(event, accumulated) == expected
