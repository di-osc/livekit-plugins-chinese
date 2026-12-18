import asyncio
import gc
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import WSMessage, WSMsgType
from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectOptions,
    APIStatusError,
    stt,
)

from livekit.plugins.aliyun.stt import STT, SpeechStream


class _EventChannel:
    def __init__(self) -> None:
        self.events = []

    def send_nowait(self, event: object) -> None:
        self.events.append(event)


class _FakeWS:
    def __init__(self) -> None:
        self.incoming: asyncio.Queue[WSMessage] = asyncio.Queue()
        self.receiving = asyncio.Event()
        self.audio_sent = asyncio.Event()
        self.finish_sent = asyncio.Event()
        self.closed = False

    def event(self, name: str, **payload: object) -> None:
        data = json.dumps({"header": {"event": name}, "payload": payload})
        self.incoming.put_nowait(WSMessage(type=WSMsgType.TEXT, data=data, extra=None))

    async def receive(self) -> WSMessage:
        self.receiving.set()
        try:
            return await self.incoming.get()
        finally:
            self.receiving.clear()

    async def send_json(self, data: dict) -> None:
        if data["header"]["action"] == "finish-task":
            self.finish_sent.set()

    async def send_bytes(self, data: bytes) -> None:
        self.audio_sent.set()

    async def close(self) -> None:
        assert not self.receiving.is_set()
        self.closed = True


def _stream(*sockets: _FakeWS) -> SpeechStream:
    session = SimpleNamespace(ws_connect=AsyncMock(side_effect=sockets))
    plugin = STT(api_key="test", http_session=session)
    return plugin.stream(conn_options=APIConnectOptions(max_retry=0))


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [False, True])
async def test_close_while_waiting_for_websocket(
    started: bool, caplog: pytest.LogCaptureFixture
) -> None:
    ws = _FakeWS()
    async with _stream(ws) as stream:
        await asyncio.wait_for(ws.receiving.wait(), timeout=2)
        if started:
            ws.event("task-started")
            stream.push_frame(rtc.AudioFrame.create(16000, 1, 1600))
            await asyncio.wait_for(ws.audio_sent.wait(), timeout=2)

    assert ws.closed
    # asyncio reports unobserved exceptions when the last reference is dropped.
    del stream
    gc.collect()
    assert "exception was never retrieved" not in caplog.text


@pytest.mark.asyncio
async def test_reconnect_cleans_up_and_propagates_task_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    first, second = _FakeWS(), _FakeWS()
    async with _stream(first, second) as stream:
        await asyncio.wait_for(first.receiving.wait(), timeout=2)
        stream._reconnect_event.set()
        await asyncio.wait_for(second.receiving.wait(), timeout=2)
        assert first.closed
        second.event("task-failed")
        with pytest.raises(APIStatusError, match="stt task failed"):
            await asyncio.wait_for(anext(stream), timeout=2)

    assert second.closed
    gc.collect()
    assert "exception was never retrieved" not in caplog.text


@pytest.mark.asyncio
async def test_end_input_waits_for_final_transcript() -> None:
    ws = _FakeWS()
    async with _stream(ws) as stream:
        ws.event("task-started")
        stream.push_frame(rtc.AudioFrame.create(16000, 1, 320))
        stream.end_input()
        await asyncio.wait_for(ws.finish_sent.wait(), timeout=2)
        ws.event(
            "result-generated",
            output={
                "sentence": {
                    "sentence_end": True,
                    "begin_time": 0,
                    "end_time": 20,
                    "text": "你好",
                }
            },
        )
        ws.event("task-finished")
        events = [event async for event in stream]

    assert ws.closed
    assert [event.type for event in events] == [
        stt.SpeechEventType.START_OF_SPEECH,
        stt.SpeechEventType.FINAL_TRANSCRIPT,
        stt.SpeechEventType.END_OF_SPEECH,
    ]
    assert events[1].alternatives[0].text == "你好"


def test_stream_normalizes_missing_provider_timestamps() -> None:
    plugin = STT(api_key="test")
    stream = object.__new__(SpeechStream)
    stream._opts = plugin._opts
    stream._speaking = False
    stream._event_ch = _EventChannel()
    stream._request_id = "request-1"

    stream._process_stream_event(
        {
            "header": {"event": "result-generated"},
            "payload": {
                "output": {
                    "sentence": {
                        "sentence_end": False,
                        "begin_time": 100,
                        "end_time": None,
                        "text": "你好",
                    }
                }
            },
        }
    )

    transcript = stream._event_ch.events[-1]
    assert transcript.alternatives[0].start_time == 100.0
    assert transcript.alternatives[0].end_time == 0.0


def test_run_task_uses_pcm_at_16khz() -> None:
    params = STT(api_key="test")._opts.get_run_task_params(task_id="task-1")

    assert params["payload"]["parameters"]["format"] == "pcm"
    assert params["payload"]["parameters"]["sample_rate"] == 16000


@pytest.mark.asyncio
async def test_stream_requests_16khz_resample() -> None:
    plugin = STT(api_key="test")
    stream = SpeechStream(
        stt=plugin,
        opts=plugin._opts,
        conn_options=DEFAULT_API_CONNECT_OPTIONS,
        http_session=object(),
    )
    try:
        assert stream._needed_sr == 16000
    finally:
        await stream.aclose()


@pytest.mark.parametrize(
    "model",
    [
        "qwen-audio-3.0-asr-flash-streaming",
        "qwen-audio-3.1-asr-flash-streaming",
    ],
)
def test_run_task_includes_immediate_vocabulary(model: str) -> None:
    vocabulary = {"祺元项目": 4}
    plugin = STT(
        api_key="test", model=model, vocabulary=vocabulary, vocabulary_id="saved"
    )
    vocabulary["祺元项目"] = 5

    params = plugin._opts.get_run_task_params(task_id="task-1")["payload"]["parameters"]

    assert params == {
        "format": "pcm",
        "sample_rate": 16000,
        "max_sentence_silence": 500,
        "heartbeat": True,
        "language_hints": ["zh"],
        "vocabulary_id": "saved",
        "vocabulary": {"祺元项目": 4},
    }


def test_default_model_uses_precompiled_vocabulary() -> None:
    plugin = STT(api_key="test", vocabulary_id="saved")
    params = plugin._opts.get_run_task_params(task_id="task-1")["payload"]["parameters"]

    assert params["vocabulary_id"] == "saved"
    assert params["punctuation_prediction_enabled"] is True
    assert "vocabulary" not in params


def test_default_model_rejects_immediate_vocabulary() -> None:
    with pytest.raises(ValueError, match="unsupported for 'paraformer-realtime-v2'"):
        STT(api_key="test", vocabulary={"祺元项目": 4})


@pytest.mark.asyncio
async def test_usage_deduplicated_with_final_update():
    ws = _FakeWS()
    received = []
    async with _stream(ws) as stream:
        stream._stt.on_usage = lambda *args: received.append(args)
        ws.event("task-started")
        stream.end_input()
        await asyncio.wait_for(ws.finish_sent.wait(), 2)
        for _ in range(2):
            ws.event(
                "result-generated",
                output={"usage": {"input_tokens": 3, "output_tokens": 1}},
            )
        ws.event("task-finished", usage={"input_tokens": 4, "output_tokens": 2})
        assert [e async for e in stream] == []
    assert [(i, o) for _, i, o in received] == [(3, 1), (4, 2)]
    assert received[0][0] == received[1][0]
