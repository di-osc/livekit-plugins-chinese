import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import av
import pytest
from livekit import rtc
from livekit.agents import Agent, AgentSession, function_tool, llm
from livekit.agents.voice.io import AudioOutput, AudioOutputCapabilities
from livekit.plugins import volcengine


class Provider:
    def __init__(self, *, acknowledge_start=True, acknowledge_close=True):
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.events_sent = []
        self.audio_sent_at = []
        self.closed = asyncio.Event()
        self.acknowledge_start = acknowledge_start
        self.acknowledge_close = acknowledge_close
        self.http = SimpleNamespace(ws_connect=AsyncMock(return_value=self))

    def emit(self, kind, **fields):
        event = {"type": kind, **fields}
        self.incoming.put_nowait(
            SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(event))
        )

    async def send_str(self, data):
        event = json.loads(data)
        self.events_sent.append(event["type"])
        self.outgoing.put_nowait(event)
        if event["type"] == "session.create" and self.acknowledge_start:
            self.emit("session.created", session={"id": "remote-session"})
        elif event["type"] == "session.close" and self.acknowledge_close:
            self.emit("session.closed")
        elif event["type"] == "input_audio_buffer.append":
            self.audio_sent_at.append(asyncio.get_running_loop().time())

    async def expect(self, kind):
        while True:
            event = await asyncio.wait_for(self.outgoing.get(), 1)
            if event["type"] == kind:
                return event

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await self.incoming.get()
        if event is None:
            raise StopAsyncIteration
        return event

    async def close(self):
        self.closed.set()
        self.incoming.put_nowait(None)


class Speaker(AudioOutput):
    def __init__(self):
        super().__init__(
            label="test", capabilities=AudioOutputCapabilities(pause=False)
        )
        self.captured = asyncio.Event()
        self.cleared = asyncio.Event()
        self.flushed = asyncio.Event()
        self.frames = asyncio.Queue()

    async def capture_frame(self, frame):
        await super().capture_frame(frame)
        self.flushed.clear()
        self.captured.set()
        self.frames.put_nowait(bytes(frame.data))

    def flush(self):
        super().flush()
        self.flushed.set()

    def clear_buffer(self):
        self.cleared.set()
        self.on_playback_finished(playback_position=0, interrupted=True)


def test_seed_realtime_requires_new_api_key(monkeypatch):
    monkeypatch.delenv("VOLCENGINE_REALTIME_API_KEY", raising=False)
    monkeypatch.setenv("VOLCENGINE_REALTIME_APP_ID", "legacy-app")
    monkeypatch.setenv("VOLCENGINE_REALTIME_ACCESS_TOKEN", "legacy-token")
    with pytest.raises(ValueError, match="VOLCENGINE_REALTIME_API_KEY"):
        volcengine.SeedRealtime()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", [volcengine.SeedDuplex, volcengine.SeedRealtime])
async def test_realtime_assistant_history_preserves_complete_pairs(model_type):
    provider = Provider()
    model = model_type(api_key="test", http_session=provider.http)
    session = model.session()
    history = llm.ChatContext.empty()
    roles = ["assistant", "user", "assistant", "assistant"]
    for i, role in enumerate(roles):
        history.add_message(role=role, content=str(i))
    try:
        initial = await provider.expect("session.create")
        assert "tools" not in initial["session"]
        await session.update_chat_ctx(history)
        packet = await provider.expect("conversation.item.create")
        items = packet["items"]
        if model_type is volcengine.SeedDuplex:
            assert [i["role"] for i in items] == ["user", "assistant"] * 3
            for index in (0, 4):
                assert items[index]["content"] == [{"type": "input_text", "text": ""}]
            items = [items[i] for i in (1, 2, 3, 5)]
        assert [i["id"] for i in items] == [i.id for i in history.items]
        assert [i["role"] for i in items] == roles
        assert [i["content"][0]["text"] for i in items] == ["0", "1", "2", "3"]
        assert session._current_generation is None
        assert provider.events_sent == ["session.create", "conversation.item.create"]
    finally:
        await session.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["text", "audio", "tool"])
async def test_duplex_late_events_cannot_end_a_replacement(first):
    provider = Provider()
    model = volcengine.SeedDuplex(api_key="test", http_session=provider.http)
    session = model.session()
    generations = asyncio.Queue()
    metrics = asyncio.Queue()
    session.on("generation_created", generations.put_nowait)
    session.on("metrics_collected", metrics.put_nowait)
    try:
        await provider.expect("session.create")
        provider.emit("response.output_text.delta", response_id="a", delta="Old")
        provider.emit("response.output_audio.delta", response_id="a", delta="AQI=")
        provider.emit(
            "conversation.item.input_audio_transcription.started", item_id="q"
        )
        provider.emit(
            "conversation.item.input_audio_transcription.completed",
            item_id="q",
            transcript="Next",
        )
        if first == "tool":
            provider.emit(
                "response.function_call_arguments.done",
                response_id="b",
                items=[{"call_id": "new", "name": "lookup", "arguments": "{}"}],
            )
        elif first == "audio":
            provider.emit("response.output_audio.delta", response_id="b", delta="AwQ=")
        else:
            provider.emit("response.output_text.delta", response_id="b", delta="New")

        provider.emit("response.output_text.delta", response_id="a", delta="stale")
        provider.emit("response.output_audio.delta", response_id="a", delta="AQI=")
        provider.emit(
            "response.function_call_arguments.done",
            response_id="a",
            items=[{"call_id": "stale", "name": "lookup", "arguments": "{}"}],
        )
        provider.emit("response.output_audio.done", response_id="a")
        provider.emit("response.canceled", response_id="a")
        provider.emit(
            "response.done", response={"id": "a", "usage": {"input_tokens": 7}}
        )
        if first != "text":
            provider.emit("response.output_text.delta", response_id="b", delta="New")
        if first != "audio":
            provider.emit("response.output_audio.delta", response_id="b", delta="AwQ=")
        provider.emit("response.done", response_id="b", usage={"input_tokens": 11})

        old = await asyncio.wait_for(metrics.get(), 1)
        new = await asyncio.wait_for(metrics.get(), 1)
        assert (old.request_id, new.request_id) == ("a", "b")
        assert session.usage.input_tokens == 18
        assert generations.qsize() == 2
        for text, pcm in (("Old", b"\x01\x02"), ("New", b"\x03\x04")):
            generation = generations.get_nowait()
            [message] = [m async for m in generation.message_stream]
            assert [t async for t in message.text_stream] == [text]
            assert [bytes(f.data) async for f in message.audio_stream] == [pcm]
            calls = [c.call_id async for c in generation.function_stream]
            assert calls == (["new"] if text == "New" and first == "tool" else [])
    finally:
        await session.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("model_type", [volcengine.SeedDuplex, volcengine.SeedRealtime])
async def test_realtime_paces_audio_buffered_during_handshake(model_type):
    provider = Provider(acknowledge_start=False)
    model = model_type(api_key="test", http_session=provider.http)
    session = model.session()
    frames = [bytes([index, 0]) * 320 for index in range(6)]
    try:
        await provider.expect("session.create")
        for frame in frames:
            session.push_audio(rtc.AudioFrame(frame, 16000, 1, 320))
        assert not provider.audio_sent_at

        provider.emit("session.created", session={"id": "remote-session"})
        for frame in frames:
            event = await provider.expect("input_audio_buffer.append")
            assert base64.b64decode(event["audio"]) == frame
        assert len(provider.audio_sent_at) == len(frames)
        for earlier, later in zip(provider.audio_sent_at, provider.audio_sent_at[1:]):
            assert later - earlier >= 0.015

        # Closing should not wait for the audio queued behind the paced sender.
        session.push_audio(rtc.AudioFrame(bytes(64000), 16000, 1, 32000))
    finally:
        if not provider.audio_sent_at:
            provider.emit("session.created", session={"id": "remote-session"})
        await asyncio.wait_for(session.aclose(), 1)
    assert len(provider.audio_sent_at) <= len(frames) + 1


@pytest.mark.asyncio
@pytest.mark.parametrize("audit_response", [None, "这题有点重，咱们换一个吧。"])
async def test_seed_realtime_av_protocol_and_graceful_close(
    monkeypatch, audit_response
):
    monkeypatch.setenv("VOLCENGINE_REALTIME_API_KEY", " test-key ")
    provider = Provider(acknowledge_close=False)
    model = volcengine.SeedRealtime(
        system_role="Use the camera",
        opening="你好",
        http_session=provider.http,
        audit_response=audit_response,
    )
    session = model.session()
    generations = asyncio.Queue()
    metrics = asyncio.Queue()
    session.on("generation_created", generations.put_nowait)
    session.on("metrics_collected", metrics.put_nowait)
    try:
        packet = await provider.expect("session.create")
        provider.http.ws_connect.assert_awaited_once_with(
            url="wss://openspeech.bytedance.com/api/v3/realtime",
            headers={"X-Api-Key": "test-key"},
        )
        assert packet["session"]["model"] == "1.3.0.0"
        assert packet["session"]["instructions"] == "Use the camera"
        assert packet["session"]["audio"] == {
            "input": {"format": {"type": "pcm", "rate": 16000}},
            "output": {
                "format": {"type": "pcm_s16le", "rate": 24000},
                "voice": "zh_female_vv_jupiter_bigtts",
            },
        }
        expected_extension = {"video": {"frame_format": "JPEG", "frame_rate": 2}}
        if audit_response is not None:
            expected_extension["dialog"] = {"extra": {"audit_response": audit_response}}
        assert packet["extension"] == expected_extension
        assert (await provider.expect("speech_text_buffer.commit"))["text"] == "你好"
        await provider.expect("input_audio_mute.commit")

        session.push_audio(rtc.AudioFrame(b"\x04\0\x02\0" * 320, 16000, 2, 320))
        await provider.expect("input_audio_unmute.commit")
        audio = await provider.expect("input_audio_buffer.append")
        assert base64.b64decode(audio["audio"]) == b"\x03\0" * 320
        session.push_audio(rtc.AudioFrame(bytes(3840), 48000, 1, 1920))
        resampled = await provider.expect("input_audio_buffer.append")
        assert len(base64.b64decode(resampled["audio"])) == 640

        frame = rtc.VideoFrame(
            32, 16, rtc.VideoBufferType.I420, bytes(32 * 16 * 3 // 2)
        )
        session.push_video(frame)
        session.push_video(frame)
        image = await provider.expect("input_image_buffer.append")
        video_task = session._video_task
        session.push_video(frame)
        assert session._video_task is video_task
        assert provider.events_sent.count("input_image_buffer.append") == 1
        codec = av.CodecContext.create("mjpeg", "r")
        [decoded] = codec.decode(av.Packet(base64.b64decode(image["image"])))
        assert (decoded.width, decoded.height) == (32, 16)

        provider.emit("response.created", response={"id": "opening"})
        provider.emit(
            "response.output_audio.delta", response_id="opening", delta="AAA="
        )
        provider.emit("response.output_audio.done", response_id="opening")
        provider.emit("response.output_text.delta", response_id="opening", delta="你好")
        provider.emit(
            "response.done",
            response_id="opening",
            usage={"input_tokens_details": {"image_tokens": 5}},
        )
        generation = await asyncio.wait_for(generations.get(), 1)
        [message] = [item async for item in generation.message_stream]
        assert [text async for text in message.text_stream] == ["你好"]
        [audio_frame] = [frame async for frame in message.audio_stream]
        assert (audio_frame.sample_rate, audio_frame.num_channels) == (24000, 1)
        usage = await asyncio.wait_for(metrics.get(), 1)
        assert usage.input_token_details.image_tokens == 5

        closing = asyncio.create_task(session.aclose())
        await provider.expect("session.close")
        assert not provider.closed.is_set()
        provider.emit("session.closed")
        await asyncio.wait_for(closing, 1)
        assert provider.closed.is_set()
    finally:
        if not provider.closed.is_set():
            provider.emit("session.closed")
            await asyncio.wait_for(session.aclose(), 2)


@pytest.mark.asyncio
async def test_seed_realtime_clears_playout_on_server_cancel():
    provider = Provider()
    model = volcengine.SeedRealtime(api_key="test", http_session=provider.http)
    session = AgentSession(llm=model, turn_handling={"turn_detection": "realtime_llm"})
    model.bind_agent_session(session)
    speaker = Speaker()
    session.output.audio = speaker
    transcripts = asyncio.Queue()
    session.on("user_input_transcribed", transcripts.put_nowait)
    await session.start(Agent(instructions="Help the user"))
    try:
        await provider.expect("session.update")
        provider.emit("response.created", response={"id": "reply"})
        provider.emit("response.output_text.delta", response_id="reply", delta="测试")
        provider.emit(
            "response.output_audio.delta",
            response_id="reply",
            delta=base64.b64encode(bytes(4800)).decode(),
        )
        first_frame = await asyncio.wait_for(speaker.frames.get(), 2)
        assert len(first_frame) == 960
        speech = session.current_speech
        assert speech is not None

        provider.emit("response.output_audio.done", response_id="reply")
        provider.emit("response.canceled", response_id="older-reply")
        provider.emit(
            "conversation.item.input_audio_transcription.started", item_id="turn"
        )
        provider.emit(
            "conversation.item.input_audio_transcription.completed",
            item_id="turn",
            transcript="继续",
        )
        transcription = await asyncio.wait_for(transcripts.get(), 2)
        assert transcription.transcript == "继续"
        assert not speech.interrupted
        assert not speaker.cleared.is_set()

        provider.emit("response.canceled", response_id="reply")
        await asyncio.wait_for(speaker.cleared.wait(), 2)
        assert speech.interrupted
        await asyncio.wait_for(speech.wait_for_playout(), 2)
        assert "response.cancel" not in provider.events_sent
    finally:
        await session.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("queued_response_finished", [False, True])
async def test_seed_realtime_cancels_the_matching_reply_while_another_reply_is_queued(
    queued_response_finished,
):
    provider = Provider()
    model = volcengine.SeedRealtime(api_key="test", http_session=provider.http)
    session = AgentSession(llm=model, turn_handling={"turn_detection": "realtime_llm"})
    model.bind_agent_session(session)
    speaker = Speaker()
    session.output.audio = speaker
    transcripts = asyncio.Queue()
    session.on("user_input_transcribed", transcripts.put_nowait)
    await session.start(Agent(instructions="Help the user"))
    realtime = next(iter(model._sessions))
    first_pcm = bytes([1, 0]) * 480
    canceled_pcm = bytes([2, 0]) * 480
    next_pcm = bytes([3, 0]) * 480

    def emit_reply(response_id, pcm):
        provider.emit("response.created", response={"id": response_id})
        provider.emit(
            "response.output_audio.delta",
            response_id=response_id,
            delta=base64.b64encode(pcm).decode(),
        )

    try:
        await provider.expect("session.update")
        emit_reply("first", first_pcm)
        provider.emit("response.done", response_id="first")
        assert await asyncio.wait_for(speaker.frames.get(), 2) == first_pcm
        await asyncio.wait_for(speaker.flushed.wait(), 2)
        first_speech = session.current_speech
        assert first_speech is not None

        emit_reply("queued", canceled_pcm)
        if queued_response_finished:
            provider.emit("response.done", response_id="queued")
        provider.emit("response.canceled", response_id="queued")
        provider.emit(
            "conversation.item.input_audio_transcription.completed",
            item_id="turn",
            transcript="继续",
        )
        await asyncio.wait_for(transcripts.get(), 2)
        assert not first_speech.interrupted
        assert not speaker.cleared.is_set()

        emit_reply("next", next_pcm)
        # Even though the server has started "next", the first reply is the
        # one that still has audio in the speaker buffer.
        provider.emit("response.canceled", response_id="first")
        await asyncio.wait_for(speaker.cleared.wait(), 2)
        assert first_speech.interrupted
        assert realtime._response_id == "next"
        assert await asyncio.wait_for(speaker.frames.get(), 2) == next_pcm
        next_speech = session.current_speech
        assert next_speech is not None and next_speech is not first_speech
        provider.emit("response.done", response_id="next")
        await asyncio.wait_for(speaker.flushed.wait(), 2)
        speaker.on_playback_finished(playback_position=0.02, interrupted=False)
        await asyncio.wait_for(next_speech.wait_for_playout(), 2)
        assert not next_speech.interrupted
        assert "response.cancel" not in provider.events_sent
    finally:
        await session.aclose()


@pytest.mark.asyncio
async def test_seed_realtime_cancels_finished_audio_before_unbound_consumer_reads_it():
    provider = Provider()
    model = volcengine.SeedRealtime(api_key="test", http_session=provider.http)
    session = model.session()
    generations = asyncio.Queue()
    transcripts = asyncio.Queue()
    session.on("generation_created", generations.put_nowait)
    session.on("input_audio_transcription_completed", transcripts.put_nowait)
    try:
        # A queued update confirms the session has entered its event loop.
        await session.update_instructions("Help the user")
        await provider.expect("session.update")
        provider.emit("response.created", response={"id": "queued"})
        provider.emit("response.output_audio.delta", response_id="queued", delta="AAA=")
        provider.emit("response.done", response_id="queued")
        provider.emit("response.canceled", response_id="queued")
        provider.emit(
            "conversation.item.input_audio_transcription.completed", item_id="turn"
        )
        await asyncio.wait_for(transcripts.get(), 1)

        generation = await asyncio.wait_for(generations.get(), 1)
        [message] = [item async for item in generation.message_stream]
        assert [frame async for frame in message.audio_stream] == []
    finally:
        await session.aclose()


@pytest.mark.asyncio
async def test_seed_realtime_sends_tool_batch_before_server_finishes():
    provider = Provider()
    model = volcengine.SeedRealtime(api_key="test", http_session=provider.http)
    session = AgentSession(llm=model, turn_handling={"turn_detection": "realtime_llm"})

    @function_tool
    async def lookup() -> str:
        """Look up a test value."""
        return "found"

    await session.start(Agent(instructions="Help the user", tools=[lookup]))
    try:
        await provider.expect("session.update")
        provider.emit("response.created", response={"id": "tools"})
        provider.emit(
            "response.function_call_arguments.done",
            response_id="tools",
            items=[
                {"call_id": call_id, "name": "lookup", "arguments": "{}"}
                for call_id in ("one", "two")
            ],
        )
        result = await provider.expect("conversation.item.create")
        assert {item["call_id"] for item in result["items"]} == {"one", "two"}
        assert all(item["role"] == "tool" for item in result["items"])
        provider.emit("response.done", response_id="tools")
    finally:
        await session.aclose()
