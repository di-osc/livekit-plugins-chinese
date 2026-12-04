import asyncio
import base64
import json
from types import SimpleNamespace

import aiohttp
import pytest
from livekit import rtc
from livekit.agents import Agent, AgentSession
from livekit.agents.voice import io
from livekit.plugins import volcengine
from livekit.plugins.volcengine.realtime import RealtimeSession


class Provider:
    def __init__(self):
        self.events = asyncio.Queue()
        self.sent = []

    def emit(self, kind, **fields):
        self.events.put_nowait({"type": kind, **fields})

    async def send_str(self, data):
        kind = json.loads(data)["type"]
        self.sent.append(kind)
        if kind == "session.create":
            self.emit("session.created")
        elif kind == "session.close":
            await self.close()

    def __aiter__(self):
        return self

    async def __anext__(self):
        event = await self.events.get()
        if event is None:
            raise StopAsyncIteration
        return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(event))

    async def close(self):
        self.events.put_nowait(None)


class BufferedSpeaker(io.AudioOutput):
    def __init__(self):
        super().__init__(
            label="test speaker", capabilities=io.AudioOutputCapabilities(pause=False)
        )
        self.captured = asyncio.Event()
        self.cleared = asyncio.Event()

    async def capture_frame(self, frame):
        await super().capture_frame(frame)
        self.captured.set()

    def flush(self):
        super().flush()

    def clear_buffer(self):
        self.cleared.set()
        self.on_playback_finished(playback_position=0, interrupted=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["native_barge_in", "normal_end", "cached_greeting"])
async def test_volc_barge_in_stops_local_playout(monkeypatch, case):
    provider = Provider()

    async def connect(_session):
        return provider

    monkeypatch.setattr(RealtimeSession, "_create_ws_conn", connect)
    model = volcengine.SeedDuplex(api_key="test-key")
    session = AgentSession(llm=model, turn_handling={"turn_detection": "realtime_llm"})
    speaker = BufferedSpeaker()
    session.output.audio = speaker
    model.bind_agent_session(session)
    started = asyncio.Event()

    @session.on("user_state_changed")
    def on_user_state(event):
        if event.new_state == "speaking":
            started.set()

    await session.start(Agent(instructions="Test instructions"))
    pcm = bytes(4800)

    async def greeting():
        yield rtc.AudioFrame(
            pcm, sample_rate=24000, num_channels=1, samples_per_channel=2400
        )

    try:
        if case == "cached_greeting":
            session.say("嗯，我在。", audio=greeting(), allow_interruptions=True)
        else:
            provider.emit("response.output_text.delta", delta="A test response.")
            provider.emit(
                "response.output_audio.delta", delta=base64.b64encode(pcm).decode()
            )
        await asyncio.wait_for(speaker.captured.wait(), 2)
        old_speech = session.current_speech
        assert old_speech is not None

        if case == "normal_end":
            provider.emit("response.output_audio.done")
        if case != "cached_greeting":
            provider.emit("response.done")
        provider.emit(
            "conversation.item.input_audio_transcription.started", item_id="new-turn"
        )
        await asyncio.wait_for(started.wait(), 2)

        if case == "normal_end":
            assert not old_speech.interrupted
            assert not speaker.cleared.is_set()
            speaker.on_playback_finished(playback_position=0.1, interrupted=False)
        else:
            await asyncio.wait_for(speaker.cleared.wait(), 2)
            assert old_speech.interrupted
        await asyncio.wait_for(old_speech.wait_for_playout(), 2)
        assert "response.cancel" not in provider.sent
    finally:
        await session.aclose()
