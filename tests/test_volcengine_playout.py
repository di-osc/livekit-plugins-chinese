import asyncio
import base64
import json
from types import SimpleNamespace

import aiohttp
import pytest
from livekit import rtc
from livekit.agents import Agent, AgentSession, RunContext, function_tool, llm
from livekit.agents.voice import SpeechHandle, io
from livekit.agents.voice.transcription import TranscriptSynchronizer
from livekit.plugins import volcengine
from livekit.plugins.volcengine.realtime import RealtimeSession


class Provider:
    def __init__(self):
        self.events = asyncio.Queue()
        self.sent = []
        self.tool_results = asyncio.Queue()
        self.sessions = []

    def emit(self, kind, **fields):
        self.events.put_nowait({"type": kind, **fields})

    async def send_str(self, data):
        event = json.loads(data)
        kind = event["type"]
        self.sent.append(kind)
        if kind in ("session.create", "session.update"):
            self.sessions.append(event["session"])
        if kind == "session.create":
            self.emit("session.created")
        elif kind == "conversation.item.create":
            for item in event.get("items", []):
                if item.get("role") == "tool":
                    self.tool_results.put_nowait(item)
                    self.emit("response.done")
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
        self.flushed = asyncio.Event()
        self.cleared = asyncio.Event()
        self.frames = asyncio.Queue()

    async def capture_frame(self, frame):
        await super().capture_frame(frame)
        self.flushed.clear()
        self.captured.set()
        self.frames.put_nowait(bytes(frame.data))

    def flush(self):
        super().flush()
        if self.captured.is_set():
            self.flushed.set()

    def clear_buffer(self):
        self.cleared.set()
        self.on_playback_finished(playback_position=0, interrupted=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "native_barge_in",
        "normal_end",
        "cached_greeting",
        "new_reply",
        "overlapping_audio",
        "late_usage",
        "asr_before_normal_end",
        "new_reply_without_ids",
        "same_question",
        "new_reply_without_asr",
        "failed_asr",
    ],
)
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
    pcm = bytes(960)

    async def greeting():
        yield rtc.AudioFrame(
            pcm, sample_rate=24000, num_channels=1, samples_per_channel=480
        )

    try:
        if case == "cached_greeting":
            session.say("嗯，我在。", audio=greeting(), allow_interruptions=True)
        else:
            provider.emit("response.output_text.delta", delta="A test response.")
            provider.emit(
                "response.output_audio.delta",
                delta=base64.b64encode(pcm).decode(),
                question_id="old-question",
                response_id="old-response",
            )
        assert await asyncio.wait_for(speaker.frames.get(), 2) == pcm
        old_speech = session.current_speech
        assert old_speech is not None

        def start_asr():
            provider.emit(
                "conversation.item.input_audio_transcription.started",
                item_id="new-turn",
            )

        if case == "asr_before_normal_end":
            start_asr()
        if case not in {"native_barge_in", "cached_greeting", "overlapping_audio"}:
            provider.emit("response.output_audio.done")
        if case not in {"cached_greeting", "overlapping_audio", "late_usage"}:
            provider.emit("response.done")
        if case not in {"asr_before_normal_end", "new_reply_without_asr"}:
            start_asr()

        if case == "failed_asr":
            provider.emit(
                "conversation.item.input_audio_transcription.failed",
                item_id="new-turn",
            )

        next_pcm = bytes([1, 0]) * 480
        new_audio = {
            "new_reply",
            "overlapping_audio",
            "late_usage",
            "asr_before_normal_end",
            "new_reply_without_ids",
            "same_question",
            "new_reply_without_asr",
            "failed_asr",
        }
        if case in new_audio:
            ids = {}
            if case != "new_reply_without_ids":
                ids = {
                    "question_id": "old-question"
                    if case == "same_question"
                    else "new-question",
                    "response_id": "new-response",
                }
            text_ids = ids if case in {"overlapping_audio", "late_usage"} else {}
            provider.emit(
                "response.output_text.delta", delta="Another test response.", **text_ids
            )
            if case == "late_usage":
                provider.emit("response.done", response_id="old-response")
            if case == "overlapping_audio":
                await asyncio.wait_for(speaker.flushed.wait(), 2)
                assert not old_speech.interrupted
            provider.emit(
                "response.output_audio.delta",
                delta=base64.b64encode(next_pcm).decode(),
                **ids,
            )
            provider.emit("response.output_audio.done")
            provider.emit("response.done")

        if case != "new_reply_without_asr":
            await asyncio.wait_for(started.wait(), 2)
        if case in {
            "normal_end",
            "same_question",
            "new_reply_without_asr",
            "failed_asr",
        }:
            await asyncio.wait_for(speaker.flushed.wait(), 2)
            assert not old_speech.interrupted
            assert not speaker.cleared.is_set()
            speaker.on_playback_finished(playback_position=0.1, interrupted=False)
        else:
            await asyncio.wait_for(speaker.cleared.wait(), 2)
            assert old_speech.interrupted
        await asyncio.wait_for(old_speech.wait_for_playout(), 2)
        if case in new_audio:
            assert await asyncio.wait_for(speaker.frames.get(), 2) == next_pcm
            new_speech = session.current_speech
            assert new_speech is not None and new_speech is not old_speech
            assert not new_speech.interrupted
            await asyncio.wait_for(speaker.flushed.wait(), 2)
            speaker.on_playback_finished(playback_position=0.1, interrupted=False)
            await asyncio.wait_for(new_speech.wait_for_playout(), 2)
            if case in {"overlapping_audio", "late_usage"}:
                assert [
                    m.text_content for m in new_speech.chat_items if m.type == "message"
                ] == ["Another test response."]
        assert "response.cancel" not in provider.sent
    finally:
        await session.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("cut_over", [False, True])
async def test_seed_duplex_paces_buffered_audio(monkeypatch, cut_over):
    provider = Provider()

    async def connect(_session):
        return provider

    monkeypatch.setattr(RealtimeSession, "_create_ws_conn", connect)
    model = volcengine.SeedDuplex(api_key="test-key")
    session = AgentSession(llm=model, turn_handling={"turn_detection": "realtime_llm"})
    speaker = BufferedSpeaker()
    session.output.audio = speaker
    model.bind_agent_session(session)
    await session.start(Agent(instructions="Test instructions"))
    realtime = next(iter(model._sessions))
    blocks = [bytes([i, 0]) * 480 for i in range(1, 13)]
    tail = bytes([13, 0]) * 73

    def emit_audio(pcm, question_id):
        provider.emit(
            "response.output_audio.delta",
            delta=base64.b64encode(pcm).decode(),
            question_id=question_id,
        )

    try:
        emit_audio(b"".join(blocks[:6]), "old")
        emit_audio(b"".join(blocks[6:]) + tail, "old")
        first = await asyncio.wait_for(speaker.frames.get(), 2)
        first_at = asyncio.get_running_loop().time()
        assert first == blocks[0]
        old_speech = session.current_speech
        assert old_speech is not None
        old_item = realtime._current_item
        assert old_item is not None
        assert not old_item.audio_ch.empty()
        provider.emit("response.output_audio.done")
        provider.emit("response.done")

        if cut_over:
            provider.emit(
                "conversation.item.input_audio_transcription.started", item_id="new"
            )
            new_pcm = bytes([22, 0]) * 480
            emit_audio(new_pcm, "new")
            provider.emit("response.output_audio.done")
            provider.emit("response.done")
            await asyncio.wait_for(speaker.cleared.wait(), 2)
            assert old_speech.interrupted
            assert old_item.audio_discarded and old_item.audio_ch.empty()

            # The fake speaker records every capture, including frames already
            # handed to LiveKit when it cleared its buffer.
            captured = []
            while new_pcm not in captured:
                captured.append(await asyncio.wait_for(speaker.frames.get(), 2))
            assert captured[:-1] == blocks[1 : len(captured)]
            assert len(captured) < len(blocks)
            active = session.current_speech
            assert active is not None and active is not old_speech
        else:
            for expected in [*blocks[1:], tail]:
                assert await asyncio.wait_for(speaker.frames.get(), 2) == expected
            assert asyncio.get_running_loop().time() - first_at >= 0.15
            assert not speaker.cleared.is_set()
            active = old_speech

        await asyncio.wait_for(speaker.flushed.wait(), 2)
        speaker.on_playback_finished(playback_position=0.02, interrupted=False)
        await asyncio.wait_for(active.wait_for_playout(), 2)
        assert not active.interrupted
        assert "response.cancel" not in provider.sent
    finally:
        await session.aclose()


@pytest.mark.asyncio
async def test_tool_can_play_local_speech_before_returning_result(monkeypatch):
    provider = Provider()

    async def connect(_session):
        return provider

    monkeypatch.setattr(RealtimeSession, "_create_ws_conn", connect)
    model = volcengine.SeedDuplex(api_key="test-key", eager_tool_outputs=True)
    session = AgentSession(llm=model, turn_handling={"turn_detection": "realtime_llm"})
    speaker = BufferedSpeaker()
    session.output.audio = speaker
    model.bind_agent_session(session)
    executed = asyncio.Event()
    pcm = bytes(4800)

    async def acknowledgement():
        yield rtc.AudioFrame(
            pcm, sample_rate=24000, num_channels=1, samples_per_channel=2400
        )

    @function_tool
    async def run_action(context: RunContext) -> llm.ToolResult:
        speech = context.speech_handle
        call_id = context.function_call.call_id
        stale_speech = SpeechHandle.create(allow_interruptions=True)
        model.release_tool_playout(stale_speech, call_id)
        model.release_tool_playout(speech, "stale-call")
        assert not realtime._current_generation_event.function_stream.closed
        model.release_tool_playout(speech, call_id)
        response = context.session.say("好。", audio=acknowledgement())
        await response.wait_for_playout()
        executed.set()
        return llm.ToolResult("completed", reply_required=False)

    await session.start(Agent(instructions="Test instructions", tools=[run_action]))
    realtime = next(iter(model._sessions))
    try:
        provider.emit(
            "response.function_call_arguments.done",
            items=[{"call_id": "call-one", "name": "run_action", "arguments": "{}"}],
        )
        await asyncio.wait_for(speaker.flushed.wait(), 2)
        assert speaker.captured.is_set()
        assert not executed.is_set()
        assert provider.tool_results.empty()

        speaker.on_playback_finished(playback_position=0.1, interrupted=False)
        result = await asyncio.wait_for(provider.tool_results.get(), 2)
        initial, *updates = provider.sessions
        assert [t["name"] for t in initial["tools"]] == ["run_action"]
        assert any(update.get("tools") == initial["tools"] for update in updates)
        assert executed.is_set()
        assert result["call_id"] == "call-one"
        assert result["content"] == [{"type": "input_text", "text": "completed"}]
        assert "response.cancel" not in provider.sent
    finally:
        await session.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["text", "audio", "no_ids", "canceled", "same_question", "failed_asr"]
)
async def test_seed_duplex_overlap_before_first_audio(monkeypatch, caplog, case):
    provider = Provider()

    async def connect(_session):
        return provider

    monkeypatch.setattr(RealtimeSession, "_create_ws_conn", connect)
    model = volcengine.SeedDuplex(api_key="test")
    session = AgentSession(llm=model, turn_handling={"turn_detection": "realtime_llm"})
    speaker = BufferedSpeaker()
    sync = TranscriptSynchronizer(next_in_chain_audio=speaker, next_in_chain_text=None)
    session.output.audio = sync.audio_output
    session.output.transcription = sync.text_output
    model.bind_agent_session(session)
    speeches = asyncio.Queue()
    session.on("speech_created", lambda ev: speeches.put_nowait(ev.speech_handle))
    text_started = asyncio.Event()
    capture_text = sync.text_output.capture_text

    async def capture(text):
        await capture_text(text)
        text_started.set()

    monkeypatch.setattr(sync.text_output, "capture_text", capture)
    await session.start(Agent(instructions="Test instructions"))
    try:
        old = {} if case == "no_ids" else {"response_id": "a", "question_id": "q1"}
        new = {} if case == "no_ids" else {"response_id": "b", "question_id": "q2"}
        if case == "same_question":
            new["question_id"] = "q1"
        provider.emit("response.output_text.delta", delta="First.", **old)
        first = await asyncio.wait_for(speeches.get(), 2)
        await asyncio.wait_for(text_started.wait(), 2)
        asr = "conversation.item.input_audio_transcription."
        provider.emit(asr + "started", item_id="input")
        if case == "failed_asr":
            provider.emit(asr + "failed", item_id="input")
        else:
            provider.emit(asr + "completed", item_id="input", transcript="Next?")
        if case == "canceled":
            provider.emit("response.canceled", **old)

        continuing = case in {"same_question", "failed_asr"}
        if not continuing and case != "audio":
            provider.emit("response.output_text.delta", delta="Second.", **new)
        pcm = b"\x01\x00" * 480
        audio = base64.b64encode(pcm).decode()
        provider.emit("response.output_audio.delta", delta=audio, **new)
        if case == "audio":
            provider.emit("response.output_text.delta", delta="Second.", **new)
        provider.emit("response.output_audio.done", **new)
        provider.emit("response.done", **new)
        assert await asyncio.wait_for(speaker.frames.get(), 2) == pcm
        await asyncio.wait_for(speaker.flushed.wait(), 2)
        speaker.on_playback_finished(playback_position=0.02, interrupted=False)
        active = first if continuing else await asyncio.wait_for(speeches.get(), 2)
        await asyncio.wait_for(active.wait_for_playout(), 2)
        assert first.interrupted == (not continuing)
        assert not active.interrupted and speeches.empty()
        assert [m.text_content for m in active.chat_items if m.type == "message"] == [
            "First." if continuing else "Second."
        ]
        assert "response.cancel" not in provider.sent
        assert "end_text_input called after close" not in caplog.text
    finally:
        await session.aclose()
        await sync.aclose()
