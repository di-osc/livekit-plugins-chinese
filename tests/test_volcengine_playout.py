import asyncio
import base64
import json
from types import SimpleNamespace

import aiohttp
import pytest
from livekit import rtc
from livekit.agents import Agent, AgentSession, RunContext, function_tool, llm, vad
from livekit.agents.voice import SpeechHandle, io
from livekit.agents.voice.transcription import TranscriptSynchronizer
from livekit.plugins import volcengine
from livekit.plugins.volcengine.realtime import RealtimeSession


class Provider:
    def __init__(self):
        self.events = asyncio.Queue()
        self.sent = []
        self.tool_results = asyncio.Queue()
        self.cuts = asyncio.Queue()
        self.retrieves = asyncio.Queue()
        self.sessions = []

    def emit(self, kind, **fields):
        self.events.put_nowait({"type": kind, **fields})

    async def send_str(self, data):
        event = json.loads(data)
        kind = event["type"]
        self.sent.append(kind)
        if kind in ("session.create", "session.update"):
            self.sessions.append(event["session"])
        if kind == "conversation.item.truncate":
            self.cuts.put_nowait(event)
        if kind == "conversation.item.retrieve":
            self.retrieves.put_nowait(event)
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


class VoiceDetector:
    def __init__(self):
        self.events = asyncio.Queue()
        self.closed = False
        self.frames = 0

    def stream(self):
        return self

    def push_frame(self, frame):
        assert frame.sample_rate == 24000
        self.frames += 1

    def emit(self, kind, duration, probability=1.0):
        self.events.put_nowait(
            SimpleNamespace(
                type=kind,
                timestamp=duration,
                speech_duration=duration,
                probability=probability,
            )
        )

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self.events.get()

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boundary",
    [
        "done",
        "next_asr",
        "already_finished",
        "queued",
        "audio_done_only",
        "disabled",
        "text_before_audio",
        "no_start_events",
        "external",
    ],
)
async def test_seed_duplex_interrupt_and_truncate(monkeypatch, boundary):
    provider = Provider()

    async def connect(_session):
        return provider

    monkeypatch.setattr(RealtimeSession, "_create_ws_conn", connect)
    detector = VoiceDetector()
    model = volcengine.SeedDuplex(
        api_key="test",
        interruption_vad=None if boundary == "external" else detector,
        message_truncation=boundary != "disabled",
    )
    session = AgentSession(llm=model, turn_handling={"turn_detection": "realtime_llm"})
    speaker = BufferedSpeaker()

    def clear():
        speaker.cleared.set()
        speaker.on_playback_finished(playback_position=0.02, interrupted=True)

    monkeypatch.setattr(speaker, "clear_buffer", clear)
    session.output.audio = speaker
    model.bind_agent_session(session)
    handles = []
    session.on("speech_created", lambda e: handles.append(e.speech_handle))
    await session.start(Agent(instructions="Test"))
    rt = next(iter(model._sessions))
    emit = provider.emit
    try:
        old = bytes([1, 0]) * 480
        new = bytes([2, 0]) * 480
        if boundary == "no_start_events":
            emit("response.output_text.delta", response_id="old", delta="Old")
        else:
            emit("response.output_audio.started", response_id="old", question_id="q")
        emit("response.output_audio.delta", delta=base64.b64encode(old).decode())
        if boundary in {"already_finished", "audio_done_only", "queued"}:
            emit("response.output_audio.done", response_id="old")
        if boundary in {"already_finished", "queued"}:
            emit("response.done", response={"id": "old", "usage": {"input_tokens": 7}})
        assert await asyncio.wait_for(speaker.frames.get(), 2) == old
        if boundary == "queued":
            emit("response.output_audio.started", response_id="new")
            emit("response.output_audio.delta", delta=base64.b64encode(new).decode())
            await asyncio.sleep(0)
            assert rt._current_item.response_id == "new"
        first = handles[0]
        mid = rt._playing_audio[1].message_id
        assert mid != "old"
        rt.push_audio(rtc.AudioFrame.create(24000, 1, 480))
        assert rt.server_ready
        if boundary == "external":
            texts = []
            rt.retrieve_truncated_text = True
            rt.on(
                "volcengine_truncated_text", lambda mid, text: texts.append((mid, text))
            )
            rt.confirm_voice_interruption()
            assert not first.interrupted
            rt.mark_voice_start()
            rt.confirm_voice_interruption()
            rt.confirm_voice_interruption()
        else:
            assert detector.frames == 1
            detector.emit(vad.VADEventType.START_OF_SPEECH, 0.064)
            detector.emit(vad.VADEventType.INFERENCE_DONE, 0.16, 0.01)
            detector.emit(vad.VADEventType.END_OF_SPEECH, 0.2)
            await asyncio.sleep(0)
            assert not first.interrupted
            detector.emit(vad.VADEventType.START_OF_SPEECH, 0.064)
            detector.emit(vad.VADEventType.INFERENCE_DONE, 0.16)
        await asyncio.wait_for(first.wait_for_playout(), 2)
        assert first.interrupted and speaker.cleared.is_set()
        assert provider.sent.count("response.cancel") == (
            boundary not in {"already_finished", "audio_done_only", "queued"}
        )
        if boundary not in {"already_finished", "queued"}:
            assert provider.cuts.empty()
            if boundary not in {"next_asr", "audio_done_only"}:
                emit("response.canceled")
            emit("response.output_audio.delta", delta=base64.b64encode(old).decode())
            emit("response.output_audio.done", response_id="old")
            if boundary != "next_asr":
                emit("response.done", usage={"input_tokens": 7})
        emit("conversation.item.input_audio_transcription.started", item_id="next")
        if boundary != "disabled":
            cut = await asyncio.wait_for(provider.cuts.get(), 2)
            assert cut["item_id"] == "old"
            assert cut["audio_end_ms"] == 20 and cut["content_index"] == 0
            rt.truncate(message_id=mid, modalities=["audio"], audio_end_ms=1)
            assert provider.retrieves.empty()
            if boundary == "external":
                row = {
                    "id": "old",
                    "role": "assistant",
                    "content": [{"text": "完整回复"}],
                }
                emit("conversation.item.retrieved", items=[row])
            emit("conversation.item.truncated")
            if boundary == "external":
                request = await asyncio.wait_for(provider.retrieves.get(), 2)
                assert request["items"] == [{"id": "old"}]
                assert not texts
                cut_row = {**row, "content": [{"text": "已播"}]}
                for _ in range(2):
                    emit("conversation.item.retrieved", items=[cut_row])
        emit(
            "conversation.item.input_audio_transcription.completed",
            item_id="next",
            transcript="next",
        )
        if boundary in {"text_before_audio", "no_start_events"}:
            emit("response.output_text.delta", response_id="new", delta="Next")
        if boundary == "text_before_audio":
            # A new transcript can arrive before the last anonymous audio
            # packet of the canceled reply. It is not an audio boundary.
            emit("response.output_audio.delta", delta=base64.b64encode(old).decode())
        if boundary not in {"no_start_events", "queued"}:
            emit("response.output_audio.started", response_id="new")
        if boundary == "next_asr":
            emit("response.canceled")
            emit("response.done", response={"id": "old", "usage": {"input_tokens": 7}})
        emit(
            "response.output_audio.delta",
            response_id="old",
            delta=base64.b64encode(old).decode(),
        )
        if boundary != "queued":
            emit("response.output_audio.delta", delta=base64.b64encode(new).decode())
        emit("response.output_audio.done", response_id="new")
        emit("response.done", response={"id": "new", "usage": {"input_tokens": 11}})
        assert await asyncio.wait_for(speaker.frames.get(), 2) == new
        await asyncio.wait_for(speaker.flushed.wait(), 2)
        speaker.on_playback_finished(playback_position=0.02, interrupted=False)
        await asyncio.wait_for(handles[-1].wait_for_playout(), 2)
        assert len(handles) == 2 and not handles[-1].interrupted
        assert provider.cuts.empty() and rt.usage.input_tokens == 18
    finally:
        await session.aclose()
        await model.aclose()
    assert not rt.server_ready
    if boundary == "external":
        assert texts == [(mid, "已播")]
    else:
        assert detector.closed
        assert provider.retrieves.empty()


def test_seed_duplex_voice_options():
    with pytest.raises(ValueError, match="min_interruption_duration"):
        volcengine.SeedDuplex(api_key="test", min_interruption_duration=-1)
    assert volcengine.SeedDuplex(api_key="test").capabilities.message_truncation
    text = volcengine.SeedDuplex(api_key="test", audio_output=False)
    assert not text.capabilities.message_truncation
    assert not volcengine.SeedRealtime(api_key="test").capabilities.message_truncation


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["protected", "unidentified", "late", "broken_vad"])
async def test_seed_duplex_ignores_unsafe_interruptions(monkeypatch, case):
    provider = Provider()

    async def connect(_session):
        return provider

    monkeypatch.setattr(RealtimeSession, "_create_ws_conn", connect)
    detector = VoiceDetector()
    model = volcengine.SeedDuplex(api_key="test", interruption_vad=detector)
    session = AgentSession(llm=model, turn_handling={"turn_detection": "realtime_llm"})
    speaker = BufferedSpeaker()
    session.output.audio = speaker
    model.bind_agent_session(session)
    await session.start(Agent(instructions="Test"))
    rt = next(iter(model._sessions))
    try:
        if case != "unidentified":
            provider.emit("response.output_audio.started", response_id="old")
        provider.emit(
            "response.output_audio.delta", delta=base64.b64encode(bytes(960)).decode()
        )
        await asyncio.wait_for(speaker.frames.get(), 2)
        speech = session.current_speech
        if case == "protected":
            speech.allow_interruptions = False
        if case == "broken_vad":

            def fail(frame):
                raise RuntimeError("detector error")

            monkeypatch.setattr(detector, "push_frame", fail)
        for _ in range(21 if case == "late" else 3):
            rt.push_audio(rtc.AudioFrame.create(24000, 1, 480))
        detector.emit(vad.VADEventType.START_OF_SPEECH, 0.064)
        detector.emit(vad.VADEventType.INFERENCE_DONE, 0.16)
        provider.emit("response.output_audio.done")
        provider.emit("response.done")
        await asyncio.wait_for(speaker.flushed.wait(), 2)
        speaker.on_playback_finished(playback_position=0.02, interrupted=False)
        await asyncio.wait_for(speech.wait_for_playout(), 2)
        assert not speech.interrupted
        assert "input_audio_buffer.append" in provider.sent
        assert "response.cancel" not in provider.sent
        assert provider.cuts.empty()
    finally:
        await session.aclose()
        await model.aclose()
    assert detector.closed


@pytest.mark.asyncio
async def test_seed_duplex_manual_cancel_and_truncate_error(monkeypatch, caplog):
    provider = Provider()
    ready = asyncio.Event()

    async def connect(_session):
        return provider

    monkeypatch.setattr(RealtimeSession, "_create_ws_conn", connect)
    model = volcengine.SeedDuplex(api_key="test")
    rt = model.session()
    monkeypatch.setattr(rt, "_on_session_ready", lambda ws: ready.set())
    generations = asyncio.Queue()
    rt.on("generation_created", generations.put_nowait)
    emit = provider.emit
    audio = base64.b64encode(bytes(960)).decode()
    try:
        await asyncio.wait_for(ready.wait(), 2)
        emit("response.output_text.delta", response_id="old", delta="Old")
        emit("response.output_audio.delta", delta=audio)
        first = await asyncio.wait_for(generations.get(), 2)
        msg = await first.message_stream.__anext__()
        rt.interrupt()
        rt.interrupt()
        for modalities, ms in [(["text"], 10), (["audio"], 0), (["audio"], 17)]:
            rt.truncate(
                message_id=msg.message_id, modalities=modalities, audio_end_ms=ms
            )
        emit("response.canceled")
        emit("response.output_audio.delta", delta=audio)
        emit("response.done", response_id="old")
        cut = await asyncio.wait_for(provider.cuts.get(), 2)
        assert cut["item_id"] == "old" and cut["audio_end_ms"] == 17
        assert provider.sent.count("response.cancel") == 1
        emit("error", error={"event_id": cut["event_id"]})
        emit(
            "response.function_call_arguments.done",
            response_id="tool",
            items=[{"call_id": "call", "name": "lookup", "arguments": "{}"}],
        )
        emit("response.done", response_id="tool")
        second = await asyncio.wait_for(generations.get(), 2)
        assert [call.name async for call in second.function_stream] == ["lookup"]
        assert "disabling it for this session" in caplog.text
        assert model.capabilities.message_truncation
        emit("response.output_audio.delta", response_id="new", delta=audio)
        emit("response.done", response_id="new")
        third = await asyncio.wait_for(generations.get(), 2)
        [msg] = [m async for m in third.message_stream]
        assert len([frame async for frame in msg.audio_stream]) == 1
        rt.truncate(message_id=msg.message_id, modalities=["audio"], audio_end_ms=10)
        emit("error", error={"event_id": "another", "message": "unrelated error"})
        with pytest.raises(RuntimeError, match="unrelated error"):
            await asyncio.wait_for(asyncio.shield(rt._main_atask), 2)
        assert provider.cuts.empty()
    finally:
        if not rt._main_atask.done():
            await model.aclose()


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


@pytest.mark.asyncio
@pytest.mark.parametrize("server_cancel", [True, False])
async def test_duplex_playback_position_before_response_done(
    monkeypatch, server_cancel
):
    provider = Provider()

    async def connect(_session):
        return provider

    monkeypatch.setattr(RealtimeSession, "_create_ws_conn", connect)
    rt = volcengine.SeedDuplex(api_key="test").session()
    ready = asyncio.Event()
    monkeypatch.setattr(rt, "_on_session_ready", lambda ws: ready.set())
    await asyncio.wait_for(ready.wait(), 2)
    generations = asyncio.Queue()
    rt.on("generation_created", generations.put_nowait)
    emit = provider.emit
    try:
        emit("response.output_audio.started", response_id="old")
        emit("response.output_audio.delta", delta="AQI=")
        generation = await asyncio.wait_for(generations.get(), 2)
        message = await generation.message_stream.__anext__()
        rt.truncate(
            message_id=message.message_id, modalities=["audio"], audio_end_ms=15
        )
        if server_cancel:
            emit("response.canceled", response_id="old")
            emit("response.output_audio.delta", delta="AQI=")
        emit("response.output_audio.done", response_id="old")
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(generation.message_stream.__anext__(), 2)
        assert provider.cuts.empty()
        emit("response.done", response_id="old", usage={"input_tokens": 3})
        cut = await asyncio.wait_for(provider.cuts.get(), 2)
        assert cut["item_id"] == "old" and cut["audio_end_ms"] == 15
        rt.interrupt()
        emit("response.output_audio.started", response_id="new")
        emit("response.output_audio.delta", delta="AwQ=")
        emit("response.done", response_id="new")
        new = await asyncio.wait_for(generations.get(), 2)
        [msg] = [m async for m in new.message_stream]
        assert [bytes(f.data) async for f in msg.audio_stream] == [bytes([3, 4])]
        assert generations.empty() and provider.cuts.empty()
        assert rt.usage.input_tokens == 3
        assert "response.cancel" not in provider.sent
    finally:
        await rt.aclose()


@pytest.mark.asyncio
async def test_seed_duplex_disconnect_clears_ready(monkeypatch):
    provider = Provider()
    ready = asyncio.Event()

    async def connect(_session):
        return provider

    monkeypatch.setattr(RealtimeSession, "_create_ws_conn", connect)
    monkeypatch.setattr(RealtimeSession, "_on_session_ready", lambda *_: ready.set())
    model = volcengine.SeedDuplex(api_key="test")
    rt = model.session()
    try:
        assert not rt.server_ready
        await asyncio.wait_for(ready.wait(), 2)
        assert rt.server_ready
        await provider.close()
        await asyncio.wait_for(rt._main_atask, 2)
        assert not rt.server_ready
    finally:
        await model.aclose()
