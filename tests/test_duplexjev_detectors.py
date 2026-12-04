import asyncio
import base64
import io
import logging
import time
import wave
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import WeakKeyDictionary

import numpy as np
import pytest
from aiohttp import ClientSession, web

from livekit import rtc
from livekit.agents import Agent, AgentSession, TurnHandlingOptions, llm, utils, vad
from livekit.agents.voice.audio_recognition import AudioRecognition
from livekit.agents.voice.endpointing import create_endpointing
from livekit.agents.voice.agent_activity import AgentActivity
from livekit.agents.voice.turn import (
    _StreamingTurnDetector,
    _StreamingTurnDetectorStream,
)
from livekit.agents.inference.interruption import (
    _AgentSpeechStartedSentinel,
    _OverlapSpeechStartedSentinel,
)
from livekit.plugins import duplexjev_detectors
from livekit.plugins.duplexjev_detectors import interruption, turn_detector
from livekit.plugins.duplexjev_detectors.client import (
    BARGE_IN_QUESTION,
    SAMPLE_RATE,
    InvalidGatewayResponse,
    decision_answer,
    http_session,
    wav16k,
)
from livekit.plugins.duplexjev_detectors.interruption import (
    _resolve_interruption_detection,
)
from livekit.plugins.duplexjev_detectors.turn_detector import (
    TURN_QUESTION,
    _ClassifiedTurnEvent,
)


def _pcm(seconds: float, amplitude: int = 8000) -> rtc.AudioFrame:
    samples = np.full(int(seconds * SAMPLE_RATE), amplitude, np.int16)
    return rtc.AudioFrame(samples.tobytes(), SAMPLE_RATE, 1, len(samples))


def _read_wav(data: bytes) -> tuple[int, int, np.ndarray]:
    with wave.open(io.BytesIO(data), "rb") as handle:
        pcm = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
        return handle.getframerate(), handle.getnchannels(), pcm


class _Message:
    def __init__(self, role: str, text: str) -> None:
        self.role = role
        self.text_content = text


class _Chat:
    def __init__(self, items: list[_Message]) -> None:
        self.items = items


class _Activity:
    def __init__(self, **kwargs: object) -> None:
        self._session = AgentSession()
        self._agent = Agent(instructions="test")
        self._text_only = False
        self.vad = object()
        self.allow_interruptions = True
        self._turn_detection = "stt"
        self.llm = None
        self.stt = object()
        self._rt_turn_detection_enabled = False
        for key, value in kwargs.items():
            setattr(self, key, value)


async def _serve(handler):
    app = web.Application()
    app.router.add_post("/v1/decide", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    sockets = site._server.sockets
    assert sockets
    port = sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


def test_http_client_lifetime_outside_worker() -> None:
    async def run():
        async with http_session() as owned:
            assert not owned.closed
        assert owned.closed

        async with utils.http_context.open() as job_client:
            async with http_session() as borrowed:
                assert borrowed is job_client
            assert not job_client.closed

            async with ClientSession() as injected:
                async with http_session(injected) as borrowed:
                    assert borrowed is injected
                assert not injected.closed

        return owned

    assert asyncio.run(run()) is not asyncio.run(run())


@pytest.mark.parametrize("probability", (None, True, float("nan"), -0.1, 1.1))
def test_invalid_gateway_probability(probability: object) -> None:
    response = {
        "answers": {"barge_in": {"answer": "yes", "probs": {"yes": probability}}}
    }
    with pytest.raises(InvalidGatewayResponse):
        decision_answer(response, BARGE_IN_QUESTION)


@pytest.fixture
def restore_resolver(monkeypatch):
    monkeypatch.setattr(interruption, "_detector", None)
    monkeypatch.setattr(interruption, "_session_bindings", WeakKeyDictionary())
    monkeypatch.setattr(interruption, "_standalone_audio", WeakKeyDictionary())
    for cls, names in (
        (
            AgentActivity,
            (
                "_resolve_interruption_detection",
                "on_start_of_speech",
                "on_overlap_speech",
                "on_backchannel_confirmed",
                "on_end_of_turn",
            ),
        ),
        (
            AudioRecognition,
            (
                "_run_eou_detection",
                "_clear_user_turn",
                "_push_audio",
                "_on_vad_event",
                "_on_end_of_agent_speech",
            ),
        ),
    ):
        for name in names:
            monkeypatch.setattr(cls, name, getattr(cls, name))


def test_turn_detector_matches_streaming_protocol() -> None:
    from livekit.plugins import duplexjev_detectors

    detector = duplexjev_detectors.TurnDetector(api_url="http://127.0.0.1:9")
    assert isinstance(detector, _StreamingTurnDetector)
    stream = detector.stream()
    assert isinstance(stream, _StreamingTurnDetectorStream)
    assert stream.prediction_timeout == 1.0
    assert detector.questions[0]["text"] == TURN_QUESTION["en"]["text"]


@pytest.mark.parametrize(
    "agent_starts,agent_ends,expected_amplitudes",
    [
        (None, None, [1000, 2000, 3000]),
        (10.5, 10.75, [3000]),
        (10.5, None, [3000]),
        (11.0, None, [1000, 2000, 3000]),
    ],
)
def test_turn_audio_window_on_user_speech_resumption(
    monkeypatch, agent_starts, agent_ends, expected_amplitudes
) -> None:
    now = 10.25
    monkeypatch.setattr(turn_detector, "time", SimpleNamespace(time=lambda: now))
    stream = duplexjev_detectors.TurnDetector(
        api_url="http://127.0.0.1:9", trim_silence=False
    ).stream()
    stream.push_audio(_pcm(0.25, 500))
    stream.push_audio(_pcm(0.25, 1000))
    stream.on_start_of_user_speech(10.0, new_turn=True)
    stream.on_end_of_user_speech(10.25)

    if agent_starts is not None:
        stream.on_start_of_agent_speech(agent_starts)
    if agent_ends is not None:
        stream.on_end_of_agent_speech(agent_ends)
    stream.push_audio(_pcm(0.5, 2000))
    stream.push_audio(_pcm(0.25, 3000))
    now = 11.0
    stream.on_start_of_user_speech(10.75, new_turn=False)

    assert np.unique(stream._window()).tolist() == expected_amplitudes


@pytest.mark.asyncio
async def test_predict_sends_audio_and_assistant_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from livekit.plugins import duplexjev_detectors

    seen: list[dict] = []

    async def decide(request: web.Request) -> web.Response:
        body = await request.json()
        seen.append(body)
        options = TURN_QUESTION["en"]["options"]
        return web.json_response(
            {
                "model": "DuplexJev-Fake",
                "ms": 42,
                "answers": {
                    "turn": {
                        "answer": options[0],
                        "probs": {options[0]: 0.8, options[2]: 0.1},
                    },
                },
            }
        )

    runner, url = await _serve(decide)
    client = ClientSession()
    try:
        caplog.set_level(logging.INFO, logger="livekit.plugins.duplexjev_detectors")
        answers: list[dict] = []
        detector = duplexjev_detectors.TurnDetector(
            api_url=url,
            http_session=client,
            on_answers=answers.append,
            trim_silence=False,
        )
        stream = detector.stream()
        stream.push_audio(_pcm(0.5))
        stream.on_start_of_user_speech(0.0, new_turn=True)
        event = await asyncio.wait_for(
            stream.predict(
                _Chat([_Message("assistant", "上一句"), _Message("user", "嗯")])
            ),
            2,
        )
        assert event.end_of_turn_probability == pytest.approx(0.9)
        assert event.inference_duration == pytest.approx(0.042)
        assert detector.model == "DuplexJev-Fake"
        assert detector.last_turn_class == "finished"
        turn_logs = [
            record for record in caplog.records if record.message == "duplexjev turn"
        ]
        assert turn_logs[-1].question == TURN_QUESTION["en"]["text"]
        assert turn_logs[-1].answer == TURN_QUESTION["en"]["options"][0]
        assert turn_logs[-1].turn_class == "finished"
        assert turn_logs[-1].probability == pytest.approx(0.9)
        assert turn_logs[-1].outcome == "predicted"
        assert turn_logs[-1].probabilities == {
            "finished": 0.8,
            "not_finished": 0.0,
            "backchannel": 0.1,
            "hesitating": 0.0,
        }
        assert answers[-1] == {
            "turn": {
                "answer": TURN_QUESTION["en"]["options"][0],
                "probs": {
                    TURN_QUESTION["en"]["options"][0]: 0.8,
                    TURN_QUESTION["en"]["options"][2]: 0.1,
                },
            }
        }
        assert seen[-1]["assistant_said"] == "上一句"
        assert seen[-1]["lang"] == "en"
        assert seen[-1]["questions"] == [TURN_QUESTION["en"]]
        assert event.backchannel_probability is None
        assert await stream.backchannel_threshold(None) is None
        rate, channels, pcm = _read_wav(base64.b64decode(seen[-1]["audio_b64"]))
        assert (rate, channels) == (SAMPLE_RATE, 1)
        assert len(pcm) == int(0.5 * SAMPLE_RATE)
        await stream.aclose()
    finally:
        await client.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_empty_predict_uses_fallback_without_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from livekit.plugins import duplexjev_detectors

    detector = duplexjev_detectors.TurnDetector(
        api_url="http://127.0.0.1:9", fallback_probability=0.25
    )
    stream = detector.stream()
    caplog.set_level(logging.INFO, logger="livekit.plugins.duplexjev_detectors")
    event = await stream.predict()
    assert event.end_of_turn_probability == pytest.approx(0.25)
    [result] = [
        record for record in caplog.records if record.message == "duplexjev turn"
    ]
    assert (result.outcome, result.reason, result.probability) == (
        "fallback",
        "empty_audio",
        0.25,
    )
    await stream.aclose()


@pytest.mark.asyncio
async def test_missing_gateway_probabilities_use_fallback(caplog) -> None:
    from livekit.plugins import duplexjev_detectors

    async def decide(request: web.Request) -> web.Response:
        body = await request.json()
        [question] = body["questions"]
        return web.json_response(
            {
                "answers": {
                    question["id"]: {"answer": question["options"][0], "probs": {}}
                }
            }
        )

    runner, url = await _serve(decide)
    turn = duplexjev_detectors.TurnDetector(api_url=url, fallback_probability=0.8)
    turn_stream = turn.stream()
    interruption_stream = duplexjev_detectors.InterruptionDetector(turn).stream()
    try:
        turn_stream.push_audio(_pcm(0.4))
        event = await asyncio.wait_for(turn_stream.predict(), 1)
        assert event.end_of_turn_probability == 0.8
        assert turn.last_turn_class is None

        interruption_stream.push_frame(_AgentSpeechStartedSentinel())
        interruption_stream.push_frame(_pcm(0.4))
        interruption_stream.push_frame(
            _OverlapSpeechStartedSentinel(speech_duration=0.4, started_at=1.0)
        )
        event = await asyncio.wait_for(anext(interruption_stream), 1)
        assert isinstance(event, interruption._VADFallback)
        assert not event.is_interruption
        assert [
            (record.message, record.outcome, record.reason)
            for record in caplog.records
            if record.message in ("duplexjev turn", "duplexjev interruption")
        ] == [
            ("duplexjev turn", "fallback", "invalid_response"),
            ("duplexjev interruption", "fallback", "invalid_response"),
        ]
    finally:
        await turn_stream.aclose()
        await interruption_stream.aclose()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_each_turn_request_gets_a_result_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from livekit.plugins import duplexjev_detectors

    async def unavailable(_request: web.Request) -> web.Response:
        return web.Response(status=503)

    runner, url = await _serve(unavailable)
    client = ClientSession()
    try:
        detector = duplexjev_detectors.TurnDetector(
            api_url=url, http_session=client, fallback_probability=0.25
        )
        stream = detector.stream()
        caplog.set_level(logging.INFO, logger="livekit.plugins.duplexjev_detectors")
        stream.push_audio(_pcm(0.4))
        cancelled = stream.predict()
        timed_out = stream.predict()
        stream.cancel_inference(timed_out=True)
        assert (await cancelled).end_of_turn_probability == 0.0
        assert (await timed_out).end_of_turn_probability == 0.0
        for _ in range(2):
            assert (await stream.predict()).end_of_turn_probability == 0.25
        await stream.aclose()

        results = [
            record for record in caplog.records if record.message == "duplexjev turn"
        ]
        assert [(r.request_id, r.outcome, r.reason) for r in results] == [
            (1, "cancelled", "superseded"),
            (2, "timeout", "endpointing_timeout"),
            (3, "fallback", "http_error"),
            (4, "fallback", "http_error"),
        ]
        assert len({r.stream_id for r in results}) == 1
        assert [r.http_status for r in results[2:]] == [503, 503]
    finally:
        await client.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_interruption_stream_reports_barge_in(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from livekit.plugins import duplexjev_detectors

    turn = duplexjev_detectors.TurnDetector(api_url="http://127.0.0.1:9")
    turn.set_assistant_said("我先说完")
    turn.set_user_transcript("我想问个事")
    detector = duplexjev_detectors.InterruptionDetector(turn, threshold=0.5)

    async def classify(
        pcm: np.ndarray, *, assistant_said: str
    ) -> tuple[float, str, float]:
        assert len(pcm) > 0
        assert wav16k(pcm).startswith(b"RIFF")
        assert assistant_said == "我先说完"
        return 0.8, "yes", 30.0

    detector.classify = classify  # type: ignore[method-assign]
    caplog.set_level(logging.INFO, logger="livekit.plugins.duplexjev_detectors")
    stream = detector.stream()
    stream.push_frame(_AgentSpeechStartedSentinel())
    stream.push_frame(_pcm(0.4))
    stream.push_frame(
        _OverlapSpeechStartedSentinel(speech_duration=0.4, started_at=0.0)
    )
    event = await asyncio.wait_for(anext(stream), 2)
    assert event.is_interruption
    assert event.probability == pytest.approx(0.8)
    interruption_logs = [
        record
        for record in caplog.records
        if record.message == "duplexjev interruption"
    ]
    assert interruption_logs[-1].answer == "yes"
    assert interruption_logs[-1].outcome == "predicted"
    assert interruption_logs[-1].is_interruption is True
    assert interruption_logs[-1].probability == pytest.approx(0.8)
    assert interruption_logs[-1].question == BARGE_IN_QUESTION["text"]
    assert interruption_logs[-1].agent_said == "我先说完"
    assert interruption_logs[-1].user_said == "我想问个事"
    assert event.prediction_duration == pytest.approx(0.03)
    assert event.num_requests == 1
    [decision] = [
        record
        for record in caplog.records
        if record.message == "duplexjev interruption decision"
    ]
    assert (decision.decision, decision.reason) == ("interrupt", "model")
    assert decision.stream_id == interruption_logs[-1].stream_id
    assert decision.overlap_started_at == interruption_logs[-1].overlap_started_at
    await stream.aclose()


@pytest.mark.asyncio
async def test_install_replaces_resolver(restore_resolver: None) -> None:
    from livekit.plugins import duplexjev_detectors

    turn = duplexjev_detectors.TurnDetector(api_url="http://127.0.0.1:9")
    detector = duplexjev_detectors.InterruptionDetector(turn)
    duplexjev_detectors.install(detector)

    assert _resolve_interruption_detection(_Activity()) is detector
    assert _resolve_interruption_detection(_Activity(vad=None)) is None
    assert _resolve_interruption_detection(_Activity(_turn_detection="manual")) is None
    assert _resolve_interruption_detection(_Activity(stt=None)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("vad_mode_owner", ("session", "agent"))
async def test_explicit_vad_mode_takes_precedence(
    restore_resolver: None, vad_mode_owner: str
) -> None:
    from livekit.plugins import duplexjev_detectors

    vad_mode = {"mode": "vad"}
    session = AgentSession(
        turn_handling={
            "interruption": duplexjev_detectors.interruption_options(
                **(vad_mode if vad_mode_owner == "session" else {}),
            ),
        },
    )
    agent = Agent(
        instructions="test",
        turn_handling={"interruption": vad_mode} if vad_mode_owner == "agent" else {},
    )
    activity = _Activity(_session=session, _agent=agent)

    assert AgentActivity._resolve_interruption_detection(activity) is None
    assert session not in interruption._session_bindings


@pytest.mark.asyncio
async def test_install_uses_session_turn_detector_and_tracks_context(
    restore_resolver: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from livekit.plugins import duplexjev_detectors

    turn = duplexjev_detectors.TurnDetector(api_url="http://127.0.0.1:9")
    session = AgentSession(turn_handling={"turn_detection": turn})
    set_assistant_said = Mock(wraps=turn.set_assistant_said)
    monkeypatch.setattr(turn, "set_assistant_said", set_assistant_said)

    duplexjev_detectors.install(session=session)
    duplexjev_detectors.install(session=session)

    detector = _resolve_interruption_detection(_Activity(_session=session))
    assert isinstance(detector, duplexjev_detectors.InterruptionDetector)
    assert detector._turn is turn
    session.emit(
        "conversation_item_added",
        SimpleNamespace(item=_Message("assistant", "Hello")),
    )
    session.emit("user_input_transcribed", SimpleNamespace(transcript="Hi"))
    set_assistant_said.assert_called_once_with("Hello")
    assert turn.assistant_said == "Hello"
    assert turn.last_user_transcript == "Hi"


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_turn_detector", (False, True))
async def test_turn_handling_configures_duplexjev(
    restore_resolver: None, custom_turn_detector: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from livekit.plugins import duplexjev_detectors

    options: TurnHandlingOptions = {
        "endpointing": {"max_delay": 1.25},
        "interruption": duplexjev_detectors.interruption_options(
            backchannel_boundary=(0.0, 0.0),
        ),
        "turn_detection": "vad",
    }
    if custom_turn_detector:
        options["turn_detection"] = duplexjev_detectors.TurnDetector(
            api_url="http://127.0.0.1:8420"
        )

    session = AgentSession(turn_handling=options)
    activity = _Activity(_session=session)
    detector = AgentActivity._resolve_interruption_detection(activity)

    assert isinstance(detector, duplexjev_detectors.InterruptionDetector)
    turn = detector._turn
    assert isinstance(turn, duplexjev_detectors.TurnDetector)
    assert session.turn_detection == (turn if custom_turn_detector else "vad")
    assert session.options.turn_handling["endpointing"]["max_delay"] == 1.25
    assert session.options.interruption["backchannel_boundary"] == (0.0, 0.0)
    assert AgentActivity._resolve_interruption_detection(activity) is detector
    session.emit(
        "conversation_item_added", SimpleNamespace(item=_Message("assistant", "Hello"))
    )
    assert turn.assistant_said == "Hello"

    original_resolver = Mock()
    monkeypatch.setattr(interruption, "_original_resolver", original_resolver)
    other_activity = _Activity()
    assert AgentActivity._resolve_interruption_detection(other_activity) is (
        original_resolver.return_value
    )
    original_resolver.assert_called_once_with(other_activity)


@pytest.mark.asyncio
async def test_barge_in_sends_one_english_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from livekit.plugins import duplexjev_detectors

    seen = []

    async def decide(request: web.Request) -> web.Response:
        seen.append(await request.json())
        return web.json_response(
            {
                "answers": {"barge_in": {"answer": "yes", "probs": {"yes": 0.8}}},
                "ms": 30,
            }
        )

    runner, url = await _serve(decide)
    client = ClientSession()
    caplog.set_level(logging.INFO, logger="livekit.plugins.duplexjev_detectors")
    try:
        turn = duplexjev_detectors.TurnDetector(api_url=url, http_session=client)
        turn.set_assistant_said("我先说完")
        detector = duplexjev_detectors.InterruptionDetector(turn)
        result = await detector.classify(np.full(800, 8000, np.int16))
        assert result == (0.8, "yes", 30)
        assert seen[0]["lang"] == "en"
        assert seen[0]["assistant_said"] == "我先说完"
        assert seen[0]["questions"] == [BARGE_IN_QUESTION]

        stream = detector.stream()
        try:
            stream.push_frame(_AgentSpeechStartedSentinel())
            stream.push_frame(
                _OverlapSpeechStartedSentinel(speech_duration=0.0, started_at=1.0)
            )
            await asyncio.sleep(0)
            turn.set_assistant_said("新上下文")
            stream.push_frame(_pcm(0.4))
            assert (await asyncio.wait_for(anext(stream), 1)).is_interruption
            [prediction] = [
                record
                for record in caplog.records
                if record.message == "duplexjev interruption"
            ]
            assert seen[1]["assistant_said"] == prediction.agent_said == "我先说完"
        finally:
            await stream.aclose()
    finally:
        await client.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_session_installation_does_not_replace_the_process_default(
    restore_resolver,
) -> None:
    from livekit.plugins import duplexjev_detectors

    default = duplexjev_detectors.InterruptionDetector(
        duplexjev_detectors.TurnDetector()
    )
    local = duplexjev_detectors.InterruptionDetector(duplexjev_detectors.TurnDetector())
    first = _Activity()
    second = _Activity()
    duplexjev_detectors.install(default)
    duplexjev_detectors.install(local, session=first._session)
    duplexjev_detectors.install(local, session=first._session)

    assert _resolve_interruption_detection(first) is local
    assert _resolve_interruption_detection(second) is default
    first._session.emit("close", None)
    assert _resolve_interruption_detection(first) is default

    with pytest.raises(ValueError, match="requires an AgentSession"):
        duplexjev_detectors.install(local, preserve_backchannel_audio=True)
    with pytest.raises(ValueError, match="configure a DuplexJev TurnDetector"):
        duplexjev_detectors.install(session=second._session)


def _realtime_activity(
    *,
    timeout: float = 1.0,
    preserve: bool = True,
    mode: str = "vad",
    skip_backchannel: bool = False,
    turn: duplexjev_detectors.TurnDetector | None = None,
    interruption_mode: str | None = None,
):
    model = llm.RealtimeModel(
        capabilities=llm.RealtimeCapabilities(
            message_truncation=True,
            turn_detection=False,
            user_transcription=True,
            auto_tool_reply_generation=False,
            audio_output=True,
            manual_function_calls=False,
        )
    )
    vad_model = SimpleNamespace(capabilities=vad.VADCapabilities(update_interval=0.02))
    turn = turn or duplexjev_detectors.TurnDetector(prediction_timeout=timeout)
    detector = duplexjev_detectors.InterruptionDetector(turn)
    session = AgentSession(
        llm=model,
        vad=vad_model,
        turn_handling={
            "turn_detection": mode,
            "endpointing": {"min_delay": 0.01},
            "interruption": duplexjev_detectors.interruption_options(
                detector=detector,
                preserve_backchannel_audio=preserve,
                skip_reply_on_backchannel=skip_backchannel,
                backchannel_boundary=(0.0, 0.0),
                resume_false_interruption=False,
                **({"mode": interruption_mode} if interruption_mode else {}),
            ),
        },
    )
    activity = AgentActivity(Agent(instructions="test"), session)
    activity._scheduling_paused = False
    activity._rt_session = Mock()
    activity._generate_reply = Mock(return_value=SimpleNamespace(id="next"))
    activity._interrupt_background_speeches = Mock(return_value=[])
    recognition = AudioRecognition(
        session,
        hooks=activity,
        stt=None,
        vad=vad_model,
        interruption_detection=activity._interruption_detector,
        endpointing=create_endpointing(activity.endpointing_opts),
        turn_detection=activity._turn_detection,
    )
    activity._audio_recognition = recognition
    recognition._update_interruption_detection(activity._interruption_detector)
    return activity, recognition, detector


def _vad_event(event_type: vad.VADEventType) -> vad.VADEvent:
    return vad.VADEvent(
        type=event_type,
        samples_index=0,
        timestamp=time.time(),
        speech_duration=0,
        silence_duration=0,
    )


async def _start_overlap(
    activity: AgentActivity, recognition: AudioRecognition, duration: float = 0.2
) -> None:
    recognition._on_start_of_agent_speech(started_at=time.time())
    activity.interruption_by_audio_activity_enabled = False
    started = _vad_event(vad.VADEventType.START_OF_SPEECH)
    started.inference_duration = duration
    await recognition._on_vad_event(started)


async def _finish_eou(activity: AgentActivity, recognition: AudioRecognition) -> None:
    while task := recognition._end_of_turn_task:
        await asyncio.wait_for(asyncio.shield(task), timeout=1)
        if task is recognition._end_of_turn_task:
            break
    if activity._user_turn_completed_atask is not None:
        await asyncio.wait_for(
            asyncio.shield(activity._user_turn_completed_atask), timeout=1
        )


def _use_editable_audio(activity: AgentActivity, recognition: AudioRecognition) -> None:
    recognition._vad_ch = utils.aio.Chan()
    session = activity._rt_session
    session.audio_input_position = 0.0
    session.discard_audio_range.return_value = True

    def push(frame: rtc.AudioFrame) -> None:
        session.audio_input_position += frame.duration

    session.push_audio.side_effect = push


def _push_realtime_audio(
    activity: AgentActivity, recognition: AudioRecognition, frame: rtc.AudioFrame
) -> None:
    activity._rt_session.push_audio(frame)
    recognition._push_audio(frame)


async def _advance_vad(
    recognition: AudioRecognition,
    frame: rtc.AudioFrame,
    *,
    sample_index: int,
    event_type: vad.VADEventType,
) -> None:
    inference = _vad_event(vad.VADEventType.INFERENCE_DONE)
    inference.samples_index = sample_index
    inference.frames = [frame]
    await recognition._on_vad_event(inference)
    event = _vad_event(event_type)
    event.samples_index = sample_index
    if event_type == vad.VADEventType.START_OF_SPEECH:
        event.speech_duration = frame.duration
    else:
        event.silence_duration = frame.duration
    await recognition._on_vad_event(event)


@pytest.mark.asyncio
@pytest.mark.parametrize("preserve", [True, False])
@pytest.mark.parametrize(
    "classification,skip_backchannel,resume,skipped",
    [
        ("backchannel", True, False, True),
        ("backchannel", False, False, False),
        ("finished", True, False, False),
        ("fallback", True, False, False),
        ("backchannel", True, True, False),
    ],
)
async def test_standalone_backchannel_gate(
    restore_resolver,
    caplog,
    classification,
    skip_backchannel,
    resume,
    skipped,
    preserve,
) -> None:
    classifications = iter([classification, "finished"])

    async def decide(_request):
        label = next(classifications)
        if label == "fallback":
            return web.Response(status=503)
        options = TURN_QUESTION["en"]["options"]
        answer = options[2 if label == "backchannel" else 0]
        return web.json_response(
            {
                "answers": {"turn": {"answer": answer, "probs": {answer: 0.99}}},
            }
        )

    runner, url = await _serve(decide)
    async with ClientSession() as client:
        turn = duplexjev_detectors.TurnDetector(api_url=url, http_session=client)
        activity, recognition, _ = _realtime_activity(
            turn=turn,
            preserve=preserve,
            skip_backchannel=skip_backchannel,
        )
        _use_editable_audio(activity, recognition)
        recognition._update_turn_detector(turn)
        stream = recognition._turn_detector_stream
        try:
            speech = _pcm(0.3)
            _push_realtime_audio(activity, recognition, speech)
            current_sample = speech.samples_per_channel
            await _advance_vad(
                recognition,
                speech,
                sample_index=current_sample,
                event_type=vad.VADEventType.START_OF_SPEECH,
            )
            prediction = stream.predict()
            recognition._turn_detector_prediction_fut = prediction
            await asyncio.wait_for(prediction, 1)
            if resume:
                resumed = _pcm(0.4)
                _push_realtime_audio(activity, recognition, resumed)
                current_sample += resumed.samples_per_channel
                await _advance_vad(
                    recognition,
                    resumed,
                    sample_index=current_sample,
                    event_type=vad.VADEventType.START_OF_SPEECH,
                )
                assert recognition._turn_detector_prediction_fut is None
                recognition._turn_detector_prediction_fut = stream.predict()
            with caplog.at_level(logging.INFO):
                silence = _pcm(0.25, amplitude=0)
                _push_realtime_audio(activity, recognition, silence)
                current_sample += silence.samples_per_channel
                await _advance_vad(
                    recognition,
                    silence,
                    sample_index=current_sample,
                    event_type=vad.VADEventType.END_OF_SPEECH,
                )
                await _finish_eou(activity, recognition)
            if skipped:
                activity._rt_session.discard_audio_range.assert_called_once_with(
                    0.0, pytest.approx(0.3)
                )
                activity._rt_session.clear_audio.assert_not_called()
                activity._rt_session.commit_audio.assert_not_called()
                activity._generate_reply.assert_not_called()
                assert "duplexjev standalone backchannel skipped" in caplog.text
                assert recognition._turn_detector_prediction_fut is None
                speech = _pcm(0.4)
                _push_realtime_audio(activity, recognition, speech)
                current_sample += speech.samples_per_channel
                await _advance_vad(
                    recognition,
                    speech,
                    sample_index=current_sample,
                    event_type=vad.VADEventType.START_OF_SPEECH,
                )
                recognition._turn_detector_prediction_fut = stream.predict()
                _push_realtime_audio(activity, recognition, silence)
                current_sample += silence.samples_per_channel
                await _advance_vad(
                    recognition,
                    silence,
                    sample_index=current_sample,
                    event_type=vad.VADEventType.END_OF_SPEECH,
                )
                await _finish_eou(activity, recognition)
                activity._rt_session.commit_audio.assert_called_once_with()
                activity._generate_reply.assert_called_once()
            else:
                activity._rt_session.discard_audio_range.assert_not_called()
                activity._rt_session.clear_audio.assert_not_called()
                activity._rt_session.commit_audio.assert_called_once_with()
                activity._generate_reply.assert_called_once()
        finally:
            await recognition._aclose()
            await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("overlaps_playout", [False, True])
async def test_backchannel_discard_respects_audio_and_playout_boundaries(
    restore_resolver, overlaps_playout: bool
) -> None:
    activity, recognition, _ = _realtime_activity(
        preserve=False,
        skip_backchannel=True,
        interruption_mode="vad",
    )
    _use_editable_audio(activity, recognition)
    speech = _pcm(0.2)
    silence = _pcm(0.25, amplitude=0)
    next_speech = _pcm(0.032, amplitude=4000)
    try:
        if overlaps_playout:
            recognition._on_start_of_agent_speech(started_at=time.time())
        _push_realtime_audio(activity, recognition, speech)
        if overlaps_playout:
            # Playout has already stopped when VAD delivers the delayed onset.
            recognition._on_end_of_agent_speech(ended_at=time.time())
        await _advance_vad(
            recognition,
            speech,
            sample_index=speech.samples_per_channel,
            event_type=vad.VADEventType.START_OF_SPEECH,
        )

        prediction = asyncio.get_running_loop().create_future()
        prediction.set_result(
            _ClassifiedTurnEvent(
                type="eot_prediction",
                end_of_turn_probability=0.99,
                last_speaking_time=time.time(),
                turn_class="backchannel",
                request_id=1,
            )
        )
        recognition._turn_detector_prediction_fut = prediction
        _push_realtime_audio(activity, recognition, silence)
        # The next frame reaches realtime ahead of the older VAD end event.
        _push_realtime_audio(activity, recognition, next_speech)
        await _advance_vad(
            recognition,
            silence,
            sample_index=speech.samples_per_channel + silence.samples_per_channel,
            event_type=vad.VADEventType.END_OF_SPEECH,
        )
        await _finish_eou(activity, recognition)
        activity._rt_session.clear_audio.assert_not_called()
        if overlaps_playout:
            activity._rt_session.discard_audio_range.assert_not_called()
            activity._rt_session.commit_audio.assert_called_once_with()
            activity._generate_reply.assert_called_once()
        else:
            activity._rt_session.discard_audio_range.assert_called_once_with(
                0.0, pytest.approx(speech.duration)
            )
            activity._rt_session.commit_audio.assert_not_called()
            activity._generate_reply.assert_not_called()
    finally:
        await recognition._aclose()


@pytest.mark.asyncio
async def test_confirmed_overlap_waits_and_preserves_input_and_playout(
    restore_resolver,
    caplog,
) -> None:
    caplog.set_level(logging.INFO, logger="livekit.plugins.duplexjev_detectors")
    activity, recognition, detector = _realtime_activity()
    current_speech = Mock(interrupted=False, allow_interruptions=True)
    activity._current_speech = current_speech
    called = asyncio.Event()
    settle = asyncio.Event()

    async def classify(_pcm, *, assistant_said):
        called.set()
        await settle.wait()
        return 0.02, "no", 30.0

    detector.classify = classify
    try:
        await _start_overlap(activity, recognition)
        recognition._push_audio(_pcm(0.2))
        await recognition._on_vad_event(_vad_event(vad.VADEventType.END_OF_SPEECH))
        await asyncio.wait_for(called.wait(), 1)
        assert recognition._end_of_turn_task.get_name() == "duplexjev_overlap_eou"
        assert recognition._agent_speaking
        assert activity._rt_session.mock_calls == []
        activity._generate_reply.assert_not_called()

        recognition._push_audio(_pcm(0.6, amplitude=0))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        settle.set()
        await _finish_eou(activity, recognition)
        assert recognition._agent_speaking
        assert activity._rt_session.mock_calls == []
        activity._generate_reply.assert_not_called()
        activity._interrupt_background_speeches.assert_not_called()
        current_speech.interrupt.assert_not_called()
        assert not recognition._overlap_in_current_turn
        [decision] = [
            record
            for record in caplog.records
            if record.message == "duplexjev interruption decision"
        ]
        [retained] = [
            record
            for record in caplog.records
            if record.message == "DuplexJev overlap backchannel retained"
        ]
        assert decision.decision == "backchannel"
        assert retained.overlap_started_at == decision.overlap_started_at

        activity._current_speech = None
        recognition._on_end_of_agent_speech(ended_at=time.time())
        await recognition._on_vad_event(_vad_event(vad.VADEventType.START_OF_SPEECH))
        recognition._push_audio(_pcm(0.7))
        await recognition._on_vad_event(_vad_event(vad.VADEventType.END_OF_SPEECH))
        await _finish_eou(activity, recognition)
        activity._rt_session.commit_audio.assert_called_once_with()
        activity._rt_session.clear_audio.assert_not_called()
        activity._generate_reply.assert_called_once()
    finally:
        await recognition._aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "probability,duration,interrupts", [(0.98, 0.4, True), (0.02, 0.6, False)]
)
async def test_overlap_real_turns_still_commit(
    restore_resolver, caplog, probability, duration, interrupts
):
    caplog.set_level(logging.INFO, logger="livekit.plugins.duplexjev_detectors")
    activity, recognition, detector = _realtime_activity()
    if interrupts:
        finished = asyncio.get_running_loop().create_future()
        finished.set_result(None)
        current_speech = Mock(interrupted=False, allow_interruptions=True)
        current_speech.interrupt.return_value = finished
        activity._current_speech = current_speech
    started = asyncio.Event()
    settle = asyncio.Event()

    async def classify(_pcm, *, assistant_said):
        started.set()
        await settle.wait()
        return probability, "yes" if interrupts else "no", 30.0

    detector.classify = classify
    try:
        await _start_overlap(activity, recognition, duration=duration)
        recognition._push_audio(_pcm(duration))
        await asyncio.wait_for(started.wait(), 1)
        await recognition._on_vad_event(_vad_event(vad.VADEventType.END_OF_SPEECH))
        settle.set()
        await _finish_eou(activity, recognition)
        activity._rt_session.commit_audio.assert_called_once_with()
        activity._rt_session.clear_audio.assert_not_called()
        activity._generate_reply.assert_called_once()
        [decision] = [
            record
            for record in caplog.records
            if record.message == "duplexjev interruption decision"
        ]
        assert decision.decision == ("interrupt" if interrupts else "keep_turn")
        assert activity._rt_session.start_user_activity.called is interrupts
        if interrupts:
            current_speech.interrupt.assert_called()
            activity._rt_session.interrupt.assert_called()
    finally:
        await recognition._aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True])
async def test_slow_overlap_cannot_discard_a_following_turn(
    restore_resolver, caplog, resume
):
    caplog.set_level(logging.INFO, logger="livekit.plugins.duplexjev_detectors")
    activity, recognition, detector = _realtime_activity(timeout=0.07)
    started = asyncio.Event()
    settle = asyncio.Event()

    async def classify(_pcm, *, assistant_said):
        started.set()
        await settle.wait()
        return 0.02, "no", None

    detector.classify = classify
    try:
        await _start_overlap(activity, recognition)
        recognition._push_audio(_pcm(0.2))
        await recognition._on_vad_event(_vad_event(vad.VADEventType.END_OF_SPEECH))
        await asyncio.wait_for(started.wait(), 1)
        waiting = recognition._end_of_turn_task
        if resume:
            resumed = _vad_event(vad.VADEventType.START_OF_SPEECH)
            resumed.inference_duration = 0.7
            await recognition._on_vad_event(resumed)
            with pytest.raises(asyncio.CancelledError):
                await waiting
            assert activity._rt_session.mock_calls == []
            recognition._push_audio(_pcm(0.7))
            await recognition._on_vad_event(_vad_event(vad.VADEventType.END_OF_SPEECH))
        await _finish_eou(activity, recognition)
        settle.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        activity._rt_session.commit_audio.assert_called_once_with()
        activity._rt_session.clear_audio.assert_not_called()
        activity._generate_reply.assert_called_once()
        assert recognition._interruption_detection is None
        assert any(
            r.message == "duplexjev interruption wait expired" for r in caplog.records
        )
    finally:
        await recognition._aclose()


@pytest.mark.asyncio
async def test_unenabled_session_still_clears_overlap(restore_resolver) -> None:
    _, enabled_recognition, _ = _realtime_activity()
    activity, recognition, detector = _realtime_activity(preserve=False)
    heard = asyncio.Event()
    activity._session.on("overlapping_speech", lambda _ev: heard.set())

    async def classify(_pcm, *, assistant_said):
        return 0.02, "no", None

    detector.classify = classify
    try:
        await _start_overlap(activity, recognition)
        recognition._push_audio(_pcm(0.2))
        await recognition._on_vad_event(_vad_event(vad.VADEventType.END_OF_SPEECH))
        await asyncio.wait_for(heard.wait(), timeout=1)
        await _finish_eou(activity, recognition)
        activity._rt_session.clear_audio.assert_called()
        activity._rt_session.commit_audio.assert_not_called()
        activity._generate_reply.assert_not_called()
    finally:
        await recognition._aclose()
        await enabled_recognition._aclose()


@pytest.mark.asyncio
async def test_agent_ending_first_releases_user_speech_to_normal_eou(
    restore_resolver,
    caplog,
) -> None:
    caplog.set_level(logging.INFO, logger="livekit.plugins.duplexjev_detectors")
    activity, recognition, detector = _realtime_activity()
    started = asyncio.Event()

    async def classify(_pcm, *, assistant_said):
        started.set()
        await asyncio.Future()

    detector.classify = classify
    try:
        await _start_overlap(activity, recognition)
        recognition._push_audio(_pcm(0.35))
        await asyncio.wait_for(started.wait(), timeout=1)
        recognition._on_end_of_agent_speech(ended_at=time.time())
        recognition._push_audio(_pcm(0.4))
        await recognition._on_vad_event(_vad_event(vad.VADEventType.END_OF_SPEECH))
        await _finish_eou(activity, recognition)
        activity._rt_session.commit_audio.assert_called_once_with()
        activity._rt_session.clear_audio.assert_not_called()
        activity._generate_reply.assert_called_once()
        [prediction] = [
            record
            for record in caplog.records
            if record.message == "duplexjev interruption"
        ]
        [decision] = [
            record
            for record in caplog.records
            if record.message == "duplexjev interruption decision"
        ]
        assert (prediction.outcome, prediction.reason) == ("cancelled", "agent_ended")
        assert (decision.decision, decision.reason) == ("undecided", "agent_ended")
    finally:
        await recognition._aclose()


@pytest.mark.asyncio
async def test_interruption_timeout_falls_back_to_native_vad(
    restore_resolver, caplog
) -> None:
    activity, recognition, detector = _realtime_activity()
    finished = asyncio.get_running_loop().create_future()
    finished.set_result(None)
    current_speech = Mock(interrupted=False, allow_interruptions=True)
    current_speech.interrupt.return_value = finished
    activity._current_speech = current_speech
    fallen_back = asyncio.Event()
    fall_back = activity._fallback_to_vad_interruption

    async def classify(_pcm, *, assistant_said):
        raise asyncio.TimeoutError

    def mark_fallback():
        fall_back()
        fallen_back.set()

    detector.classify = classify
    activity._fallback_to_vad_interruption = mark_fallback
    caplog.set_level(logging.INFO, logger="livekit.plugins.duplexjev_detectors")
    try:
        await _start_overlap(activity, recognition)
        recognition._push_audio(_pcm(0.4))
        await asyncio.wait_for(fallen_back.wait(), 1)
        activity._rt_session.interrupt.assert_not_called()
        activity._rt_session.clear_audio.assert_not_called()
        assert recognition._interruption_detection is None
        assert activity.interruption_by_audio_activity_enabled

        vad_result = _vad_event(vad.VADEventType.INFERENCE_DONE)
        vad_result.speech_duration = 0.4
        await recognition._on_vad_event(vad_result)
        activity._rt_session.interrupt.assert_not_called()

        vad_result.speech_duration = 0.6
        await recognition._on_vad_event(vad_result)
        activity._rt_session.interrupt.assert_called_once()

        [prediction, decision] = [
            record
            for record in caplog.records
            if record.message.startswith("duplexjev interruption")
        ]
        assert (prediction.outcome, prediction.reason) == (
            "fallback",
            "request_timeout",
        )
        assert prediction.fallback_to == "vad"
        assert (decision.decision, decision.reason) == (
            "vad_fallback",
            "request_timeout",
        )
    finally:
        await recognition._aclose()


@pytest.mark.asyncio
async def test_gateway_failure_releases_waiting_end_of_turn(restore_resolver) -> None:
    activity, recognition, detector = _realtime_activity()
    started = asyncio.Event()
    fail_request = asyncio.Event()

    async def classify(_pcm, *, assistant_said):
        started.set()
        await fail_request.wait()
        raise InvalidGatewayResponse("missing probabilities")

    detector.classify = classify
    try:
        await _start_overlap(activity, recognition)
        recognition._push_audio(_pcm(0.2))
        await recognition._on_vad_event(_vad_event(vad.VADEventType.END_OF_SPEECH))
        await asyncio.wait_for(started.wait(), 1)
        assert recognition._end_of_turn_task.get_name() == "duplexjev_overlap_eou"
        activity._rt_session.commit_audio.assert_not_called()

        fail_request.set()
        await _finish_eou(activity, recognition)
        assert recognition._interruption_detection is None
        activity._rt_session.clear_audio.assert_not_called()
        activity._rt_session.commit_audio.assert_called_once_with()
        activity._generate_reply.assert_called_once()
    finally:
        await recognition._aclose()
