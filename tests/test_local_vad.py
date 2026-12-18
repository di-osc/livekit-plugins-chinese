import asyncio
from hashlib import sha256
from pathlib import Path
from threading import get_ident

import numpy as np
import pytest
from livekit import rtc
from livekit.agents import vad
from livekit.plugins import firered_vad, fsmn_vad


class _Model:
    def new_session(self):
        return _Session()

    def new_score_stream(self):
        return _ScoreStream()


class _ScoreStream:
    def __init__(self):
        self._session = _Session()

    def push(self, samples, sample_rate):
        index, scores, _ = self._session.push_with_scores(samples, sample_rate)
        return index, scores

    def finish(self):
        index, scores, _ = self._session.finish_with_scores()
        return index, scores


class _Session:
    def __init__(self):
        self._thread = get_ident()
        self._index = 0

    def push_with_scores(self, samples, sample_rate):
        assert get_ident() == self._thread
        assert sample_rate == 16000
        first = self._index
        scores = [
            0.95 if max(samples[start : start + 160]) > 0.1 else 0.01
            for start in range(0, len(samples) - 159, 160)
        ]
        self._index += len(scores)
        return first, scores, []

    def finish_with_scores(self):
        assert get_ident() == self._thread
        index = self._index
        self._index = 0
        return index, [], []


def _frame(samples, amplitude=0, sample_rate=16000, channels=1):
    pcm = np.full(samples * channels, amplitude, dtype=np.int16)
    return rtc.AudioFrame(pcm.tobytes(), sample_rate, channels, samples)


async def _event(stream, kind):
    async def find():
        async for event in stream:
            if event.type == kind:
                return event
        pytest.fail(f"stream closed before {kind}")

    return await asyncio.wait_for(find(), 5)


@pytest.fixture(params=[(firered_vad, "FireRedVadModel"), (fsmn_vad, "FsmnVadModel")])
def detector(monkeypatch, request):
    plugin, model_name = request.param
    monkeypatch.setattr(
        plugin.vad,
        model_name,
        type("TestModel", (), {"from_pretrained": staticmethod(lambda _: _Model())}),
    )
    return plugin.VAD.load(
        min_speech_duration=0.03,
        min_silence_duration=0.04,
        prefix_padding_duration=0.02,
    )


@pytest.mark.asyncio
async def test_start_precedes_silence_and_flush_resets_state(detector):
    stream = detector.stream()
    try:
        stream.push_frame(_frame(320))
        stream.push_frame(_frame(640, 8000))
        start = await _event(stream, vad.VADEventType.START_OF_SPEECH)
        assert start.samples_index == 800
        assert start.speech_duration == pytest.approx(0.03)
        assert start.frames[0].samples_per_channel == 800

        stream.flush()
        end = await _event(stream, vad.VADEventType.END_OF_SPEECH)
        assert end.samples_index == 960

        stream.push_frame(_frame(640, 8000))
        resumed = await _event(stream, vad.VADEventType.START_OF_SPEECH)
        assert resumed.samples_index == 1440
        assert resumed.frames[0].samples_per_channel == 480

        stream.push_frame(_frame(640))
        end = await _event(stream, vad.VADEventType.END_OF_SPEECH)
        assert end.raw_accumulated_silence == pytest.approx(0.04)
        assert not end.speaking
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_streams_do_not_share_speech_state(detector):
    first, second = detector.stream(), detector.stream()
    try:
        first.push_frame(_frame(640, 8000))
        second.push_frame(_frame(640))
        await _event(first, vad.VADEventType.START_OF_SPEECH)
        second.end_input()
        events = [e async for e in second]
        assert len(events) == 4
        assert all(e.type == vad.VADEventType.INFERENCE_DONE for e in events)
    finally:
        await asyncio.gather(first.aclose(), second.aclose())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "plugin,resources_sha256",
    [
        (
            firered_vad,
            {
                "model.pth.tar": "ec88a8ae8ac5f004cdbd20c1eac4a9e9d12067c3d51ac5b141afa1f921fb59c9",
                "cmvn.ark": "c87f6f13edf0f0ec7535ddfc9cc3387d9268cb234b70182d566c5e2edf3ca473",
            },
        ),
        (
            fsmn_vad,
            {
                "model.pt": "b3be75be477f0780277f3bae0fe489f48718f585f3a6e45d7dd1fbb1a4255fc5",
                "am.mvn": "6820fef9687708c4fc3fab2530179c8fcea6262daa25514380056cd8f6eb1754",
            },
        ),
    ],
)
async def test_packaged_model_processes_stereo_silence(plugin, resources_sha256):
    resources = Path(plugin.__file__).with_name("resources")
    for filename, digest in resources_sha256.items():
        assert sha256((resources / filename).read_bytes()).hexdigest() == digest
    stream = plugin.VAD.load().stream()
    try:
        for _ in range(10):
            stream.push_frame(_frame(960, sample_rate=48000, channels=2))
        stream.end_input()
        events = [e async for e in stream]
        assert events
        assert all(e.type == vad.VADEventType.INFERENCE_DONE for e in events)
        assert all(0 <= e.probability < 0.5 for e in events)
        assert [e.samples_index for e in events] == list(
            range(160, 160 * (len(events) + 1), 160)
        )
        assert all(e.frames[0].sample_rate == 16000 for e in events)
    finally:
        await stream.aclose()


@pytest.mark.asyncio
async def test_firered_observer_tracks_onset(monkeypatch):
    monkeypatch.setattr(
        firered_vad.vad,
        "FireRedVadModel",
        type("TestModel", (), {"from_pretrained": staticmethod(lambda _: _Model())}),
    )
    detector = firered_vad.VAD.load(min_speech_duration=0.03, min_silence_duration=0.04)
    observed = []
    detector.observe = lambda ev, at: observed.append((ev, at))
    stream = detector.stream()
    try:
        stream.push_frame(_frame(320))
        stream.push_frame(_frame(640, 8000))
        start = await _event(stream, vad.VADEventType.START_OF_SPEECH)
        assert observed[-1][0] is start
        assert observed[-1][1] is not None
    finally:
        await stream.aclose()
