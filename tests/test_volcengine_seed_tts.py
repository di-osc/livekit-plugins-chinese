import asyncio
import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest
from livekit.agents import APIError

from livekit.plugins.volcengine import SeedTTS


class Socket:
    def __init__(self, *, fail=False):
        self.closed = False
        self.sent = []
        self.replies = asyncio.Queue()
        self.fail = fail

    async def send_json(self, event):
        self.sent.append(event)
        if event["event"] == "init":
            self.replies.put_nowait({"event": "ready"})
        elif event["event"] == "close":
            if self.fail:
                self.replies.put_nowait(
                    {
                        "event": "error",
                        "error": {"code": "bad_voice", "message": "private"},
                    }
                )
                return
            self.replies.put_nowait(
                {
                    "event": "audio",
                    "audio": base64.b64encode(b"\x01\x00" * 480).decode(),
                }
            )
            self.replies.put_nowait(
                {"event": "final", "reason": "TTS_STREAM_FINAL_REASON_CLOSED"}
            )

    async def receive(self, timeout):
        reply = await asyncio.wait_for(self.replies.get(), 1)
        return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, json=lambda: reply)

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_seed_tts_pcm_and_close(streaming):
    ws = Socket()
    http = SimpleNamespace(ws_connect=AsyncMock(return_value=ws))
    tts = SeedTTS(api_key="test", http_session=http)
    try:
        if streaming:
            stream = tts.stream()
            stream.push_text("你")
            stream.push_text("好")
            stream.end_input()
        else:
            stream = tts.synthesize("你好")
        async with stream:
            frames = [audio.frame async for audio in stream]
        assert ws.sent[0]["output_format"] == {"format": "pcm", "sample_rate": 24000}
        assert "".join(e["content"] for e in ws.sent if e["event"] == "text") == "你好"
        assert ws.sent[-1]["event"] == "close" and ws.closed
        assert all(f.sample_rate == 24000 and f.num_channels == 1 for f in frames)
        pcm = b"".join(bytes(f.data) for f in frames)
        expected = b"\x01\x00" * 480
        # LiveKit may add a 10 ms silent end marker after a flush.
        assert pcm.startswith(expected)
        assert pcm[len(expected):] in (b"", bytes(480), bytes(960)), len(pcm)
    finally:
        await tts.aclose()


@pytest.mark.asyncio
async def test_seed_tts_provider_error_closes_without_replaying_text():
    ws = Socket(fail=True)
    http = SimpleNamespace(ws_connect=AsyncMock(return_value=ws))
    tts = SeedTTS(api_key="test", http_session=http)
    try:
        async with tts.stream() as stream:
            stream.push_text("private")
            stream.end_input()
            with pytest.raises(APIError, match="bad_voice") as exc:
                await anext(stream)
            assert "private" not in str(exc.value)
        assert ws.closed and http.ws_connect.await_count == 1
    finally:
        await tts.aclose()
