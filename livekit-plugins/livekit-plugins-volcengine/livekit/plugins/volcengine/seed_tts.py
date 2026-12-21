"""将火山 SeedTTS 3.0 的双向文本流接入 LiveKit 语音合成节点。"""

import asyncio
import base64
import math
import uuid
from collections.abc import Iterator
from time import monotonic

import aiohttp
from aiohttp.helpers import ceil_timeout
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    tts,
    utils,
)
from livekit.agents.voice.events import SpeechCreatedEvent
from livekit.agents.voice.io import TimedString

_VOICE = "multi_male_kailangdidi_v3_uranus_bigtts"
_EARLY_FLUSH_AFTER_S = 0.25
_PAUSES = ("，", "。", "！", "？", "；")


async def _close(ws: aiohttp.ClientWebSocketResponse) -> None:
    if not ws.closed:
        await ws.close()


async def _receive(ws: aiohttp.ClientWebSocketResponse, timeout: float) -> dict:
    msg = await ws.receive(timeout=timeout)
    if msg.type != aiohttp.WSMsgType.TEXT:
        raise APIConnectionError("火山 TTS 在返回完整音频前断开")
    data = msg.json()
    if data.get("event") == "error":
        # 服务端 message 可能包含待合成的文本，只记录错误码。
        code = data.get("error", {}).get("code", "unknown")
        raise APIError(f"火山 TTS 合成失败 ({code})", retryable=False)
    return data


class SeedTTS(tts.TTS):
    """SeedTTS 3.0。每个连接只合成一段，允许在 LLM 生成期间提前握手。"""

    def __init__(
        self,
        *,
        api_key: str,
        voice: str = _VOICE,
        enable_timestamps: bool = False,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=True, aligned_transcript=enable_timestamps
            ),
            sample_rate=24000,
            num_channels=1,
        )
        if (
            not voice
            or not all(c.isalnum() or c in "_-." for c in voice)
            or voice in (".", "..")
        ):
            raise ValueError("invalid voice ID")
        self._url = f"wss://voice.cn-beijing.volces.com/api/v3/text-to-speech/{voice}/streaming-input"
        self._api_key = api_key
        self._http_session = http_session
        self._pool = utils.ConnectionPool[aiohttp.ClientWebSocketResponse](
            connect_cb=self._connect,
            close_cb=_close,
            max_session_duration=5,
        )

    @property
    def model(self) -> str:
        return "doubao-seed-tts-3.0"

    @property
    def provider(self) -> str:
        return "volcengine"

    def prepare_reply(self, event: SpeechCreatedEvent) -> None:
        # say 播放本地欢迎语、口头禅等录音，不需要云端连接。
        if event.source == "generate_reply":
            self._pool.prewarm()

    async def _connect(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        http = self._http_session or utils.http_context.http_session()
        async with ceil_timeout(timeout, ceil_threshold=float("inf")):
            ws = await http.ws_connect(
                self._url,
                headers={"X-Api-Key": self._api_key, "X-Request-Id": str(uuid.uuid4())},
            )
            try:
                await ws.send_json(
                    {
                        "event": "init",
                        "model_id": self.model,
                        **(
                            {"enable_subtitle": True}
                            if self.capabilities.aligned_transcript
                            else {}
                        ),
                        "output_format": {
                            "format": "pcm",
                            "sample_rate": self.sample_rate,
                        },
                    }
                )
                if (await _receive(ws, timeout)).get("event") != "ready":
                    raise APIConnectionError("火山 TTS 未返回 ready")
                return ws
            except BaseException:
                await ws.close()
                raise

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.SynthesizeStream:
        return _Stream(tts=self, conn_options=conn_options)

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> tts.ChunkedStream:
        return self._synthesize_with_stream(text, conn_options=conn_options)

    async def aclose(self) -> None:
        await self._pool.aclose()


class _Stream(tts.SynthesizeStream):
    _tts: SeedTTS

    def push_text(self, token: str) -> None:
        # 从第一段输入计时，首帧延迟包含尚未完成的握手。
        if token:
            self._mark_started()
        super().push_text(token)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = str(uuid.uuid4())
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._tts.sample_rate,
            num_channels=self._tts.num_channels,
            mime_type="audio/pcm",
            frame_size_ms=20,
            stream=True,
        )
        async for first in self._input_ch:
            if isinstance(first, str):
                break
        else:
            return

        try:
            ws = await self._tts._pool.get(timeout=self._conn_options.timeout)
            try:
                output_emitter.start_segment(segment_id=request_id)
                self._can_flush_early = True
                send = asyncio.create_task(self._send(ws, first))
                receive = asyncio.create_task(self._read_audio(ws, output_emitter))
                try:
                    await asyncio.gather(send, receive)
                finally:
                    send.cancel()
                    receive.cancel()
                    await asyncio.gather(send, receive, return_exceptions=True)
                output_emitter.end_segment()
            finally:
                # close 提交文本后该连接不可复用，打断时也要立即断开。
                self._tts._pool.remove(ws)
                await ws.close()
        except asyncio.TimeoutError:
            raise APITimeoutError("火山 TTS 请求超时") from None
        except aiohttp.WSServerHandshakeError as exc:
            raise APIStatusError("火山 TTS 握手失败", status_code=exc.status) from None
        except (aiohttp.ClientError, OSError, ValueError, KeyError):
            raise APIConnectionError("火山 TTS 连接或音频数据异常") from None

    async def _send(self, ws: aiohttp.ClientWebSocketResponse, token: str) -> None:
        flush_after = monotonic() + _EARLY_FLUSH_AFTER_S
        letters = 0
        while True:
            await ws.send_json({"event": "text", "content": token})
            # 短回复直接由 close 提交。持续出字但还没有音频时，趁下次
            # 等待模型的间隙提交一次，避免把“嗯，”等开场单独合成。
            if self._can_flush_early:
                letters += sum(char.isalpha() for char in token)
                if (
                    letters >= 2
                    and token.rstrip().endswith(_PAUSES)
                    and monotonic() >= flush_after
                    and self._input_ch.empty()
                    and not self._input_ch.closed
                ):
                    self._can_flush_early = False
                    await ws.send_json({"event": "flush"})
            chunk = await anext(self._input_ch, None)
            if not isinstance(chunk, str):
                break
            token = chunk
        await ws.send_json({"event": "close"})

    async def _read_audio(
        self, ws: aiohttp.ClientWebSocketResponse, emitter: tts.AudioEmitter
    ) -> None:
        while True:
            data = await _receive(ws, self._conn_options.timeout)
            if data["event"] == "audio":
                self._can_flush_early = False
                emitter.push(base64.b64decode(data["audio"], validate=True))
            elif (
                data["event"] == "alignment"
                and self._tts.capabilities.aligned_transcript
            ):
                # FLUSHED 后仍可能收到上一批字幕，直到 CLOSED 才结束。
                for token in _timestamps(data.get("words")):
                    emitter.push_timed_transcript(token)
            elif (
                data["event"] == "final"
                and data["reason"] == "TTS_STREAM_FINAL_REASON_CLOSED"
            ):
                return


def _timestamps(words: object) -> Iterator[TimedString]:
    if not isinstance(words, list):
        return
    for word in words:
        if not isinstance(word, dict):
            continue
        text = word.get("word")
        start, end = word.get("startTime"), word.get("endTime")
        if (
            isinstance(text, str)
            and text
            and type(start) in (int, float)
            and type(end) in (int, float)
            and 0 <= start <= end
            and math.isfinite(end)
        ):
            yield TimedString(text, start_time=start, end_time=end)
