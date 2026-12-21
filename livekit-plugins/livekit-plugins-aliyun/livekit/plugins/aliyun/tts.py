import asyncio
import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Optional

import aiohttp
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectOptions,
    APIStatusError,
    tts,
    utils,
)
from livekit.agents.voice.io import TimedString
from osc_data.text_stream import TextStreamSentencizer

from .log import logger

STREAM_EOS = "EOS"


@dataclass
class TTSOptions:
    api_key: str
    model: str
    # 语速，取值范围：0.5~2。
    rate: float
    # 音色
    voice: str
    # 合成音频的语速，取值范围：0.5~2。
    speech_rate: int
    # 合成音频的音量，取值范围：0~100。
    volume: int
    # 采样率，取值范围：8000, 16000, 22050, 24000, 44100, 48000
    sample_rate: int
    # 音调，取值范围：0.5~2。
    pitch: float = 1.0
    enable_timestamps: bool = False

    def get_ws_url(self) -> str:
        return "wss://dashscope.aliyuncs.com/api-ws/v1/inference"

    def get_ws_header(self) -> dict[str, str]:
        return {
            "Authorization": f"bearer {self.api_key}",
            "X-DashScope-DataInspection": "enable",
        }

    def get_run_task_params(self, task_id: str) -> dict:
        params = {
            "header": {
                "action": "run-task",
                "task_id": task_id,
                "streaming": "duplex",
            },
            "payload": {
                "task_group": "audio",
                "task": "tts",
                "function": "SpeechSynthesizer",
                "model": self.model,
                "parameters": {
                    "text_type": "PlainText",
                    "voice": self.voice,
                    "format": "pcm",
                    "sample_rate": self.sample_rate,
                    "volume": self.volume,
                    "rate": self.rate,
                    "pitch": self.pitch,
                },
                "input": {},
            },
        }
        if self.enable_timestamps:
            params["payload"]["parameters"]["word_timestamp_enabled"] = True
        return params

    def get_continue_task_params(self, text: str, task_id: str) -> dict:
        params = {
            "header": {
                "action": "continue-task",
                "task_id": task_id,
                "streaming": "duplex",
            },
            "payload": {
                "input": {
                    "text": text,
                }
            },
        }
        return params

    def get_finish_task_params(self, task_id: str) -> dict:
        params = {
            "header": {
                "action": "finish-task",
                "task_id": task_id,
                "streaming": "duplex",
            },
            "payload": {"input": {}},
        }
        return params


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        sample_rate: int = 24000,
        # 该模型和音色组合同时支持新加坡、中国（北京）。
        # CosyVoice 音色与模型版本绑定，不能跨版本混用。
        voice: str = "longanyang",
        model: str = "cosyvoice-v3-flash",
        speech_rate: int = 1,
        volume: int = 100,
        rate: float = 1.0,
        pitch: float = 1.0,
        enable_timestamps: bool = False,
        http_session: aiohttp.ClientSession | None = None,
        max_session_duration: float = 600,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(
                streaming=True, aligned_transcript=enable_timestamps
            ),
            sample_rate=sample_rate,
            num_channels=1,
        )
        api_key = api_key or os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY must be set")
        self._session = http_session
        self._opts = TTSOptions(
            model=model,
            api_key=api_key,
            voice=voice,
            speech_rate=speech_rate,
            volume=volume,
            sample_rate=sample_rate,
            rate=rate,
            pitch=pitch,
            enable_timestamps=enable_timestamps,
        )
        self._pool = utils.ConnectionPool[aiohttp.ClientWebSocketResponse](
            connect_cb=self._connect_ws,
            close_cb=self._close_ws,
            max_session_duration=max_session_duration,
            mark_refreshed_on_get=True,
        )

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = utils.http_context.http_session()

        return self._session

    async def _connect_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        session = self._ensure_session()
        url = self._opts.get_ws_url()
        headers = self._opts.get_ws_header()
        return await asyncio.wait_for(
            session.ws_connect(url, headers=headers),
            timeout=timeout,
        )

    async def _close_ws(self, ws: aiohttp.ClientWebSocketResponse):
        await ws.close()

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> tts.ChunkedStream:
        raise NotImplementedError

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> "SynthesizeStream":
        return SynthesizeStream(tts=self, opts=self._opts, conn_options=conn_options)


class SynthesizeStream(tts.SynthesizeStream):
    def __init__(
        self,
        *,
        tts: TTS,
        opts: TTSOptions,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ):
        super().__init__(tts=tts, conn_options=conn_options)
        self._opts = opts

    async def _run(self, emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        task_id = utils.shortuuid()
        emitter.initialize(
            request_id=request_id,
            sample_rate=self._opts.sample_rate,
            mime_type="audio/pcm",
            stream=True,
            num_channels=1,
            frame_size_ms=200,
        )
        started = asyncio.Event()

        async def _send_task(ws: aiohttp.ClientWebSocketResponse):
            await ws.send_json(self._opts.get_run_task_params(task_id=task_id))
            await started.wait()

            splitter = TextStreamSentencizer(remove_emoji=True)
            is_first_sentence = True
            start_time = time.perf_counter()
            async for token in self._input_ch:
                if isinstance(token, self._FlushSentinel):
                    sentences = splitter.flush()
                else:
                    sentences = splitter.push(text=token)
                for sentence in sentences:
                    if not sentence.strip():
                        continue
                    if is_first_sentence:
                        first_sentence_spend = time.perf_counter() - start_time
                        logger.info(
                            "llm first sentence",
                            extra={"spent": str(first_sentence_spend)},
                        )
                        is_first_sentence = False
                    logger.info("tts start", extra={"sentence": sentence})
                    await ws.send_json(
                        self._opts.get_continue_task_params(
                            text=sentence, task_id=task_id
                        )
                    )

            await ws.send_json(self._opts.get_finish_task_params(task_id=task_id))

        async def _recv_task(ws: aiohttp.ClientWebSocketResponse):
            seen = set()
            is_first_response = True
            start_time = time.perf_counter()
            while True:
                msg = await ws.receive()
                if msg.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                    aiohttp.WSMsgType.ERROR,
                ):
                    raise APIStatusError(
                        message="connection closed unexpectedly", retryable=True
                    )
                if msg.type == aiohttp.WSMsgType.BINARY:
                    if is_first_response:
                        elapsed_time = time.perf_counter() - start_time
                        logger.info(
                            "tts first response",
                            extra={"spent": round(elapsed_time, 4)},
                        )
                        is_first_response = False
                    emitter.push(data=msg.data)
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    msg_json = json.loads(msg.data)
                    header = msg_json.get("header") or {}
                    event = header.get("event")
                    if event == "task-started":
                        started.set()
                    elif event == "result-generated" and self._opts.enable_timestamps:
                        output = (msg_json.get("payload") or {}).get("output") or {}
                        sentence = output.get("sentence") or {}
                        # 同一句的中间结果和结束事件可能包含相同的字。
                        for token in _timestamps(sentence.get("words")):
                            key = (
                                sentence.get("index"),
                                token.start_time,
                                token.end_time,
                                str(token),
                            )
                            if key not in seen:
                                emitter.push_timed_transcript(token)
                                seen.add(key)
                    elif event == "task-finished":
                        break
                    elif event == "task-failed":
                        raise APIStatusError(
                            message=f"tts task failed: {msg_json}",
                            retryable=True,
                        )

        async with self._tts._pool.connection(timeout=self._conn_options.timeout) as ws:
            assert not ws.closed, "WebSocket connection is closed"
            emitter.start_segment(segment_id=request_id)
            tasks = [
                asyncio.create_task(_send_task(ws)),
                asyncio.create_task(_recv_task(ws)),
            ]
            try:
                await asyncio.gather(*tasks)
            finally:
                await utils.aio.gracefully_cancel(*tasks)
            emitter.end_segment()
            logger.info("tts end")


def _timestamps(words: object) -> Iterator[TimedString]:
    if not isinstance(words, list):
        return
    for word in words:
        if not isinstance(word, dict):
            continue
        text = word.get("text")
        start, end = word.get("begin_time"), word.get("end_time")
        if (
            isinstance(text, str)
            and text
            and type(start) is int
            and type(end) is int
            and 0 <= start <= end
        ):
            yield TimedString(text, start_time=start / 1000, end_time=end / 1000)
