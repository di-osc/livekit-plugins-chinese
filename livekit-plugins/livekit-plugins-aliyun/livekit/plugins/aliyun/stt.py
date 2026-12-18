from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import List

import aiohttp
from livekit import rtc
from livekit.agents import (
    APIConnectOptions,
    APIStatusError,
    DEFAULT_API_CONNECT_OPTIONS,
    stt,
    utils,
)
from livekit.agents.types import (
    NOT_GIVEN,
    NotGivenOr,
)

from .log import logger


_IMMEDIATE_VOCABULARY_MODELS = frozenset(
    {
        "qwen-audio-3.0-asr-flash-streaming",
        "qwen-audio-3.1-asr-flash-streaming",
    }
)


@dataclass
class STTOptions:
    api_key: str | None
    language: str | None
    detect_language: bool
    interim_results: bool
    punctuate: bool
    model: str
    max_sentence_silence: int = 500
    sample_rate: int = 16000
    workspace: str | None = None

    # 增加热词表 提供热词识别
    # 参考url 创建 热词表
    # https://help.aliyun.com/zh/model-studio/custom-hot-words?spm=a2c4g.11186623.0.0.1a7c2fc2CeNIxu
    vocabulary_id: str | None = None
    # 过滤语气词
    disfluency_removal_enabled: bool = False
    # 设置是否开启语义断句，默认关闭。
    semantic_punctuation_enabled: bool = False
    # 设置是否开启标点预测，默认关闭。
    punctuation_prediction_enabled: bool = True
    # 设置是否开启文本逆归一化，默认关闭。
    inverse_text_normalization_enabled: bool = True

    vocabulary: dict[str, int] | None = None

    def get_ws_url(self):
        return "wss://dashscope.aliyuncs.com/api-ws/v1/inference"

    def get_header(self):
        header = {
            "Authorization": f"bearer {self.api_key}",
            "X-DashScope-DataInspection": "enable",
        }
        if self.workspace is not None:
            header["X-DashScope-WorkSpace"] = self.workspace
        return header

    def get_run_task_params(self, task_id: str):
        parameters = {
            "format": "pcm",
            "sample_rate": self.sample_rate,
            "max_sentence_silence": self.max_sentence_silence,
            "heartbeat": True,
            "language_hints": [self.language],
        }
        if self.model in _IMMEDIATE_VOCABULARY_MODELS:
            if self.vocabulary_id is not None:
                parameters["vocabulary_id"] = self.vocabulary_id
            if self.vocabulary is not None:
                parameters["vocabulary"] = self.vocabulary.copy()
        else:
            parameters.update(
                vocabulary_id=self.vocabulary_id,
                disfluency_removal_enabled=self.disfluency_removal_enabled,
                semantic_punctuation_enabled=self.semantic_punctuation_enabled,
                punctuation_prediction_enabled=self.punctuation_prediction_enabled,
                inverse_text_normalization_enabled=self.inverse_text_normalization_enabled,
            )

        return {
            "header": {
                "action": "run-task",
                "task_id": task_id,
                "streaming": "duplex",
            },
            "payload": {
                "task_group": "audio",
                "task": "asr",
                "function": "recognition",
                "model": self.model,
                "parameters": parameters,
                "input": {},
            },
        }

    def get_finish_task_params(self, task_id: str):
        params = {
            "header": {
                "action": "finish-task",
                "task_id": task_id,
                "streaming": "duplex",
            },
            "payload": {"input": {}},
        }
        return params


def _timestamp(value: int | float | None) -> float:
    return 0.0 if value is None else float(value)


class STT(stt.STT):
    # Cumulative input and output token counts per recognition task.
    on_usage: Callable[[str, int, int], None] | None = None

    def __init__(
        self,
        *,
        language="zh",
        detect_language: bool = False,
        interim_results: bool = True,
        punctuate: bool = True,
        model: str = "paraformer-realtime-v2",
        api_key: str | None = None,
        max_sentence_silence: int = 500,
        disfluency_removal_enabled: bool = False,
        semantic_punctuation_enabled: bool = False,
        punctuation_prediction_enabled: bool = True,
        inverse_text_normalization_enabled: bool = True,
        vocabulary_id: str | None = None,
        vocabulary: Mapping[str, int] | None = None,
        workspace: str | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        if vocabulary is not None and model not in _IMMEDIATE_VOCABULARY_MODELS:
            supported = ", ".join(sorted(_IMMEDIATE_VOCABULARY_MODELS))
            raise ValueError(
                f"Immediate hotwords (vocabulary) are unsupported for {model!r}. "
                f"Supported models: {supported}."
            )

        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True, interim_results=interim_results
            )
        )
        api_key = api_key or os.environ.get("DASHSCOPE_API_KEY")
        if api_key is None:
            raise ValueError("DASHSCOPE API key is required")
        self._opts = STTOptions(
            api_key=api_key,
            language=language,
            detect_language=detect_language,
            interim_results=interim_results,
            punctuate=punctuate,
            model=model,
            max_sentence_silence=max_sentence_silence,
            disfluency_removal_enabled=disfluency_removal_enabled,
            semantic_punctuation_enabled=semantic_punctuation_enabled,
            punctuation_prediction_enabled=punctuation_prediction_enabled,
            inverse_text_normalization_enabled=inverse_text_normalization_enabled,
            vocabulary_id=vocabulary_id,
            vocabulary=dict(vocabulary) if vocabulary is not None else None,
            workspace=workspace,
        )

        self._session = http_session

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()

        return self._session

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        raise NotImplementedError("not implemented")

    def stream(
        self,
        *,
        language: str | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> "SpeechStream":
        return SpeechStream(
            stt=self,
            opts=self._opts,
            conn_options=conn_options,
            http_session=self._ensure_session(),
        )


class SpeechStream(stt.SpeechStream):
    def __init__(
        self,
        stt: STT,
        opts: STTOptions,
        conn_options: APIConnectOptions,
        http_session: aiohttp.ClientSession,
    ) -> None:
        super().__init__(
            stt=stt, conn_options=conn_options, sample_rate=opts.sample_rate
        )

        if opts.language is None:
            raise ValueError("language detection is not supported in streaming mode")
        self._opts: STTOptions = opts
        self._config = opts
        self._speaking = False
        self._closed = False
        self._request_id = utils.shortuuid()
        self._reconnect_event = asyncio.Event()
        self._session = http_session

    async def _connect_ws(self) -> aiohttp.ClientWebSocketResponse:
        ws = await asyncio.wait_for(
            self._session.ws_connect(
                self._opts.get_ws_url(), headers=self._opts.get_header()
            ),
            self._conn_options.timeout,
        )
        logger.info("connected to stt websocket successfully")
        return ws

    async def _run(self) -> None:
        closing_ws = False

        ws: aiohttp.ClientWebSocketResponse | None = None

        while True:
            task_id = utils.shortuuid()
            started = asyncio.Event()

            @utils.log_exceptions(logger=logger)
            async def send_task(
                ws: aiohttp.ClientWebSocketResponse,
                *,
                _task_id: str = task_id,
                _started: asyncio.Event = started,
            ):
                nonlocal closing_ws
                await _started.wait()
                samples_100ms = self._opts.sample_rate // 10
                audio_bstream = utils.audio.AudioByteStream(
                    sample_rate=self._opts.sample_rate,
                    num_channels=1,
                    samples_per_channel=samples_100ms,
                )

                has_ended = False
                async for data in self._input_ch:
                    frames: list[rtc.AudioFrame] = []
                    if isinstance(data, rtc.AudioFrame):
                        frames.extend(audio_bstream.write(data.data.tobytes()))
                    elif isinstance(data, self._FlushSentinel):
                        frames.extend(audio_bstream.flush())
                        has_ended = True

                    for frame in frames:
                        await ws.send_bytes(frame.data.tobytes())

                    if has_ended:
                        closing_ws = True
                        await ws.send_json(self._opts.get_finish_task_params(_task_id))
                        has_ended = False

            @utils.log_exceptions(logger=logger)
            async def recv_task(
                ws: aiohttp.ClientWebSocketResponse,
                *,
                _started: asyncio.Event = started,
            ):
                nonlocal closing_ws
                last_usage = None
                while True:
                    msg = await ws.receive()
                    if msg.type in (
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSING,
                    ):
                        if closing_ws:  # close is expected, see SpeechStream.aclose
                            return

                        # this will trigger a reconnection, see the _run loop
                        raise APIStatusError(message="connection closed unexpectedly")
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue

                    try:
                        data = json.loads(msg.data)
                        event = data["header"]["event"]
                    except Exception:
                        logger.exception("failed to process message")
                        continue

                    if self._stt.on_usage and event in (
                        "result-generated",
                        "task-finished",
                    ):
                        # 每个任务返回累计 token，同一读数只通知一次，重连后另计。
                        try:
                            payload = data.get("payload") or {}
                            usage = (
                                payload.get("usage")
                                or (payload.get("output") or {}).get("usage")
                                or {}
                            )
                            counts = (
                                usage.get("input_tokens"),
                                usage.get("output_tokens"),
                            )
                            if counts != last_usage and all(
                                type(n) is int and n >= 0 for n in counts
                            ):
                                self._stt.on_usage(task_id, *counts)
                                last_usage = counts
                        except Exception as exc:  # noqa: BLE001
                            logger.debug("识别用量不可用 (%s)", type(exc).__name__)
                    if event == "task-started":
                        _started.set()
                    elif event == "task-failed":
                        _started.set()
                        raise APIStatusError(
                            message=f"stt task failed: {data['header'].get('error_code')}",
                            retryable=True,
                        )
                    elif event == "task-finished":
                        return
                    elif event == "result-generated":
                        try:
                            self._process_stream_event(data)
                        except Exception:
                            logger.exception("failed to process message")

            try:
                ws = await self._connect_ws()
                await ws.send_json(self._opts.get_run_task_params(task_id=task_id))
                reconnect = asyncio.create_task(self._reconnect_event.wait())
                tasks = {
                    asyncio.create_task(send_task(ws)),
                    asyncio.create_task(recv_task(ws)),
                    reconnect,
                }
                try:
                    pending = tasks
                    while reconnect in pending:
                        done, pending = await asyncio.wait(
                            pending, return_when=asyncio.FIRST_COMPLETED
                        )
                        for task in done:
                            task.result()

                        # The sender can finish before the final transcript arrives.
                        if pending == {reconnect}:
                            return

                    self._reconnect_event.clear()
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                if ws is not None:
                    await ws.close()

    def _process_stream_event(self, data: dict) -> None:
        event_type = data["header"]["event"]
        if event_type == "result-generated":
            output = data["payload"]["output"]["sentence"]
            is_sentence_end = output["sentence_end"]
            start_time = _timestamp(output["begin_time"])
            end_time = _timestamp(output["end_time"])
            text = output["text"]
            if not self._speaking:
                start_event = stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH)
                self._event_ch.send_nowait(start_event)
                logger.info("transcription start")
                self._speaking = True
            if text and not is_sentence_end:
                alternatives = [
                    stt.SpeechData(
                        language=self._opts.language,
                        text=text,
                        start_time=start_time,
                        end_time=end_time,
                    )
                ]
                interim_event = stt.SpeechEvent(
                    type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                    request_id=self._request_id,
                    alternatives=alternatives,
                )
                self._event_ch.send_nowait(interim_event)
            if text and is_sentence_end:
                alternatives = [
                    stt.SpeechData(
                        language=self._opts.language,
                        text=text,
                        start_time=start_time,
                        end_time=end_time,
                    )
                ]
                interim_event = stt.SpeechEvent(
                    type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                    request_id=self._request_id,
                    alternatives=alternatives,
                )
                self._event_ch.send_nowait(interim_event)
                end_event = stt.SpeechEvent(
                    type=stt.SpeechEventType.END_OF_SPEECH, request_id=self._request_id
                )
                self._event_ch.send_nowait(end_event)
                self._speaking = False
                logger.info(
                    "transcription end",
                    extra={
                        "text": text,
                        "start_time": start_time,
                        "end_time": end_time,
                    },
                )


def live_transcription_to_speech_data(
    language: str,
    data,
) -> List[stt.SpeechData]:
    return [
        stt.SpeechData(
            language=language,
            start_time=_timestamp(data["begin_time"]),
            end_time=_timestamp(data["end_time"]),
            confidence=0.0,
            text=data["text"],
        )
    ]
