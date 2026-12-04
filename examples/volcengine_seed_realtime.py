"""火山引擎 Seed-Realtime 1.0 音视频示例。

通过火山 WebSocket 上传一张 JPEG/PNG 和一段 16 kHz 单声道 PCM16 WAV。
建议录制一句针对画面的问题，例如“图片里有什么？”。回复会保存成 WAV。

uv run --with aiohttp --with python-dotenv python examples/volcengine_seed_realtime.py \
    --image scene.jpg --audio question.wav --output reply.wav
"""

import argparse
import asyncio
import os
import wave
from base64 import b64decode, b64encode
from pathlib import Path

import aiohttp
from dotenv import load_dotenv

REALTIME_URL = "wss://openspeech.bytedance.com/api/v3/realtime"
INPUT_RATE = 16000
OUTPUT_RATE = 24000
FRAME_SECONDS = 0.02
FRAME_BYTES = 640  # 16 kHz × 20 ms × 2 bytes


def load_inputs(image_path: Path, audio_path: Path) -> tuple[bytes, str, bytes]:
    image = image_path.read_bytes()
    if image.startswith(b"\xff\xd8\xff"):
        image_format = "JPEG"
    elif image.startswith(b"\x89PNG\r\n\x1a\n"):
        image_format = "PNG"
    else:
        raise ValueError("--image 需要 JPEG 或 PNG 图片")

    with wave.open(str(audio_path), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (
            1,
            2,
            INPUT_RATE,
        ):
            raise ValueError("--audio 需要 16 kHz、单声道、16 位 PCM WAV")
        audio = source.readframes(source.getnframes())
    if not audio:
        raise ValueError("--audio 没有音频帧")
    return image, image_format, audio


async def receive_event(ws: aiohttp.ClientWebSocketResponse) -> dict:
    message = await ws.receive(timeout=30)
    if message.type != aiohttp.WSMsgType.TEXT:
        raise RuntimeError(
            f"收到意外的 WebSocket 消息或连接已关闭（{message.type.name}）"
        )
    event = message.json()
    if event["type"] == "error":
        error = event.get("error", event)
        raise RuntimeError(f"Seed-Realtime 返回错误：{error}")
    return event


async def send_audio(ws: aiohttp.ClientWebSocketResponse, audio: bytes) -> None:
    for offset in range(0, len(audio), FRAME_BYTES):
        frame = audio[offset : offset + FRAME_BYTES].ljust(FRAME_BYTES, b"\0")
        await ws.send_json(
            {"type": "input_audio_buffer.append", "audio": b64encode(frame).decode()}
        )
        await asyncio.sleep(FRAME_SECONDS)
    await ws.send_json({"type": "input_audio_buffer.commit"})
    await ws.send_json({"type": "input_audio_mute.commit"})


async def receive_reply(ws: aiohttp.ClientWebSocketResponse) -> tuple[str, bytearray]:
    text: list[str] = []
    audio = bytearray()
    while True:
        event = await receive_event(ws)
        match event["type"]:
            case "response.output_text.delta":
                text.append(event["delta"])
            case "response.output_audio.delta":
                audio.extend(b64decode(event["delta"]))
            case "response.canceled":
                raise RuntimeError("模型取消了本次回复")
            case "response.done":
                return "".join(text), audio


async def ask(
    api_key: str, image: bytes, image_format: str, audio: bytes, voice: str
) -> tuple[str, bytearray]:
    async with aiohttp.ClientSession() as client:
        async with client.ws_connect(
            REALTIME_URL, headers={"X-Api-Key": api_key}
        ) as ws:
            await ws.send_json(
                {
                    "type": "session.create",
                    "session": {
                        "model": "1.3.0.0",
                        "instructions": "根据画面简洁地回答用户的问题。",
                        "audio": {
                            "input": {"format": {"type": "pcm", "rate": INPUT_RATE}},
                            "output": {
                                "format": {"type": "pcm_s16le", "rate": OUTPUT_RATE},
                                "voice": voice,
                            },
                        },
                    },
                    "extension": {
                        "video": {"frame_format": image_format, "frame_rate": 2}
                    },
                }
            )
            while (await receive_event(ws))["type"] != "session.created":
                pass

            await ws.send_json(
                {
                    "type": "input_image_buffer.append",
                    "image": b64encode(image).decode(),
                }
            )
            sending = asyncio.create_task(send_audio(ws, audio))
            receiving = asyncio.create_task(receive_reply(ws))
            try:
                _, reply = await asyncio.gather(sending, receiving)
            finally:
                sending.cancel()
                receiving.cancel()
                await asyncio.gather(sending, receiving, return_exceptions=True)
            await ws.send_json({"type": "session.close"})
            return reply


def main() -> None:
    parser = argparse.ArgumentParser(description="豆包 Seed-Realtime 单轮音视频示例")
    parser.add_argument("--image", type=Path, required=True, help="JPEG 或 PNG 图片")
    parser.add_argument(
        "--audio",
        type=Path,
        required=True,
        help="包含一个口头问题的 16 kHz 单声道 PCM16 WAV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("seed-realtime-reply.wav"),
        help="回复 WAV 路径，默认 %(default)s",
    )
    parser.add_argument(
        "--voice",
        default="zh_female_vv_jupiter_bigtts",
        help="豆包音色 ID，默认 %(default)s",
    )
    args = parser.parse_args()
    load_dotenv()
    api_key = os.getenv("VOLCENGINE_REALTIME_API_KEY", "").strip()
    if not api_key:
        parser.error("请设置已开通 Seed-Realtime 的 VOLCENGINE_REALTIME_API_KEY")
    if args.output.exists():
        parser.error(f"输出文件已存在：{args.output}")

    try:
        image, image_format, audio = load_inputs(args.image, args.audio)
        text, reply = asyncio.run(ask(api_key, image, image_format, audio, args.voice))
        if not reply:
            raise RuntimeError("本次回复没有音频")
        with args.output.open("xb") as output, wave.open(output, "wb") as wav:
            wav.setparams((1, 2, OUTPUT_RATE, 0, "NONE", "not compressed"))
            wav.writeframes(reply)
    except asyncio.TimeoutError:
        parser.exit(1, "等待 Seed-Realtime 消息超时\n")
    except (
        aiohttp.ClientError,
        EOFError,
        OSError,
        RuntimeError,
        ValueError,
        wave.Error,
    ) as exc:
        parser.exit(1, f"{exc}\n")

    if text:
        print(text)
    print(f"已保存回复音频到 {args.output}")


if __name__ == "__main__":
    main()
