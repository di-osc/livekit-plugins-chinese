"""用 FireRed VAD 和阿里云 STT、LLM、TTS 运行中文语音 Agent。"""

import logging
import os

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentServer, AgentSession, UserStateChangedEvent
from livekit.plugins import aliyun, firered_vad


logger = logging.getLogger(__name__)
server = AgentServer()


def prewarm(proc: agents.JobProcess) -> None:
    proc.userdata["vad"] = firered_vad.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext) -> None:
    if not os.getenv("DASHSCOPE_API_KEY"):
        raise RuntimeError("请在 .env 中设置 DASHSCOPE_API_KEY")

    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=aliyun.STT(model="paraformer-realtime-v2", language="zh"),
        llm=aliyun.LLM(model="qwen-plus"),
        tts=aliyun.TTS(model="cosyvoice-v3-flash", voice="longanyang"),
        turn_handling={
            "turn_detection": "vad",
            "interruption": {"mode": "vad", "min_duration": 0.3},
        },
    )

    @session.on("user_state_changed")
    def on_user_state_changed(event: UserStateChangedEvent) -> None:
        if event.new_state == "speaking":
            logger.info("FireRed VAD 检测到用户开始说话")
        elif event.old_state == "speaking":
            logger.info("FireRed VAD 检测到用户停声")

    await session.start(
        room=ctx.room,
        agent=Agent(
            instructions="你是一个友好的中文语音助手。用简短、自然的口语回答。"
        ),
    )
    await session.say("你好，我是你的语音助手。你可以在我说话时直接打断我。")


if __name__ == "__main__":
    load_dotenv()
    agents.cli.run_app(server)
