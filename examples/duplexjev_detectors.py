"""DuplexJev 轮次检测和打断检测示例，搭配阿里云 Qwen Audio Realtime。"""

import os

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession
from livekit.plugins import aliyun, duplexjev_detectors, silero


load_dotenv()


async def entrypoint(ctx: agents.JobContext) -> None:
    if not os.getenv("DASHSCOPE_API_KEY"):
        raise RuntimeError("请先设置 DASHSCOPE_API_KEY")

    session = AgentSession(
        vad=silero.VAD.load(min_silence_duration=0.25),
        llm=aliyun.QwenAudioRealtime(
            model="qwen-audio-3.1-realtime-plus",
            voice="longanqian_v3.1",
            # 由 LiveKit 和 DuplexJev 控制用户回合。
            turn_detection=None,
        ),
        turn_handling={
            # 读取 DUPLEXJEV_API_URL 和 DUPLEXJEV_API_KEY，未设置 URL 时使用官方接口。
            "turn_detection": duplexjev_detectors.TurnDetector(),
            "interruption": duplexjev_detectors.interruption_options(
                backchannel_boundary=(0.0, 0.0),
                resume_false_interruption=False,
                preserve_backchannel_audio=True,
            ),
        },
    )

    await session.start(
        room=ctx.room,
        agent=Agent(instructions="你是一个简洁、友好的中文语音助手。"),
    )
    await session.generate_reply(instructions="请先用中文向用户问好。")


if __name__ == "__main__":
    agents.cli.run_app(
        agents.WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="duplexjev-detectors",
        )
    )
