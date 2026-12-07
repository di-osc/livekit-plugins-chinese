"""在 LiveKit 房间使用火山 Seed-Realtime 1.0 进行音视频对话。

配置 LiveKit 连接凭证与 VOLCENGINE_REALTIME_API_KEY 后运行
uv run --all-packages python examples/volcengine_seed_realtime_agent.py dev
将 volcengine-seed-realtime Agent 调度到房间，再开启麦克风和摄像头。
"""

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession, room_io
from livekit.plugins import volcengine

load_dotenv()


async def entrypoint(ctx: agents.JobContext) -> None:
    model = volcengine.SeedRealtime(opening="你好，你可以边说话边给我看画面。")
    session = AgentSession(
        llm=model,
        turn_handling={"turn_detection": "realtime_llm"},
        video_sampler=None,
    )
    model.bind_agent_session(session)
    await session.start(
        room=ctx.room,
        agent=Agent(
            instructions="你是一个友好的中文语音助手，请根据用户提供的画面回答问题。"
        ),
        room_options=room_io.RoomOptions(video_input=True),
    )


if __name__ == "__main__":
    agents.cli.run_app(
        agents.WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="volcengine-seed-realtime",
        )
    )
