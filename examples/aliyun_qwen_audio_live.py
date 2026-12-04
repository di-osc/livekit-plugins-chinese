"""阿里云 Qwen-Audio-Live 全双工示例。

前台模型边听边说，通过 Client 委派交出天气和库存查询。
应用在本进程启动独立的后台 AgentSession，由 DashScope 文本模型选择工具，
执行本地查询后，再用 ``append_commentary`` 把结果交给前台播报。
"""

import asyncio
import logging
import os

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession, function_tool, llm
from livekit.plugins import aliyun

load_dotenv()

logger = logging.getLogger("aliyun_qwen_audio_live")

# 本机演示数据，不访问网络。真实项目里换成自己的天气接口。
_WEATHER: dict[tuple[str, str], str] = {
    ("北京", "今天"): "晴，-8°C 到 3°C，北风三四级",
    ("北京", "明天"): "晴转多云，-6°C 到 6°C，北风二三级",
    ("北京", "后天"): "多云，-4°C 到 7°C，微风",
    ("上海", "今天"): "小雨，5°C 到 10°C，东风二三级",
    ("上海", "明天"): "小雨，4°C 到 9°C，东风二三级",
    ("上海", "后天"): "阴，5°C 到 11°C，微风",
}


@function_tool
async def get_weather(city: str, day: str = "明天") -> str:
    """查询某个城市某一天的演示天气。

    Args:
        city: 城市名，例如北京、上海。
        day: 今天、明天或后天，默认明天。
    """
    weather = _WEATHER.get((city, day))
    if weather is None:
        return f"暂时没有{city}{day}的天气数据。"
    return f"{city}{day}的天气是{weather}。"


@function_tool
async def get_inventory(item: str) -> str:
    """按商品名称查询演示库存。"""
    if item in {"黑色折叠伞", "折叠伞", "雨伞"}:
        return "黑色折叠伞还有七把。"
    return f"暂时没有{item}的库存数据。"


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "你是中文语音助手。用户问天气或库存时，立即把任务交给应用。"
                "委派时写清用户提到的城市、日期或商品。"
                "可以简短告知正在查询，收到应用回传的结果后再用一句话播报。"
                "不要自己猜测查询结果。"
            ),
            llm=aliyun.QwenAudioLive(voice="xiaoman", delegation="client"),
        )
        self._live: aliyun.QwenAudioLiveSession | None = None
        self._backend_llm = aliyun.LLM(model=os.getenv("TASK_LLM_MODEL", "qwen-flash"))
        self._tasks: set[asyncio.Task[None]] = set()

    async def on_enter(self) -> None:
        live = self.duplex_session
        assert isinstance(live, aliyun.QwenAudioLiveSession)
        self._live = live
        live.on("delegation_created", self._on_delegation)

    async def on_exit(self) -> None:
        if self._live is not None:
            self._live.off("delegation_created", self._on_delegation)
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self._backend_llm.aclose()

    def _on_delegation(self, delegation: aliyun.QwenAudioLiveDelegation) -> None:
        # 回调在收包循环里，模型调用放到后台任务，避免挡住音频收发。
        task = asyncio.create_task(self._answer_delegation(delegation))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _answer_delegation(
        self, delegation: aliyun.QwenAudioLiveDelegation
    ) -> None:
        assert self._live is not None
        asked = delegation.summary or delegation.pending_transcript
        try:
            answer = await asyncio.wait_for(self._run_backend(asked), timeout=20)
        except Exception:
            logger.exception("后台查询失败")
            answer = "这次查询没有成功，请稍后再试。"
        self._live.append_commentary(answer, delegation_id=delegation.id)

    async def _run_backend(self, asked: str) -> str:
        async with AgentSession(llm=self._backend_llm) as backend:
            await backend.start(
                Agent(
                    instructions=(
                        "执行语音助手交来的天气或库存查询。调用相应工具获取结果，"
                        "然后用一句中文回答。缺少必要条件时请说明需要补充什么。"
                        "只使用工具提供的数据。"
                    ),
                    tools=[get_weather, get_inventory],
                ),
                record=False,
                session_host=False,
            )
            run = await backend.run(user_input=asked)
            for event in reversed(run.events):
                message = event.item
                if isinstance(message, llm.ChatMessage) and message.role == "assistant":
                    if text := message.text_content:
                        return text
            return "这次查询没有得到结果，请稍后再试。"


async def entrypoint(ctx: agents.JobContext) -> None:
    if not os.getenv("DASHSCOPE_API_KEY"):
        raise RuntimeError("请先设置 DASHSCOPE_API_KEY")

    session = AgentSession()
    await session.start(room=ctx.room, agent=Assistant())
    await session.generate_reply(instructions="请先用中文向用户问好。")


if __name__ == "__main__":
    agents.cli.run_app(
        agents.WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="aliyun-qwen-audio-live",
        )
    )
