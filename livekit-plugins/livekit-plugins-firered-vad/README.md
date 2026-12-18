# FireRed VAD

在 LiveKit Agents 中使用本地 FireRed Stream-VAD。插件通过 `vad-burn` 推理，wheel 和源码包自带 Stream-VAD 权重及 CMVN，加载模型时无需联网。

```bash
uv add livekit-plugins-firered-vad
```

```python
from livekit.agents import AgentSession
from livekit.plugins import firered_vad

session = AgentSession(
    vad=firered_vad.VAD.load(),
    turn_handling={"turn_detection": "vad"},
    # 配置你的 STT、LLM 和 TTS。
)
```

可以在 AgentServer 的预热阶段调用 `VAD.load()` 来复用已加载的权重。每条音频流有独立的模型状态。输入会转为 16 kHz 单声道。用 `model_dir` 可指定本地权重目录，或包含 `VAD/` 与 `Stream-VAD/` 的上游目录。

默认语音概率阈值为 `0.5`，连续人声至少 `0.05` 秒时发出起声事件，连续静音至少 `0.55` 秒时发出停声事件。检测事件最多保留 `60` 秒语音和 `0.3` 秒前缀。这些参数可在 `VAD.load()` 中配置。

随包权重采用 Apache 2.0 许可证，来源和校验和见 `livekit/plugins/firered_vad/resources/NOTICE`。

## 完整示例

在仓库根目录的 `.env` 中设置 `DASHSCOPE_API_KEY`，然后运行 `uv run --all-packages python examples/firered_vad.py console`。示例结合阿里云 STT、LLM 和 TTS，实现语音问答、停声提交和播报打断。[示例源码](https://github.com/di-osc/livekit-plugins-chinese/blob/main/examples/firered_vad.py)

在创建检测流前设置 `detector.observe = callback`。回调接收 VAD 事件及语音开始帧的本地单调时钟时间。非起音事件或找不到对应帧时，时间为 `None`。未设置回调时不记录帧到达时间。
