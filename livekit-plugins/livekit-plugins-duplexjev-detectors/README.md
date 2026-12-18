# livekit-plugins-duplexjev-detectors

面向 LiveKit Agents 的 DuplexJev 插件，用同一套语音模型做轮次检测和打断检测。判断来自音频，不依赖转写。

在 LiveKit Agents 1.9.5 中，可将检测器直接传给 `AgentSession` 的 `turn_handling` 参数。请同时配置 VAD，流水线模式还需 STT。

```python
from livekit.plugins import duplexjev_detectors

turn = duplexjev_detectors.TurnDetector()
turn_handling = {
    "turn_detection": turn,
    "interruption": {"mode": duplexjev_detectors.InterruptionDetector(turn)},
}
```

会话创建后调用 `turn.attach(session)` 可同步对话上下文。实时模型需要关闭服务端回合检测。保留附和音频的增强配置见完整文档。

📚 完整文档：[https://di-osc.github.io/livekit-plugins-chinese/plugins/duplexjev-detectors](https://di-osc.github.io/livekit-plugins-chinese/plugins/duplexjev-detectors)
