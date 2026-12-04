# livekit-plugins-volcengine

面向 LiveKit Agents 的火山引擎插件，支持豆包语音识别与语音合成、方舟大语言模型以及端到端实时语音。

使用 `volcengine.SeedDuplex()` 接入豆包实时语音模型 3.0，模型编号为 `1.2.6.1`。

设置豆包语音 `VOLCENGINE_REALTIME_API_KEY` 即可使用新版鉴权。使用旧版鉴权时，同时设置
`VOLCENGINE_REALTIME_APP_ID` 和 `VOLCENGINE_REALTIME_ACCESS_TOKEN`，并留空 API Key。

使用 LiveKit `AgentSession` 时，在启动会话前绑定本地播放。火山判定插话后，会清掉上一句在 LiveKit 中排队的音频。

```python
model = volcengine.SeedDuplex()
session = AgentSession(llm=model, turn_handling={"turn_detection": "realtime_llm"})
model.bind_agent_session(session)
```

📚 完整文档：[https://di-osc.github.io/livekit-plugins-chinese/plugins/volcengine](https://di-osc.github.io/livekit-plugins-chinese/plugins/volcengine)
