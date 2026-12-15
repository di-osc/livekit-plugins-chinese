# livekit-plugins-volcengine

面向 LiveKit Agents 的火山引擎插件，支持豆包语音识别与语音合成、方舟大语言模型以及端到端实时语音和音视频对话。

独立语音合成使用 `volcengine.TTS()`，请设置 `VOLCENGINE_TTS_API_KEY` 或传入 `api_key`。
未设置 API Key 时，仍可使用旧版 `app_id` 和 `access_token`。

使用 `volcengine.SeedDuplex()` 接入豆包实时语音模型 3.0，模型编号为 `1.2.6.1`。
可通过 `SeedDuplex(audit_response="咱们换个话题吧。")` 自定义用户请求命中火山安全审核时的回复。
从旧的 `volcengine.RealtimeModel()` 迁移时，请使用 `volcengine.SeedDuplex()` 并移除
`model`、`rag_fn` 和 `max_session_duration` 参数。

设置豆包语音 `VOLCENGINE_REALTIME_API_KEY` 即可使用新版鉴权。使用旧版鉴权时，同时设置
`VOLCENGINE_REALTIME_APP_ID` 和 `VOLCENGINE_REALTIME_ACCESS_TOKEN`，并留空 API Key。

使用 LiveKit `AgentSession` 时，在启动会话前绑定本地播放。火山判定插话后，会清掉上一句在 LiveKit 中排队的音频。

```python
model = volcengine.SeedDuplex()
session = AgentSession(llm=model, turn_handling={"turn_detection": "realtime_llm"})
model.bind_agent_session(session)
```

在 `session.start()` 前为 Agent 配置的工具会随 `session.create` 发给 SeedDuplex。
用户插话时，插件按回复和问题 ID 分开处理新旧语音、字幕和工具调用。
已开始播放的语音会等到新回复的音频到达再切换。

向 SeedDuplex 显式提交历史时，如果一条助手消息前没有对应的用户消息，
`RealtimeSession.update_chat_ctx()` 会在发送时补一个空用户占位，组成服务端需要的问答对。
占位不写入本地历史。此操作不触发朗读，也不会自动同步 `session.say()` 的录音。

`volcengine.SeedRealtime()` 接入豆包实时音视频模型 1.0。设置开通音视频服务的
`VOLCENGINE_REALTIME_API_KEY`，调用 `model.bind_agent_session(session)`，再通过
`room_io.RoomOptions(video_input=True)` 启用 LiveKit 房间的视频输入。完整用法见
[Seed-Realtime 文档](https://di-osc.github.io/livekit-plugins-chinese/plugins/volcengine#seed-realtime)。

📚 完整文档：[https://di-osc.github.io/livekit-plugins-chinese/plugins/volcengine](https://di-osc.github.io/livekit-plugins-chinese/plugins/volcengine)
