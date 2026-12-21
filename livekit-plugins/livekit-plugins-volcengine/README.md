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

使用 LiveKit `AgentSession` 时，在启动会话前绑定本地播放。默认由火山判断话轮，通常在新回复的首帧到达时切换播放。
如果需要在用户开口时更快停播，可额外安装 `livekit-plugins-silero` 并传入本地 VAD。

```python
from livekit.agents import AgentSession
from livekit.plugins import silero, volcengine

model = volcengine.SeedDuplex(
    interruption_vad=silero.VAD.load(min_silence_duration=0.16),
    min_interruption_duration=0.16,
)
session = AgentSession(llm=model, turn_handling={"turn_detection": "realtime_llm"})
model.bind_agent_session(session)
```

本地 VAD 只提前打断正在播放且允许打断的模型语音。它不提交话轮，也不判断用户说了什么。
省略 `interruption_vad` 即可仅使用服务端检测。使用扬声器时请保留回声消除保护。
在无回声的虚拟回放中，可给 `AgentSession` 设置 `aec_warmup_duration=0`，避免首次播放时输入被替换为静音。

SeedDuplex 语音输出默认使用 LiveKit 回报的播放进度截断被打断的助手历史。
火山公开协议尚未列出 `conversation.item.truncate`，可用 `message_truncation=False` 关闭。

在 `session.start()` 前为 Agent 配置的工具会随 `session.create` 发给 SeedDuplex。
用户插话时，插件按回复和问题 ID 分开处理新旧语音、字幕和工具调用。

向 SeedDuplex 显式提交历史时，如果一条助手消息前没有对应的用户消息，
`RealtimeSession.update_chat_ctx()` 会在发送时补一个空用户占位，组成服务端需要的问答对。
占位不写入本地历史。此操作不触发朗读，也不会自动同步 `session.say()` 的录音。

`volcengine.SeedRealtime()` 接入豆包实时音视频模型 1.0。设置开通音视频服务的
`VOLCENGINE_REALTIME_API_KEY`，调用 `model.bind_agent_session(session)`，再通过
`room_io.RoomOptions(video_input=True)` 启用 LiveKit 房间的视频输入。完整用法见
[Seed-Realtime 文档](https://di-osc.github.io/livekit-plugins-chinese/plugins/volcengine#seed-realtime)。

📚 完整文档：[https://di-osc.github.io/livekit-plugins-chinese/plugins/volcengine](https://di-osc.github.io/livekit-plugins-chinese/plugins/volcengine)

双向流式合成使用 `SeedTTS(api_key=..., voice=...)`，默认音色为开朗弟弟。可将 `prepare_reply` 注册到会话的 `speech_created` 事件，生成回复时提前连接。

SeedDuplex 会话通过 `uplink_backlog` 和 `audio_sent_at(position)` 提供排队时长与单调时钟写入时间。已有外部检测器时，用 `mark_voice_start()` 记录起音时正在播放的回复，再用 `confirm_voice_interruption()` 确认打断。设置 `retrieve_truncated_text = True` 后，插件收到截断确认才查询该条回复，并通过 `volcengine_truncated_text` 事件发送本地消息 ID 和已播文本。

使用支持字幕的语种时，可设置 `SeedTTS(..., enable_timestamps=True)`。插件在初始化时发送 `enable_subtitle`，接收 [SeedTTS 3.0 的 alignment](https://docs.volcengine.com/docs/doubao-voice/seed-tts-3-0-websocket?lang=zh) 事件。字幕可能晚于对应音频到达，插件不会为等待字幕而缓存音频。该选项默认关闭。启用后通过 LiveKit 的 `TimedString` 输出合成时间戳，可配合 `AgentSession(use_tts_aligned_transcript=True)` 使用。时间戳对应合成音频，实际播放位置仍需由播放端确认。
