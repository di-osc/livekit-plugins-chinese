# livekit-plugins-aliyun

面向 LiveKit Agents 的阿里云插件，支持 Paraformer 实时语音识别、CosyVoice 语音合成、Qwen 大语言模型、Qwen Audio 3.0 / 3.1 与 Qwen-Omni 端到端实时语音，以及 Qwen-Audio-Live 全双工对话。

📚 完整文档：[https://di-osc.github.io/livekit-plugins-chinese/plugins/aliyun](https://di-osc.github.io/livekit-plugins-chinese/plugins/aliyun)

用 `aliyun.WarmupModel(aliyun.QwenAudioRealtime(...))` 包装原生模型。在指令和工具配置完成后调用实时会话的 `start(warmup=True, owner=agent_session)`。预热会额外生成一次短回复，可能产生费用。检测到本地人声时调用 `notify_local_voice()` 可取消备用连接的切换。用量通过 `aliyun_warmup_metrics` 事件单独报告。

流式识别器支持 `stt.on_usage = callback`。回调依次接收任务 ID、累计输入 token 和累计输出 token，同一任务内相同计数只报告一次。

使用支持字级时间戳的流式音色时，可设置 `aliyun.TTS(..., enable_timestamps=True)`。插件发送 `word_timestamp_enabled`，将 [Qwen-Audio-TTS 的 words](https://help.aliyun.com/zh/model-studio/qwen-audio-tts-server-events) 从毫秒转换为秒。该选项默认关闭。启用后通过 LiveKit 的 `TimedString` 输出合成时间戳，可配合 `AgentSession(use_tts_aligned_transcript=True)` 使用。时间戳对应合成音频，实际播放位置仍需由播放端确认。
