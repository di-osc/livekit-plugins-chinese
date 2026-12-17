# 简介

该项目为[livekit-agents](https://github.com/livekit/agents)**实时语音智能体**框架提供中文插件支持。

📚 在线文档：[https://di-osc.github.io/livekit-plugins-chinese/](https://di-osc.github.io/livekit-plugins-chinese/)

<details>
<summary><strong>📌 近期更新与支持计划</strong></summary>

### ✨ 新增

- 阿里云 Qwen-Audio-Live，支持全双工对话和任务委派。
- 阿里云 Qwen Audio Realtime，支持 3.0 与 3.1。
- 阿里云 Qwen Omni Realtime，支持语音以及图片、视频输入。
- DuplexJev 回合检测与打断检测。

### 📦 支持调整

以下插件将逐步停止维护：

- FlashTTS
- 百度
- MiniMax（建议迁移至 LiveKit 官方插件）
- 腾讯
- 讯飞
- 智谱
- 阶跃星辰（建议迁移至 LiveKit 官方插件）

</details>

## 环境变量

复制 [`.env.example`](.env.example) 为 `.env`，再填入要用的密钥。示例通过 `python-dotenv` 加载这个文件。各变量的申请入口见[密钥与环境变量](https://di-osc.github.io/livekit-plugins-chinese/getting-started/credentials)。

## 插件列表

| 插件 | 语音识别 | 语音合成 | 语言模型 | 实时语音 | 实时音视频 | 语音活动检测 | 回合检测 | 打断检测 | 使用说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 火山引擎 | ✅ | ✅ | ✅ | ✅ | ✅ | ❎ | ❎ | ❎ | [点击这里](livekit-plugins/livekit-plugins-volcengine) |
| 阿里云 | ✅ | ✅ | ✅ | ✅ | ✅ | ❎ | ❎ | ❎ | [点击这里](livekit-plugins/livekit-plugins-aliyun) |
| Dify | ❎ | ❎ | ✅ | ❎ | ❎ | ❎ | ❎ | ❎ | [点击这里](livekit-plugins/livekit-plugins-dify) |
| FlashTTS（将逐步停止支持） | ❎ | ✅ | ❎ | ❎ | ❎ | ❎ | ❎ | ❎ | [点击这里](livekit-plugins/livekit-plugins-flashtts) |
| DuplexJev | ❎ | ❎ | ❎ | ❎ | ❎ | ❎ | ✅ | ✅ | [点击这里](livekit-plugins/livekit-plugins-duplexjev-detectors) |
| FireRed VAD | ❎ | ❎ | ❎ | ❎ | ❎ | ✅ | ❎ | ❎ | [点击这里](livekit-plugins/livekit-plugins-firered-vad) |
| FSMN VAD | ❎ | ❎ | ❎ | ❎ | ❎ | ✅ | ❎ | ❎ | [点击这里](livekit-plugins/livekit-plugins-fsmn-vad) |
