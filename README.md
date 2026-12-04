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

以下厂商插件将逐步停止维护：

- 百度
- MiniMax（建议迁移至 LiveKit 官方插件）
- 腾讯
- 讯飞
- 智谱
- 阶跃星辰（建议迁移至 LiveKit 官方插件）

</details>

## 环境变量

复制 [`.env.example`](.env.example) 为 `.env`，再填入要用的密钥。示例通过 `python-dotenv` 加载这个文件。各变量的申请入口见[密钥与环境变量](https://di-osc.github.io/livekit-plugins-chinese/getting-started/credentials)。

## 示例

- [阿里云语音流水线](examples/aliyun_pipeline.py)串联语音识别、大模型和语音合成。
- 实时半双工语音有[阿里云纯语音示例](examples/aliyun_qwen_audio_realtime.py)和[摄像头输入示例](examples/aliyun_qwen_omini_realtime.py)。
- [阿里云实时全双工语音示例](examples/aliyun_qwen_audio_live.py)演示任务委派。
- [火山引擎豆包实时语音 3.0（SeedDuplex）](examples/volcengine_seed_duplex.py)通过 LiveKit 演示纯语音全双工。
- [火山引擎豆包实时音视频 1.0（Seed-Realtime）](examples/volcengine_seed_realtime.py)直接连接火山 WebSocket，上传图片和语音问题并保存语音回复。[协议与官方 Demo](https://docs.volcengine.com/docs/doubao-voice/seedrealtime?lang=zh)
- [DuplexJev 回合检测与打断检测](examples/duplexjev_detectors.py)。

## 插件列表

| 插件 | 语音识别 | 语音合成 | 大模型 | 实时半双工语音 | 实时全双工语音 | 回合检测 | 打断检测 | 使用说明 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 火山引擎 | ✅ | ✅ | ✅ | ❎ | ✅ | ❎ | ❎ | [点击这里](livekit-plugins/livekit-plugins-volcengine) |
| 阿里云 | ✅ | ✅ | ✅ | ✅ | ✅ | ❎ | ❎ | [点击这里](livekit-plugins/livekit-plugins-aliyun) |
| Dify | ❎ | ❎ | ✅ | ❎ | ❎ | ❎ | ❎ | [点击这里](livekit-plugins/livekit-plugins-dify) |
| FlashTTS | ❎ | ✅ | ❎ | ❎ | ❎ | ❎ | ❎ | [点击这里](livekit-plugins/livekit-plugins-flashtts) |
| DuplexJev | ❎ | ❎ | ❎ | ❎ | ❎ | ✅ | ✅ | [点击这里](livekit-plugins/livekit-plugins-duplexjev-detectors) |
