# Provider Clients

这个目录是飞书、豆包实时语音、ASR、TTS 等服务的 Python 客户端实现。运行赛场专版不需要直接进入这个目录操作。

请从项目根目录阅读 `README.md`，按其中步骤启动服务并在浏览器页面填写参数。

主要文件：

- `feishu.py`：飞书 Bot 入会、离会、realtime endpoint、会议事件查询。
- `doubao.py`：豆包实时语音 WebSocket 协议和音频事件处理。
- `asr.py`：ASR 2.0 流式识别客户端。
- `tts.py`：TTS 双向合成客户端。
- `responses.py`：Responses API 客户端。
