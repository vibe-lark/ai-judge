# 飞书会议语音 Agent 接入链路

本文是给 coding agent 阅读的飞书侧接入说明。目标不是做一个普通聊天机器人，而是让一个飞书自建应用的 Bot 进入飞书视频会议，通过 ByteView Realtime WebSocket 收发会议音频，再把音频交给豆包实时语音大模型。

## 目标形态

```text
Web 控制台
  -> 保存飞书应用、豆包语音、Agent Profile、会议上下文
  -> 输入飞书 meeting_no 一键加入

后端 MeetingAgentSession
  -> 飞书 Bot 入会
  -> 建立 ByteView Realtime WebSocket
  -> 建立豆包 Realtime WebSocket
  -> 音频格式转换、分片、打断、日志

飞书会议
  -> 参会人直接和 Agent 语音对话
```

## 前置条件

飞书侧必须具备：

- 飞书自建应用 `app_id`、`app_secret`。
- 应用已获得 `tenant_access_token` 对应的会议 Bot 权限。后端会用 `app_id` / `app_secret` 自动获取 TAT。
- `user_access_token` 仅用于用户身份兼容能力，不是 Bot 独立入会的前置条件。
- 应用已发布或在测试租户内可用。
- 已开通会议实时交互权限。没有这个权限，`/vc/v1/realtime/endpoint` 会失败。
- 应用具备 Bot 入会、访问目标会议、获取 Realtime endpoint 的权限。
- 目标会议号 `meeting_no` 可被该 Bot 加入。

豆包侧必须具备：

- 豆包实时语音 `app_id`。
- 豆包实时语音 `access_key`。
- 默认模型使用 `1.2.1.1`（O2.0），可直接使用 4 个内置 jupiter 中文音色，无需额外配置克隆音色。
- 如需使用 SC2.0 克隆音色，将 model 改为 `2.2.0.0` 并配置对应的克隆音色 speaker_id。

## 飞书侧调用顺序

### 1. 获取 tenant_access_token

```http
POST /open-apis/auth/v3/tenant_access_token/internal
Host: open.feishu.cn
Content-Type: application/json

{
  "app_id": "...",
  "app_secret": "..."
}
```

响应里保存：

```text
tenant_access_token
```

Bot 独立入会链路固定使用：

```http
Authorization: Bearer {tenant_access_token}
```

注意：最新能力里 `BotJoinMeeting` / `BotLeaveMeeting` 仅支持 TAT；User Token 调用会被拒。`GetBotRealtimeEndpoint` 和 `ListMeetingEvents` 同时支持 UAT / TAT，但本 PoC 默认使用 TAT，以获得可上行音频的实时语音 Agent 能力。

### 2. Bot 加入会议

输入是用户在 Web 控制台填的 `meeting_no`。

```http
POST /open-apis/vc/v1/bots/join
Authorization: Bearer {tenant_access_token}
Content-Type: application/json

{
  "join_type": 1,
  "join_identify": {
    "meeting_no": "123456789"
  }
}
```

成功后保存：

```text
data.meeting.id        -> meeting_id
data.meeting.topic     -> meeting_topic
data.meeting.meeting_no
```

后续所有 Realtime 调用使用 `meeting_id`，不是 `meeting_no`。

### 3. 获取 Realtime WebSocket 地址

```http
GET /open-apis/vc/v1/realtime/endpoint?meeting_id={meeting_id}
Authorization: Bearer {tenant_access_token}
```

成功后保存：

```text
data.websocket_url
data.expires_time
```

`websocket_url` 是一次性或短时有效地址。断线、过期、session expired 时，重新获取 endpoint，不要长期复用旧地址。

### 4. 查询 Bot 会中事件和字幕

飞书智能体会中事件不是当前 Realtime WebSocket 的主动推送事件。字幕模式需要轮询：

```http
GET /open-apis/vc/v1/bots/events?meeting_id={meeting_id}&page_size=100
Authorization: Bearer {tenant_access_token}
```

首次查询可以带 `start_time={unix_seconds}`，避免拉取 Bot 入会前的历史事件；后续用响应里的 `page_token` 增量续拉。PoC 默认每 500ms 拉一次，可在启动前通过页面参数 `feishu_bot_events_poll_interval_ms` 调整。该接口要求权限点：

```text
vc:meeting.meetingevent:read
```

响应里的 `data.events[]` 包含 `event_type` 和 `payload`。字幕文本来自会中活动里的：

```text
event_type = transcript_received
payload.transcript_received_items[].text
payload.transcript_received_items[].speaker
payload.transcript_received_items[].start_time_ms
payload.transcript_received_items[].end_time_ms
```

注意：字段名叫 `*_time_ms`，但实际可能返回 ISO 8601 时间字符串，解析时要兼容数字时间戳和 ISO 字符串。

### 5. 连接 ByteView Realtime WebSocket

连接 `websocket_url` 后，只发送 binary message。

消息分三层：

```text
WebSocket binary message
  -> Frontier Frame protobuf
    -> meeting_realtime.v1.ClientEvent / ServerEvent protobuf
```

不要发送 JSON 文本消息。

## Frontier Frame

外层是 proto2：

```proto
message Frame {
  required uint64 SeqID = 1;
  required uint64 LogID = 2;
  required int32 service = 3;
  required int32 method = 4;
  repeated Header headers = 5;
  optional string payload_encoding = 6;
  optional string payload_type = 7;
  optional bytes payload = 8;
  optional string LogIDNew = 9;
  optional string server_timing = 10;
  optional string msg_id = 11;
  optional int32 frame_type = 12;
}
```

客户端发送时固定：

```text
SeqID = 0
LogID = 0
service = 33555721
method = 1
payload_encoding = binary
payload_type = application/x-protobuf
payload = ClientEvent protobuf bytes
msg_id = ClientEvent.event_id
frame_type = 0
```

服务端返回时：

```text
WebSocket bytes
  -> Parse Frontier Frame
  -> 跳过非业务控制帧
  -> frame.payload Parse ServerEvent
```

## Realtime Session

WebSocket 连接建立后必须先发送：

```text
ClientEvent.type = session.create
ClientEvent.session_id = 0
```

音频格式声明：

```text
type = audio/pcm
encoding = s16le
sample_rate = 24000
channels = mono
```

收到：

```text
ServerEvent.type = session.created
ServerEvent.session_id = ...
```

保存这个 `session_id`。后续 `audio.upstream.append`、`audio.upstream.clear`、`session.close` 都要带它。

## 下行音频：飞书会议到 Agent

飞书推送：

```text
ServerEvent.type = audio.downstream.delta
payload = AudioDownstreamDelta
```

字段：

```text
track_id
source
format.type = audio/pcm
format.encoding = s16le
format.sample_rate = 24000
pts_ms
duration_ms
delta = raw PCM bytes
```

后端处理：

```text
delta 24k s16le mono
  -> 重采样为 16k s16le mono
  -> 按配置切片并按媒体时间 pacing，默认 20ms
  -> 发送给豆包 TaskRequest
```

24k s16le mono：

```text
20ms = 960 bytes
100ms = 4800 bytes
```

16k s16le mono：

```text
20ms = 640 bytes
```

## 上行音频：Agent 到飞书会议

豆包 StartSession 配置 TTS 输出：

```json
{
  "tts": {
    "audio_config": {
      "format": "pcm_s16le",
      "sample_rate": 24000,
      "channel": 1
    }
  }
}
```

豆包 `TTSResponse` 返回的音频可直接作为飞书上行音频：

```text
24k pcm_s16le mono
```

发送到飞书：

```text
ClientEvent.type = audio.upstream.append
ClientEvent.session_id = {feishu_session_id}
AudioUpstreamAppend.delta = pcm bytes
```

发送策略：

- 每帧 20ms 到 100ms。
- 100ms 为 4800 bytes。
- 单帧不要超过 8000 bytes。
- 必须按真实媒体时间 pacing，不要把整段音频瞬间发完。

## 打断逻辑

豆包返回 `ASRInfo` 表示识别到用户开始说话。

收到 `ASRInfo` 后：

```text
1. 停止继续向飞书发送当前 Agent TTS 音频
2. 清空本地 playback queue
3. 发送飞书 audio.upstream.clear
4. 发送豆包 ClientInterrupt，打断旧回复生成
5. 写入 interrupt 日志
6. 如果做上下文精调，再按已播进度调用豆包 ConversationTruncate
```

飞书侧清空事件：

```text
ClientEvent.type = audio.upstream.clear
ClientEvent.session_id = {feishu_session_id}
```

注意：当前文档列出的飞书下行服务端事件只有 `audio.downstream.delta`，它是会议混音 PCM，不是明确的“用户开始说话”信令。若下行 `source/track_id` 只能看到 `mixed`，不要把每个下行音频帧直接当作用户打断，否则 Agent 播放出的声音可能被自己听回并触发自我打断。只有拿到可区分用户轨道的字段、可靠回声过滤结果，或飞书后续提供明确 user-speaking 事件时，才应在飞书下行阶段提前触发 `audio.upstream.clear`。

## 质量和体验优化策略

飞书会议里实际播放的内容由后端发送给飞书的 `audio.upstream.append` 决定。豆包可能会比真实播放速度更快返回整段 TTS，所以后端必须自己做“会议上行播放器”，不要把整段音频一次性塞给飞书。

当前建议：

- 豆包输入默认仍按实时语音推荐切成 20ms PCM 帧；飞书上行播放默认切成 20ms PCM 帧，也就是 960 bytes。
- 豆包 `TTSResponse` 的 chunk 大小不稳定，不能直接透传给飞书；后端要先按配置重组为定长帧，最后不足一帧时补零。
- 分片参数在页面 `音频桥接` 中配置。A/B 测试建议先只调整飞书播放分片，豆包输入保持 20ms；如需验证一致性，再把两侧都设为 100ms。
- 按真实媒体时间 pacing，只提前预缓冲少量帧，避免飞书侧堆积过多未播放音频。
- 正常播放时不要因为本地队列长度丢弃 TTS 帧；只允许在真实打断时清空队列。
- 收到 `ASRInfo` 后立刻清空后端待发送队列，并调用 `audio.upstream.clear` 清飞书上行缓冲。
- 打断期间继续到达的旧 TTS 音频直接丢弃，直到下一次 `TTSSentenceStart`。
- 记录 `audio.downstream.delta` 的 `track_id`、`source`、`pts_ms`、`duration_ms`。测试后如果能识别 Bot 自己的轨道，优先按 `source/track_id` 过滤自回声，而不是粗暴丢弃所有下行音频。
- 记录上行播放队列深度、pacing lag、打断时丢弃帧数。音质问题先看这些指标，再调豆包音色或 VAD。

后续可继续做：

- 飞书 WS 出现 `SESSION_EXPIRED`、`IDLE_TIMEOUT`、可重试错误时，按断线处理流程重建 endpoint 和 realtime session。
- 根据 `pts_ms/duration_ms` 检测下行音频是否乱序、抖动或丢帧。
- 如果飞书下行包含 Bot 自己的上行音频，结合 `track_id/source` 或音频指纹做自回声过滤，减少 Agent 听到自己说话导致的误打断。
- 如果仍有爆音或断续，给上行 PCM 分片边界加极短 fade in/out，并把预缓冲在 40ms 到 100ms 小范围调参观察。

## 关闭流程

正常离开会议：

```text
豆包 FinishSession
豆包 FinishConnection
飞书 session.close
关闭两个 WebSocket
飞书 Bot 离会 OpenAPI
写 session.ended 日志
```

飞书关闭事件：

```text
ClientEvent.type = session.close
SessionClose.reason = USER_LEFT
```

Bot 真正离开会议还需要调用 OpenAPI；只关闭 Realtime WebSocket 不等于 Bot 离会。

```http
POST /open-apis/vc/v1/bots/leave
Authorization: Bearer {tenant_access_token}
Content-Type: application/json

{
  "meeting_id": "{meeting_id}"
}
```

这里传 `meeting_id`，不是页面输入的 `meeting_no`。

PoC 调试阶段只有显式 stop/离开会议才调用 `bots/leave`。豆包或 Realtime 链路报错时只关闭本地 WebSocket 并保留日志，避免 Bot 因单次模型错误自动离开会议。

断线处理：

- 飞书 WS 断线后，不复用旧 `session_id`。
- 重新获取 Realtime endpoint。
- 重新连接 WS。
- 重新发送 `session.create`。
- 豆包侧按需要重建 session。

## PoC 模块映射

```text
app/clients/feishu.py
  FeishuRealtimeClient
  - join_bot
  - leave_bot
  - get_realtime_endpoint
  - connect
  - create_session
  - iter_downstream_audio
  - append_upstream_audio
  - clear_upstream_audio
  - close_session

app/clients/doubao.py
  DoubaoRealtimeClient
  - connect
  - start_connection
  - start_session
  - send_audio
  - iter_events
  - finish_session
  - finish_connection

app/session_manager.py
  MeetingAgentSession
  - 编排两端连接
  - 处理音频桥接
  - 处理打断
  - 写 JSONL 日志
```

## Debug 必打日志

每个 session 写：

```text
data/sessions/{session_id}/events.jsonl
```

至少记录：

- `session.start`
- `feishu.bot.joined`
- `feishu.realtime.connected`
- `feishu subtitle.poll_started`
- `feishu subtitle.events_polled`
- `feishu subtitle.transcript_received`
- `doubao.session.started`
- `feishu audio.downstream.delta` 的 bytes、duration_ms
- `feishu audio.downstream.delta.server_event`，包括 `event_id/session_id/created_at/payload_case/format/track_id/source/pts_ms/duration_ms/delta_sha256`
- `feishu audio.downstream.delta.frontier_frame`，包括 `msg_id/frame_type/payload_encoding/payload_type/payload_sha256/server_timing`
- `doubao ASRResponse` 的 text
- `doubao ChatResponse` 的 text
- `doubao TTSResponse` 的 bytes
- `doubao *.protocol`，包括 `event_id/session_id/message_type/flags/serialization/compression/payload_bytes/raw_sha256`
- `doubao audio.upstream.send`，包括帧号、frame_ms、scheduled_drift_ms、send_cost_ms、next_delay_ms
- `feishu audio.upstream.append`，包括帧号、frame_ms、queue_wait_ms、scheduled_drift_ms、send_cost_ms、queue_frames_after_get
- `audio interrupt.detected` 和 `audio interrupt.completed`，包括本地丢弃帧、飞书 clear 耗时、豆包 ClientInterrupt 耗时
- `ASRInfo.interrupt`
- `session.failed`
- `session.ended`

不要把所有音频 bytes 直接写进 JSONL。音频 dump 如需调试，单独写 `.pcm` 文件。

## 最小验收

一版可用 PoC 只看这些：

1. Web 页面能保存飞书、豆包和 Agent 配置。
2. 输入 `meeting_no` 后点击加入会议。
3. 飞书会议里出现 Bot/Agent。
4. 会议中说话后，日志出现豆包 ASR 文本。
5. 豆包生成 TTS 后，飞书会议里能听到 Agent 回复。
6. 用户说话打断 Agent 时，日志出现 `ASRInfo.interrupt`，飞书上行音频被 clear。
