# 飞聆赛场专版运行指南

这是「飞聆 · 赛场专版」的本地运行包。启动后在浏览器中打开赛场控制台，把飞书会议、豆包实时语音和 ASR 参数填入页面，即可让飞聆 Bot 加入飞书会议，记录字幕、标记赛段，并对选中的赛段开麦点评。

## 1. 环境准备

建议使用 Linux、macOS 或 Windows WSL。

需要准备：

- Python 3.10 或更高版本。
- 可访问飞书开放平台和火山引擎语音服务的网络。
- 飞书自建应用的 `app_id`、`app_secret`，并确保应用 Bot 可以加入目标会议。
- 豆包实时语音的 `app_id`、`access_key`。默认使用 O2.0 模型（1.2.1.1），内置 4 个中文预置音色可直接使用，无需额外配置克隆音色。
- 目标飞书会议号 `meeting_no`。

飞书应用通常需要开通这些权限：

- `vc:meeting.bot.join:write`
- `vc:meeting.bot.realtime:write`
- `vc:meeting.meetingevent:read`

如果要使用“评分并落表”，还需要本机提前配置好 Codex/lark-cli 访问目标飞书多维表格。只体验入会、字幕、分段、开麦点评时，可以先不配置评分能力。

## 2. 解压并进入目录

```bash
tar -xzf arena-reference-source.tar.gz
cd arena-reference-source
```

## 3. 启动服务

推荐直接运行：

```bash
./scripts/start.sh
```

脚本会自动创建 `.venv`、安装 Python 依赖，并启动后端和前端代理。

默认地址：

```text
赛场控制台：http://127.0.0.1:3900/arena
后端 API：  http://127.0.0.1:3901
```

如果浏览器和服务不在同一台机器上，可以访问服务所在机器的 3900 端口。需要调整端口时，复制 `.env.example` 为 `.env` 后修改：

```bash
cp .env.example .env
```

常用端口配置：

```text
FRONTEND_HOST=0.0.0.0
FRONTEND_PORT=3900
BACKEND_HOST=127.0.0.1
BACKEND_PORT=3901
```

停止服务：

```bash
./scripts/stop.sh
```

## 4. 在页面填写参数

打开：

```text
http://127.0.0.1:3900/arena
```

点击右上角设置按钮，填写以下信息，然后点击“保存参数”。

### 飞书自建应用

必填：

- `app_id`
- `app_secret`

可选：

- `user_access_token`：只有使用用户身份兼容能力时才需要。
- `X-TT-ENV`、`X-USE-PPE`：只有测试环境或 PPE 环境需要。

### ASR 2.0

用于赛场字幕记录。

- 如果 ASR 和豆包实时语音使用同一套火山凭据，可以先留空 `app_key`、`access_key`，系统会回退使用豆包配置。
- `resource_id`、`websocket_url`、`language` 默认值通常不用改。
- 建议先保留默认帧长和 `end_window_size`，确认链路跑通后再调优。

### 豆包实时语音

用于飞聆开麦点评。

必填：

- `app_id`
- `access_key`

可选：

- `speaker`：默认使用 `zh_female_vv_jupiter_bigtts`（vv 女声，活泼灵动）。内置可用中文音色：
  - `zh_female_vv_jupiter_bigtts`（推荐，默认）
  - `zh_female_xiaohe_jupiter_bigtts`（甜美活泼女声，台湾口音）
  - `zh_male_yunzhou_jupiter_bigtts`（清爽沉稳男声）
  - `zh_male_xiaotian_jupiter_bigtts`（清爽磁性男声）
- `model`：默认是 `1.2.1.1`（O2.0 版本，支持内置音色）。如需使用 SC2.0 克隆音色，请改为 `2.2.0.0` 并配置对应的克隆音色 speaker_id。

### 音频桥接

首次运行建议保留默认值：

- `doubao 输入帧长 ms = 20`
- `feishu 输出帧长 ms = 20`
- `playback_prebuffer_ms = 60`
- `playback_prebuffer_timeout_ms = 80`

## 5. 加入会议并验证

1. 在飞书中先创建或打开一个视频会议。
2. 在赛场控制台顶部输入会议号 `meeting_no`。
3. 点击“加入会议”。
4. 飞书会议中应出现 Bot/飞聆参会者。
5. 会议中说话后，页面“字幕”区域应出现 ASR 或飞书字幕记录。
6. 点击预设或自定义 Section，后续字幕会归入当前分段。
7. 勾选一个或多个分段，填写点评提示词，点击“开麦点评”。
8. 会议中应能听到飞聆对所选分段进行点评。

## 6. 查看日志

页面底部“运行日志”可以查看最近事件。

本地日志文件：

```text
logs/backend.log
logs/frontend.log
```

如果启动失败，先看 `logs/backend.log`。如果页面显示后端连接失败，确认 3901 端口后端是否已启动。

## 7. 常见问题

### 缺少必填字段

启动会议时如果提示 `missing required fields`，按提示补齐飞书、豆包和音色参数后重新保存。

### Bot 没有进入会议

检查飞书应用权限、Bot 是否允许加入目标会议、会议号是否正确，以及应用是否已发布/启用到对应租户。

### 没有字幕

检查 ASR 配置、火山凭据、网络连通性，以及飞书会议是否有实际发言音频。ASR 配置留空时，会尝试回退使用豆包 `app_id/access_key`。

### 会议里听不到飞聆

先确认“开麦点评”后页面是否显示上行音频帧数。如果页面有上行帧但会议中听不到，通常是飞书会议侧没有播放 Bot 音频或实时音频权限未生效。

### HTTPS 证书错误

如果公司网络代理替换了 HTTPS 证书，可以在 `.env` 里配置公司 CA：

```text
INSIGHTTALK_CA_BUNDLE=/path/to/company-ca.pem
```

仅本地临时排查时，也可以关闭证书校验：

```text
INSIGHTTALK_SSL_VERIFY=false
```

## 8. 配置文件位置

页面保存的参数会写入本地：

```text
data/config.json
```

这个文件会包含飞书和火山引擎凭据，只应保存在本机私有环境中，不要提交到代码仓库或转发给他人。
