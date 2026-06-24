from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class FeishuConfig(BaseModel):
    app_id: str = ""
    app_secret: str = ""
    user_access_token: str = ""
    openapi_base_url: str = "https://open.feishu.cn"
    x_tt_env: str = ""
    x_use_ppe: bool = False
    bot_name: str = "会议助理"


class DoubaoConfig(BaseModel):
    app_id: str = ""
    access_key: str = ""
    app_key: str = "PlgvMymc7f3tQnJ6"
    resource_id: str = "volc.speech.dialog"
    websocket_url: str = "wss://openspeech.bytedance.com/api/v3/realtime/dialogue"
    tts_resource_id: str = "seed-tts-2.0"
    tts_websocket_url: str = "wss://openspeech.bytedance.com/api/v3/tts/bidirection"
    tts_model: str = "seed-tts-2.0-standard"
    tts_speaker: str = "zh_female_vv_uranus_bigtts"
    model: str = "1.2.1.1"
    speaker: str = "zh_female_vv_jupiter_bigtts"
    asr_end_smooth_window_ms: int = Field(default=1800, ge=500, le=50000)
    enable_custom_vad: bool = True
    enable_punc: bool = True
    enable_asr_twopass: bool = True
    speech_rate: int = Field(default=0, ge=-50, le=100)
    loudness_rate: int = Field(default=0, ge=-50, le=100)
    enable_loudness_norm: bool = False


class AsrConfig(BaseModel):
    app_key: str = ""
    access_key: str = ""
    api_key: str = ""
    resource_id: str = "volc.seedasr.sauc.duration"
    websocket_url: str = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"
    model_name: str = "bigmodel"
    language: str = "zh-CN"
    enable_nonstream: bool = True
    enable_speaker_info: bool = True
    ssd_version: str = "200"
    show_utterances: bool = True
    show_volume: bool = True
    show_speech_rate: bool = True
    enable_punc: bool = True
    enable_itn: bool = True
    enable_ddc: bool = True
    end_window_size: int = Field(default=800, ge=200, le=5000)
    audio_frame_ms: int = Field(default=200, ge=100, le=200)
    result_type: Literal["full", "single"] = "single"


class AgentProfile(BaseModel):
    name: str = "会议助理"
    system_role: str = "你是一个加入飞书会议的实时语音助理。你要在被问到时简洁回答，避免主动打断会议。"
    speaking_style: str = "自然、简洁、适合会议讨论。"
    meeting_context: str = ""
    enable_user_query_exit: bool = True
    enable_conversation_truncate: bool = True


class BridgeConfig(BaseModel):
    doubao_input_frame_ms: int = Field(default=20, ge=20, le=100)
    feishu_output_frame_ms: int = Field(default=20, ge=20, le=100)
    playback_prebuffer_ms: int = Field(default=60, ge=0, le=1000)
    playback_prebuffer_timeout_ms: int = Field(default=80, ge=0, le=2000)
    feishu_bot_events_poll_interval_ms: int = Field(default=500, ge=200, le=10000)


class AiJudgeConfig(BaseModel):
    ark_api_key: str = ""
    responses_base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    control_model: str = "doubao-seed-2-0-lite-260215"
    text_model: str = ""
    trigger_mode: Literal["local_vad", "asr_utterance"] = "local_vad"
    task_context: str = ""
    commentary_prompt: str = "你是现场 AI 评委飞聆。请基于整理后的章节内容给出专业、克制、可执行的点评，时长控制在 60 秒以内。"
    scoring_prompt: str = ""
    min_audio_ms: int = Field(default=1600, ge=200, le=30000)
    max_audio_ms: int = Field(default=6000, ge=500, le=60000)
    control_interval_ms: int = Field(default=2500, ge=100, le=60000)
    silence_rms_threshold: int = Field(default=120, ge=0, le=5000)
    endpoint_silence_ms: int = Field(default=800, ge=200, le=3000)
    preroll_ms: int = Field(default=300, ge=0, le=2000)
    min_confidence: float = Field(default=0.65, ge=0, le=1)
    auto_section_enabled: bool = True
    auto_summary_enabled: bool = True
    auto_mic_enabled: bool = True
    auto_score_enabled: bool = False
    reset_context_turns: int = Field(default=60, ge=1, le=500)


class AppConfig(BaseModel):
    feishu: FeishuConfig = Field(default_factory=FeishuConfig)
    doubao: DoubaoConfig = Field(default_factory=DoubaoConfig)
    asr: AsrConfig = Field(default_factory=AsrConfig)
    agent: AgentProfile = Field(default_factory=AgentProfile)
    bridge: BridgeConfig = Field(default_factory=BridgeConfig)
    ai_judge: AiJudgeConfig = Field(default_factory=AiJudgeConfig)
    updated_at: datetime = Field(default_factory=utc_now)


class SessionMode(str, Enum):
    one_to_one = "one_to_one"
    jury_review = "jury_review"
    arena = "arena"
    ai_judge = "ai_judge"


class StartSessionRequest(BaseModel):
    meeting_no: str
    mode: SessionMode = SessionMode.one_to_one
    config: Optional[AppConfig] = None
    dump_audio: bool = False
    judge_system_prompt: str = ""
    judge_asr_engine: Literal["feishu_subtitle", "realtime_dialogue", "asr2"] = "feishu_subtitle"


class SessionStatus(str, Enum):
    created = "created"
    joining = "joining"
    connecting_feishu = "connecting_feishu"
    connecting_doubao = "connecting_doubao"
    running = "running"
    leaving = "leaving"
    ended = "ended"
    failed = "failed"


class AudioStats(BaseModel):
    feishu_downstream_frames: int = 0
    feishu_downstream_bytes: int = 0
    doubao_upstream_frames: int = 0
    doubao_upstream_bytes: int = 0
    doubao_tts_frames: int = 0
    doubao_tts_bytes: int = 0
    feishu_upstream_frames: int = 0
    feishu_upstream_bytes: int = 0
    interrupts: int = 0


class SessionSnapshot(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    status: SessionStatus = SessionStatus.created
    mode: SessionMode = SessionMode.one_to_one
    meeting_no: str = ""
    meeting_id: Optional[str] = None
    meeting_topic: Optional[str] = None
    bot_left: bool = False
    agent_name: str = ""
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    ended_at: Optional[datetime] = None
    error: Optional[str] = None
    last_asr_text: str = ""
    last_agent_text: str = ""
    audio: AudioStats = Field(default_factory=AudioStats)
    asr_connected: bool = False
    mic_active: bool = False
    mic_connected: bool = False
    current_section: str = ""


class EventLog(BaseModel):
    ts: datetime = Field(default_factory=utc_now)
    session_id: str
    side: Literal["app", "feishu", "doubao", "audio"]
    direction: Literal["tx", "rx", "internal"] = "internal"
    event: str
    data: Dict[str, Any] = Field(default_factory=dict)


class JudgeReviewRequest(BaseModel):
    segment_ids: list[str] = Field(default_factory=list)
    source: Literal["text", "audio", "both"] = "text"
    system_prompt: str = ""
    review_engine: Literal["doubao", "agent"] = "agent"
    delivery_mode: Literal["tts_audio"] = "tts_audio"
    agent_task_prompt: str = ""
    codex_agent: str = ""


class ArenaSectionRequest(BaseModel):
    label: str = ""


class ArenaSectionContentRequest(BaseModel):
    text: str = ""


class ArenaMicRequest(BaseModel):
    section_ids: list[str] = Field(default_factory=list)
    system_prompt: str = ""
    trigger_text: str = ""


class ArenaScoreRequest(BaseModel):
    section_ids: list[str] = Field(default_factory=list)
    system_prompt: str = ""
    agent_task_prompt: str = ""
    codex_agent: str = ""
