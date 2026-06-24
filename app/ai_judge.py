from __future__ import annotations

import array
from collections import deque
from dataclasses import dataclass
from math import sqrt
from typing import Any, Mapping


AI_JUDGE_CONTROL_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "name": "ai_judge_control",
    "description": "AI judge automation control instructions.",
    "strict": False,
    "schema": {
        "type": "object",
        "properties": {
            "confidence": {"type": "number"},
            "heard_summary": {"type": "string"},
            "reason": {"type": "string"},
            "actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": [
                                "none",
                                "mark_section",
                                "summarize_section",
                                "open_mic",
                                "close_mic",
                                "score_sections",
                            ],
                        },
                        "label": {"type": "string"},
                        "section_selector": {
                            "type": "string",
                            "enum": [
                                "current",
                                "previous",
                                "last_completed",
                                "latest",
                                "all_completed",
                                "all",
                            ],
                        },
                        "section_labels": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "trigger_text": {"type": "string"},
                        "reason": {"type": "string"},
                        "confidence": {"type": "number"},
                    },
                    "required": ["type"],
                    "additionalProperties": True,
                },
            },
        },
        "required": ["confidence", "actions"],
        "additionalProperties": True,
    },
}


@dataclass
class AiJudgeAudioWindow:
    pcm: bytes
    duration_ms: int
    rms: int
    chunk_count: int
    start_pts_ms: int = 0
    end_pts_ms: int = 0
    trigger_source: str = "local_vad"
    transcript_text: str = ""
    speaker: str = ""
    continued: bool = False


class AiJudgeAudioAccumulator:
    def __init__(self, *, min_audio_ms: int, max_audio_ms: int, sample_rate: int = 16000) -> None:
        self.min_audio_ms = max(200, int(min_audio_ms))
        self.max_audio_ms = max(self.min_audio_ms, int(max_audio_ms))
        self.sample_rate = sample_rate
        self._chunks: list[bytes] = []
        self._duration_ms = 0
        self._chunk_count = 0
        self._start_pts_ms = 0
        self._end_pts_ms = 0

    def append(self, pcm: bytes, *, duration_ms: int, pts_ms: int = 0) -> AiJudgeAudioWindow | None:
        if not pcm:
            return None
        if not self._chunks:
            self._start_pts_ms = int(pts_ms or 0)
        self._chunks.append(pcm)
        resolved_duration = int(duration_ms or _pcm_duration_ms(pcm, self.sample_rate))
        self._duration_ms += max(0, resolved_duration)
        self._chunk_count += 1
        self._end_pts_ms = int(pts_ms or 0) + resolved_duration
        if self._duration_ms >= self.max_audio_ms:
            return self.flush(force=True)
        return None

    def flush(self, *, force: bool = False) -> AiJudgeAudioWindow | None:
        if not self._chunks:
            return None
        if not force and self._duration_ms < self.min_audio_ms:
            return None
        pcm = b"".join(self._chunks)
        window = AiJudgeAudioWindow(
            pcm=pcm,
            duration_ms=self._duration_ms or _pcm_duration_ms(pcm, self.sample_rate),
            rms=pcm_rms(pcm),
            chunk_count=self._chunk_count,
            start_pts_ms=self._start_pts_ms,
            end_pts_ms=self._end_pts_ms,
        )
        self.clear()
        return window

    def clear(self) -> None:
        self._chunks = []
        self._duration_ms = 0
        self._chunk_count = 0
        self._start_pts_ms = 0
        self._end_pts_ms = 0


class AiJudgeUtteranceSegmenter:
    def __init__(
        self,
        *,
        min_audio_ms: int,
        max_audio_ms: int,
        speech_rms_threshold: int,
        endpoint_silence_ms: int,
        preroll_ms: int,
        sample_rate: int = 16000,
    ) -> None:
        self.min_audio_ms = max(200, int(min_audio_ms))
        self.max_audio_ms = max(self.min_audio_ms, int(max_audio_ms))
        self.speech_rms_threshold = max(0, int(speech_rms_threshold))
        self.endpoint_silence_ms = max(200, int(endpoint_silence_ms))
        self.preroll_ms = max(0, int(preroll_ms))
        self.sample_rate = sample_rate
        self._preroll: deque[tuple[bytes, int, int, int]] = deque()
        self._preroll_ms = 0
        self._chunks: list[tuple[bytes, int, int, int]] = []
        self._speech_ms = 0
        self._trailing_silence_ms = 0
        self._started = False

    def append(self, pcm: bytes, *, duration_ms: int, pts_ms: int = 0) -> AiJudgeAudioWindow | None:
        if not pcm:
            return None
        duration = int(duration_ms or _pcm_duration_ms(pcm, self.sample_rate))
        rms = pcm_rms(pcm)
        is_speech = rms >= self.speech_rms_threshold
        if not self._started:
            self._append_preroll(pcm, duration, pts_ms, rms)
            if not is_speech:
                return None
            self._started = True
            self._chunks = list(self._preroll)
            self._speech_ms = sum(item[1] for item in self._chunks)
            self._trailing_silence_ms = 0
            return None

        self._chunks.append((pcm, duration, pts_ms, rms))
        self._speech_ms += duration
        if is_speech:
            self._trailing_silence_ms = 0
        else:
            self._trailing_silence_ms += duration

        if self._speech_ms >= self.max_audio_ms:
            return self.flush(force=True, continued=True)
        if self._speech_ms >= self.min_audio_ms and self._trailing_silence_ms >= self.endpoint_silence_ms:
            return self.flush(force=True)
        return None

    def flush(self, *, force: bool = False, continued: bool = False) -> AiJudgeAudioWindow | None:
        if not self._chunks:
            return None
        duration = sum(item[1] for item in self._chunks)
        if not force and duration < self.min_audio_ms:
            return None
        # Trim endpoint silence from the utterance payload while keeping enough
        # context to make the final word audible.
        chunks = list(self._chunks)
        trim_budget = max(0, self._trailing_silence_ms - 180)
        while trim_budget > 0 and chunks:
            pcm, duration_ms, pts_ms, rms = chunks[-1]
            if rms >= self.speech_rms_threshold:
                break
            if duration_ms <= trim_budget:
                chunks.pop()
                trim_budget -= duration_ms
            else:
                break
        if not chunks:
            self.clear()
            return None
        pcm = b"".join(item[0] for item in chunks)
        window = AiJudgeAudioWindow(
            pcm=pcm,
            duration_ms=sum(item[1] for item in chunks),
            rms=pcm_rms(pcm),
            chunk_count=len(chunks),
            start_pts_ms=chunks[0][2],
            end_pts_ms=chunks[-1][2] + chunks[-1][1],
            trigger_source="local_vad",
            continued=continued,
        )
        self.clear()
        return window

    def clear(self) -> None:
        self._chunks = []
        self._speech_ms = 0
        self._trailing_silence_ms = 0
        self._started = False

    def _append_preroll(self, pcm: bytes, duration_ms: int, pts_ms: int, rms: int) -> None:
        self._preroll.append((pcm, duration_ms, pts_ms, rms))
        self._preroll_ms += duration_ms
        while self._preroll_ms > self.preroll_ms and self._preroll:
            _, removed_duration, _, _ = self._preroll.popleft()
            self._preroll_ms -= removed_duration


def pcm_rms(pcm: bytes) -> int:
    if len(pcm) < 2:
        return 0
    samples = array.array("h")
    even = len(pcm) - (len(pcm) % 2)
    samples.frombytes(pcm[:even])
    if not samples:
        return 0
    total = 0
    for sample in samples:
        total += int(sample) * int(sample)
    return int(sqrt(total / len(samples)))


def is_effective_audio(pcm: bytes, *, rms_threshold: int) -> bool:
    return pcm_rms(pcm) >= max(0, int(rms_threshold))


def normalize_control_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    confidence = _float(payload.get("confidence"), 0.0)
    actions = payload.get("actions")
    normalized: list[dict[str, Any]] = []
    if isinstance(actions, list):
        for action in actions:
            if not isinstance(action, Mapping):
                continue
            action_type = str(action.get("type") or "none").strip()
            if not action_type:
                action_type = "none"
            item = dict(action)
            item["type"] = action_type
            item["confidence"] = _float(item.get("confidence"), confidence)
            normalized.append(item)
    elif _bool(payload.get("ready_to_segment")):
        normalized.append(
            {
                "type": "mark_section",
                "label": str(payload.get("section_label") or "").strip(),
                "reason": str(payload.get("segment_reason") or payload.get("reason") or ""),
                "confidence": confidence,
            }
        )
    if _bool(payload.get("should_open_mic")):
        normalized.append(
            {
                "type": "open_mic",
                "section_selector": str(payload.get("section_selector") or "last_completed"),
                "trigger_text": str(payload.get("trigger_text") or ""),
                "reason": str(payload.get("mic_reason") or payload.get("reason") or ""),
                "confidence": confidence,
            }
        )
    if _bool(payload.get("should_score")):
        normalized.append(
            {
                "type": "score_sections",
                "section_selector": str(payload.get("section_selector") or "last_completed"),
                "reason": str(payload.get("score_reason") or payload.get("reason") or ""),
                "confidence": confidence,
            }
        )
    if not normalized:
        normalized.append({"type": "none", "confidence": confidence})
    return {
        "confidence": confidence,
        "heard_summary": str(payload.get("heard_summary") or ""),
        "reason": str(payload.get("reason") or ""),
        "actions": normalized[:5],
    }


def build_control_instructions(
    *,
    meeting_no: str,
    meeting_topic: str,
    agent_name: str,
    meeting_context: str,
    task_context: str,
    current_section: str,
    sections_text: str,
    min_confidence: float,
) -> str:
    return (
        f"你是{agent_name or '飞聆'}的赛场 AI 评委控制器，只根据会议语音和当前赛场状态输出控制指令 JSON。\n"
        "你不直接点评，不输出自然语言给会场，也不解释流程。\n\n"
        "可用动作：\n"
        "- none：没有足够证据时保持等待。\n"
        "- mark_section：主持人明确进入下一组、下一环节、点评环节、总结环节时，创建新章节。label 要短且可显示。\n"
        "- summarize_section：某章节结束后整理该章节内容。\n"
        "- open_mic：主持人或现场评委明确邀请飞聆/AI 评委/智能体点评或发言时开麦。\n"
        "- close_mic：主持人要求停止、进入下一流程或不再需要 AI 发言时关麦。\n"
        "- score_sections：明确进入评分、打分、登记成绩时触发评分。\n\n"
        "判断规则：\n"
        f"- 只有置信度 >= {min_confidence:.2f} 时才给出非 none 动作。\n"
        "- 不要因为普通讨论、寒暄、参赛者展示内容就自动分段或开麦。\n"
        "- 听到“有请下一组/下面请第 N 组/请评委点评/请飞聆点评/开始打分”等明确主持语后再行动。\n"
        "- 如果要点评，优先选择 last_completed；如果还在当前组展示但已被邀请点评，可以选择 current。\n"
        "- 输出必须是 JSON，且 actions 是数组。\n\n"
        f"会议号：{meeting_no}\n"
        f"会议主题：{meeting_topic or '未获取'}\n"
        f"当前章节：{current_section or '尚未开始'}\n"
        f"已有章节：\n{sections_text or '暂无'}\n\n"
        f"会议背景：\n{meeting_context or '未提供'}\n\n"
        f"任务背景：\n{task_context or '未提供'}"
    )


def build_recent_state_text(
    *,
    transcript_text: str,
    audio_ms: int,
    rms: int,
    trigger_source: str,
    utterance_text: str = "",
    continued: bool = False,
) -> str:
    parts = [
        "请分析本次触发内容，只返回控制 JSON。",
        f"触发来源：{trigger_source}。",
        f"本次音频窗口：{audio_ms} ms，RMS={rms}，continued={str(bool(continued)).lower()}。",
    ]
    if utterance_text.strip():
        parts.append("ASR 已确认完整话语：\n" + utterance_text.strip())
    parts.append("最近可参考字幕如下（可能延迟或不完整）：\n" + (transcript_text or "暂无字幕"))
    return "\n".join(parts)


def _pcm_duration_ms(pcm: bytes, sample_rate: int) -> int:
    return round(len(pcm) / 2 / sample_rate * 1000)


def _float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return False
