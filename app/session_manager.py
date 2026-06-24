from __future__ import annotations

from datetime import datetime, timezone
import asyncio
import hashlib
import json
import re
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4
from typing import Any, Dict, List, Optional

from .ai_judge import (
    AI_JUDGE_CONTROL_SCHEMA,
    AiJudgeUtteranceSegmenter,
    AiJudgeAudioWindow,
    build_control_instructions,
    build_recent_state_text,
    pcm_rms,
    normalize_control_payload,
)
from .logging_utils import SessionLogger
from .models import AppConfig, JudgeReviewRequest, SessionMode, SessionSnapshot, SessionStatus, StartSessionRequest, utc_now
from .store import SESSIONS_DIR, ArenaStore, arena_meeting_archive


DOUBAO_UPSTREAM_SAMPLE_RATE = 16000
DOUBAO_UPSTREAM_FRAME_MS = 20
DOUBAO_UPSTREAM_LAG_RESET_MS = 100
FEISHU_UPSTREAM_SAMPLE_RATE = 24000
FEISHU_UPSTREAM_FRAME_MS = 20
PLAYBACK_PREBUFFER_MS = 60
PLAYBACK_PREBUFFER_TIMEOUT_MS = 80
PLAYBACK_IDLE_RESET_MS = 100
PLAYBACK_LAG_RESET_MS = 100
FEISHU_BOT_EVENTS_PAGE_SIZE = 100
FEISHU_BOT_EVENTS_PAGE_LIMIT = 20
FEISHU_BOT_EVENTS_POLL_INTERVAL_MS = 500
FEISHU_BOT_EVENTS_ERROR_INTERVAL_SECONDS = 5.0
ASR2_KEEPALIVE_INTERVAL_SECONDS = 4.0
ASR2_MIN_IDLE_FINALIZE_SECONDS = 1.0
ASR_UTTERANCE_MAX_MS = 30000
ASR_UTTERANCE_MAX_CHARS = 220
AI_JUDGE_AUDIO_HISTORY_MS = 45000
AI_JUDGE_ASR_AUDIO_MARGIN_MS = 300


@dataclass
class _PlaybackFrame:
    data: bytes
    frame_seq: int
    tts_response_seq: int
    source_event: str
    queued_at: float
    question_id: str = ""
    reply_id: str = ""
    tts_type: str = ""


@dataclass
class _AsrAudioFrame:
    data: bytes
    source: str
    feishu_pts_ms: int = 0
    feishu_duration_ms: int = 0


@dataclass
class _AiJudgeAudioChunk:
    data: bytes
    duration_ms: int
    pts_ms: int = 0
    rms: int = 0


@dataclass
class _AiJudgeAsrTrigger:
    text: str
    speaker: str = ""
    start_ms: int = 0
    end_ms: int = 0


@dataclass
class _AsrUtteranceSlice:
    text: str
    speaker: str = ""
    start_time: int = 0
    end_time: int = 0
    definite: bool = True


@dataclass
class _JudgeTextItem:
    ts: str
    text: str


@dataclass
class _JudgeSegment:
    segment_id: str
    start_at: str
    end_at: str
    start_audio_ms: int
    end_audio_ms: int
    start_audio_byte: int
    end_audio_byte: int
    text_start_index: int
    text_end_index: int
    text: str
    speaker: str = ""


@dataclass
class _JudgeReply:
    reply_id: str
    created_at: str
    segment_ids: List[str]
    source: str
    system_prompt: str
    input_text: str
    audio_file: str
    status: str
    audio_bytes: int
    review_engine: str = "doubao"
    delivery_mode: str = "tts_audio"
    output_text: str = ""
    error_message: str = ""


class MeetingAgentSession:
    def __init__(self, request: StartSessionRequest, config: AppConfig) -> None:
        self.config = config
        self.mode = request.mode
        self.snapshot = SessionSnapshot(
            meeting_no=request.meeting_no,
            mode=request.mode,
            agent_name=config.agent.name,
        )
        self.dump_audio = request.dump_audio
        self.logger = SessionLogger(self.snapshot.session_id)
        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._feishu: Any = None
        self._doubao: Any = None
        self._bot_left = False
        self._explicit_stop = False
        self._doubao_upstream_frame_ms = _frame_ms(config.bridge.doubao_input_frame_ms, DOUBAO_UPSTREAM_FRAME_MS)
        self._doubao_upstream_frame_bytes = _pcm_frame_bytes(
            DOUBAO_UPSTREAM_SAMPLE_RATE,
            self._doubao_upstream_frame_ms,
        )
        self._feishu_upstream_frame_ms = _frame_ms(config.bridge.feishu_output_frame_ms, FEISHU_UPSTREAM_FRAME_MS)
        self._feishu_upstream_frame_bytes = _pcm_frame_bytes(
            FEISHU_UPSTREAM_SAMPLE_RATE,
            self._feishu_upstream_frame_ms,
        )
        self._playback_prebuffer_ms = _non_negative_ms(config.bridge.playback_prebuffer_ms, PLAYBACK_PREBUFFER_MS)
        self._playback_prebuffer_timeout_ms = _non_negative_ms(
            config.bridge.playback_prebuffer_timeout_ms,
            PLAYBACK_PREBUFFER_TIMEOUT_MS,
        )
        self._feishu_bot_events_poll_interval_ms = _bounded_int(
            config.bridge.feishu_bot_events_poll_interval_ms,
            fallback=FEISHU_BOT_EVENTS_POLL_INTERVAL_MS,
            min_value=200,
            max_value=10000,
        )
        self._judge_mode = request.mode == SessionMode.jury_review
        self._judge_asr_engine = request.judge_asr_engine
        self._judge_prompt = request.judge_system_prompt.strip()
        self._judge_session_dir = SESSIONS_DIR / self.snapshot.session_id / "jury"
        self._judge_audio_file = self._judge_session_dir / "audio_16k.pcm"
        self._judge_text_file = self._judge_session_dir / "asr_lines.jsonl"
        self._judge_segments_file = self._judge_session_dir / "segments.json"
        self._judge_replies_file = self._judge_session_dir / "replies.json"
        self._judge_lock = asyncio.Lock()
        self._judge_text_items: List[_JudgeTextItem] = self._load_jsonl(self._judge_text_file, _decode_json_text_item)
        self._judge_segments: List[_JudgeSegment] = self._load_json_list(self._judge_segments_file, _decode_judge_segment)
        self._judge_replies: List[_JudgeReply] = self._load_json_list(self._judge_replies_file, _decode_judge_reply)
        self._judge_audio_byte_offset = self._judge_audio_file.stat().st_size if self._judge_audio_file.exists() else 0
        self._judge_audio_wall_anchor_ms: Optional[int] = None
        self._judge_audio_anchor_ms = round(self._judge_audio_byte_offset / 2 / DOUBAO_UPSTREAM_SAMPLE_RATE * 1000)
        self._judge_segment_audio_anchor = self._judge_audio_byte_offset
        self._judge_segment_text_anchor = len(self._judge_text_items)
        self._subtitle_seen_keys: set[str] = set()
        self._subtitle_poll_start_ms = 0
        if not self._judge_prompt:
            self._judge_prompt = "你是一个专业评委，给出清晰、可执行的评价。"
        self._judge_session_dir.mkdir(parents=True, exist_ok=True)

        # Arena edition runtime state. AI judge reuses the same media, transcript,
        # section, mic and scoring pipeline with an extra automation controller.
        self._ai_judge_mode = request.mode == SessionMode.ai_judge
        self._arena_mode = request.mode in {SessionMode.arena, SessionMode.ai_judge}
        self._arena_store: Optional[ArenaStore] = None
        self._asr_in_queue: Optional[asyncio.Queue] = None
        self._ai_judge_audio_queue: Optional[asyncio.Queue] = None
        self._ai_judge_asr_trigger_queue: Optional[asyncio.Queue] = None
        self._ai_judge_audio_history: deque[_AiJudgeAudioChunk] = deque()
        self._ai_judge_audio_history_ms = 0
        self._ai_judge_audio_clock_ms = 0
        self._arena_asr_seen: set[tuple] = set()
        self._current_section_id: Optional[str] = None
        self._mic_lock = asyncio.Lock()
        self._mic_active = False
        self._mic_should_run = False
        self._mic_doubao: Any = None
        self._mic_in_queue: Optional[asyncio.Queue] = None
        self._mic_playback_queue: Optional[asyncio.Queue] = None
        self._mic_interrupt_event: Optional[asyncio.Event] = None
        self._mic_tasks: List[asyncio.Task] = []
        self._score_tasks: set[asyncio.Task] = set()
        self._ai_judge_previous_response_id = ""
        self._ai_judge_turns = 0
        self._ai_judge_last_action_at: Dict[str, float] = {}
        self._ai_judge_last_control: Dict[str, Any] = {}
        self._ai_judge_lane_controls: Dict[str, Dict[str, Any]] = {}
        self._ai_judge_lane_turns: Dict[str, int] = {"local_vad": 0, "asr_utterance": 0}
        self._ai_judge_recent_asr_triggers: deque[_AiJudgeAsrTrigger] = deque()
        self._ai_judge_summary_tasks: set[asyncio.Task] = set()
        if self._arena_mode:
            self._arena_dir = SESSIONS_DIR / self.snapshot.session_id / "arena"
            self._arena_store = ArenaStore(self._arena_dir)
            restored = arena_meeting_archive.restore_to_store(request.meeting_no, self._arena_store)
            if restored.get("restored"):
                current = self._arena_store.current_section()
                if current:
                    self._current_section_id = str(current["id"])
                    self.snapshot.current_section = str(current["label"])
                self.logger.write(
                    "app",
                    "arena.sections_restored",
                    {
                        "meeting_no": request.meeting_no,
                        "sections": restored.get("restored", 0),
                        "archive_updated_at": restored.get("updated_at"),
                    },
                    "internal",
                )
            elif restored.get("error"):
                self.logger.write(
                    "app",
                    "arena.sections_restore_failed",
                    {"meeting_no": request.meeting_no, "error": restored.get("error")},
                    "internal",
                )
            self._asr_in_queue = asyncio.Queue()
            if self._ai_judge_mode:
                self._ai_judge_audio_queue = asyncio.Queue(maxsize=240)
                self._ai_judge_asr_trigger_queue = asyncio.Queue(maxsize=120)
            self._asr_frame_ms = min(max(int(self.config.asr.audio_frame_ms), 100), 200)
            self._asr_frame_bytes = _pcm_frame_bytes(DOUBAO_UPSTREAM_SAMPLE_RATE, self._asr_frame_ms)

    def start(self) -> None:
        if self._task is not None:
            return
        self._task = asyncio.create_task(self.run(), name=f"meeting-agent-{self.snapshot.session_id}")

    async def stop(self) -> None:
        if self.snapshot.status == SessionStatus.ended:
            await self._leave_bot(self._feishu)
            self.logger.close()
            return
        self.snapshot.status = SessionStatus.leaving
        self.snapshot.updated_at = utc_now()
        self._explicit_stop = True
        self._stop_event.set()
        self.logger.write("app", "session.stop_requested")
        if self._task and not self._task.done():
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        else:
            await self._close_clients(self._feishu, self._doubao, leave_bot=True)
        if self.snapshot.status == SessionStatus.leaving:
            self.snapshot.status = SessionStatus.ended
            self.snapshot.ended_at = utc_now()
            self.snapshot.updated_at = utc_now()
        self.logger.close()

    async def run(self) -> None:
        self.logger.write(
            "app",
            "session.start",
            {
                "meeting_no": self.snapshot.meeting_no,
                "bridge": self._bridge_log_payload(),
            },
        )
        feishu = None
        doubao = None
        try:
            from .audio.resample import resample_24k_to_16k
            from .clients.doubao import DoubaoRealtimeClient, build_start_session_payload
            from .clients.feishu import FeishuRealtimeClient

            self.snapshot.status = SessionStatus.joining
            self.snapshot.updated_at = utc_now()

            feishu = FeishuRealtimeClient(
                app_id=self.config.feishu.app_id,
                app_secret=_secret_value(self.config.feishu.app_secret),
                user_access_token=_secret_value(self.config.feishu.user_access_token),
                openapi_base_url=self.config.feishu.openapi_base_url,
                x_tt_env=self.config.feishu.x_tt_env,
                x_use_ppe=self.config.feishu.x_use_ppe,
            )
            self._feishu = feishu
            join_result = await feishu.join_bot(self.snapshot.meeting_no)
            meeting = join_result.get("meeting", join_result)
            self.snapshot.meeting_id = str(meeting.get("id") or "")
            self.snapshot.meeting_topic = meeting.get("topic")
            self._subtitle_poll_start_ms = _epoch_ms(utc_now())
            self.logger.write("feishu", "bot.joined", {"meeting": meeting}, "rx")

            use_asr2 = self._judge_mode and self._judge_asr_engine == "asr2"
            use_feishu_subtitle = self._judge_mode and self._judge_asr_engine == "feishu_subtitle"
            use_doubao_realtime = not (use_asr2 or use_feishu_subtitle or self._arena_mode)
            if use_doubao_realtime:
                doubao = DoubaoRealtimeClient(
                    app_id=self.config.doubao.app_id,
                    access_key=_secret_value(self.config.doubao.access_key),
                    speaker=self.config.doubao.speaker,
                    model=self.config.doubao.model,
                    app_key=self.config.doubao.app_key,
                    resource_id=self.config.doubao.resource_id,
                    url=self.config.doubao.websocket_url,
                )
                self._doubao = doubao

            async def connect_feishu_realtime() -> None:
                endpoint = await feishu.get_realtime_endpoint(self.snapshot.meeting_id)
                await feishu.connect(endpoint["websocket_url"])
                await feishu.create_session()
                self.logger.write(
                    "feishu",
                    "realtime.connected",
                    {
                        "expires_time": endpoint.get("expires_time"),
                        **feishu.last_server_message_summary(),
                    },
                )

            async def connect_doubao_session() -> None:
                if doubao is None:
                    return
                await doubao.connect()
                await doubao.start_connection()
                doubao_payload = _doubao_session_payload(self.config)
                start_payload = build_start_session_payload(
                    speaker=self.config.doubao.speaker,
                    model=self.config.doubao.model,
                    payload=doubao_payload,
                )
                self.logger.write("doubao", "session.start_payload", start_payload)
                await doubao.start_session(
                    model=self.config.doubao.model,
                    speaker=self.config.doubao.speaker,
                    payload=doubao_payload,
                )
                self.logger.write("doubao", "session.started", {"model": self.config.doubao.model})

            self.snapshot.status = SessionStatus.connecting_feishu
            self.snapshot.updated_at = utc_now()
            self.logger.write(
                "app",
                "media.connecting_parallel",
                {"judge_asr_engine": self._judge_asr_engine if self._judge_mode else ""},
            )
            if use_asr2 or use_feishu_subtitle or self._arena_mode:
                await connect_feishu_realtime()
            else:
                await asyncio.gather(connect_feishu_realtime(), connect_doubao_session())

            self.snapshot.status = SessionStatus.running
            self.snapshot.updated_at = utc_now()
            if self._arena_mode:
                # Two transcript chains run in parallel, each feeding a different
                # consumer:
                #   - ASR 2.0 over downstream audio -> real-time subtitle panel
                #     and the realtime 开麦 context (low latency, source="asr").
                #   - feishu subtitle events (poll + long-connection) -> the
                #     background record used for codex 评分 (higher latency but
                #     carries real speaker names, source="feishu").
                arena_tasks = [
                    self._arena_downstream_supervisor(feishu, resample_24k_to_16k),
                    self._arena_asr_supervisor(),
                    self._poll_feishu_bot_events(feishu),
                    self._watch_stop(),
                ]
                if self._ai_judge_mode:
                    arena_tasks.append(self._ai_judge_control_loop())
                await asyncio.gather(*arena_tasks)
            elif self._judge_mode and use_feishu_subtitle:
                await asyncio.gather(
                    self._record_feishu_audio_only(feishu, resample_24k_to_16k),
                    self._poll_feishu_bot_events(feishu),
                    self._watch_stop(),
                )
            elif self._judge_mode and use_asr2:
                await asyncio.gather(
                    self._feishu_to_asr2(feishu, resample_24k_to_16k),
                    self._watch_stop(),
                )
            elif self._judge_mode:
                await asyncio.gather(
                    self._feishu_to_doubao(feishu, doubao, resample_24k_to_16k),
                    self._judge_mode_doubao_loop(doubao),
                    self._watch_stop(),
                )
            else:
                await asyncio.gather(
                    self._feishu_to_doubao(feishu, doubao, resample_24k_to_16k),
                    self._doubao_to_feishu(doubao, feishu),
                    self._watch_stop(),
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.snapshot.status = SessionStatus.failed
            self.snapshot.error = f"{type(exc).__name__}: {exc}"
            self.logger.write("app", "session.failed", {"error": self.snapshot.error})
        finally:
            if self._arena_mode:
                await self._arena_teardown()
            await self._close_clients(feishu, doubao, leave_bot=self._explicit_stop or self.snapshot.status == SessionStatus.failed)
            self._feishu = None
            self._doubao = None
            if self.snapshot.status not in {SessionStatus.failed, SessionStatus.ended}:
                self.snapshot.status = SessionStatus.ended
            self.snapshot.ended_at = utc_now()
            self.snapshot.updated_at = utc_now()
            self.logger.write("app", "session.ended", {"status": self.snapshot.status.value})
            self.logger.close()

    async def _feishu_to_doubao(self, feishu: Any, doubao: Any, resample: Any) -> None:
        loop = asyncio.get_running_loop()
        frame_buffer = _PcmFrameBuffer(self._doubao_upstream_frame_bytes)
        next_send_at: Optional[float] = None
        frame_seq = 0
        async for audio in feishu.iter_downstream_audio():
            if self._stop_event.is_set():
                break
            pcm24 = audio.delta
            self.snapshot.audio.feishu_downstream_frames += 1
            self.snapshot.audio.feishu_downstream_bytes += len(pcm24)
            self.logger.write(
                "feishu",
                "audio.downstream.delta",
                {
                    "received_at": utc_now().isoformat(),
                    "bytes": len(pcm24),
                    "duration_ms": getattr(audio, "duration_ms", None),
                    "track_id": getattr(audio, "track_id", ""),
                    "source": getattr(audio, "source", ""),
                    "pts_ms": getattr(audio, "pts_ms", 0),
                    "sample_rate": getattr(audio, "sample_rate", 24000),
                    "server_event": audio.server_event or {},
                    "frontier_frame": audio.frontier_frame or {},
                },
                "rx",
            )
            pcm16 = resample(pcm24)
            self._record_judge_audio(pcm16)
            for frame_offset, frame in enumerate(frame_buffer.push(pcm16)):
                if next_send_at is None:
                    next_send_at = loop.time()
                now = loop.time()
                wait_seconds = next_send_at - now
                if wait_seconds > 0:
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=wait_seconds)
                    except asyncio.TimeoutError:
                        pass
                    if self._stop_event.is_set():
                        break
                elif -wait_seconds * 1000 > DOUBAO_UPSTREAM_LAG_RESET_MS:
                    next_send_at = loop.time()

                scheduled_at = next_send_at
                send_start = loop.time()
                await doubao.send_audio(frame)
                send_end = loop.time()
                frame_seq += 1
                self.snapshot.audio.doubao_upstream_frames += 1
                self.snapshot.audio.doubao_upstream_bytes += len(frame)
                duration = self._doubao_upstream_frame_ms / 1000
                next_send_at += duration
                self.logger.write(
                    "doubao",
                    "audio.upstream.send",
                    {
                        "frame_seq": frame_seq,
                        "bytes": len(frame),
                        "frame_ms": self._doubao_upstream_frame_ms,
                        "sample_rate": DOUBAO_UPSTREAM_SAMPLE_RATE,
                        "scheduled_drift_ms": _round_ms(send_start - scheduled_at),
                        "send_cost_ms": _round_ms(send_end - send_start),
                        "next_delay_ms": _round_ms(next_send_at - send_end),
                        "source_feishu_chunk_pts_ms": getattr(audio, "pts_ms", 0),
                        "source_feishu_frame_offset_ms": frame_offset * self._doubao_upstream_frame_ms,
                        "source_feishu_duration_ms": getattr(audio, "duration_ms", None),
                    },
                    "tx",
                )

    async def _record_feishu_audio_only(self, feishu: Any, resample: Any) -> None:
        async for audio in feishu.iter_downstream_audio():
            if self._stop_event.is_set():
                break
            pcm24 = audio.delta
            self.snapshot.audio.feishu_downstream_frames += 1
            self.snapshot.audio.feishu_downstream_bytes += len(pcm24)
            self.logger.write(
                "feishu",
                "audio.downstream.delta",
                {
                    "received_at": utc_now().isoformat(),
                    "bytes": len(pcm24),
                    "duration_ms": getattr(audio, "duration_ms", None),
                    "track_id": getattr(audio, "track_id", ""),
                    "source": getattr(audio, "source", ""),
                    "pts_ms": getattr(audio, "pts_ms", 0),
                    "sample_rate": getattr(audio, "sample_rate", 24000),
                    "server_event": audio.server_event or {},
                    "frontier_frame": audio.frontier_frame or {},
                    "judge_asr_engine": "feishu_subtitle",
                },
                "rx",
            )
            self._record_judge_audio(resample(pcm24))

    async def _poll_feishu_bot_events(self, feishu: Any) -> None:
        meeting_id = (self.snapshot.meeting_id or "").strip()
        if not meeting_id:
            self.logger.write("feishu", "subtitle.poll_skipped", {"reason": "missing_meeting_id"})
            return

        page_token = ""
        start_time = str(self._subtitle_poll_start_ms // 1000) if self._subtitle_poll_start_ms > 0 else ""
        last_error = ""
        self.logger.write(
            "feishu",
            "subtitle.poll_started",
            {
                "meeting_id": meeting_id,
                "start_time": start_time,
                "page_size": FEISHU_BOT_EVENTS_PAGE_SIZE,
                "interval_ms": self._feishu_bot_events_poll_interval_ms,
            },
        )

        while not self._stop_event.is_set():
            try:
                result = await self._fetch_feishu_bot_events_pages(
                    feishu,
                    meeting_id=meeting_id,
                    page_token=page_token,
                    start_time=start_time if not page_token else "",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if error != last_error:
                    self.logger.write("feishu", "subtitle.poll_failed", {"meeting_id": meeting_id, "error": error}, "rx")
                    last_error = error
                await self._wait_for_stop_timeout(FEISHU_BOT_EVENTS_ERROR_INTERVAL_SECONDS)
                continue

            if result.get("page_token"):
                page_token = str(result["page_token"])
            if last_error:
                self.logger.write("feishu", "subtitle.poll_recovered", {"meeting_id": meeting_id}, "rx")
                last_error = ""
            if result["event_count"] or result["recorded"]:
                self.logger.write(
                    "feishu",
                    "subtitle.events_polled",
                    {
                        "meeting_id": meeting_id,
                        "pages": result["pages"],
                        "event_count": result["event_count"],
                        "recorded": result["recorded"],
                        "has_more": result["has_more"],
                        "page_token": page_token,
                    },
                    "rx",
                )
            await self._wait_for_stop_timeout(self._feishu_bot_events_poll_interval_ms / 1000)

    async def _fetch_feishu_bot_events_pages(
        self,
        feishu: Any,
        *,
        meeting_id: str,
        page_token: str,
        start_time: str,
    ) -> Dict[str, Any]:
        cursor = page_token
        last_page_token = page_token
        event_count = 0
        recorded = 0
        has_more = False
        pages = 0

        while not self._stop_event.is_set() and pages < FEISHU_BOT_EVENTS_PAGE_LIMIT:
            data = await feishu.get_bot_events(
                meeting_id,
                page_token=cursor,
                page_size=FEISHU_BOT_EVENTS_PAGE_SIZE,
                start_time=start_time if not cursor else "",
            )
            raw_events = data.get("events") or []
            events = raw_events if isinstance(raw_events, list) else []
            for event in events:
                if isinstance(event, dict):
                    recorded += self._consume_feishu_subtitle_event(event, source="poll")
            event_count += len(events)
            pages += 1

            next_page_token = str(data.get("page_token") or "")
            if next_page_token:
                last_page_token = next_page_token
            has_more = bool(data.get("has_more"))
            if not has_more or not next_page_token:
                break
            if next_page_token == cursor:
                break
            cursor = next_page_token

        return {
            "page_token": last_page_token,
            "event_count": event_count,
            "recorded": recorded,
            "has_more": has_more,
            "pages": pages,
        }

    async def _wait_for_stop_timeout(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    def _consume_feishu_subtitle_event(self, event: Any, *, source: str) -> int:
        if not isinstance(event, dict):
            return 0
        payload = event.get("payload")
        if isinstance(payload, str):
            with suppress(Exception):
                payload = json.loads(payload)
        if not isinstance(payload, dict):
            payload = event.get("event")
        if isinstance(payload, str):
            with suppress(Exception):
                payload = json.loads(payload)
        if not isinstance(payload, dict):
            return 0
        activity_items = _extract_feishu_activity_items(payload)
        if not activity_items:
            return 0
        event_id = str(event.get("event_id") or "")
        recorded = 0
        for activity_index, activity in enumerate(activity_items):
            if not isinstance(activity, dict):
                continue
            if str(activity.get("activity_event_type") or "") != "transcript_received":
                continue
            transcripts = activity.get("transcript_received_items") or []
            if not isinstance(transcripts, list):
                continue
            for transcript_index, transcript in enumerate(transcripts):
                if not isinstance(transcript, dict):
                    continue
                text = str(transcript.get("text") or "").strip()
                if not text:
                    continue
                sentence_id = str(transcript.get("sentence_id") or "")
                start_epoch_ms = _subtitle_time_to_epoch_ms(transcript.get("start_time_ms"))
                end_epoch_ms = _subtitle_time_to_epoch_ms(transcript.get("end_time_ms"))
                key = sentence_id or f"{event_id}:{activity_index}:{transcript_index}:{start_epoch_ms}:{end_epoch_ms}:{text}"
                if key in self._subtitle_seen_keys:
                    continue
                self._subtitle_seen_keys.add(key)
                speaker = _subtitle_speaker_label(transcript.get("speaker"))
                tagged_text = _speaker_tagged_text(speaker, text)
                start_audio_ms, end_audio_ms = self._subtitle_epoch_to_audio_ms(start_epoch_ms, end_epoch_ms)
                if self._arena_mode and self._arena_store is not None:
                    # Arena: feishu subtitles are the background record for codex
                    # scoring. Store raw text + real speaker name separately under
                    # source="feishu"; the live panel uses the ASR source instead.
                    self._arena_store.add_transcript(
                        speaker=speaker,
                        text=text,
                        audio_start_ms=start_epoch_ms,
                        audio_end_ms=end_epoch_ms,
                        section_id=self._current_section_id,
                        source="feishu",
                    )
                else:
                    self._record_judge_text(
                        tagged_text,
                        speaker=speaker,
                        start_audio_ms=start_audio_ms,
                        end_audio_ms=end_audio_ms,
                    )
                self.snapshot.last_asr_text = tagged_text
                self.logger.write(
                    "feishu",
                    "subtitle.transcript_received",
                    {
                        "sentence_id": sentence_id,
                        "source": source,
                        "speaker": speaker,
                        "language": str(transcript.get("language") or ""),
                        "start_time_ms": start_epoch_ms,
                        "end_time_ms": end_epoch_ms,
                        "start_audio_ms": start_audio_ms,
                        "end_audio_ms": end_audio_ms,
                        "text": tagged_text,
                        "raw_text": text,
                    },
                    "rx",
                )
                recorded += 1
        return recorded

    def consume_feishu_meeting_activity(self, event: Dict[str, Any], header: Dict[str, Any] | None = None) -> int:
        if not self.wants_feishu_subtitle_events():
            return 0
        received_at = utc_now().isoformat()
        envelope = {
            "event_id": str((header or {}).get("event_id") or ""),
            "event": event,
        }
        summary = _feishu_meeting_activity_summary(event)
        recorded = self._consume_feishu_subtitle_event(envelope, source="long_connection")
        self.logger.write(
            "feishu",
            "subtitle.event_received",
            {
                "received_at": received_at,
                "event_id": envelope["event_id"],
                "event_type": str((header or {}).get("event_type") or ""),
                "event_create_time": str((header or {}).get("create_time") or ""),
                "header": header or {},
                "recorded": recorded,
                "event_keys": sorted(event.keys()),
                **summary,
            },
            "rx",
        )
        return recorded

    def _subtitle_epoch_to_audio_ms(self, start_epoch_ms: int, end_epoch_ms: int) -> tuple[int, int]:
        if not self._judge_audio_wall_anchor_ms or start_epoch_ms <= 0 or end_epoch_ms <= 0:
            return 0, 0
        start_audio_ms = max(0, self._judge_audio_anchor_ms + start_epoch_ms - self._judge_audio_wall_anchor_ms)
        end_audio_ms = max(start_audio_ms, self._judge_audio_anchor_ms + end_epoch_ms - self._judge_audio_wall_anchor_ms)
        return start_audio_ms, end_audio_ms

    async def _feishu_to_asr2(self, feishu: Any, resample: Any) -> None:
        from .clients.asr import DoubaoAsrClient, build_asr2_request_payload

        frame_ms = min(max(int(self.config.asr.audio_frame_ms), 100), 200)
        frame_bytes = _pcm_frame_bytes(DOUBAO_UPSTREAM_SAMPLE_RATE, frame_ms)
        frame_buffer = _PcmFrameBuffer(frame_bytes)
        audio_queue: asyncio.Queue[Optional[_AsrAudioFrame]] = asyncio.Queue()
        asr = DoubaoAsrClient(
            app_key=self.config.asr.app_key or self.config.doubao.app_id,
            access_key=_secret_value(self.config.asr.access_key or self.config.doubao.access_key),
            api_key=self.config.asr.api_key,
            resource_id=self.config.asr.resource_id,
            url=self.config.asr.websocket_url,
        )
        await asr.connect()
        await asr.start(
            build_asr2_request_payload(
                model_name=self.config.asr.model_name,
                language=self.config.asr.language,
                enable_nonstream=self.config.asr.enable_nonstream,
                enable_speaker_info=self.config.asr.enable_speaker_info,
                ssd_version=self.config.asr.ssd_version,
                show_utterances=self.config.asr.show_utterances,
                show_volume=self.config.asr.show_volume,
                show_speech_rate=self.config.asr.show_speech_rate,
                enable_punc=self.config.asr.enable_punc,
                enable_itn=self.config.asr.enable_itn,
                enable_ddc=self.config.asr.enable_ddc,
                end_window_size=self.config.asr.end_window_size,
                result_type=self.config.asr.result_type,
            )
        )
        self.logger.write(
            "doubao",
            "asr2.session.started",
            {
                "resource_id": self.config.asr.resource_id,
                "url": self.config.asr.websocket_url,
                "frame_ms": frame_ms,
                "enable_speaker_info": self.config.asr.enable_speaker_info,
                "end_window_size": self.config.asr.end_window_size,
            },
            "tx",
        )

        async def read_feishu_audio() -> None:
            async for audio in feishu.iter_downstream_audio():
                if self._stop_event.is_set():
                    break
                pcm24 = audio.delta
                self.snapshot.audio.feishu_downstream_frames += 1
                self.snapshot.audio.feishu_downstream_bytes += len(pcm24)
                self.logger.write(
                    "feishu",
                    "audio.downstream.delta",
                    {
                        "received_at": utc_now().isoformat(),
                        "bytes": len(pcm24),
                        "duration_ms": getattr(audio, "duration_ms", None),
                        "track_id": getattr(audio, "track_id", ""),
                        "source": getattr(audio, "source", ""),
                        "pts_ms": getattr(audio, "pts_ms", 0),
                        "sample_rate": getattr(audio, "sample_rate", 24000),
                        "server_event": audio.server_event or {},
                        "frontier_frame": audio.frontier_frame or {},
                    },
                    "rx",
                )
                pcm16 = resample(pcm24)
                for frame in frame_buffer.push(pcm16):
                    await audio_queue.put(
                        _AsrAudioFrame(
                            data=frame,
                            source="feishu",
                            feishu_pts_ms=getattr(audio, "pts_ms", 0),
                            feishu_duration_ms=int(getattr(audio, "duration_ms", 0) or 0),
                        )
                    )
            final_frame = frame_buffer.flush(pad=True)
            if final_frame:
                await audio_queue.put(_AsrAudioFrame(data=final_frame, source="feishu_flush"))
            await audio_queue.put(None)

        async def send_asr_audio() -> None:
            frame_seq = 0
            finalize_silence_ms = max(frame_ms, int(self.config.asr.end_window_size))
            silence_frame = b"\x00" * frame_bytes
            real_audio_ms = 0
            injected_silence_ms = 0
            idle_finalized = False

            async def send_frame(frame: _AsrAudioFrame) -> None:
                nonlocal frame_seq, real_audio_ms, injected_silence_ms
                send_start = asyncio.get_running_loop().time()
                await asr.send_audio(frame.data)
                send_end = asyncio.get_running_loop().time()
                frame_seq += 1
                self.snapshot.audio.doubao_upstream_frames += 1
                self.snapshot.audio.doubao_upstream_bytes += len(frame.data)
                self._record_judge_audio(frame.data)
                if frame.source.startswith("feishu"):
                    real_audio_ms += frame_ms
                else:
                    injected_silence_ms += frame_ms
                self.logger.write(
                    "doubao",
                    "asr2.audio.send",
                    {
                        "frame_seq": frame_seq,
                        "bytes": len(frame.data),
                        "frame_ms": frame_ms,
                        "sample_rate": DOUBAO_UPSTREAM_SAMPLE_RATE,
                        "source": frame.source,
                        "send_cost_ms": _round_ms(send_end - send_start),
                        "real_audio_ms": real_audio_ms,
                        "injected_silence_ms": injected_silence_ms,
                        "sent_audio_ms": real_audio_ms + injected_silence_ms,
                        "source_feishu_chunk_pts_ms": frame.feishu_pts_ms,
                        "source_feishu_duration_ms": frame.feishu_duration_ms or None,
                    },
                    "tx",
                )

            while not self._stop_event.is_set():
                timeout_seconds = (
                    ASR2_KEEPALIVE_INTERVAL_SECONDS
                    if idle_finalized
                    else max(ASR2_MIN_IDLE_FINALIZE_SECONDS, finalize_silence_ms / 1000)
                )
                try:
                    queued_frame = await asyncio.wait_for(audio_queue.get(), timeout=timeout_seconds)
                except asyncio.TimeoutError:
                    if idle_finalized:
                        await send_frame(_AsrAudioFrame(data=silence_frame, source="keepalive"))
                    else:
                        silence_frames = max(1, round(finalize_silence_ms / frame_ms))
                        for _ in range(silence_frames):
                            await send_frame(_AsrAudioFrame(data=silence_frame, source="finalize_silence"))
                        idle_finalized = True
                        self.logger.write(
                            "doubao",
                            "asr2.finalize_silence_sent",
                            {
                                "frames": silence_frames,
                                "silence_ms": silence_frames * frame_ms,
                                "real_audio_ms": real_audio_ms,
                                "injected_silence_ms": injected_silence_ms,
                            },
                            "tx",
                        )
                    continue
                if queued_frame is None:
                    break

                if queued_frame.source.startswith("feishu"):
                    idle_finalized = False
                await send_frame(queued_frame)
            with suppress(Exception):
                await asr.finish()

        async def read_asr_results() -> None:
            seen_utterances: set[tuple[int, int, str, str]] = set()
            async for result in asr.iter_results():
                if self._stop_event.is_set():
                    break
                definite_count = 0
                for utterance in result.utterances:
                    if not utterance.definite:
                        continue
                    key = (utterance.start_time, utterance.end_time, utterance.text, utterance.speaker)
                    if key in seen_utterances:
                        continue
                    seen_utterances.add(key)
                    slices = _split_asr_utterance(utterance)
                    if len(slices) > 1:
                        self.logger.write(
                            "doubao",
                            "asr2.utterance_split",
                            {
                                "sequence": result.sequence,
                                "original_ms": max(0, int(utterance.end_time or 0) - int(utterance.start_time or 0)),
                                "original_chars": len(str(utterance.text or "")),
                                "segments": len(slices),
                            },
                            "internal",
                        )
                    definite_count += len(slices)
                    for item in slices:
                        self.snapshot.last_asr_text = item.text
                        self._record_judge_text(
                            item.text,
                            speaker=item.speaker,
                            start_audio_ms=item.start_time,
                            end_audio_ms=item.end_time,
                        )
                self.logger.write(
                    "doubao",
                    "asr2.result",
                    {
                        "sequence": result.sequence,
                        "text_chars": len(result.text),
                        "utterance_count": len(result.utterances),
                        "definite_count": definite_count,
                        "payload": result.payload,
                    },
                    "rx",
                )

        reader = asyncio.create_task(read_feishu_audio(), name=f"asr2-feishu-reader-{self.snapshot.session_id}")
        sender = asyncio.create_task(send_asr_audio(), name=f"asr2-sender-{self.snapshot.session_id}")
        receiver = asyncio.create_task(read_asr_results(), name=f"asr2-reader-{self.snapshot.session_id}")
        stopper = asyncio.create_task(self._stop_event.wait(), name=f"asr2-stop-{self.snapshot.session_id}")
        asr_failed = ""
        feishu_failed = False
        try:
            done, _ = await asyncio.wait(
                {reader, sender, receiver, stopper},
                return_when=asyncio.FIRST_EXCEPTION,
            )
            if stopper in done:
                return
            for task in done:
                if task is stopper or task.cancelled():
                    continue
                task_exc = task.exception()
                if task_exc is None:
                    continue
                feishu_failed = task is reader
                raise task_exc
        except Exception as exc:
            if feishu_failed:
                raise
            if self._stop_event.is_set():
                return
            asr_failed = f"{type(exc).__name__}: {exc}"
            self.snapshot.error = asr_failed
            self.snapshot.updated_at = utc_now()
            self.logger.write("doubao", "asr2.failed", {"error": asr_failed}, "rx")
        finally:
            reader.cancel()
            sender.cancel()
            receiver.cancel()
            stopper.cancel()
            with suppress(asyncio.CancelledError):
                await reader
            with suppress(asyncio.CancelledError):
                await sender
            with suppress(asyncio.CancelledError):
                await receiver
            with suppress(asyncio.CancelledError):
                await stopper
            with suppress(Exception):
                await asr.close()
        if asr_failed and not self._stop_event.is_set():
            try:
                await self._record_feishu_audio_only(feishu, resample)
            except Exception as exc:
                self.logger.write(
                    "feishu",
                    "asr2.drain_failed",
                    {"error": f"{type(exc).__name__}: {exc}"},
                    "rx",
                )

    async def _doubao_to_feishu(self, doubao: Any, feishu: Any) -> None:
        playback_queue: asyncio.Queue[Optional[_PlaybackFrame]] = asyncio.Queue()
        interrupt_event = asyncio.Event()
        reader = asyncio.create_task(
            self._doubao_event_reader(doubao, feishu, playback_queue, interrupt_event),
            name=f"doubao-reader-{self.snapshot.session_id}",
        )
        player = asyncio.create_task(
            self._feishu_playback_loop(feishu, playback_queue, interrupt_event),
            name=f"feishu-playback-{self.snapshot.session_id}",
        )
        try:
            await asyncio.gather(reader, player)
        finally:
            reader.cancel()
            player.cancel()
            with suppress(asyncio.CancelledError):
                await reader
            with suppress(asyncio.CancelledError):
                await player

    async def _judge_mode_doubao_loop(self, doubao: Any) -> None:
        frame_buffer = _PcmFrameBuffer(self._feishu_upstream_frame_bytes)
        playback_frame_seq = 0
        tts_response_seq = 0
        async for event in doubao.iter_events():
            if self._stop_event.is_set():
                break
            name = event.name
            protocol = _doubao_protocol_summary(event)
            if event.audio is not None:
                tts_response_seq += 1
                audio_bytes = len(event.audio)
                self.snapshot.audio.doubao_tts_frames += 1
                self.snapshot.audio.doubao_tts_bytes += audio_bytes
                for _ in frame_buffer.push(event.audio):
                    playback_frame_seq += 1
                self.logger.write(
                    "doubao",
                    "TTSResponse" if name == "TTSResponse" else "AudioResponse",
                    {
                        "tts_response_seq": tts_response_seq,
                        "event_id": event.event_id,
                        "name": name,
                        "bytes": audio_bytes,
                        "audio_sha256": _sha256_hex(event.audio),
                        "playback_frame_seq": playback_frame_seq,
                        "protocol": protocol,
                    },
                    "rx",
                )
            elif name == "ASRResponse":
                text = _extract_asr_text(event.payload)
                if text:
                    self.snapshot.last_asr_text = text
                    self._record_judge_text(text, event.payload)
                self.logger.write("doubao", "ASRResponse", {"text": text, "payload": event.payload, "protocol": protocol}, "rx")
            elif name == "ChatResponse":
                text = str(event.payload.get("content") or "")
                if text:
                    self.snapshot.last_agent_text = text
                self.logger.write("doubao", "ChatResponse", {"text": text, "payload": event.payload, "protocol": protocol}, "rx")
            elif name in {"TTSSentenceEnd", "ChatEnded", "ASREnded", "UsageResponse"}:
                self.logger.write("doubao", name, _doubao_log_payload(event, protocol), "rx")
            elif name == "Unknown" or name.startswith("Event"):
                summary = _doubao_event_summary(event)
                summary["protocol"] = protocol
                self.logger.write("doubao", "event.unhandled", summary, "rx")
            elif name.endswith("Error") or name in {"SessionFailed", "ConnectionFailed", "DialogCommonError"}:
                self.logger.write("doubao", name, _doubao_log_payload(event, protocol), "rx")
                self.snapshot.error = _doubao_error_text(event)
                self.snapshot.status = SessionStatus.failed
                self.snapshot.updated_at = utc_now()
                self._stop_event.set()
                break

    async def _doubao_event_reader(
        self,
        doubao: Any,
        feishu: Any,
        playback_queue: asyncio.Queue[Optional[_PlaybackFrame]],
        interrupt_event: asyncio.Event,
        *,
        kill_session: bool = True,
    ) -> None:
        loop = asyncio.get_running_loop()
        frame_buffer = _PcmFrameBuffer(self._feishu_upstream_frame_bytes)
        playback_frame_seq = 0
        tts_response_seq = 0
        interrupt_seq = 0
        current_tts: Dict[str, str] = {}
        async for event in doubao.iter_events():
            if self._stop_event.is_set():
                break
            name = event.name
            protocol = _doubao_protocol_summary(event)
            if event.audio is not None:
                tts_response_seq += 1
                audio_bytes = len(event.audio)
                self.snapshot.audio.doubao_tts_frames += 1
                self.snapshot.audio.doubao_tts_bytes += audio_bytes
                dropped_by_interrupt = interrupt_event.is_set()
                frames_enqueued = 0
                if not dropped_by_interrupt:
                    for frame in frame_buffer.push(event.audio):
                        playback_frame_seq += 1
                        frames_enqueued += 1
                        _put_playback_frame(
                            playback_queue,
                            _PlaybackFrame(
                                data=frame,
                                frame_seq=playback_frame_seq,
                                tts_response_seq=tts_response_seq,
                                source_event=name,
                                queued_at=loop.time(),
                                question_id=current_tts.get("question_id", ""),
                                reply_id=current_tts.get("reply_id", ""),
                                tts_type=current_tts.get("tts_type", ""),
                            ),
                        )
                self.logger.write(
                    "doubao",
                    "TTSResponse" if name == "TTSResponse" else "AudioResponse",
                    {
                        "tts_response_seq": tts_response_seq,
                        "event_id": event.event_id,
                        "name": name,
                        "bytes": audio_bytes,
                        "audio_sha256": _sha256_hex(event.audio),
                        "frames_enqueued": frames_enqueued,
                        "queued_frames": 0 if dropped_by_interrupt else playback_queue.qsize(),
                        "dropped_by_interrupt": dropped_by_interrupt,
                        "question_id": current_tts.get("question_id", ""),
                        "reply_id": current_tts.get("reply_id", ""),
                        "protocol": protocol,
                    },
                    "rx",
                )
            elif name == "ASRInfo":
                self.snapshot.audio.interrupts += 1
                interrupt_seq += 1
                interrupt_received_at = loop.time()
                first_interrupt = not interrupt_event.is_set()
                payload = dict(event.payload) if isinstance(event.payload, dict) else {}
                self.logger.write(
                    "audio",
                    "interrupt.detected",
                    {
                        "interrupt_seq": interrupt_seq,
                        "first_interrupt": first_interrupt,
                        "asr_task_id": payload.get("asr_task_id"),
                        "question_id": payload.get("question_id"),
                        "round_id": payload.get("round_id"),
                        "playback_queue_frames": playback_queue.qsize(),
                        "frame_buffer_bytes": frame_buffer.buffered_bytes,
                    },
                    "internal",
                )
                dropped = _clear_playback_queue(playback_queue)
                frame_buffer.clear()
                interrupt_event.set()
                clear_result, interrupt_result = await asyncio.gather(
                    _timed_await(feishu.clear_upstream_audio()),
                    _timed_await(doubao.client_interrupt()) if first_interrupt else _timed_await(_noop()),
                )
                total_interrupt_cost_ms = _round_ms(loop.time() - interrupt_received_at)
                payload["interrupt_seq"] = interrupt_seq
                payload["first_interrupt"] = first_interrupt
                payload["dropped_playback_frames"] = dropped["frames"]
                payload["dropped_playback_bytes"] = dropped["bytes"]
                payload["dropped_playback_ms"] = dropped["duration_ms"]
                payload["dropped_playback_replies"] = dropped["replies"]
                payload["feishu_clear_cost_ms"] = clear_result["cost_ms"]
                payload["doubao_interrupt_cost_ms"] = interrupt_result["cost_ms"]
                payload["total_interrupt_cost_ms"] = total_interrupt_cost_ms
                payload["protocol"] = protocol
                if clear_result.get("error"):
                    payload["feishu_clear_error"] = clear_result["error"]
                if interrupt_result.get("error"):
                    payload["doubao_interrupt_error"] = interrupt_result["error"]
                self.logger.write(
                    "audio",
                    "interrupt.completed",
                    {
                        "interrupt_seq": interrupt_seq,
                        "first_interrupt": first_interrupt,
                        "dropped_playback_frames": dropped["frames"],
                        "dropped_playback_bytes": dropped["bytes"],
                        "dropped_playback_ms": dropped["duration_ms"],
                        "dropped_playback_replies": dropped["replies"],
                        "feishu_clear_ok": clear_result["ok"],
                        "feishu_clear_cost_ms": clear_result["cost_ms"],
                        "feishu_clear_error": clear_result.get("error", ""),
                        "doubao_interrupt_ok": interrupt_result["ok"],
                        "doubao_interrupt_cost_ms": interrupt_result["cost_ms"],
                        "doubao_interrupt_error": interrupt_result.get("error", ""),
                        "total_interrupt_cost_ms": total_interrupt_cost_ms,
                    },
                    "internal",
                )
                self.logger.write("doubao", "ASRInfo.interrupt", payload, "rx")
            elif name == "ASRResponse":
                text = _extract_asr_text(event.payload)
                if text:
                    self.snapshot.last_asr_text = text
                self.logger.write("doubao", "ASRResponse", {"text": text, "payload": event.payload, "protocol": protocol}, "rx")
            elif name == "ChatResponse":
                text = str(event.payload.get("content") or "")
                if text:
                    self.snapshot.last_agent_text = text
                self.logger.write("doubao", "ChatResponse", {"text": text, "payload": event.payload, "protocol": protocol}, "rx")
            elif name == "ASREnded":
                self.logger.write("doubao", name, _doubao_log_payload(event, protocol), "rx")
            elif name == "TTSSentenceStart":
                if interrupt_event.is_set():
                    _clear_playback_queue(playback_queue)
                    frame_buffer.clear()
                interrupt_event.clear()
                tts_payload = event.payload if isinstance(event.payload, dict) else {}
                current_tts = {
                    "question_id": str(tts_payload.get("question_id") or ""),
                    "reply_id": str(tts_payload.get("reply_id") or ""),
                    "tts_type": str(tts_payload.get("tts_type") or ""),
                }
                self.logger.write("doubao", name, _doubao_log_payload(event, protocol), "rx")
            elif name == "TTSEnded":
                if not interrupt_event.is_set():
                    final_frame = frame_buffer.flush(pad=True)
                    if final_frame:
                        playback_frame_seq += 1
                        _put_playback_frame(
                            playback_queue,
                            _PlaybackFrame(
                                data=final_frame,
                                frame_seq=playback_frame_seq,
                                tts_response_seq=tts_response_seq,
                                source_event="TTSEnded.flush",
                                queued_at=loop.time(),
                                question_id=current_tts.get("question_id", ""),
                                reply_id=current_tts.get("reply_id", ""),
                                tts_type=current_tts.get("tts_type", ""),
                            ),
                        )
                self.logger.write("doubao", name, _doubao_log_payload(event, protocol), "rx")
            elif name in {"TTSSentenceEnd", "ChatEnded", "UsageResponse"}:
                if name == "TTSSentenceEnd" and isinstance(event.payload, dict):
                    sentence = str(event.payload.get("text") or "").strip()
                    if sentence:
                        self.snapshot.last_agent_text = sentence
                self.logger.write("doubao", name, _doubao_log_payload(event, protocol), "rx")
            elif name.endswith("Error") or name in {"SessionFailed", "ConnectionFailed"}:
                self.logger.write("doubao", name, _doubao_log_payload(event, protocol), "rx")
                if kill_session:
                    self.snapshot.error = _doubao_error_text(event)
                    self.snapshot.status = SessionStatus.failed
                    self.snapshot.updated_at = utc_now()
                    self._stop_event.set()
                    with suppress(Exception):
                        await feishu.close_session()
                else:
                    self.snapshot.mic_connected = False
                    self.snapshot.updated_at = utc_now()
                break
            elif name == "Unknown" or name.startswith("Event"):
                summary = _doubao_event_summary(event)
                summary["protocol"] = protocol
                self.logger.write("doubao", "event.unhandled", summary, "rx")
        _put_playback_sentinel(playback_queue)

    async def _feishu_playback_loop(
        self,
        feishu: Any,
        playback_queue: asyncio.Queue[Optional[_PlaybackFrame]],
        interrupt_event: asyncio.Event,
    ) -> None:
        loop = asyncio.get_running_loop()
        next_send_at: Optional[float] = None
        while not self._stop_event.is_set():
            playback_frame = await playback_queue.get()
            if playback_frame is None:
                break
            if interrupt_event.is_set():
                next_send_at = None
                self.logger.write(
                    "audio",
                    "playback.frame_dropped",
                    _playback_frame_trace(playback_frame, reason="interrupt_before_prebuffer"),
                    "internal",
                )
                continue
            if next_send_at is None:
                prebuffer_start = loop.time()
                await _wait_for_playback_prebuffer(
                    playback_queue,
                    interrupt_event,
                    frame_ms=self._feishu_upstream_frame_ms,
                    prebuffer_ms=self._playback_prebuffer_ms,
                    timeout_ms=self._playback_prebuffer_timeout_ms,
                )
                prebuffer_end = loop.time()
                self.logger.write(
                    "audio",
                    "playback.prebuffer",
                    {
                        "frame_seq": playback_frame.frame_seq,
                        "target_ms": self._playback_prebuffer_ms,
                        "timeout_ms": self._playback_prebuffer_timeout_ms,
                        "wait_cost_ms": _round_ms(prebuffer_end - prebuffer_start),
                        "queue_frames": playback_queue.qsize(),
                        "interrupted": interrupt_event.is_set(),
                    },
                    "internal",
                )
                next_send_at = loop.time()
            if interrupt_event.is_set():
                next_send_at = None
                self.logger.write(
                    "audio",
                    "playback.frame_dropped",
                    _playback_frame_trace(playback_frame, reason="interrupt_after_prebuffer"),
                    "internal",
                )
                continue

            now = loop.time()
            if next_send_at is None or (now - next_send_at) * 1000 > PLAYBACK_IDLE_RESET_MS:
                next_send_at = now
            wait_seconds = next_send_at - now
            if wait_seconds > 0:
                try:
                    await asyncio.wait_for(interrupt_event.wait(), timeout=wait_seconds)
                except asyncio.TimeoutError:
                    pass
                if interrupt_event.is_set():
                    next_send_at = None
                    self.logger.write(
                        "audio",
                        "playback.frame_dropped",
                        _playback_frame_trace(playback_frame, reason="interrupt_before_send"),
                        "internal",
                    )
                    continue
            elif -wait_seconds * 1000 > PLAYBACK_LAG_RESET_MS:
                self.logger.write(
                    "audio",
                    "playback.pacing_lag",
                    {"lag_ms": round(-wait_seconds * 1000), "queue_frames": playback_queue.qsize()},
                    "internal",
                )
                next_send_at = loop.time()

            frame = playback_frame.data
            scheduled_at = next_send_at
            send_start = loop.time()
            await feishu.append_upstream_audio(frame)
            send_end = loop.time()
            self.snapshot.audio.feishu_upstream_frames += 1
            self.snapshot.audio.feishu_upstream_bytes += len(frame)
            duration = _pcm_duration_seconds(frame, sample_rate=24000)
            next_send_at += duration
            self.logger.write(
                "feishu",
                "audio.upstream.append",
                {
                    **_playback_frame_trace(playback_frame),
                    "frame_ms": round(duration * 1000),
                    "sample_rate": FEISHU_UPSTREAM_SAMPLE_RATE,
                    "queue_frames_after_get": playback_queue.qsize(),
                    "queue_wait_ms": _round_ms(send_start - playback_frame.queued_at),
                    "scheduled_drift_ms": _round_ms(send_start - scheduled_at),
                    "send_cost_ms": _round_ms(send_end - send_start),
                    "next_delay_ms": _round_ms(next_send_at - send_end),
                },
                "tx",
            )

    async def _watch_stop(self) -> None:
        await self._stop_event.wait()

    # ===================== Arena edition =====================

    def is_arena_mode(self) -> bool:
        return self._arena_mode

    async def _arena_downstream_supervisor(self, feishu: Any, resample: Any) -> None:
        """Keep feishu downstream audio flowing all day: if the realtime ws
        drops (session.closed / error), re-fetch the endpoint, reconnect in
        place (same client, so mic upstream keeps working) and resume."""
        backoff = 1.0
        while not self._stop_event.is_set():
            try:
                await self._arena_downstream_fanout(feishu, resample)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.logger.write(
                    "feishu",
                    "arena.downstream.error",
                    {"error": f"{type(exc).__name__}: {exc}"},
                    "rx",
                )
            if self._stop_event.is_set():
                break
            # downstream ended without an explicit stop -> reconnect realtime
            await self._wait_for_stop_timeout(backoff)
            if self._stop_event.is_set():
                break
            try:
                await self._reconnect_feishu_realtime(feishu)
                backoff = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                backoff = min(backoff * 2, 15.0)
                self.logger.write(
                    "feishu",
                    "arena.realtime.reconnect_failed",
                    {"error": f"{type(exc).__name__}: {exc}", "retry_in_s": backoff},
                    "rx",
                )

    async def _reconnect_feishu_realtime(self, feishu: Any) -> None:
        meeting_id = (self.snapshot.meeting_id or "").strip()
        if not meeting_id:
            raise RuntimeError("missing meeting_id for realtime reconnect")
        with suppress(Exception):
            await feishu.close()
        endpoint = await feishu.get_realtime_endpoint(meeting_id)
        await feishu.connect(endpoint["websocket_url"])
        await feishu.create_session()
        self.logger.write(
            "feishu",
            "realtime.reconnected",
            {"expires_time": endpoint.get("expires_time"), **feishu.last_server_message_summary()},
            "rx",
        )

    async def _arena_downstream_fanout(self, feishu: Any, resample: Any) -> None:
        """Single consumer of the feishu downstream iterator. Always feeds the
        ASR send queue; when the mic phase is active it also forwards the raw
        16k PCM to the realtime mic sender queue."""
        asr_buffer = _PcmFrameBuffer(self._asr_frame_bytes)
        frames = 0
        self.logger.write("feishu", "arena.downstream.waiting", {}, "rx")
        try:
            async for audio in feishu.iter_downstream_audio():
                if self._stop_event.is_set():
                    break
                pcm24 = audio.delta
                frames += 1
                self.snapshot.audio.feishu_downstream_frames += 1
                self.snapshot.audio.feishu_downstream_bytes += len(pcm24)
                if frames == 1:
                    self.logger.write(
                        "feishu",
                        "arena.downstream.started",
                        {
                            "track_id": getattr(audio, "track_id", ""),
                            "source": getattr(audio, "source", ""),
                            "bytes": len(pcm24),
                            "sample_rate": getattr(audio, "sample_rate", 24000),
                        },
                        "rx",
                    )
                elif frames % 3000 == 0:
                    self.logger.write("feishu", "arena.downstream.progress", {"frames": frames}, "rx")
                pcm16 = resample(pcm24)
                duration_ms = int(getattr(audio, "duration_ms", 0) or 0)
                ai_judge_pts_ms = self._record_ai_judge_audio_history(
                    pcm16,
                    duration_ms=duration_ms,
                )
                self._enqueue_ai_judge_audio(
                    pcm16,
                    pts_ms=ai_judge_pts_ms,
                    duration_ms=duration_ms,
                )
                for frame in asr_buffer.push(pcm16):
                    if self._asr_in_queue is not None:
                        self._asr_in_queue.put_nowait(
                            _AsrAudioFrame(
                                data=frame,
                                source="feishu",
                                feishu_pts_ms=getattr(audio, "pts_ms", 0),
                                feishu_duration_ms=int(getattr(audio, "duration_ms", 0) or 0),
                            )
                        )
                if self._mic_active and self._mic_in_queue is not None:
                    self._mic_in_queue.put_nowait(pcm16)
        finally:
            # If this returns while the session is still running, feishu stopped
            # delivering downstream audio (session.closed) — that is the usual
            # reason the ASR transcript dries up; make it visible.
            self.logger.write(
                "feishu",
                "arena.downstream.ended",
                {"frames": frames, "stop_requested": self._stop_event.is_set()},
                "rx",
                )

    def _record_ai_judge_audio_history(self, pcm16: bytes, *, duration_ms: int) -> int:
        duration = duration_ms or round(len(pcm16) / 2 / DOUBAO_UPSTREAM_SAMPLE_RATE * 1000)
        if not self._ai_judge_mode or not pcm16:
            return self._ai_judge_audio_clock_ms
        start_ms = self._ai_judge_audio_clock_ms
        chunk = _AiJudgeAudioChunk(
            data=pcm16,
            duration_ms=duration,
            pts_ms=start_ms,
            rms=pcm_rms(pcm16),
        )
        self._ai_judge_audio_history.append(chunk)
        self._ai_judge_audio_history_ms += duration
        self._ai_judge_audio_clock_ms += duration
        max_history_ms = max(
            AI_JUDGE_AUDIO_HISTORY_MS,
            self.config.ai_judge.max_audio_ms + AI_JUDGE_ASR_AUDIO_MARGIN_MS * 2 + 5000,
        )
        while self._ai_judge_audio_history and self._ai_judge_audio_history_ms > max_history_ms:
            removed = self._ai_judge_audio_history.popleft()
            self._ai_judge_audio_history_ms -= removed.duration_ms
        return start_ms

    def _enqueue_ai_judge_audio(self, pcm16: bytes, *, pts_ms: int, duration_ms: int) -> None:
        if (
            not self._ai_judge_mode
            or self._ai_judge_audio_queue is None
        ):
            return
        duration = duration_ms or round(len(pcm16) / 2 / DOUBAO_UPSTREAM_SAMPLE_RATE * 1000)
        chunk = _AiJudgeAudioChunk(data=pcm16, duration_ms=duration, pts_ms=pts_ms, rms=pcm_rms(pcm16))
        try:
            self._ai_judge_audio_queue.put_nowait(chunk)
        except asyncio.QueueFull:
            with suppress(asyncio.QueueEmpty):
                self._ai_judge_audio_queue.get_nowait()
            with suppress(asyncio.QueueFull):
                self._ai_judge_audio_queue.put_nowait(chunk)
            self.logger.write("app", "ai_judge.audio_queue_dropped_oldest", {}, "internal")

    async def _ai_judge_control_loop(self) -> None:
        if self._ai_judge_audio_queue is None or self._ai_judge_asr_trigger_queue is None:
            return
        from .clients.responses import DoubaoResponsesClient

        config = self.config.ai_judge
        client = DoubaoResponsesClient(
            api_key=_secret_value(config.ark_api_key),
            base_url=config.responses_base_url,
        )
        self.logger.write(
            "app",
            "ai_judge.control_started",
            {
                "model": config.control_model,
                "trigger_mode": config.trigger_mode,
                "lanes": ["local_vad:input_audio", "asr_utterance:input_text"],
                "min_audio_ms": config.min_audio_ms,
                "max_audio_ms": config.max_audio_ms,
                "control_interval_ms": config.control_interval_ms,
                "silence_rms_threshold": config.silence_rms_threshold,
                "endpoint_silence_ms": config.endpoint_silence_ms,
                "preroll_ms": config.preroll_ms,
            },
            "internal",
        )
        await asyncio.gather(
            self._ai_judge_local_audio_control_loop(client),
            self._ai_judge_asr_text_control_loop(client),
        )

    async def _ai_judge_local_audio_control_loop(self, client: Any) -> None:
        local_segmenter = self._build_ai_judge_segmenter()
        local_signature = self._ai_judge_segmenter_signature()
        last_request_at = 0.0
        while not self._stop_event.is_set():
            signature = self._ai_judge_segmenter_signature()
            if signature != local_signature:
                local_segmenter = self._build_ai_judge_segmenter()
                local_signature = signature
            window = await self._next_local_vad_window(local_segmenter)
            if window is None:
                continue
            window_ready_at = time.monotonic()
            self._log_ai_judge_audio_window(window)
            last_request_at = await self._wait_ai_judge_control_interval(last_request_at)
            if self._stop_event.is_set():
                break
            try:
                await self._ai_judge_process_audio_window(
                    client,
                    window,
                    input_type="audio",
                    execute_actions=window.trigger_source == self.config.ai_judge.trigger_mode,
                    window_ready_at=window_ready_at,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._record_ai_judge_lane_error(
                    window,
                    input_type="audio",
                    error=f"{type(exc).__name__}: {exc}",
                    window_ready_at=window_ready_at,
                )
                self.logger.write(
                    "app",
                    "ai_judge.control_failed",
                    {
                        "error": f"{type(exc).__name__}: {exc}",
                        "audio_ms": window.duration_ms,
                        "trigger_source": window.trigger_source,
                        "input_type": "audio",
                    },
                    "tx",
                )

    async def _ai_judge_asr_text_control_loop(self, client: Any) -> None:
        last_request_at = 0.0
        while not self._stop_event.is_set():
            trigger = await self._latest_ai_judge_asr_trigger(timeout=0.8)
            if trigger is None:
                continue
            window = self._ai_judge_window_from_asr_trigger(trigger)
            window_ready_at = time.monotonic()
            self._log_ai_judge_audio_window(window)
            last_request_at = await self._wait_ai_judge_control_interval(last_request_at)
            if self._stop_event.is_set():
                break
            try:
                await self._ai_judge_process_audio_window(
                    client,
                    window,
                    input_type="text",
                    execute_actions=window.trigger_source == self.config.ai_judge.trigger_mode,
                    window_ready_at=window_ready_at,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._record_ai_judge_lane_error(
                    window,
                    input_type="text",
                    error=f"{type(exc).__name__}: {exc}",
                    window_ready_at=window_ready_at,
                )
                self.logger.write(
                    "app",
                    "ai_judge.control_failed",
                    {
                        "error": f"{type(exc).__name__}: {exc}",
                        "trigger_source": window.trigger_source,
                        "input_type": "text",
                        "text": trigger.text[:120],
                    },
                    "tx",
                )

    async def _wait_ai_judge_control_interval(self, last_request_at: float) -> float:
        now = time.monotonic()
        min_interval = max(0.1, self.config.ai_judge.control_interval_ms / 1000)
        wait_seconds = min_interval - (now - last_request_at)
        if wait_seconds > 0:
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=wait_seconds)
            except asyncio.TimeoutError:
                pass
        return time.monotonic()

    def _build_ai_judge_segmenter(self) -> AiJudgeUtteranceSegmenter:
        config = self.config.ai_judge
        return AiJudgeUtteranceSegmenter(
            min_audio_ms=config.min_audio_ms,
            max_audio_ms=config.max_audio_ms,
            speech_rms_threshold=config.silence_rms_threshold,
            endpoint_silence_ms=config.endpoint_silence_ms,
            preroll_ms=config.preroll_ms,
            sample_rate=DOUBAO_UPSTREAM_SAMPLE_RATE,
        )

    def _ai_judge_segmenter_signature(self) -> tuple[int, int, int, int, int]:
        config = self.config.ai_judge
        return (
            int(config.min_audio_ms),
            int(config.max_audio_ms),
            int(config.silence_rms_threshold),
            int(config.endpoint_silence_ms),
            int(config.preroll_ms),
        )

    async def _next_local_vad_window(
        self,
        segmenter: AiJudgeUtteranceSegmenter,
    ) -> AiJudgeAudioWindow | None:
        if self._ai_judge_audio_queue is None:
            return None
        try:
            chunk = await asyncio.wait_for(self._ai_judge_audio_queue.get(), timeout=0.8)
        except asyncio.TimeoutError:
            return segmenter.flush(force=False)
        return segmenter.append(
            chunk.data,
            duration_ms=chunk.duration_ms,
            pts_ms=chunk.pts_ms,
        )

    async def _latest_ai_judge_asr_trigger(self, *, timeout: float) -> _AiJudgeAsrTrigger | None:
        if self._ai_judge_asr_trigger_queue is None:
            return None
        try:
            trigger = await asyncio.wait_for(self._ai_judge_asr_trigger_queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None
        while True:
            try:
                trigger = self._ai_judge_asr_trigger_queue.get_nowait()
            except asyncio.QueueEmpty:
                return trigger

    def _log_ai_judge_audio_window(self, window: AiJudgeAudioWindow) -> None:
        self.logger.write(
            "app",
            "ai_judge.audio_window_ready",
            {
                "trigger_source": window.trigger_source,
                "audio_ms": window.duration_ms,
                "rms": window.rms,
                "chunk_count": window.chunk_count,
                "start_pts_ms": window.start_pts_ms,
                "end_pts_ms": window.end_pts_ms,
                "continued": window.continued,
                "transcript_chars": len(window.transcript_text),
            },
            "internal",
        )

    async def _ai_judge_local_vad_loop(self, client: Any) -> None:
        config = self.config.ai_judge
        segmenter = AiJudgeUtteranceSegmenter(
            min_audio_ms=config.min_audio_ms,
            max_audio_ms=config.max_audio_ms,
            speech_rms_threshold=config.silence_rms_threshold,
            endpoint_silence_ms=config.endpoint_silence_ms,
            preroll_ms=config.preroll_ms,
            sample_rate=DOUBAO_UPSTREAM_SAMPLE_RATE,
        )
        min_interval = max(0.1, config.control_interval_ms / 1000)
        last_request_at = 0.0
        while not self._stop_event.is_set():
            window: AiJudgeAudioWindow | None = None
            try:
                chunk = await asyncio.wait_for(self._ai_judge_audio_queue.get(), timeout=0.8)
            except asyncio.TimeoutError:
                window = segmenter.flush(force=False)
            else:
                window = segmenter.append(
                    chunk.data,
                    duration_ms=chunk.duration_ms,
                    pts_ms=chunk.pts_ms,
                )
            if window is None:
                continue
            self.logger.write(
                "app",
                "ai_judge.audio_window_ready",
                {
                    "trigger_source": window.trigger_source,
                    "audio_ms": window.duration_ms,
                    "rms": window.rms,
                    "chunk_count": window.chunk_count,
                    "start_pts_ms": window.start_pts_ms,
                    "end_pts_ms": window.end_pts_ms,
                    "continued": window.continued,
                },
                "internal",
            )
            now = time.monotonic()
            wait_seconds = min_interval - (now - last_request_at)
            if wait_seconds > 0:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=wait_seconds)
                except asyncio.TimeoutError:
                    pass
                if self._stop_event.is_set():
                    break
            last_request_at = time.monotonic()
            try:
                await self._ai_judge_process_audio_window(client, window)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.logger.write(
                    "app",
                    "ai_judge.control_failed",
                    {"error": f"{type(exc).__name__}: {exc}", "audio_ms": window.duration_ms},
                    "tx",
                )

    async def _ai_judge_asr_trigger_loop(self, client: Any) -> None:
        min_interval = max(0.1, self.config.ai_judge.control_interval_ms / 1000)
        last_request_at = 0.0
        while not self._stop_event.is_set():
            try:
                trigger = await asyncio.wait_for(self._ai_judge_asr_trigger_queue.get(), timeout=0.8)
            except asyncio.TimeoutError:
                continue
            window = self._ai_judge_window_from_asr_trigger(trigger)
            now = time.monotonic()
            wait_seconds = min_interval - (now - last_request_at)
            if wait_seconds > 0:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=wait_seconds)
                except asyncio.TimeoutError:
                    pass
                if self._stop_event.is_set():
                    break
            last_request_at = time.monotonic()
            try:
                await self._ai_judge_process_audio_window(client, window)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.logger.write(
                    "app",
                    "ai_judge.control_failed",
                    {"error": f"{type(exc).__name__}: {exc}", "trigger": "asr_utterance", "text": trigger.text[:120]},
                    "tx",
                )

    def _ai_judge_window_from_asr_trigger(self, trigger: _AiJudgeAsrTrigger) -> AiJudgeAudioWindow:
        duration = max(0, int(trigger.end_ms or 0) - int(trigger.start_ms or 0))
        start_ms = max(0, int(trigger.start_ms or 0) - AI_JUDGE_ASR_AUDIO_MARGIN_MS)
        end_ms = max(start_ms, int(trigger.end_ms or 0) + AI_JUDGE_ASR_AUDIO_MARGIN_MS)
        chunks = [
            chunk
            for chunk in self._ai_judge_audio_history
            if chunk.pts_ms + chunk.duration_ms > start_ms and chunk.pts_ms < end_ms
        ]
        if not chunks and self._ai_judge_audio_history:
            target_ms = min(
                self.config.ai_judge.max_audio_ms,
                max(self.config.ai_judge.min_audio_ms, duration + AI_JUDGE_ASR_AUDIO_MARGIN_MS * 2),
            )
            chunks = []
            collected_ms = 0
            for chunk in reversed(self._ai_judge_audio_history):
                chunks.append(chunk)
                collected_ms += chunk.duration_ms
                if collected_ms >= target_ms:
                    break
            chunks.reverse()
        if chunks:
            pcm = b"".join(chunk.data for chunk in chunks)
            self.logger.write(
                "app",
                "ai_judge.asr_audio_window_matched",
                {
                    "trigger_start_ms": trigger.start_ms,
                    "trigger_end_ms": trigger.end_ms,
                    "audio_start_ms": chunks[0].pts_ms,
                    "audio_end_ms": chunks[-1].pts_ms + chunks[-1].duration_ms,
                    "audio_ms": sum(chunk.duration_ms for chunk in chunks),
                    "chunk_count": len(chunks),
                    "transcript_chars": len(trigger.text),
                    "speaker": trigger.speaker,
                },
                "internal",
            )
            return AiJudgeAudioWindow(
                pcm=pcm,
                duration_ms=sum(chunk.duration_ms for chunk in chunks),
                rms=pcm_rms(pcm),
                chunk_count=len(chunks),
                start_pts_ms=chunks[0].pts_ms,
                end_pts_ms=chunks[-1].pts_ms + chunks[-1].duration_ms,
                trigger_source="asr_utterance",
                transcript_text=trigger.text,
                speaker=trigger.speaker,
            )
        self.logger.write(
            "app",
            "ai_judge.asr_audio_window_missing",
            {
                "trigger_start_ms": trigger.start_ms,
                "trigger_end_ms": trigger.end_ms,
                "audio_history_ms": self._ai_judge_audio_history_ms,
                "transcript_chars": len(trigger.text),
                "speaker": trigger.speaker,
            },
            "internal",
        )
        return AiJudgeAudioWindow(
            pcm=b"",
            duration_ms=duration,
            rms=0,
            chunk_count=0,
            start_pts_ms=trigger.start_ms,
            end_pts_ms=trigger.end_ms,
            trigger_source="asr_utterance",
            transcript_text=trigger.text,
            speaker=trigger.speaker,
        )

    async def _ai_judge_process_audio_window(
        self,
        client: Any,
        window: AiJudgeAudioWindow,
        *,
        input_type: str = "",
        execute_actions: Optional[bool] = None,
        window_ready_at: Optional[float] = None,
    ) -> None:
        from .clients.responses import extract_response_text, parse_json_text, pcm_s16le_wav_data_url

        config = self.config.ai_judge
        if self._ai_judge_turns >= config.reset_context_turns:
            self._ai_judge_previous_response_id = ""
            self._ai_judge_turns = 0
        input_type = input_type or ("text" if window.trigger_source == "asr_utterance" else "audio")
        primary_trigger_mode = self.config.ai_judge.trigger_mode
        if execute_actions is None:
            execute_actions = window.trigger_source == primary_trigger_mode
        sections = await asyncio.to_thread(self._arena_store.list_sections) if self._arena_store else []
        recent_text = await self._ai_judge_recent_transcript_text(limit=18)
        instructions = build_control_instructions(
            meeting_no=self.snapshot.meeting_no,
            meeting_topic=self.snapshot.meeting_topic or "",
            agent_name=self.config.agent.name,
            meeting_context=self.config.agent.meeting_context,
            task_context=config.task_context,
            current_section=self.snapshot.current_section,
            sections_text=_format_sections_for_prompt(sections),
            min_confidence=config.min_confidence,
        )
        recent_state_text = build_recent_state_text(
            transcript_text=recent_text,
            audio_ms=window.duration_ms,
            rms=window.rms,
            trigger_source=window.trigger_source,
            utterance_text=window.transcript_text,
            continued=window.continued,
        )
        last_control_text = _format_ai_judge_last_control(self._ai_judge_last_control)
        if last_control_text:
            recent_state_text = f"{recent_state_text}\n\n上一轮控制状态：\n{last_control_text}"
        content_items: List[Dict[str, Any]] = [
            {
                "type": "input_text",
                "text": recent_state_text,
            }
        ]
        if input_type == "audio":
            if window.pcm:
                content_items.append(
                    {
                        "type": "input_audio",
                        "audio_url": pcm_s16le_wav_data_url(
                            window.pcm,
                            sample_rate=DOUBAO_UPSTREAM_SAMPLE_RATE,
                        ),
                    }
                )
            else:
                content_items[0]["text"] += "\n\n本次触发音频为空，请返回 none。"
        payload: Dict[str, Any] = {
            "model": config.control_model,
            "instructions": instructions,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": content_items,
                }
            ],
            "text": {"format": AI_JUDGE_CONTROL_SCHEMA},
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "reasoning": {"effort": "minimal"},
            "max_output_tokens": 600,
            "store": False,
        }
        request_started_at = time.monotonic()
        response = await client.create(payload)
        response_at = time.monotonic()
        response_id = str(response.get("id") or "")
        self._ai_judge_turns += 1
        self._ai_judge_lane_turns[window.trigger_source] = self._ai_judge_lane_turns.get(window.trigger_source, 0) + 1
        text = extract_response_text(response)
        control = normalize_control_payload(parse_json_text(text))
        lane_control = {
            **control,
            "updated_at": utc_now().isoformat(),
            "audio_ms": window.duration_ms,
            "rms": window.rms,
            "chunk_count": window.chunk_count,
            "trigger_source": window.trigger_source,
            "input_type": input_type,
            "executed": bool(execute_actions),
            "primary_trigger_mode": primary_trigger_mode,
            "llm_latency_ms": round((response_at - request_started_at) * 1000),
            "decision_latency_ms": round((response_at - (window_ready_at or request_started_at)) * 1000),
            "transcript_text": window.transcript_text,
            "continued": window.continued,
            "response_id": response_id,
        }
        self._ai_judge_lane_controls[window.trigger_source] = lane_control
        if execute_actions or not self._ai_judge_last_control:
            self._ai_judge_last_control = lane_control
        self.logger.write(
            "app",
            "ai_judge.control_received",
            {
                "response_id": response_id,
                "audio_ms": window.duration_ms,
                "rms": window.rms,
                "chunk_count": window.chunk_count,
                "trigger_source": window.trigger_source,
                "input_type": input_type,
                "executed": bool(execute_actions),
                "llm_latency_ms": lane_control["llm_latency_ms"],
                "decision_latency_ms": lane_control["decision_latency_ms"],
                "transcript_chars": len(window.transcript_text),
                "continued": window.continued,
                "confidence": control.get("confidence"),
                "actions": control.get("actions"),
                "heard_summary": control.get("heard_summary"),
            },
            "rx",
        )
        if execute_actions:
            await self._ai_judge_apply_actions(control)

    def _record_ai_judge_lane_error(
        self,
        window: AiJudgeAudioWindow,
        *,
        input_type: str,
        error: str,
        window_ready_at: Optional[float] = None,
    ) -> None:
        now = time.monotonic()
        lane_control = {
            "confidence": 0,
            "heard_summary": "",
            "reason": error,
            "error": error,
            "actions": [{"type": "none", "confidence": 0}],
            "updated_at": utc_now().isoformat(),
            "audio_ms": window.duration_ms,
            "rms": window.rms,
            "chunk_count": window.chunk_count,
            "trigger_source": window.trigger_source,
            "input_type": input_type,
            "executed": False,
            "primary_trigger_mode": self.config.ai_judge.trigger_mode,
            "decision_latency_ms": round((now - (window_ready_at or now)) * 1000),
            "transcript_text": window.transcript_text,
            "continued": window.continued,
        }
        self._ai_judge_lane_controls[window.trigger_source] = lane_control
        if not self._ai_judge_last_control:
            self._ai_judge_last_control = lane_control

    async def _ai_judge_apply_actions(self, control: Dict[str, Any]) -> None:
        actions = control.get("actions") if isinstance(control, dict) else []
        if not isinstance(actions, list):
            return
        for action in actions:
            if not isinstance(action, dict):
                continue
            action_type = str(action.get("type") or "none").strip()
            if action_type == "none":
                continue
            confidence = _float_or_default(action.get("confidence"), _float_or_default(control.get("confidence"), 0.0))
            if confidence < self.config.ai_judge.min_confidence:
                self.logger.write(
                    "app",
                    "ai_judge.action_skipped",
                    {"type": action_type, "reason": "low_confidence", "confidence": confidence},
                    "internal",
                )
                continue
            if not self._ai_judge_action_allowed(action_type, action):
                continue
            try:
                if action_type == "mark_section":
                    await self._ai_judge_mark_section(action)
                elif action_type == "summarize_section":
                    await self._ai_judge_summarize_action(action)
                elif action_type == "open_mic":
                    await self._ai_judge_open_mic(action)
                elif action_type == "close_mic":
                    await self.stop_mic()
                elif action_type == "score_sections":
                    await self._ai_judge_score_action(action)
                else:
                    self.logger.write("app", "ai_judge.action_unknown", {"action": action}, "internal")
                    continue
                self._ai_judge_last_action_at[self._ai_judge_action_key(action_type, action)] = time.monotonic()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.logger.write(
                    "app",
                    "ai_judge.action_failed",
                    {"action": action, "error": f"{type(exc).__name__}: {exc}"},
                    "tx",
                )

    def _ai_judge_action_allowed(self, action_type: str, action: Dict[str, Any]) -> bool:
        config = self.config.ai_judge
        if action_type in {"mark_section", "summarize_section"} and not (
            config.auto_section_enabled or config.auto_summary_enabled
        ):
            return False
        if action_type == "mark_section" and not config.auto_section_enabled:
            return False
        if action_type == "summarize_section" and not config.auto_summary_enabled:
            return False
        if action_type in {"open_mic", "close_mic"} and not config.auto_mic_enabled:
            return False
        if action_type == "score_sections" and not config.auto_score_enabled:
            return False
        key = self._ai_judge_action_key(action_type, action)
        last_at = self._ai_judge_last_action_at.get(key, 0.0)
        cooldown = max(5.0, self.config.ai_judge.control_interval_ms / 1000 * 3)
        if time.monotonic() - last_at < cooldown:
            self.logger.write(
                "app",
                "ai_judge.action_skipped",
                {"type": action_type, "reason": "cooldown", "key": key},
                "internal",
            )
            return False
        return True

    def _ai_judge_action_key(self, action_type: str, action: Dict[str, Any]) -> str:
        label = str(action.get("label") or "").strip()
        selector = str(action.get("section_selector") or "").strip()
        labels = ",".join(str(item).strip() for item in action.get("section_labels") or [] if str(item).strip())
        return f"{action_type}:{label}:{selector}:{labels}"

    async def _ai_judge_mark_section(self, action: Dict[str, Any]) -> None:
        previous_section_id = self._current_section_id
        label = str(action.get("label") or "").strip() or _next_auto_section_label()
        if self.snapshot.current_section and label == self.snapshot.current_section:
            self.logger.write("app", "ai_judge.action_skipped", {"type": "mark_section", "reason": "same_label"}, "internal")
            return
        section = await self.mark_section(label)
        self.logger.write(
            "app",
            "ai_judge.section_marked",
            {
                "section_id": section.get("id"),
                "label": label,
                "reason": str(action.get("reason") or ""),
                "previous_section_id": previous_section_id,
            },
            "tx",
        )
        if previous_section_id and self.config.ai_judge.auto_summary_enabled:
            self._schedule_ai_judge_summary([previous_section_id], reason="section_closed")

    async def _ai_judge_summarize_action(self, action: Dict[str, Any]) -> None:
        section_ids = await self._ai_judge_resolve_sections(action)
        if section_ids:
            self._schedule_ai_judge_summary(section_ids, reason=str(action.get("reason") or ""))

    async def _ai_judge_open_mic(self, action: Dict[str, Any]) -> None:
        section_ids = await self._ai_judge_resolve_sections(action)
        if not section_ids and self._current_section_id:
            section_ids = [self._current_section_id]
        section_ids = await self._ai_judge_expand_mic_sections(section_ids)
        if section_ids and self.config.ai_judge.auto_summary_enabled:
            self._schedule_ai_judge_summary(section_ids, reason="before_mic")
        prompt = self.config.ai_judge.commentary_prompt.strip()
        trigger = str(action.get("trigger_text") or "").strip() or "请飞聆对这一组进行点评"
        await self.start_mic(section_ids, prompt, trigger)

    async def _ai_judge_expand_mic_sections(self, section_ids: List[str]) -> List[str]:
        if not section_ids or self._arena_store is None:
            return section_ids
        sections = await asyncio.to_thread(self._arena_store.list_sections)
        if not sections:
            return section_ids
        id_to_index = {str(section.get("id")): index for index, section in enumerate(sections)}
        expanded = _dedupe_strings(section_ids)
        changed = False
        for section_id in list(expanded):
            index = id_to_index.get(str(section_id))
            if index is None:
                continue
            label = str(sections[index].get("label") or "")
            group = _section_group_key(label)
            if not group or not _looks_commentary_section(label):
                continue
            for prev in reversed(sections[:index]):
                prev_id = str(prev.get("id") or "")
                prev_label = str(prev.get("label") or "")
                if (
                    prev_id
                    and prev_id not in expanded
                    and _section_group_key(prev_label) == group
                    and _looks_presentation_section(prev_label)
                ):
                    expanded.insert(0, prev_id)
                    changed = True
                    break
        if changed:
            self.logger.write(
                "app",
                "ai_judge.mic_sections_expanded",
                {"original_section_ids": section_ids, "section_ids": expanded},
                "internal",
            )
        return expanded

    def _schedule_ai_judge_summary(self, section_ids: List[str], *, reason: str) -> None:
        if not section_ids or self._stop_event.is_set():
            return
        task = asyncio.create_task(
            self._ai_judge_summarize_sections(list(section_ids), reason=reason),
            name=f"ai-judge-summary-{self.snapshot.session_id}",
        )
        self._ai_judge_summary_tasks.add(task)
        task.add_done_callback(self._ai_judge_summary_done)
        self.logger.write(
            "app",
            "ai_judge.section_summary_scheduled",
            {"section_ids": section_ids, "reason": reason},
            "internal",
        )

    def _ai_judge_summary_done(self, task: asyncio.Task) -> None:
        self._ai_judge_summary_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self.logger.write(
                "app",
                "ai_judge.section_summary_failed",
                {"error": f"{type(exc).__name__}: {exc}"},
                "tx",
            )

    async def _ai_judge_score_action(self, action: Dict[str, Any]) -> None:
        prompt = self.config.ai_judge.scoring_prompt.strip()
        if not prompt:
            self.logger.write("app", "ai_judge.action_skipped", {"type": "score_sections", "reason": "missing_scoring_prompt"}, "internal")
            return
        section_ids = await self._ai_judge_resolve_sections(action)
        if not section_ids:
            self.logger.write("app", "ai_judge.action_skipped", {"type": "score_sections", "reason": "no_sections"}, "internal")
            return
        if self.config.ai_judge.auto_summary_enabled:
            await self._ai_judge_summarize_sections(section_ids, reason="before_score")
        await self.score_sections(section_ids, prompt)

    async def _ai_judge_summarize_sections(self, section_ids: List[str], *, reason: str) -> None:
        if not section_ids or self._arena_store is None:
            return
        from .clients.responses import DoubaoResponsesClient, extract_response_text

        config = self.config.ai_judge
        client = DoubaoResponsesClient(
            api_key=_secret_value(config.ark_api_key),
            base_url=config.responses_base_url,
        )
        model = config.text_model.strip() or config.control_model
        sections = await asyncio.to_thread(self._arena_store.list_sections)
        label_map = {str(item.get("id")): str(item.get("label") or "") for item in sections}
        for section_id in section_ids:
            existing = await asyncio.to_thread(self._arena_store.get_section_content, section_id)
            if str((existing or {}).get("text") or "").strip():
                continue
            lines = await asyncio.to_thread(self._arena_store.transcript_by_sections, [section_id])
            raw_text = _format_fusion_transcript_lines(lines)
            if not raw_text.strip():
                continue
            section_label = label_map.get(section_id, section_id)
            payload = {
                "model": model,
                "instructions": _section_summarizer_instructions(self.config.agent.meeting_context, config.task_context),
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": (
                                    f"章节：{section_label}\n"
                                    f"整理原因：{reason}\n\n"
                                    "ASR 与飞书字幕混合底稿如下，请去重、修正口语和断句，保留关键事实、结论、评委问题和参赛者回答：\n"
                                    f"{raw_text}"
                                ),
                            }
                        ],
                    }
                ],
                "temperature": 0.2,
                "store": False,
            }
            response = await client.create(payload)
            text = extract_response_text(response).strip()
            if not text:
                continue
            await asyncio.to_thread(self._arena_store.upsert_section_content, section_id, text)
            self.logger.write(
                "app",
                "ai_judge.section_summarized",
                {
                    "section_id": section_id,
                    "label": section_label,
                    "model": model,
                    "input_chars": len(raw_text),
                    "output_chars": len(text),
                    "reason": reason,
                },
                "rx",
            )
        await self._save_arena_meeting_archive()

    async def _ai_judge_resolve_sections(self, action: Dict[str, Any]) -> List[str]:
        if self._arena_store is None:
            return []
        sections = await asyncio.to_thread(self._arena_store.list_sections)
        if not sections:
            return []
        labels = [str(item).strip() for item in action.get("section_labels") or [] if str(item).strip()]
        if labels:
            matched = [
                str(section["id"])
                for section in sections
                if str(section.get("label") or "").strip() in labels
            ]
            if matched:
                return matched
        selector = str(action.get("section_selector") or "last_completed").strip() or "last_completed"
        current_id = self._current_section_id
        completed = [section for section in sections if section.get("ended_at")]
        if selector == "current" and current_id:
            return [current_id]
        if selector in {"previous", "last_completed"} and completed:
            return [str(completed[-1]["id"])]
        if selector == "latest":
            return [str(sections[-1]["id"])]
        if selector == "all_completed":
            return [str(section["id"]) for section in completed]
        if selector == "all":
            return [str(section["id"]) for section in sections]
        if current_id:
            return [current_id]
        return [str(sections[-1]["id"])]

    async def _ai_judge_recent_transcript_text(self, *, limit: int, source: Optional[str] = None) -> str:
        if self._arena_store is None:
            return ""
        lines = await asyncio.to_thread(self._arena_store.tail_transcript, limit, source)
        return _format_transcript_lines(lines)

    async def _arena_asr_supervisor(self) -> None:
        backoff = 1.0
        while not self._stop_event.is_set():
            try:
                stop_requested = await self._arena_asr_session_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.snapshot.asr_connected = False
                self.snapshot.updated_at = utc_now()
                self.logger.write(
                    "doubao",
                    "arena.asr.failed",
                    {"error": f"{type(exc).__name__}: {exc}", "retry_in_s": backoff},
                    "rx",
                )
                if self._stop_event.is_set():
                    break
                await self._wait_for_stop_timeout(backoff)
                backoff = min(backoff * 2, 15.0)
                continue
            backoff = 1.0
            if stop_requested:
                break
            await self._wait_for_stop_timeout(0.5)

    async def _arena_asr_session_once(self) -> bool:
        from .clients.asr import DoubaoAsrClient, build_asr2_request_payload

        asr = DoubaoAsrClient(
            app_key=self.config.asr.app_key or self.config.doubao.app_id,
            access_key=_secret_value(self.config.asr.access_key or self.config.doubao.access_key),
            api_key=self.config.asr.api_key,
            resource_id=self.config.asr.resource_id,
            url=self.config.asr.websocket_url,
        )
        await asr.connect()
        await asr.start(
            build_asr2_request_payload(
                model_name=self.config.asr.model_name,
                language=self.config.asr.language,
                enable_nonstream=self.config.asr.enable_nonstream,
                enable_speaker_info=self.config.asr.enable_speaker_info,
                ssd_version=self.config.asr.ssd_version,
                show_utterances=self.config.asr.show_utterances,
                show_volume=self.config.asr.show_volume,
                show_speech_rate=self.config.asr.show_speech_rate,
                enable_punc=self.config.asr.enable_punc,
                enable_itn=self.config.asr.enable_itn,
                enable_ddc=self.config.asr.enable_ddc,
                end_window_size=self.config.asr.end_window_size,
                result_type=self.config.asr.result_type,
            )
        )
        self.snapshot.asr_connected = True
        self.snapshot.updated_at = utc_now()
        self.logger.write(
            "doubao",
            "arena.asr.started",
            {
                "resource_id": self.config.asr.resource_id,
                "frame_ms": self._asr_frame_ms,
                "enable_speaker_info": self.config.asr.enable_speaker_info,
            },
            "tx",
        )
        _drain_asr_queue(self._asr_in_queue)
        sender = asyncio.create_task(self._arena_asr_sender(asr), name=f"arena-asr-sender-{self.snapshot.session_id}")
        receiver = asyncio.create_task(self._arena_asr_receiver(asr), name=f"arena-asr-reader-{self.snapshot.session_id}")
        stopper = asyncio.create_task(self._stop_event.wait(), name=f"arena-asr-stop-{self.snapshot.session_id}")
        try:
            done, _ = await asyncio.wait({sender, receiver, stopper}, return_when=asyncio.FIRST_EXCEPTION)
            if stopper in done:
                return True
            for task in done:
                if task is stopper or task.cancelled():
                    continue
                task_exc = task.exception()
                if task_exc is not None:
                    raise task_exc
            return False
        finally:
            for task in (sender, receiver, stopper):
                task.cancel()
            for task in (sender, receiver, stopper):
                with suppress(asyncio.CancelledError, Exception):
                    await task
            self.snapshot.asr_connected = False
            with suppress(Exception):
                await asr.close()

    async def _arena_asr_sender(self, asr: Any) -> None:
        frame_ms = self._asr_frame_ms
        frame_bytes = self._asr_frame_bytes
        finalize_silence_ms = max(frame_ms, int(self.config.asr.end_window_size))
        silence_frame = b"\x00" * frame_bytes
        frame_seq = 0
        real_audio_ms = 0
        injected_silence_ms = 0
        idle_finalized = False

        async def send_frame(frame: _AsrAudioFrame) -> None:
            nonlocal frame_seq, real_audio_ms, injected_silence_ms
            await asr.send_audio(frame.data)
            frame_seq += 1
            self.snapshot.audio.doubao_upstream_frames += 1
            self.snapshot.audio.doubao_upstream_bytes += len(frame.data)
            if frame.source.startswith("feishu"):
                real_audio_ms += frame_ms
            else:
                injected_silence_ms += frame_ms
            if frame.source != "feishu" or frame_seq % 500 == 0:
                self.logger.write(
                    "doubao",
                    "arena.asr.audio_send",
                    {
                        "frame_seq": frame_seq,
                        "frame_ms": frame_ms,
                        "source": frame.source,
                        "real_audio_ms": real_audio_ms,
                        "injected_silence_ms": injected_silence_ms,
                        "sent_audio_ms": real_audio_ms + injected_silence_ms,
                    },
                    "tx",
                )

        while not self._stop_event.is_set():
            timeout_seconds = (
                ASR2_KEEPALIVE_INTERVAL_SECONDS
                if idle_finalized
                else max(ASR2_MIN_IDLE_FINALIZE_SECONDS, finalize_silence_ms / 1000)
            )
            try:
                queued = await asyncio.wait_for(self._asr_in_queue.get(), timeout=timeout_seconds)
            except asyncio.TimeoutError:
                if idle_finalized:
                    await send_frame(_AsrAudioFrame(data=silence_frame, source="keepalive"))
                else:
                    silence_frames = max(1, round(finalize_silence_ms / frame_ms))
                    for _ in range(silence_frames):
                        await send_frame(_AsrAudioFrame(data=silence_frame, source="finalize_silence"))
                    idle_finalized = True
                    self.logger.write(
                        "doubao",
                        "arena.asr.finalize_silence_sent",
                        {
                            "frames": silence_frames,
                            "silence_ms": silence_frames * frame_ms,
                            "real_audio_ms": real_audio_ms,
                            "injected_silence_ms": injected_silence_ms,
                        },
                        "tx",
                    )
                continue
            if queued is None:
                continue
            if queued.source.startswith("feishu"):
                idle_finalized = False
            await send_frame(queued)

    async def _arena_asr_receiver(self, asr: Any) -> None:
        async for result in asr.iter_results():
            if self._stop_event.is_set():
                break
            recorded = 0
            for utterance in result.utterances:
                if not utterance.definite:
                    continue
                key = (utterance.start_time, utterance.end_time, utterance.text, utterance.speaker)
                if key in self._arena_asr_seen:
                    continue
                self._arena_asr_seen.add(key)
                text = (utterance.text or "").strip()
                if not text:
                    continue
                slices = _split_asr_utterance(utterance)
                if len(slices) > 1:
                    self.logger.write(
                        "doubao",
                        "arena.asr.utterance_split",
                        {
                            "sequence": result.sequence,
                            "original_ms": max(0, int(utterance.end_time or 0) - int(utterance.start_time or 0)),
                            "original_chars": len(text),
                            "segments": len(slices),
                        },
                        "internal",
                    )
                for item in slices:
                    self.snapshot.last_asr_text = item.text
                    await asyncio.to_thread(
                        self._arena_store.add_transcript,
                        speaker=item.speaker or "",
                        text=item.text,
                        audio_start_ms=int(item.start_time or 0),
                        audio_end_ms=int(item.end_time or 0),
                        section_id=self._current_section_id,
                        source="asr",
                    )
                    self._enqueue_ai_judge_asr_trigger(item)
                    recorded += 1
            if recorded:
                self.logger.write(
                    "doubao",
                    "arena.asr.recorded",
                    {"sequence": result.sequence, "recorded": recorded},
                    "rx",
                )

    def _enqueue_ai_judge_asr_trigger(self, utterance: Any) -> None:
        if not self._ai_judge_mode:
            return
        text = str(getattr(utterance, "text", "") or "").strip()
        if not text:
            return
        trigger = _AiJudgeAsrTrigger(
            text=text,
            speaker=str(getattr(utterance, "speaker", "") or ""),
            start_ms=int(getattr(utterance, "start_time", 0) or 0),
            end_ms=int(getattr(utterance, "end_time", 0) or 0),
        )
        self._remember_ai_judge_asr_trigger(trigger)
        if self._ai_judge_asr_trigger_queue is None:
            return
        trigger = self._merged_ai_judge_asr_trigger(trigger)
        try:
            self._ai_judge_asr_trigger_queue.put_nowait(trigger)
            self.logger.write(
                "app",
                "ai_judge.asr_trigger_enqueued",
                {
                    "text": text[:180],
                    "speaker": trigger.speaker,
                    "start_ms": trigger.start_ms,
                    "end_ms": trigger.end_ms,
                    "queue_size": self._ai_judge_asr_trigger_queue.qsize(),
                },
                "internal",
            )
        except asyncio.QueueFull:
            with suppress(asyncio.QueueEmpty):
                self._ai_judge_asr_trigger_queue.get_nowait()
            with suppress(asyncio.QueueFull):
                self._ai_judge_asr_trigger_queue.put_nowait(trigger)
            self.logger.write("app", "ai_judge.asr_trigger_queue_dropped_oldest", {}, "internal")

    def _remember_ai_judge_asr_trigger(self, trigger: _AiJudgeAsrTrigger) -> None:
        self._ai_judge_recent_asr_triggers.append(trigger)
        while len(self._ai_judge_recent_asr_triggers) > 12:
            self._ai_judge_recent_asr_triggers.popleft()
        latest_end = trigger.end_ms
        while self._ai_judge_recent_asr_triggers:
            first = self._ai_judge_recent_asr_triggers[0]
            if latest_end - first.end_ms <= 12000:
                break
            self._ai_judge_recent_asr_triggers.popleft()

    def _merged_ai_judge_asr_trigger(self, trigger: _AiJudgeAsrTrigger) -> _AiJudgeAsrTrigger:
        items: list[_AiJudgeAsrTrigger] = []
        total_chars = 0
        previous_start = trigger.start_ms
        for item in reversed(self._ai_judge_recent_asr_triggers):
            if item.end_ms > trigger.end_ms:
                continue
            if items and previous_start - item.end_ms > 1800:
                break
            if trigger.end_ms - item.start_ms > 12000:
                break
            if trigger.speaker and item.speaker and item.speaker != trigger.speaker:
                break
            text = item.text.strip()
            if not text:
                continue
            if total_chars + len(text) > 420:
                break
            items.append(item)
            total_chars += len(text)
            previous_start = item.start_ms
            if _looks_sentence_complete(text) and item is not trigger:
                break
        if not items:
            return trigger
        items.reverse()
        merged_text = _join_asr_trigger_texts([item.text for item in items])
        if merged_text == trigger.text:
            return trigger
        return _AiJudgeAsrTrigger(
            text=merged_text,
            speaker=trigger.speaker or items[-1].speaker,
            start_ms=items[0].start_ms,
            end_ms=items[-1].end_ms,
        )

    async def mark_section(self, label: str) -> Dict[str, Any]:
        if not self._arena_mode or self._arena_store is None:
            raise RuntimeError("not in arena mode")
        label = (label or "").strip() or "未命名分段"
        section = await asyncio.to_thread(self._arena_store.mark_section, label)
        self._current_section_id = str(section["id"])
        self.snapshot.current_section = label
        self.snapshot.updated_at = utc_now()
        self.logger.write("app", "arena.section_marked", {"section_id": section["id"], "label": label}, "internal")
        await self._save_arena_meeting_archive()
        return section

    async def get_arena_state(self, limit: int = 50) -> Dict[str, Any]:
        if not self._arena_mode or self._arena_store is None:
            raise RuntimeError("not in arena mode")
        # Two parallel transcript streams, viewable as separate tabs on the page.
        transcript = await asyncio.to_thread(self._arena_store.tail_transcript, limit, "asr")
        transcript_feishu = await asyncio.to_thread(self._arena_store.tail_transcript, limit, "feishu")
        sections = await asyncio.to_thread(self._arena_store.list_sections)
        scores = await asyncio.to_thread(self._arena_store.list_scores)
        asr_total = await asyncio.to_thread(self._arena_store.transcript_count, "asr")
        feishu_total = await asyncio.to_thread(self._arena_store.transcript_count, "feishu")
        return {
            "mode": "ai_judge" if self._ai_judge_mode else "arena",
            "status": self.snapshot.status.value,
            "asr_connected": self.snapshot.asr_connected,
            "mic_active": self._mic_active,
            "mic_connected": self.snapshot.mic_connected,
            "current_section": self.snapshot.current_section,
            "current_section_id": self._current_section_id,
            "transcript_total": asr_total,
            "feishu_total": feishu_total,
            "transcript": transcript,
            "transcript_feishu": transcript_feishu,
            "sections": sections,
            "scores": scores,
            "downstream_frames": self.snapshot.audio.feishu_downstream_frames,
            "asr_sent_frames": self.snapshot.audio.doubao_upstream_frames,
            "upstream_frames": self.snapshot.audio.feishu_upstream_frames,
            "last_agent_text": self.snapshot.last_agent_text,
            "ai_judge": {
                "enabled": self._ai_judge_mode,
                "trigger_mode": self.config.ai_judge.trigger_mode if self._ai_judge_mode else "",
                "last_control": self._ai_judge_last_control,
                "control_lanes": {
                    "local_vad": self._ai_judge_lane_controls.get("local_vad", {}),
                    "asr_utterance": self._ai_judge_lane_controls.get("asr_utterance", {}),
                },
                "lane_turns": dict(self._ai_judge_lane_turns),
                "queued_audio": self._ai_judge_audio_queue.qsize() if self._ai_judge_audio_queue is not None else 0,
                "queued_asr_triggers": (
                    self._ai_judge_asr_trigger_queue.qsize()
                    if self._ai_judge_asr_trigger_queue is not None
                    else 0
                ),
                "audio_history_ms": self._ai_judge_audio_history_ms if self._ai_judge_mode else 0,
                "turns": self._ai_judge_turns,
            },
        }

    async def update_ai_judge_config(self, config: AppConfig) -> Dict[str, Any]:
        if not self._ai_judge_mode:
            raise RuntimeError("session is not in ai_judge mode")
        old_trigger_mode = self.config.ai_judge.trigger_mode
        old_control_model = self.config.ai_judge.control_model
        self.config.agent.meeting_context = config.agent.meeting_context
        self.config.ai_judge = config.ai_judge
        self.config.doubao.speech_rate = config.doubao.speech_rate
        self.config.doubao.loudness_rate = config.doubao.loudness_rate
        self.config.doubao.asr_end_smooth_window_ms = config.doubao.asr_end_smooth_window_ms
        self.snapshot.updated_at = utc_now()
        self.logger.write(
            "app",
            "ai_judge.config_updated",
            {
                "old_trigger_mode": old_trigger_mode,
                "trigger_mode": self.config.ai_judge.trigger_mode,
                "old_control_model": old_control_model,
                "control_model": self.config.ai_judge.control_model,
                "auto_section_enabled": self.config.ai_judge.auto_section_enabled,
                "auto_summary_enabled": self.config.ai_judge.auto_summary_enabled,
                "auto_mic_enabled": self.config.ai_judge.auto_mic_enabled,
                "auto_score_enabled": self.config.ai_judge.auto_score_enabled,
            },
            "internal",
        )
        return {
            "updated": True,
            "trigger_mode": self.config.ai_judge.trigger_mode,
            "control_model": self.config.ai_judge.control_model,
        }

    async def get_section_transcript(self, section_id: str) -> List[Dict[str, Any]]:
        if not self._arena_mode or self._arena_store is None:
            raise RuntimeError("not in arena mode")
        return await asyncio.to_thread(self._arena_store.transcript_by_sections, [section_id])

    async def get_section_content(self, section_id: str) -> Dict[str, Any]:
        if not self._arena_mode or self._arena_store is None:
            raise RuntimeError("not in arena mode")
        section = await asyncio.to_thread(self._arena_store.get_section, section_id)
        if not section:
            raise ValueError("section not found")
        content = await asyncio.to_thread(self._arena_store.get_section_content, section_id)
        return {
            "section_id": section_id,
            "text": str((content or {}).get("text") or ""),
            "updated_at": (content or {}).get("updated_at"),
        }

    async def update_section_content(self, section_id: str, text: str) -> Dict[str, Any]:
        if not self._arena_mode or self._arena_store is None:
            raise RuntimeError("not in arena mode")
        content = await asyncio.to_thread(
            self._arena_store.upsert_section_content,
            section_id,
            str(text or ""),
        )
        if not content:
            raise ValueError("section not found")
        self.snapshot.updated_at = utc_now()
        self.logger.write(
            "app",
            "arena.section_content_saved",
            {"section_id": section_id, "text_chars": len(str(content.get("text") or ""))},
            "tx",
        )
        await self._save_arena_meeting_archive()
        return content

    async def _save_arena_meeting_archive(self) -> None:
        if not self._arena_mode or self._arena_store is None:
            return
        try:
            payload = await asyncio.to_thread(self._arena_store.export_sections_and_contents)
            saved = await asyncio.to_thread(arena_meeting_archive.save, self.snapshot.meeting_no, payload)
            if saved:
                self.logger.write(
                    "app",
                    "arena.meeting_archive_saved",
                    {
                        "meeting_no": self.snapshot.meeting_no,
                        "sections": len(saved.get("sections") or []),
                        "contents": len(saved.get("contents") or []),
                    },
                    "internal",
                )
        except Exception as exc:
            self.logger.write(
                "app",
                "arena.meeting_archive_failed",
                {"error": f"{type(exc).__name__}: {exc}"},
                "internal",
            )

    async def _arena_section_input_text(self, section_ids: List[str], source: Optional[str]) -> str:
        if not section_ids:
            return ""
        content_rows = await asyncio.to_thread(self._arena_store.section_contents_by_sections, section_ids)
        content_by_id = {
            str(row.get("section_id")): str(row.get("text") or "").strip()
            for row in content_rows
        }
        if any(content_by_id.values()):
            parts: List[str] = []
            missing_ids: List[str] = []
            for section_id in section_ids:
                text = content_by_id.get(str(section_id), "")
                if text:
                    parts.append(text)
                else:
                    missing_ids.append(section_id)
            if missing_ids:
                lines = await asyncio.to_thread(
                    self._arena_store.transcript_by_sections,
                    missing_ids,
                    source,
                )
                fallback = _format_fusion_transcript_lines(lines)
                if fallback:
                    parts.append(fallback)
            return "\n\n".join(parts).strip()
        lines = await asyncio.to_thread(self._arena_store.transcript_by_sections, section_ids, source)
        return _format_fusion_transcript_lines(lines)

    async def _arena_mic_context_text(self, section_ids: List[str]) -> str:
        if not section_ids:
            return ""
        sections = await asyncio.to_thread(self._arena_store.list_sections)
        label_by_id = {str(section.get("id")): str(section.get("label") or "") for section in sections}
        content_rows = await asyncio.to_thread(self._arena_store.section_contents_by_sections, section_ids)
        content_by_id = {
            str(row.get("section_id")): str(row.get("text") or "").strip()
            for row in content_rows
        }
        parts: List[str] = []
        missing_labels: List[str] = []
        for section_id in section_ids:
            section_key = str(section_id)
            label = label_by_id.get(section_key, section_key)
            text = content_by_id.get(section_key, "")
            if text:
                parts.append(f"【已整理章节：{label}】\n{text}")
            else:
                missing_labels.append(label)
        recent_asr = await self._ai_judge_recent_transcript_text(limit=24, source="asr")
        if recent_asr:
            parts.append("【最近 ASR 字幕补充】\n" + recent_asr)
        if missing_labels:
            parts.append("【尚未整理完成的章节】\n" + "、".join(missing_labels))
        return "\n\n".join(parts).strip()

    async def start_mic(
        self, section_ids: List[str], system_prompt: str, trigger_text: str = ""
    ) -> Dict[str, Any]:
        if not self._arena_mode or self._arena_store is None:
            raise RuntimeError("not in arena mode")
        if self.snapshot.status != SessionStatus.running or self._stop_event.is_set():
            raise RuntimeError("session is not running")
        feishu = self._feishu
        if not feishu:
            raise RuntimeError("no active feishu session")
        async with self._mic_lock:
            if self._mic_active:
                return {"mic_active": True, "already": True}
            prompt = (system_prompt or "").strip()
            trigger = (trigger_text or "").strip() or "请飞聆对这组进行点评"
            self._mic_should_run = True
            self._mic_active = True
            self.snapshot.mic_active = True
            self.snapshot.updated_at = utc_now()
            self.logger.write(
                "app",
                "arena.mic_started",
                {
                    "section_ids": section_ids,
                    "system_prompt_chars": len(prompt),
                    "trigger_text": trigger,
                },
                "tx",
            )
            # The supervisor owns the doubao realtime lifecycle and reconnects it
            # automatically if the ws drops, until stop_mic / session stop.
            self._mic_tasks = [
                asyncio.create_task(
                    self._mic_supervisor(feishu, list(section_ids), prompt, trigger),
                    name=f"arena-mic-supervisor-{self.snapshot.session_id}",
                )
            ]
            return {"mic_active": True, "section_ids": section_ids}

    async def _mic_supervisor(
        self, feishu: Any, section_ids: List[str], prompt: str, trigger: str
    ) -> None:
        from .clients.doubao import DoubaoRealtimeClient

        first = True
        backoff = 1.0
        try:
            while self._mic_should_run and not self._stop_event.is_set():
                doubao = None
                inner: List[asyncio.Task] = []
                try:
                    context = await self._arena_mic_context_text(section_ids)
                    doubao = DoubaoRealtimeClient(
                        app_id=self.config.doubao.app_id,
                        access_key=_secret_value(self.config.doubao.access_key),
                        speaker=self.config.doubao.speaker,
                        model=self.config.doubao.model,
                        app_key=self.config.doubao.app_key,
                        resource_id=self.config.doubao.resource_id,
                        url=self.config.doubao.websocket_url,
                    )
                    await doubao.connect()
                    await doubao.start_connection()
                    payload = _doubao_session_payload(self.config)
                    system_role = _compose_mic_system_role(prompt, context)
                    payload["dialog"]["system_role"] = system_role
                    payload["dialog"]["character_manifest"] = system_role
                    payload["dialog"]["speaking_style"] = ""
                    await doubao.start_session(
                        model=self.config.doubao.model,
                        speaker=self.config.doubao.speaker,
                        payload=payload,
                    )
                    self._mic_doubao = doubao
                    self._mic_in_queue = asyncio.Queue()
                    self._mic_playback_queue = asyncio.Queue()
                    self._mic_interrupt_event = asyncio.Event()
                    self.snapshot.mic_connected = True
                    self.snapshot.updated_at = utc_now()
                    if first:
                        with suppress(Exception):
                            await doubao.send_chat_text_query(trigger)
                        first = False
                    else:
                        self.logger.write("doubao", "arena.mic.reconnected", {}, "rx")
                    backoff = 1.0
                    inner = [
                        asyncio.create_task(self._arena_mic_sender(doubao)),
                        asyncio.create_task(
                            self._doubao_event_reader(
                                doubao, feishu, self._mic_playback_queue, self._mic_interrupt_event, kill_session=False
                            )
                        ),
                        asyncio.create_task(
                            self._feishu_playback_loop(feishu, self._mic_playback_queue, self._mic_interrupt_event)
                        ),
                    ]
                    await asyncio.wait(set(inner), return_when=asyncio.FIRST_COMPLETED)
                except asyncio.CancelledError:
                    for task in inner:
                        task.cancel()
                    for task in inner:
                        with suppress(asyncio.CancelledError, Exception):
                            await task
                    raise
                except Exception as exc:
                    self.logger.write(
                        "doubao", "arena.mic.error", {"error": f"{type(exc).__name__}: {exc}"}, "rx"
                    )
                finally:
                    for task in inner:
                        task.cancel()
                    for task in inner:
                        with suppress(asyncio.CancelledError, Exception):
                            await task
                    self.snapshot.mic_connected = False
                    self._mic_in_queue = None
                    if doubao is not None:
                        with suppress(Exception):
                            await doubao.finish_session()
                        with suppress(Exception):
                            await doubao.finish_connection()
                        with suppress(Exception):
                            await doubao.close()
                    self._mic_doubao = None
                if not self._mic_should_run or self._stop_event.is_set():
                    break
                self.logger.write("doubao", "arena.mic.reconnecting", {"retry_in_s": backoff}, "rx")
                await self._wait_for_stop_timeout(backoff)
                backoff = min(backoff * 2, 10.0)
        finally:
            self.snapshot.mic_connected = False

    async def stop_mic(self) -> Dict[str, Any]:
        if not self._arena_mode:
            raise RuntimeError("not in arena mode")
        async with self._mic_lock:
            if not self._mic_should_run and not self._mic_tasks and self._mic_doubao is None:
                return {"mic_active": False}
            self._mic_should_run = False
            self._mic_active = False
            self.snapshot.mic_active = False
            doubao = self._mic_doubao
            feishu = self._feishu
            if doubao is not None:
                with suppress(Exception):
                    await doubao.client_interrupt()
            if feishu is not None:
                with suppress(Exception):
                    await feishu.clear_upstream_audio()
            for task in self._mic_tasks:
                task.cancel()
            for task in self._mic_tasks:
                with suppress(asyncio.CancelledError, Exception):
                    await task
            self._mic_tasks = []
            self._mic_doubao = None
            self._mic_in_queue = None
            self.snapshot.mic_connected = False
            self.snapshot.updated_at = utc_now()
            self.logger.write("app", "arena.mic_stopped", {}, "tx")
            return {"mic_active": False}

    async def _arena_mic_sender(self, doubao: Any) -> None:
        loop = asyncio.get_running_loop()
        frame_buffer = _PcmFrameBuffer(self._doubao_upstream_frame_bytes)
        next_send_at: Optional[float] = None
        queue = self._mic_in_queue
        while not self._stop_event.is_set():
            try:
                pcm16 = await asyncio.wait_for(queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            if pcm16 is None:
                break
            for frame in frame_buffer.push(pcm16):
                if next_send_at is None:
                    next_send_at = loop.time()
                now = loop.time()
                wait_seconds = next_send_at - now
                if wait_seconds > 0:
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=wait_seconds)
                    except asyncio.TimeoutError:
                        pass
                    if self._stop_event.is_set():
                        return
                elif -wait_seconds * 1000 > DOUBAO_UPSTREAM_LAG_RESET_MS:
                    next_send_at = loop.time()
                try:
                    await doubao.send_audio(frame)
                except Exception as exc:
                    self.logger.write(
                        "doubao", "arena.mic.send_failed", {"error": f"{type(exc).__name__}: {exc}"}, "tx"
                    )
                    self.snapshot.mic_connected = False
                    return
                self.snapshot.audio.doubao_upstream_frames += 1
                self.snapshot.audio.doubao_upstream_bytes += len(frame)
                next_send_at += self._doubao_upstream_frame_ms / 1000

    async def score_sections(
        self,
        section_ids: List[str],
        system_prompt: str,
        *,
        agent_task_prompt: str = "",
        codex_agent: str = "",
    ) -> Dict[str, Any]:
        if not self._arena_mode or self._arena_store is None:
            raise RuntimeError("not in arena mode")
        prompt = (system_prompt or "").strip()
        if not prompt:
            raise ValueError("scoring system_prompt is required")
        # Prefer manually saved section content; fall back to the feishu subtitle
        # record because it carries the background real-speaker transcript.
        text = await self._arena_section_input_text(section_ids, "feishu")
        sections = await asyncio.to_thread(self._arena_store.list_sections) if section_ids else []
        label_map = {str(item["id"]): str(item["label"]) for item in sections}
        labels = [label_map.get(str(sid), str(sid)) for sid in section_ids]
        score = await asyncio.to_thread(
            self._arena_store.add_score,
            section_ids=section_ids,
            section_labels=labels,
            system_prompt=prompt,
            status="running",
        )
        task_text = _compose_codex_score_task(
            system_prompt=prompt,
            input_text=text,
            task_prompt=agent_task_prompt,
            labels=labels,
        )
        bg = asyncio.create_task(
            self._run_score_task(str(score["id"]), task_text, codex_agent),
            name=f"arena-score-{self.snapshot.session_id}",
        )
        self._score_tasks.add(bg)
        bg.add_done_callback(self._score_tasks.discard)
        self.logger.write(
            "app",
            "arena.score_requested",
            {"score_id": score["id"], "section_ids": section_ids, "labels": labels, "text_chars": len(text)},
            "rx",
        )
        return score

    async def _run_score_task(self, score_id: str, task_text: str, codex_agent: str) -> None:
        try:
            output = await self._generate_judge_reply_text_with_codex(
                task_text, codex_agent=codex_agent, bypass_sandbox=True
            )
            await asyncio.to_thread(
                self._arena_store.update_score,
                score_id,
                status="done",
                output=output or "（codex 未返回文本）",
            )
            self.logger.write("app", "arena.score_done", {"score_id": score_id, "output_chars": len(output or "")}, "rx")
        except asyncio.CancelledError:
            with suppress(Exception):
                await asyncio.to_thread(self._arena_store.update_score, score_id, status="failed", error="cancelled")
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            with suppress(Exception):
                await asyncio.to_thread(self._arena_store.update_score, score_id, status="failed", error=error)
            self.logger.write("app", "arena.score_failed", {"score_id": score_id, "error": error}, "tx")

    async def _arena_teardown(self) -> None:
        with suppress(Exception):
            await self.stop_mic()
        for task in list(self._score_tasks):
            task.cancel()
        for task in list(self._score_tasks):
            with suppress(asyncio.CancelledError, Exception):
                await task
        self._score_tasks.clear()
        for task in list(self._ai_judge_summary_tasks):
            task.cancel()
        for task in list(self._ai_judge_summary_tasks):
            with suppress(asyncio.CancelledError, Exception):
                await task
        self._ai_judge_summary_tasks.clear()
        # Intentionally keep the ArenaStore open: the session object stays in the
        # registry after the meeting ends and the page keeps reading transcript /
        # sections / scores for post-meeting review. The SQLite connection is
        # released when the process exits.

    def is_judge_mode(self) -> bool:
        return self._judge_mode

    def is_feishu_subtitle_judge(self) -> bool:
        return self._judge_mode and self._judge_asr_engine == "feishu_subtitle"

    def wants_feishu_subtitle_events(self) -> bool:
        # Both jury_review (feishu_subtitle engine) and arena ingest feishu's own
        # meeting subtitle events; arena always runs it as the background record.
        return self.is_feishu_subtitle_judge() or self._arena_mode

    async def get_judge_state(self) -> Dict[str, Any]:
        async with self._judge_lock:
            segments = [_judge_segment_to_dict(item) for item in self._judge_segments]
            replies = [_judge_reply_to_dict(item) for item in self._judge_replies]
            return {
                "mode": self.snapshot.mode.value,
                "segment_count": len(self._judge_segments),
                "segments": segments,
                "pending": {
                    "audio_bytes": self._judge_audio_byte_offset,
                    "audio_ms": self._judge_bytes_to_ms(self._judge_audio_byte_offset),
                    "transcript_count": len(self._judge_text_items),
                    "pending_audio_ms": self._judge_bytes_to_ms(
                        self._judge_audio_byte_offset - self._judge_segment_audio_anchor
                    ),
                    "pending_transcript_count": len(self._judge_text_items) - self._judge_segment_text_anchor,
                },
                "replies": replies,
            }

    async def create_judge_segment(self) -> Dict[str, Any]:
        if not self._judge_mode:
            raise RuntimeError("not in jury_review mode")
        async with self._judge_lock:
            segment = _create_judge_segment(
                self._judge_text_items,
                self._judge_segment_text_anchor,
                self._judge_segment_audio_anchor,
                self._judge_audio_byte_offset,
            )
            if (
                segment.text_end_index == segment.text_start_index
                and segment.end_audio_byte == segment.start_audio_byte
            ):
                raise RuntimeError("no new judge content since last segment")
            self._judge_segments.append(segment)
            self._judge_segment_audio_anchor = segment.end_audio_byte
            self._judge_segment_text_anchor = segment.text_end_index
            self._save_json_list(self._judge_segments_file, [_judge_segment_to_dict(item) for item in self._judge_segments])
            self.logger.write(
                "app",
                "judge.segment_created",
                {
                    "segment_id": segment.segment_id,
                    "start_audio_byte": segment.start_audio_byte,
                    "end_audio_byte": segment.end_audio_byte,
                    "text_chars": len(segment.text),
                },
                "internal",
            )
            return _judge_segment_to_dict(segment)

    async def generate_judge_reply(self, request: JudgeReviewRequest) -> Dict[str, Any]:
        if not self._judge_mode:
            raise RuntimeError("not in jury_review mode")
        self.logger.write(
            "app",
            "judge.review_requested",
            {
                "segment_ids": request.segment_ids,
                "source": request.source,
                "review_engine": request.review_engine,
                "delivery_mode": request.delivery_mode,
                "system_prompt_chars": len(request.system_prompt or ""),
                "agent_task_prompt_chars": len(request.agent_task_prompt or ""),
                "codex_agent": request.codex_agent,
            },
            "rx",
        )
        if not request.segment_ids:
            raise ValueError("segment_ids is empty")

        selected_ids = set(request.segment_ids)
        async with self._judge_lock:
            selected_segments = [
                segment for segment in self._judge_segments if segment.segment_id in selected_ids
            ]
        if not selected_segments:
            raise ValueError("selected segments not found")

        segment_texts = [segment.text.strip() for segment in selected_segments if segment.text.strip()]
        segment_text = "\n\n".join(segment_texts).strip()
        audio_meta = [
            f"{segment.segment_id} {segment.start_audio_ms}ms~{segment.end_audio_ms}ms "
            f"({segment.start_audio_byte}~{segment.end_audio_byte} bytes)"
            for segment in selected_segments
        ]
        if request.source == "text":
            if not segment_text:
                raise ValueError("selected segments have no text")
            input_text = segment_text
        elif request.source == "audio":
            input_text = "（该片段暂无文字转写）" if not segment_text else segment_text
            input_text += "\n\n音频元数据：\n" + "\n".join(audio_meta)
        else:
            input_text = segment_text if segment_text else "（该片段暂无文字转写）"
            input_text += "\n\n音频元数据：\n" + "\n".join(audio_meta)

        system_prompt = (request.system_prompt or self._judge_prompt).strip()
        review_engine = request.review_engine
        delivery_mode = request.delivery_mode
        output_text = ""
        audio_data = b""

        if review_engine == "agent":
            task = _compose_codex_judge_task(
                system_prompt=system_prompt,
                input_text=input_text,
                task_prompt=request.agent_task_prompt,
            )
            output_text = await self._generate_judge_reply_text_with_codex(
                task,
                codex_agent=request.codex_agent,
            )
            if not output_text:
                raise ValueError("codex agent returned empty review")
            try:
                audio_data = await self._synthesize_judge_reply_audio(output_text)
                if not audio_data:
                    raise ValueError("tts returned empty audio")
            except Exception as exc:
                reply = _judge_reply(
                    session_dir=self._judge_session_dir,
                    text=input_text,
                    prompt=system_prompt,
                    source=request.source,
                    segment_ids=request.segment_ids,
                    audio_data=b"",
                    reply_id=str(uuid4()),
                    review_engine=review_engine,
                    delivery_mode=delivery_mode,
                    status="failed",
                    output_text=output_text,
                    error_message=str(exc),
                )
                self._judge_replies.append(reply)
                self._save_json_list(self._judge_replies_file, [_judge_reply_to_dict(item) for item in self._judge_replies])
                self.logger.write(
                    "app",
                    "judge.reply_failed",
                    {
                        "reply_id": reply.reply_id,
                        "segment_ids": request.segment_ids,
                        "source": request.source,
                        "review_engine": reply.review_engine,
                        "delivery_mode": reply.delivery_mode,
                        "output_text_chars": len(output_text),
                        "error": str(exc),
                    },
                    "tx",
                )
                raise RuntimeError(f"评语文本已生成，但 TTS 合成失败：{exc}") from exc
        else:
            payload = (
                f"{system_prompt}\n\n"
                "以下为演讲内容片段：\n"
                f"{input_text}\n"
                "请给出可直接播报的音频回复。"
            )
            audio_data = await self._generate_judge_reply_audio(payload)
            if not audio_data:
                raise ValueError("judge model returned empty audio")

        reply = _judge_reply(
            session_dir=self._judge_session_dir,
            text=input_text,
            prompt=system_prompt,
            source=request.source,
            segment_ids=request.segment_ids,
            audio_data=audio_data,
            reply_id=str(uuid4()),
            review_engine=review_engine,
            delivery_mode=delivery_mode,
            output_text=output_text,
        )
        self._judge_replies.append(reply)
        self._save_json_list(self._judge_replies_file, [_judge_reply_to_dict(item) for item in self._judge_replies])
        self.logger.write(
            "app",
            "judge.reply_ready",
            {
                "reply_id": reply.reply_id,
                "segment_ids": request.segment_ids,
                "source": request.source,
                "review_engine": reply.review_engine,
                "delivery_mode": reply.delivery_mode,
                "audio_bytes": reply.audio_bytes,
                "output_text_chars": len(output_text),
            },
            "tx",
        )
        return _judge_reply_to_dict(reply)

    async def play_judge_replies(self) -> Dict[str, Any]:
        if not self._judge_mode:
            raise RuntimeError("not in jury_review mode")
        if self.snapshot.status != SessionStatus.running or self._stop_event.is_set():
            raise RuntimeError("feishu session is not running")
        feishu = self._feishu
        if not feishu:
            raise RuntimeError("no active feishu session")
        if not self._judge_replies:
            return {"uploaded": 0, "total": 0}

        ready_replies = [reply for reply in self._judge_replies if reply.status == "ready"]
        if not ready_replies:
            return {"uploaded": 0, "total": len(self._judge_replies), "skipped": 0}

        uploaded = 0
        failed = 0
        for reply in ready_replies:
            reply_path = self._judge_session_dir / reply.audio_file
            if not reply.audio_file or not reply_path.exists():
                self.logger.write(
                    "app",
                    "judge.reply_missing",
                    {"reply_id": reply.reply_id, "audio_file": reply.audio_file},
                    "internal",
                )
                reply.status = "missing"
                failed += 1
                continue
            data = reply_path.read_bytes()
            await self._play_cached_audio_to_feishu(feishu, data)
            reply.status = "played"
            uploaded += 1
            self.logger.write(
                "app",
                "judge.reply_played",
                {"reply_id": reply.reply_id, "audio_bytes": len(data)},
                "tx",
            )
        self._save_json_list(self._judge_replies_file, [_judge_reply_to_dict(item) for item in self._judge_replies])
        return {
            "uploaded": uploaded,
            "total": len(self._judge_replies),
            "ready": len(ready_replies),
            "failed": failed,
        }

    async def clear_judge_upstream_audio(self) -> Dict[str, Any]:
        if not self._judge_mode:
            raise RuntimeError("not in jury_review mode")
        if self.snapshot.status != SessionStatus.running or self._stop_event.is_set():
            raise RuntimeError("feishu session is not running")
        feishu = self._feishu
        if not feishu:
            raise RuntimeError("no active feishu session")
        await feishu.clear_upstream_audio()
        self.logger.write(
            "feishu",
            "audio.upstream.clear",
            {"reason": "judge_manual_clear"},
            "tx",
        )
        return {"cleared": True}

    def _record_judge_text(
        self,
        text: str,
        payload: Dict[str, Any] | None = None,
        *,
        speaker: str = "",
        start_audio_ms: int | None = None,
        end_audio_ms: int | None = None,
    ) -> None:
        if not self._judge_mode:
            return
        text = text.strip()
        if not text:
            return
        if payload is not None and not _is_final_asr_payload(payload):
            return
        if payload is not None and self._judge_text_items and self._judge_text_items[-1].text == text:
            return
        text_start_index = len(self._judge_text_items)
        item = _JudgeTextItem(ts=utc_now().isoformat(), text=text)
        self._judge_text_items.append(item)
        with self._judge_text_file.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps({"ts": item.ts, "text": item.text}, ensure_ascii=False) + "\n"
            )
        start_byte = self._judge_segment_audio_anchor
        end_byte = self._judge_audio_byte_offset
        if start_audio_ms is not None and end_audio_ms is not None and end_audio_ms >= start_audio_ms:
            start_byte = min(_pcm_16k_ms_to_bytes(start_audio_ms), self._judge_audio_byte_offset)
            end_byte = min(max(_pcm_16k_ms_to_bytes(end_audio_ms), start_byte), self._judge_audio_byte_offset)
        segment = _JudgeSegment(
            segment_id=str(uuid4()),
            start_at=item.ts,
            end_at=item.ts,
            start_audio_ms=self._judge_bytes_to_ms(start_byte),
            end_audio_ms=self._judge_bytes_to_ms(end_byte),
            start_audio_byte=start_byte,
            end_audio_byte=end_byte,
            text_start_index=text_start_index,
            text_end_index=text_start_index + 1,
            text=item.text,
            speaker=speaker,
        )
        self._judge_segments.append(segment)
        self._judge_segment_audio_anchor = segment.end_audio_byte
        self._judge_segment_text_anchor = segment.text_end_index
        self._save_json_list(self._judge_segments_file, [_judge_segment_to_dict(item) for item in self._judge_segments])
        self.logger.write(
            "app",
            "judge.segment_auto_created",
            {
                "segment_id": segment.segment_id,
                "start_audio_byte": segment.start_audio_byte,
                "end_audio_byte": segment.end_audio_byte,
                "text_chars": len(segment.text),
            },
            "internal",
        )

    def _record_judge_audio(self, pcm16: bytes) -> None:
        if not self._judge_mode or not pcm16:
            return
        if self._judge_audio_wall_anchor_ms is None:
            self._judge_audio_wall_anchor_ms = _epoch_ms(utc_now())
            self._judge_audio_anchor_ms = round(self._judge_audio_byte_offset / 2 / DOUBAO_UPSTREAM_SAMPLE_RATE * 1000)
        with self._judge_audio_file.open("ab") as handle:
            handle.write(pcm16)
        self._judge_audio_byte_offset += len(pcm16)

    def _judge_bytes_to_ms(self, bytes_count: int) -> int:
        if bytes_count <= 0:
            return 0
        return round((bytes_count / 2 / 16000) * 1000)

    async def _generate_judge_reply_audio(self, prompt: str) -> bytes:
        from .clients.doubao import DoubaoRealtimeClient, build_start_session_payload

        reply_doubao = DoubaoRealtimeClient(
            app_id=self.config.doubao.app_id,
            access_key=_secret_value(self.config.doubao.access_key),
            speaker=self.config.doubao.speaker,
            model=self.config.doubao.model,
            app_key=self.config.doubao.app_key,
            resource_id=self.config.doubao.resource_id,
            url=self.config.doubao.websocket_url,
        )
        try:
            await reply_doubao.connect()
            await reply_doubao.start_connection()
            doubao_payload = _doubao_session_payload(self.config)
            await reply_doubao.start_session(
                speaker=self.config.doubao.speaker,
                model=self.config.doubao.model,
                payload=doubao_payload,
            )
            await reply_doubao.send_chat_text_query(prompt)

            frames: List[bytes] = []
            tts_ended = False
            chat_ended = False
            start_time = asyncio.get_running_loop().time()
            iterator = reply_doubao.iter_events()
            while True:
                timeout = max(3.0, 45.0 - (asyncio.get_running_loop().time() - start_time))
                try:
                    event = await asyncio.wait_for(anext(iterator), timeout=timeout)
                except (StopAsyncIteration, asyncio.TimeoutError):
                    break
                event_name = event.name
                protocol = _doubao_protocol_summary(event)
                if event.audio is not None:
                    frames.append(event.audio)
                    self.logger.write(
                        "doubao",
                        "judge_tts.frame",
                        {"name": event_name, "bytes": len(event.audio), "protocol": protocol},
                        "rx",
                    )
                if event_name in {"TTSEnded", "ChatEnded"}:
                    if event_name == "TTSEnded":
                        tts_ended = True
                    if event_name == "ChatEnded":
                        chat_ended = True
                if event_name in {"TTSSentenceEnd", "UsageResponse"} and not frames:
                    chat_ended = True
                if tts_ended and chat_ended:
                    break
                if tts_ended and frames:
                    break
                if event_name in {"DialogCommonError", "SessionFailed", "ConnectionFailed"} or event_name.endswith("Error"):
                    raise RuntimeError(f"judge generation failed: {event_name}")
                if event_name == "Error":
                    raise RuntimeError(f"judge generation error: {protocol}")

                if self._stop_event.is_set():
                    break

            return b"".join(frames)
        finally:
            with suppress(Exception):
                await reply_doubao.finish_session()
            with suppress(Exception):
                await reply_doubao.finish_connection()
            with suppress(Exception):
                await reply_doubao.close()

    async def _generate_judge_reply_text_with_codex(
        self, task: str, *, codex_agent: str = "", bypass_sandbox: bool = False
    ) -> str:
        output_path = self._judge_session_dir / f"codex_{uuid4().hex}.txt"
        command = ["codex", "exec", "--cd", str(Path.cwd())]
        if bypass_sandbox:
            # Arena scoring needs the agent to actually use local lark-cli to
            # write into a Feishu bitable, which requires network + exec.
            command.append("--dangerously-bypass-approvals-and-sandbox")
        else:
            command.extend(["--sandbox", "read-only"])
        command.extend(["--output-last-message", str(output_path)])
        if codex_agent.strip():
            command.extend(["--profile", codex_agent.strip()])
        command.append("-")

        self.logger.write(
            "app",
            "judge.codex.start",
            {"command": command[:-1], "task_chars": len(task), "codex_agent": codex_agent.strip()},
            "tx",
        )
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(task.encode("utf-8")), timeout=180)
        except asyncio.TimeoutError as exc:
            process.kill()
            with suppress(Exception):
                await process.wait()
            raise RuntimeError("codex agent timed out") from exc

        if process.returncode != 0:
            message = stderr.decode("utf-8", errors="replace").strip() or stdout.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"codex agent failed: {message[-2000:]}")

        if output_path.exists():
            text = output_path.read_text(encoding="utf-8").strip()
            with suppress(Exception):
                output_path.unlink()
        else:
            text = stdout.decode("utf-8", errors="replace").strip()
        text = _clean_codex_reply_text(text)
        self.logger.write("app", "judge.codex.done", {"output_chars": len(text)}, "rx")
        return text

    async def _synthesize_judge_reply_audio(self, text: str) -> bytes:
        from .clients.tts import DoubaoTTSClient

        tts = DoubaoTTSClient(
            app_id=self.config.doubao.app_id,
            access_key=_secret_value(self.config.doubao.access_key),
            speaker=self.config.doubao.tts_speaker,
            app_key=self.config.doubao.app_key,
            resource_id=self.config.doubao.tts_resource_id,
            url=self.config.doubao.tts_websocket_url,
            model=self.config.doubao.tts_model,
        )
        try:
            await tts.connect()
            audio = await tts.synthesize_pcm(
                text,
                speech_rate=self.config.doubao.speech_rate,
                loudness_rate=self.config.doubao.loudness_rate,
            )
            self.logger.write("doubao", "judge.tts.ready", {"text_chars": len(text), "audio_bytes": len(audio)}, "rx")
            return audio
        finally:
            with suppress(Exception):
                await tts.finish_connection()
            with suppress(Exception):
                await tts.close()

    async def _play_cached_audio_to_feishu(self, feishu: Any, audio_data: bytes) -> None:
        frame_buffer = _PcmFrameBuffer(self._feishu_upstream_frame_bytes)
        loop = asyncio.get_running_loop()
        next_send_at: Optional[float] = None
        playback_frame_count = 0
        frames = frame_buffer.push(audio_data)
        flushed = frame_buffer.flush(pad=True)
        if flushed:
            frames.append(flushed)
        for frame in frames:
            if self._stop_event.is_set():
                return
            if next_send_at is None:
                next_send_at = loop.time()
            now = loop.time()
            wait_seconds = next_send_at - now
            if wait_seconds > 0:
                await asyncio.sleep(wait_seconds)
            elif -wait_seconds * 1000 > PLAYBACK_LAG_RESET_MS:
                next_send_at = loop.time()
            send_start = loop.time()
            await feishu.append_upstream_audio(frame)
            send_end = loop.time()
            self.snapshot.audio.feishu_upstream_frames += 1
            self.snapshot.audio.feishu_upstream_bytes += len(frame)
            playback_frame_count += 1
            next_send_at += _pcm_duration_seconds(frame, sample_rate=FEISHU_UPSTREAM_SAMPLE_RATE)
            self.logger.write(
                "audio",
                "judge.reply_playback.frame",
                {
                    "frame_seq": playback_frame_count,
                    "frame_ms": round((send_end - send_start) * 1000),
                    "frame_bytes": len(frame),
                    "queue_wait_ms": _round_ms(send_start - (next_send_at - _pcm_duration_seconds(frame, sample_rate=FEISHU_UPSTREAM_SAMPLE_RATE))),
                },
                "tx",
            )

    def _load_jsonl(self, path: Path, decode: Any) -> List[Any]:
        if not path.exists():
            return []
        items: List[Any] = []
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                item = decode(payload)
                if item is not None:
                    items.append(item)
        except Exception:
            self.logger.write("app", "judge.jsonl_load_error", {"path": str(path)}, "internal")
        return items

    def _load_json_list(self, path: Path, decode: Any) -> List[Any]:
        if not path.exists():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return []
        except Exception:
            self.logger.write("app", "judge.json_load_error", {"path": str(path)}, "internal")
            return []
        items: List[Any] = []
        for value in raw:
            item = decode(value)
            if item is not None:
                items.append(item)
        return items

    def _save_json_list(self, path: Path, value: List[Dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

    async def _close_clients(self, feishu: Any, doubao: Any, *, leave_bot: bool = False) -> None:
        if doubao is not None:
            with suppress(Exception):
                await doubao.finish_session()
            with suppress(Exception):
                await doubao.finish_connection()
            with suppress(Exception):
                await doubao.close()
        if feishu is not None:
            with suppress(Exception):
                await feishu.close_session()
            with suppress(Exception):
                await feishu.close()
        if leave_bot:
            await self._leave_bot(feishu)

    async def _leave_bot(self, feishu: Any) -> None:
        meeting_id = (self.snapshot.meeting_id or "").strip()
        if self._bot_left or not meeting_id:
            return
        client = feishu
        if client is None:
            from .clients.feishu import FeishuRealtimeClient

            client = FeishuRealtimeClient(
                app_id=self.config.feishu.app_id,
                app_secret=_secret_value(self.config.feishu.app_secret),
                user_access_token=_secret_value(self.config.feishu.user_access_token),
                openapi_base_url=self.config.feishu.openapi_base_url,
                x_tt_env=self.config.feishu.x_tt_env,
                x_use_ppe=self.config.feishu.x_use_ppe,
            )
        try:
            result = await client.leave_bot(meeting_id)
        except Exception as exc:
            self.logger.write(
                "feishu",
                "bot.leave_failed",
                {"meeting_id": meeting_id, "error": f"{type(exc).__name__}: {exc}"},
                "tx",
            )
            return
        self._bot_left = True
        self.snapshot.bot_left = True
        self.snapshot.updated_at = utc_now()
        self.logger.write("feishu", "bot.left", {"meeting_id": meeting_id, "result": result}, "tx")

    def to_json_file(self) -> None:
        path = SESSIONS_DIR / self.snapshot.session_id / "session.json"
        path.write_text(self.snapshot.model_dump_json(indent=2), encoding="utf-8")

    def _bridge_log_payload(self) -> Dict[str, int]:
        return {
            "doubao_input_frame_ms": self._doubao_upstream_frame_ms,
            "doubao_input_frame_bytes": self._doubao_upstream_frame_bytes,
            "feishu_output_frame_ms": self._feishu_upstream_frame_ms,
            "feishu_output_frame_bytes": self._feishu_upstream_frame_bytes,
            "playback_prebuffer_ms": self._playback_prebuffer_ms,
            "playback_prebuffer_timeout_ms": self._playback_prebuffer_timeout_ms,
            "feishu_bot_events_poll_interval_ms": self._feishu_bot_events_poll_interval_ms,
        }


class SessionRegistry:
    def __init__(self) -> None:
        self._sessions: Dict[str, MeetingAgentSession] = {}

    def add(self, session: MeetingAgentSession) -> None:
        self._sessions[session.snapshot.session_id] = session

    async def stop_conflicting_meeting_sessions(self, meeting_no: str) -> List[str]:
        normalized = _normalize_meeting_no_for_match(meeting_no)
        if not normalized:
            return []
        conflicts = [
            session
            for session in self._sessions.values()
            if _normalize_meeting_no_for_match(session.snapshot.meeting_no) == normalized
            and _should_stop_before_rejoin(session.snapshot)
        ]
        stopped: List[str] = []
        for session in conflicts:
            stopped.append(session.snapshot.session_id)
            await session.stop()
        return stopped

    def get(self, session_id: str) -> Optional[MeetingAgentSession]:
        return self._sessions.get(session_id)

    def all(self) -> List[SessionSnapshot]:
        return [session.snapshot for session in self._sessions.values()]

    def dispatch_feishu_meeting_activity(self, event: Dict[str, Any], header: Dict[str, Any]) -> int:
        meeting_ids = _extract_feishu_meeting_ids(event)
        candidates = [
            session
            for session in self._sessions.values()
            if session.wants_feishu_subtitle_events() and _is_active_session_status(session.snapshot.status)
        ]
        if meeting_ids:
            candidates = [
                session
                for session in candidates
                if (session.snapshot.meeting_id or "").strip() in meeting_ids
            ]
        elif len(candidates) != 1:
            return 0

        delivered = 0
        for session in candidates:
            session.consume_feishu_meeting_activity(event, header)
            delivered += 1
        return delivered


def _secret_value(value: Any) -> str:
    if hasattr(value, "get_secret_value"):
        return value.get_secret_value()
    return str(value)


def _frame_ms(value: int, fallback: int) -> int:
    if value < 20 or value > 100:
        return fallback
    return value


def _non_negative_ms(value: int, fallback: int) -> int:
    if value < 0:
        return fallback
    return value


def _bounded_int(value: int, *, fallback: int, min_value: int, max_value: int) -> int:
    try:
        number = int(value)
    except Exception:
        return fallback
    if number < min_value or number > max_value:
        return fallback
    return number


def _is_active_session_status(status: SessionStatus) -> bool:
    return status in {
        SessionStatus.created,
        SessionStatus.joining,
        SessionStatus.connecting_feishu,
        SessionStatus.connecting_doubao,
        SessionStatus.running,
    }


def _should_stop_before_rejoin(snapshot: SessionSnapshot) -> bool:
    if _is_active_session_status(snapshot.status):
        return True
    return not snapshot.bot_left and snapshot.status in {
        SessionStatus.leaving,
        SessionStatus.ended,
        SessionStatus.failed,
    }


def _normalize_meeting_no_for_match(meeting_no: str) -> str:
    return re.sub(r"[\s-]+", "", str(meeting_no)).strip()


def _pcm_frame_bytes(sample_rate: int, frame_ms: int, channels: int = 1, sample_width: int = 2) -> int:
    samples = sample_rate * frame_ms
    if samples % 1000 != 0:
        raise ValueError("frame_ms must produce a whole number of samples")
    return (samples // 1000) * channels * sample_width


def _compose_system_role(config: AppConfig) -> str:
    parts = [config.agent.system_role.strip()]
    if config.agent.meeting_context.strip():
        parts.append("会议背景和上下文：\n" + config.agent.meeting_context.strip())
    return "\n\n".join(part for part in parts if part)


def _compose_character_manifest(config: AppConfig) -> str:
    parts = [
        f"你的名字是{(config.agent.name or '会议助理').strip()}，你正在飞书会议中以语音方式参会。",
        _compose_system_role(config),
    ]
    if config.agent.speaking_style.strip():
        parts.append("说话风格：\n" + config.agent.speaking_style.strip())
    parts.append("回答要自然、简洁、适合会议现场；除非被明确要求，不要主动长篇发言。")
    return "\n\n".join(part for part in parts if part)


def _doubao_session_payload(config: AppConfig) -> Dict[str, Any]:
    system_role = _compose_system_role(config)
    return {
        "dialog": {
            "bot_name": config.agent.name,
            "system_role": system_role,
            "speaking_style": config.agent.speaking_style,
            "character_manifest": _compose_character_manifest(config),
            "extra": {
                "model": config.doubao.model,
                "input_mod": "keep_alive",
                "enable_loudness_norm": config.doubao.enable_loudness_norm,
                "enable_conversation_truncate": config.agent.enable_conversation_truncate,
                "enable_user_query_exit": config.agent.enable_user_query_exit,
            },
        },
        "tts": {
            "audio_config": {
                "speech_rate": config.doubao.speech_rate,
                "loudness_rate": config.doubao.loudness_rate,
            },
        },
        "asr": {
            "extra": {
                "end_smooth_window_ms": config.doubao.asr_end_smooth_window_ms,
                "enable_custom_vad": config.doubao.enable_custom_vad,
                "enable_punc": config.doubao.enable_punc,
                "enable_asr_twopass": config.doubao.enable_asr_twopass,
            }
        },
    }


def _pcm_duration_seconds(pcm: bytes, sample_rate: int, channels: int = 1, sample_width: int = 2) -> float:
    bytes_per_second = sample_rate * channels * sample_width
    if bytes_per_second <= 0:
        return 0.0
    return len(pcm) / bytes_per_second


def _pcm_16k_ms_to_bytes(ms: int) -> int:
    if ms <= 0:
        return 0
    return round(ms / 1000 * DOUBAO_UPSTREAM_SAMPLE_RATE * 2)


def _epoch_ms(value: datetime) -> int:
    return round(value.timestamp() * 1000)


def _int_value(value: Any) -> int:
    try:
        return int(value)
    except Exception:
        return 0


def _subtitle_time_to_epoch_ms(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if not text:
            return 0
        try:
            numeric = float(text)
        except Exception:
            numeric = None
        if numeric is not None:
            if numeric <= 0:
                return 0
            return round(numeric * 1000) if numeric < 10_000_000_000 else round(numeric)
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except Exception:
            return 0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return round(parsed.timestamp() * 1000)


def _is_feishu_meeting_activity_payload(value: Any) -> bool:
    return isinstance(value, dict) and (
        "activity_event_type" in value
        or "transcript_received_items" in value
        or "participant_joined_items" in value
        or "participant_left_items" in value
    )


def _extract_feishu_activity_items(value: Any) -> list[dict[str, Any]]:
    activities: list[dict[str, Any]] = []
    queue = [value]
    cursor = 0
    seen: set[int] = set()
    while cursor < len(queue):
        item = queue[cursor]
        cursor += 1
        if isinstance(item, dict):
            item_id = id(item)
            if item_id in seen:
                continue
            seen.add(item_id)
            if _is_feishu_meeting_activity_payload(item):
                activities.append(item)
                continue
            for key, raw in item.items():
                if str(key) in {"meeting_actitivty_items", "meeting_activity_items"} and isinstance(raw, list):
                    queue.extend(raw)
                elif isinstance(raw, (dict, list)):
                    queue.append(raw)
        elif isinstance(item, list):
            queue.extend(item)
    return activities


def _feishu_meeting_activity_summary(event: Dict[str, Any]) -> Dict[str, Any]:
    activities = _extract_feishu_activity_items(event)
    transcripts: list[dict[str, Any]] = []
    activity_types = []
    for activity in activities:
        activity_type = str(activity.get("activity_event_type") or "")
        if activity_type:
            activity_types.append(activity_type)
        raw_transcripts = activity.get("transcript_received_items") or []
        if not isinstance(raw_transcripts, list):
            continue
        for transcript in raw_transcripts:
            if not isinstance(transcript, dict):
                continue
            start_raw = transcript.get("start_time_ms")
            end_raw = transcript.get("end_time_ms")
            transcripts.append(
                {
                    "sentence_id": str(transcript.get("sentence_id") or ""),
                    "speaker": _subtitle_speaker_label(transcript.get("speaker")),
                    "language": str(transcript.get("language") or ""),
                    "start_time_ms": _subtitle_time_to_epoch_ms(start_raw),
                    "end_time_ms": _subtitle_time_to_epoch_ms(end_raw),
                    "raw_start_time_ms": str(start_raw or ""),
                    "raw_end_time_ms": str(end_raw or ""),
                    "text": str(transcript.get("text") or ""),
                }
            )
    return {
        "meeting_ids": sorted(_extract_feishu_meeting_ids(event)),
        "activity_count": len(activities),
        "activity_types": activity_types,
        "transcript_count": len(transcripts),
        "transcripts": transcripts[:20],
        "transcripts_truncated": max(0, len(transcripts) - 20),
    }


def _subtitle_speaker_label(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    return str(value.get("user_name") or "").strip()


def _speaker_tagged_text(speaker: str, text: str) -> str:
    speaker = speaker.strip()
    text = text.strip()
    if not speaker:
        return text
    return f"{speaker}：{text}"


def _extract_feishu_meeting_ids(value: Any) -> set[str]:
    meeting_ids: set[str] = set()
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, raw in item.items():
                key_text = str(key).lower()
                if key_text in {"meeting_id", "meetingid"} or key_text.endswith("_meeting_id"):
                    meeting_id = str(raw or "").strip()
                    if meeting_id:
                        meeting_ids.add(meeting_id)
                if "meeting" in key_text and isinstance(raw, dict):
                    meeting_id = str(raw.get("id") or raw.get("meeting_id") or raw.get("meetingId") or "").strip()
                    if meeting_id:
                        meeting_ids.add(meeting_id)
                if isinstance(raw, (dict, list)):
                    stack.append(raw)
        elif isinstance(item, list):
            stack.extend(item)
    return meeting_ids


def _create_judge_segment(
    texts: List[_JudgeTextItem],
    text_anchor: int,
    audio_anchor: int,
    audio_end: int,
) -> _JudgeSegment:
    segment_id = str(uuid4())
    start_text = text_anchor
    selected = [item.text for item in texts[start_text:] if item.text]
    now = utc_now()
    start_at = now
    if texts and text_anchor < len(texts):
        start_at = _parse_ts_to_dt(texts[text_anchor].ts)
    return _JudgeSegment(
        segment_id=segment_id,
        start_at=start_at.isoformat(),
        end_at=now.isoformat(),
        start_audio_ms=round(audio_anchor / 2 / 16000 * 1000),
        end_audio_ms=round(audio_end / 2 / 16000 * 1000),
        start_audio_byte=audio_anchor,
        end_audio_byte=audio_end,
        text_start_index=start_text,
        text_end_index=len(texts),
        text="\n".join(selected).strip(),
    )


def _judge_reply(
    *,
    session_dir: Path,
    text: str,
    prompt: str,
    source: str,
    segment_ids: List[str],
    audio_data: bytes,
    reply_id: str,
    review_engine: str = "doubao",
    delivery_mode: str = "tts_audio",
    status: str = "ready",
    output_text: str = "",
    error_message: str = "",
) -> _JudgeReply:
    session_dir.mkdir(parents=True, exist_ok=True)
    audio_file = ""
    if audio_data:
        audio_file = f"reply_{reply_id}.pcm"
        (session_dir / audio_file).write_bytes(audio_data)
    return _JudgeReply(
        reply_id=reply_id,
        created_at=utc_now().isoformat(),
        segment_ids=segment_ids,
        source=source,
        system_prompt=prompt,
        input_text=text[:2000],
        audio_file=audio_file,
        status=status,
        audio_bytes=len(audio_data),
        review_engine=review_engine,
        delivery_mode=delivery_mode,
        output_text=output_text[:2000],
        error_message=error_message[:1000],
    )


def _parse_ts_to_dt(value: str) -> Any:
    try:
        return datetime.fromisoformat(value)
    except Exception:
        return utc_now()


def _judge_segment_to_dict(segment: _JudgeSegment) -> Dict[str, Any]:
    return {
        "segment_id": segment.segment_id,
        "start_at": segment.start_at,
        "end_at": segment.end_at,
        "start_audio_ms": segment.start_audio_ms,
        "end_audio_ms": segment.end_audio_ms,
        "start_audio_byte": segment.start_audio_byte,
        "end_audio_byte": segment.end_audio_byte,
        "text_start_index": segment.text_start_index,
        "text_end_index": segment.text_end_index,
        "text": segment.text,
        "speaker": segment.speaker,
    }


def _judge_reply_to_dict(reply: _JudgeReply) -> Dict[str, Any]:
    return {
        "reply_id": reply.reply_id,
        "created_at": reply.created_at,
        "segment_ids": reply.segment_ids,
        "source": reply.source,
        "review_engine": reply.review_engine,
        "delivery_mode": reply.delivery_mode,
        "system_prompt": reply.system_prompt,
        "input_text": reply.input_text,
        "output_text": reply.output_text,
        "status": reply.status,
        "audio_file": reply.audio_file,
        "audio_bytes": reply.audio_bytes,
        "error_message": reply.error_message,
    }


def _decode_json_text_item(value: Dict[str, Any]) -> Optional[_JudgeTextItem]:
    if not isinstance(value, dict):
        return None
    ts = str(value.get("ts") or utc_now().isoformat())
    text = str(value.get("text") or "").strip()
    if not text:
        return None
    return _JudgeTextItem(ts=ts, text=text)


def _decode_judge_segment(value: Dict[str, Any]) -> Optional[_JudgeSegment]:
    if not isinstance(value, dict):
        return None
    return _JudgeSegment(
        segment_id=str(value.get("segment_id") or str(uuid4())),
        start_at=str(value.get("start_at") or utc_now().isoformat()),
        end_at=str(value.get("end_at") or utc_now().isoformat()),
        start_audio_ms=int(value.get("start_audio_ms") or 0),
        end_audio_ms=int(value.get("end_audio_ms") or 0),
        start_audio_byte=int(value.get("start_audio_byte") or 0),
        end_audio_byte=int(value.get("end_audio_byte") or 0),
        text_start_index=int(value.get("text_start_index") or 0),
        text_end_index=int(value.get("text_end_index") or 0),
        text=str(value.get("text") or ""),
        speaker=str(value.get("speaker") or ""),
    )


def _decode_judge_reply(value: Dict[str, Any]) -> Optional[_JudgeReply]:
    if not isinstance(value, dict):
        return None
    return _JudgeReply(
        reply_id=str(value.get("reply_id") or str(uuid4())),
        created_at=str(value.get("created_at") or utc_now().isoformat()),
        segment_ids=list(value.get("segment_ids") or []),
        source=str(value.get("source") or "text"),
        review_engine=str(value.get("review_engine") or "doubao"),
        delivery_mode=str(value.get("delivery_mode") or "tts_audio"),
        system_prompt=str(value.get("system_prompt") or ""),
        input_text=str(value.get("input_text") or ""),
        output_text=str(value.get("output_text") or ""),
        status=str(value.get("status") or "ready"),
        audio_file=str(value.get("audio_file") or ""),
        audio_bytes=int(value.get("audio_bytes") or 0),
        error_message=str(value.get("error_message") or ""),
    )


def _compose_codex_judge_task(*, system_prompt: str, input_text: str, task_prompt: str) -> str:
    base = task_prompt.strip() or (
        "你是飞书会议中的单人项目评委。请基于候选队伍的路演转写内容，"
        "生成一段适合现场直接播报的中文评价。"
    )
    return (
        f"{base}\n\n"
        "系统提示词：\n"
        f"{system_prompt.strip()}\n\n"
        "候选队伍路演内容：\n"
        f"{input_text.strip()}\n\n"
        "输出要求：\n"
        "只输出最终评价正文，不要输出 Markdown 标题、列表符号、代码块或解释过程。\n"
        "语言要适合飞书会议现场播报，先给整体判断，再给两到三点具体建议，最后给一句收束评价。"
    )


def _format_transcript_lines(lines: List[Dict[str, Any]], *, include_source: bool = False) -> str:
    parts: List[str] = []
    for line in lines:
        source = str(line.get("source") or "").strip()
        speaker = str(line.get("speaker") or "").strip()
        text = str(line.get("text") or "").strip()
        if not text:
            continue
        prefix = f"{speaker}：" if speaker else ""
        body = f"{prefix}{text}"
        if include_source and source:
            body = f"[{source}] {body}"
        parts.append(body)
    return "\n".join(parts).strip()


def _format_ai_judge_last_control(control: Dict[str, Any]) -> str:
    if not isinstance(control, dict) or not control:
        return ""
    parts: List[str] = []
    heard = str(control.get("heard_summary") or "").strip()
    if heard:
        parts.append(f"heard_summary：{heard}")
    actions = control.get("actions")
    if isinstance(actions, list) and actions:
        action_names = [
            str(action.get("type") or "").strip()
            for action in actions
            if isinstance(action, dict) and str(action.get("type") or "").strip()
        ]
        if action_names:
            parts.append("actions：" + "、".join(action_names[:6]))
    confidence = control.get("confidence")
    if confidence is not None:
        parts.append(f"confidence：{confidence}")
    return "\n".join(parts).strip()


def _format_fusion_transcript_lines(lines: List[Dict[str, Any]]) -> str:
    source_labels = {
        "asr": "ASR 原始转写（低延迟，可能有断句和未知说话人）",
        "feishu": "飞书字幕（高延迟，优先参考说话人、翻译和关键词）",
    }
    parts: List[str] = []
    seen_sources = {str(line.get("source") or "").strip() for line in lines}
    for source in ("asr", "feishu"):
        source_lines = [line for line in lines if str(line.get("source") or "").strip() == source]
        text = _format_transcript_lines(source_lines)
        if text:
            parts.append(f"【{source_labels[source]}】\n{text}")
    other_lines = [
        line
        for line in lines
        if str(line.get("source") or "").strip() not in {"asr", "feishu"}
    ]
    other_text = _format_transcript_lines(other_lines, include_source=True)
    if other_text:
        parts.append(f"【其他字幕来源】\n{other_text}")
    if parts:
        return "\n\n".join(parts).strip()
    if seen_sources:
        return _format_transcript_lines(lines, include_source=True)
    return _format_transcript_lines(lines)


def _dedupe_strings(values: List[str]) -> List[str]:
    result: List[str] = []
    seen: set[str] = set()
    for value in values:
        item = str(value or "").strip()
        if not item or item in seen:
            continue
        result.append(item)
        seen.add(item)
    return result


def _section_group_key(label: str) -> str:
    match = re.search(r"第[零一二三四五六七八九十百千万\d]+组", str(label or ""))
    return match.group(0) if match else ""


def _looks_commentary_section(label: str) -> bool:
    value = str(label or "")
    return any(token in value for token in ("点评", "答疑", "问答", "评委", "提问"))


def _looks_presentation_section(label: str) -> bool:
    value = str(label or "")
    return any(token in value for token in ("展示", "路演", "汇报", "演示"))


def _split_asr_utterance(utterance: Any) -> List[_AsrUtteranceSlice]:
    text = str(getattr(utterance, "text", "") or "").strip()
    if not text:
        return []
    speaker = str(getattr(utterance, "speaker", "") or "")
    start_time = max(0, _int_value(getattr(utterance, "start_time", 0)))
    end_time = max(start_time, _int_value(getattr(utterance, "end_time", 0)))
    duration_ms = end_time - start_time
    if duration_ms <= ASR_UTTERANCE_MAX_MS and len(text) <= ASR_UTTERANCE_MAX_CHARS:
        return [_AsrUtteranceSlice(text=text, speaker=speaker, start_time=start_time, end_time=end_time)]

    max_chars = ASR_UTTERANCE_MAX_CHARS
    if duration_ms > ASR_UTTERANCE_MAX_MS:
        duration_limited_chars = int(len(text) * ASR_UTTERANCE_MAX_MS / max(duration_ms, 1))
        max_chars = min(max_chars, max(40, duration_limited_chars))
    chunks = _split_asr_text_chunks(text, max_chars=max(1, max_chars)) or [text]
    weights = [max(1, len(item)) for item in chunks]
    total_weight = sum(weights)
    cursor_ms = start_time
    slices: List[_AsrUtteranceSlice] = []
    consumed_weight = 0
    for index, chunk in enumerate(chunks):
        consumed_weight += weights[index]
        if index == len(chunks) - 1:
            chunk_end_ms = end_time
        elif duration_ms > 0 and total_weight > 0:
            chunk_end_ms = start_time + round(duration_ms * consumed_weight / total_weight)
        else:
            chunk_end_ms = start_time
        chunk_end_ms = max(cursor_ms, min(end_time, chunk_end_ms))
        slices.append(
            _AsrUtteranceSlice(
                text=chunk,
                speaker=speaker,
                start_time=cursor_ms,
                end_time=chunk_end_ms,
            )
        )
        cursor_ms = chunk_end_ms
    return slices


def _split_asr_text_chunks(text: str, *, max_chars: int) -> List[str]:
    units = _split_asr_sentence_units(text)
    chunks: List[str] = []
    current = ""
    for unit in units:
        for piece in _split_long_asr_text_unit(unit, max_chars):
            if not piece:
                continue
            candidate = current + piece if current else piece
            if current and len(candidate) > max_chars:
                chunks.append(current.strip())
                current = piece
            else:
                current = candidate
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _split_asr_sentence_units(text: str) -> List[str]:
    units: List[str] = []
    current: List[str] = []
    for char in text:
        current.append(char)
        if char in "。！？；;.!?\n":
            unit = "".join(current).strip()
            if unit:
                units.append(unit)
            current = []
    tail = "".join(current).strip()
    if tail:
        units.append(tail)
    return units


def _split_long_asr_text_unit(text: str, max_chars: int) -> List[str]:
    value = text.strip()
    if len(value) <= max_chars:
        return [value] if value else []
    pieces: List[str] = []
    while len(value) > max_chars:
        cut = _best_asr_text_cut(value, max_chars)
        piece = value[:cut].strip()
        if piece:
            pieces.append(piece)
        value = value[cut:].strip()
    if value:
        pieces.append(value)
    return pieces


def _best_asr_text_cut(text: str, max_chars: int) -> int:
    lower_bound = max(1, int(max_chars * 0.6))
    for index in range(min(len(text), max_chars) - 1, lower_bound - 1, -1):
        if text[index] in "，,、：: ":
            return index + 1
    return max_chars


def _join_asr_trigger_texts(texts: List[str]) -> str:
    parts: List[str] = []
    for text in texts:
        value = str(text or "").strip()
        if not value:
            continue
        if parts and value == parts[-1]:
            continue
        if parts and (parts[-1].endswith(value) or value.startswith(parts[-1])):
            if len(value) > len(parts[-1]):
                parts[-1] = value
            continue
        parts.append(value)
    joined = ""
    for part in parts:
        if not joined:
            joined = part
            continue
        if joined[-1:] in "，。！？；：,.!?;:" or part[:1] in "，。！？；：,.!?;:":
            joined += part
        else:
            joined += " " + part
    return joined.strip()


def _looks_sentence_complete(text: str) -> bool:
    return str(text or "").strip().endswith(("。", "？", "！", ".", "?", "!"))


def _format_sections_for_prompt(sections: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for index, section in enumerate(sections, 1):
        label = str(section.get("label") or "").strip() or f"章节{index}"
        status = "已结束" if section.get("ended_at") else "进行中"
        parts.append(
            f"{index}. {label} ({status}, ASR {section.get('asr_count') or 0}, 飞书 {section.get('feishu_count') or 0})"
        )
    return "\n".join(parts)


def _section_summarizer_instructions(meeting_context: str, task_context: str) -> str:
    return (
        "你是赛场会议章节整理助手。请基于 ASR 与飞书字幕混合底稿，输出干净、紧凑、可作为 AI 评委点评和评分上下文的中文章节内容。\n"
        "要求：去重，修正明显 ASR 错字和断句；保留发言人、项目事实、评委问题、回答、亮点、风险和待确认点；不要编造未出现的信息；不要输出 Markdown 表格。\n\n"
        f"会议背景：\n{meeting_context or '未提供'}\n\n"
        f"任务背景：\n{task_context or '未提供'}"
    )


def _next_auto_section_label() -> str:
    return f"自动分段 {utc_now().strftime('%H:%M:%S')}"


def _float_or_default(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _compose_mic_system_role(prompt: str, context: str) -> str:
    # Page-authoritative: the operator's commentary prompt is the system role
    # verbatim. The only thing appended is the selected transcript the operator
    # explicitly chose to feed in (structural context, not a hidden instruction).
    parts = []
    if prompt.strip():
        parts.append(prompt.strip())
    if context.strip():
        parts.append("以下是所选分段的章节内容/现场字幕：\n" + context.strip())
    return "\n\n".join(parts)


def _compose_codex_score_task(
    *, system_prompt: str, input_text: str, task_prompt: str, labels: List[str]
) -> str:
    base = task_prompt.strip() or (
        "你是赛场评分助手。请依据下方评分系统提示词对该小组进行打分，"
        "并使用本机 lark-cli 把评分写入提示词指定的飞书多维表格对应记录。"
    )
    label_text = "、".join(labels) if labels else "（未选择分段）"
    content_text = input_text.strip() or "（未提供章节内容，请依据评分提示词执行。）"
    return (
        f"{base}\n\n"
        "评分系统提示词（含目标多维表格信息与字段/记录规则）：\n"
        f"{system_prompt.strip()}\n\n"
        f"本次评分覆盖的会议分段：{label_text}\n\n"
        "分段内容（优先为人工整理的章节内容，否则为原始字幕）：\n"
        f"{content_text}\n\n"
        "执行要求：\n"
        "1) 依据提示词的评分维度给出分数与简要理由。\n"
        "2) 使用 lark-cli 把本组评分写入提示词指定的飞书多维表格对应小组记录。\n"
        "3) 最后只回一句简短中文执行结果（写入成功/失败与关键字段），不要输出多余解释或 Markdown。"
    )


def _drain_asr_queue(queue: Optional[asyncio.Queue]) -> None:
    if queue is None:
        return
    while True:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            return


def _clean_codex_reply_text(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _extract_asr_text(payload: Dict[str, Any]) -> str:
    results = payload.get("results")
    if isinstance(results, list) and results:
        return str(results[-1].get("text") or "")
    return ""


def _is_final_asr_payload(payload: Dict[str, Any]) -> bool:
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        return False
    result = results[-1]
    if not isinstance(result, dict):
        return False
    return result.get("is_interim") is False


class _PcmFrameBuffer:
    def __init__(self, frame_bytes: int) -> None:
        if frame_bytes <= 0:
            raise ValueError("frame_bytes must be > 0")
        self._frame_bytes = frame_bytes
        self._buffer = bytearray()

    def push(self, pcm: bytes) -> List[bytes]:
        if not pcm:
            return []
        if len(pcm) % 2 != 0:
            raise ValueError("PCM s16le payload must contain an even number of bytes")

        self._buffer.extend(pcm)
        frames: List[bytes] = []
        while len(self._buffer) >= self._frame_bytes:
            frames.append(bytes(self._buffer[: self._frame_bytes]))
            del self._buffer[: self._frame_bytes]
        return frames

    def flush(self, *, pad: bool = False) -> Optional[bytes]:
        if not self._buffer:
            return None
        frame = bytes(self._buffer)
        self._buffer.clear()
        if pad:
            frame += b"\x00" * (self._frame_bytes - len(frame))
        return frame

    def clear(self) -> None:
        self._buffer.clear()

    @property
    def buffered_bytes(self) -> int:
        return len(self._buffer)


def _put_playback_frame(queue: asyncio.Queue[Optional[_PlaybackFrame]], frame: _PlaybackFrame) -> None:
    queue.put_nowait(frame)


def _put_playback_sentinel(queue: asyncio.Queue[Optional[_PlaybackFrame]]) -> None:
    queue.put_nowait(None)


async def _noop() -> None:
    return None


async def _timed_await(coro: Any) -> Dict[str, Any]:
    loop = asyncio.get_running_loop()
    start = loop.time()
    try:
        await coro
    except Exception as exc:
        return {
            "ok": False,
            "cost_ms": _round_ms(loop.time() - start),
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {"ok": True, "cost_ms": _round_ms(loop.time() - start)}


async def _wait_for_playback_prebuffer(
    queue: asyncio.Queue[Optional[_PlaybackFrame]],
    interrupt_event: asyncio.Event,
    *,
    frame_ms: int,
    prebuffer_ms: int,
    timeout_ms: int,
) -> None:
    target_frames = max(0, prebuffer_ms // frame_ms - 1)
    if target_frames <= 0:
        return

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_ms / 1000
    while queue.qsize() < target_frames and not interrupt_event.is_set():
        remaining = deadline - loop.time()
        if remaining <= 0:
            return
        await asyncio.sleep(min(0.01, remaining))


def _clear_playback_queue(queue: asyncio.Queue[Optional[_PlaybackFrame]]) -> Dict[str, Any]:
    frames = 0
    total_bytes = 0
    replies: Dict[str, Dict[str, Any]] = {}
    while True:
        try:
            item = queue.get_nowait()
        except asyncio.QueueEmpty:
            return {
                "frames": frames,
                "bytes": total_bytes,
                "duration_ms": round(total_bytes / (FEISHU_UPSTREAM_SAMPLE_RATE * 2) * 1000),
                "replies": replies,
            }
        if item is None:
            continue
        frames += 1
        total_bytes += len(item.data)
        reply_key = item.reply_id or "unknown"
        reply = replies.setdefault(
            reply_key,
            {
                "frames": 0,
                "bytes": 0,
                "question_id": item.question_id,
                "reply_id": item.reply_id,
                "first_frame_seq": item.frame_seq,
                "last_frame_seq": item.frame_seq,
            },
        )
        reply["frames"] += 1
        reply["bytes"] += len(item.data)
        reply["last_frame_seq"] = item.frame_seq


def _playback_frame_trace(frame: _PlaybackFrame, *, reason: str = "") -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "frame_seq": frame.frame_seq,
        "tts_response_seq": frame.tts_response_seq,
        "source_event": frame.source_event,
        "bytes": len(frame.data),
        "pcm_sha256": _sha256_hex(frame.data),
        "question_id": frame.question_id,
        "reply_id": frame.reply_id,
        "tts_type": frame.tts_type,
    }
    if reason:
        payload["reason"] = reason
    return payload


def _round_ms(seconds: float) -> float:
    return round(seconds * 1000, 3)


def _doubao_log_payload(event: Any, protocol: Dict[str, Any]) -> Dict[str, Any]:
    payload = dict(event.payload) if isinstance(event.payload, dict) else {"payload": event.payload}
    payload["protocol"] = protocol
    return payload


def _doubao_protocol_summary(event: Any) -> Dict[str, Any]:
    raw = bytes(getattr(event, "raw", b"") or b"")
    return {
        "event_id": getattr(event, "event_id", None),
        "name": getattr(event, "name", ""),
        "session_id": getattr(event, "session_id", None),
        "message_type": getattr(event, "message_type", None),
        "flags": getattr(event, "flags", None),
        "serialization": getattr(event, "serialization", None),
        "compression": getattr(event, "compression", None),
        "error_code": getattr(event, "error_code", None),
        "payload_bytes": getattr(event, "payload_bytes", None),
        "audio_bytes": len(event.audio) if getattr(event, "audio", None) is not None else 0,
        "raw_bytes": len(raw),
        "raw_sha256": _sha256_hex(raw),
    }


def _sha256_hex(data: bytes) -> str:
    if not data:
        return ""
    return hashlib.sha256(data).hexdigest()


def _doubao_event_summary(event: Any) -> Dict[str, Any]:
    payload = event.payload if isinstance(event.payload, dict) else None
    return {
        "event_id": event.event_id,
        "name": event.name,
        "message_type": event.message_type,
        "error_code": event.error_code,
        "payload": payload,
        "payload_type": type(event.payload).__name__,
    }


def _doubao_error_text(event: Any) -> str:
    payload = event.payload
    if isinstance(payload, dict):
        message = payload.get("message") or payload.get("error") or payload.get("msg")
        if message:
            return f"Doubao {event.name} {event.error_code}: {message}"
    if payload:
        return f"Doubao {event.name} {event.error_code}: {payload}"
    return f"Doubao {event.name} {event.error_code}"


registry = SessionRegistry()
