from __future__ import annotations

import html
import json
import secrets
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .clients.feishu import (
    FEISHU_OAUTH_SCOPES,
    FeishuRealtimeError,
    build_oauth_authorize_url,
    exchange_oauth_code_for_user_access_token,
    normalize_oauth_scopes,
)
from .clients.feishu_events import feishu_event_subscriber
from .logging_utils import SessionLogger
from .models import AppConfig, StartSessionRequest
from .models import JudgeReviewRequest
from .models import ArenaSectionRequest, ArenaSectionContentRequest, ArenaMicRequest, ArenaScoreRequest
from .session_manager import MeetingAgentSession, registry
from .store import SESSIONS_DIR, config_store


app = FastAPI(title="InsightTalk Meeting Agent PoC")
app.mount("/static", StaticFiles(directory="app/static"), name="static")
_OAUTH_STATE_TTL_SECONDS = 10 * 60
_oauth_states: dict[str, dict[str, Any]] = {}


@app.get("/", response_class=HTMLResponse)
async def index() -> FileResponse:
    return FileResponse("app/templates/arena.html")


@app.get("/arena", response_class=HTMLResponse)
async def arena_page() -> FileResponse:
    return FileResponse("app/templates/arena.html")


@app.get("/api/config", response_model=AppConfig)
async def get_config() -> AppConfig:
    return config_store.load()


@app.post("/api/config", response_model=AppConfig)
async def save_config(config: AppConfig) -> AppConfig:
    config = _preserve_fresh_feishu_token(config)
    return config_store.save(config)


@app.patch("/api/sessions/{session_id}/ai_judge/config")
async def update_ai_judge_session_config(session_id: str, config: AppConfig):
    session = registry.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="session not found")
    if not session.is_arena_mode() or session.snapshot.mode.value != "ai_judge":
        raise HTTPException(status_code=400, detail="session is not in ai_judge mode")
    config = _preserve_fresh_feishu_token(config)
    config_store.save(config)
    try:
        return await session.update_ai_judge_config(config)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/feishu/oauth/authorize-url")
async def get_feishu_oauth_authorize_url(
    request: Request,
    redirect_uri: str = "",
    scope: str = Query(default="", alias="scope"),
    scopes: str = Query(default="", alias="scopes"),
    state: str = "",
):
    config = config_store.load()
    if not config.feishu.app_id.strip() or not config.feishu.app_secret.strip():
        raise HTTPException(status_code=400, detail="feishu.app_id and feishu.app_secret are required")

    resolved_redirect_uri = redirect_uri.strip() or str(request.url_for("feishu_oauth_callback"))
    resolved_scopes = normalize_oauth_scopes(scope or scopes or FEISHU_OAUTH_SCOPES)
    resolved_state = state.strip() or secrets.token_urlsafe(24)
    _remember_oauth_state(resolved_state, resolved_redirect_uri)

    try:
        authorize_url = build_oauth_authorize_url(
            app_id=config.feishu.app_id,
            redirect_uri=resolved_redirect_uri,
            scopes=resolved_scopes,
            state=resolved_state,
            openapi_base_url=config.feishu.openapi_base_url,
        )
    except FeishuRealtimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "authorize_url": authorize_url,
        "redirect_uri": resolved_redirect_uri,
        "scopes": list(resolved_scopes),
        "scope": " ".join(resolved_scopes),
        "state": resolved_state,
    }


@app.get("/api/feishu/oauth/callback", response_class=HTMLResponse)
async def feishu_oauth_callback(
    code: str = "",
    state: str = "",
    error: str = "",
    error_description: str = "",
) -> HTMLResponse:
    if error.strip():
        detail = error_description.strip() or error.strip()
        return _oauth_callback_html(False, "Feishu authorization failed", detail, status_code=400)
    if not code.strip():
        return _oauth_callback_html(False, "Feishu authorization failed", "Missing OAuth code.", status_code=400)

    oauth_state = _consume_oauth_state(state.strip())
    if not oauth_state:
        return _oauth_callback_html(
            False,
            "Feishu authorization failed",
            "OAuth state is missing, expired, or mismatched. Please start authorization again.",
            status_code=400,
        )

    config = config_store.load()
    try:
        token_info = await exchange_oauth_code_for_user_access_token(
            app_id=config.feishu.app_id,
            app_secret=config.feishu.app_secret,
            code=code,
            redirect_uri=str(oauth_state["redirect_uri"]),
            openapi_base_url=config.feishu.openapi_base_url,
            x_tt_env=config.feishu.x_tt_env,
            x_use_ppe=config.feishu.x_use_ppe,
        )
    except FeishuRealtimeError as exc:
        return _oauth_callback_html(False, "Feishu authorization failed", str(exc), status_code=400)

    config.feishu.user_access_token = str(token_info["access_token"])
    config_store.save(config)

    detail_parts = ["user_access_token saved."]
    if token_info.get("expires_in"):
        detail_parts.append(f"expires_in={token_info['expires_in']}")
    if token_info.get("scope"):
        detail_parts.append(f"scope={token_info['scope']}")
    return _oauth_callback_html(True, "Feishu authorization complete", " ".join(detail_parts))


@app.post("/api/sessions/start")
async def start_session(request: StartSessionRequest):
    config = _preserve_fresh_feishu_token(request.config) if request.config else config_store.load()
    _validate_start_request(request, config)
    config_store.save(config)
    stopped_sessions = await registry.stop_conflicting_meeting_sessions(request.meeting_no)
    session = MeetingAgentSession(request=request, config=config)
    registry.add(session)
    if stopped_sessions:
        session.logger.write("app", "session.conflicts_stopped", {"session_ids": stopped_sessions})
    # Only the jury_review feishu_subtitle mode relies on the long-connection
    # event subscriber. Arena pulls subtitles via polling (works behind the
    # corporate self-signed-cert proxy that breaks the lark_oapi websocket), so
    # we don't start the flaky subscriber for it.
    if session.is_feishu_subtitle_judge():
        _ensure_feishu_event_subscriber(config, session)
    session.start()
    return session.snapshot


@app.get("/api/sessions")
async def list_sessions():
    return registry.all()


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    session = registry.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="session not found")
    return session.snapshot


@app.post("/api/sessions/{session_id}/stop")
async def stop_session(session_id: str):
    session = registry.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="session not found")
    await session.stop()
    return session.snapshot


@app.get("/api/sessions/{session_id}/judge/state")
async def get_judge_state(session_id: str):
    session = registry.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="session not found")
    if not session.is_judge_mode():
        raise HTTPException(status_code=400, detail="session is not in jury_review mode")
    return await session.get_judge_state()


@app.post("/api/sessions/{session_id}/judge/segment")
async def create_judge_segment(session_id: str):
    session = registry.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="session not found")
    if not session.is_judge_mode():
        raise HTTPException(status_code=400, detail="session is not in jury_review mode")
    try:
        return await session.create_judge_segment()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/sessions/{session_id}/judge/review")
async def review_judge_segments(session_id: str, request: JudgeReviewRequest):
    session = registry.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="session not found")
    if not session.is_judge_mode():
        raise HTTPException(status_code=400, detail="session is not in jury_review mode")
    try:
        return await session.generate_judge_reply(request)
    except (RuntimeError, ValueError, TimeoutError) as exc:
        session.logger.write(
            "app",
            "judge.review_failed",
            {"error": f"{type(exc).__name__}: {exc}"},
            "tx",
        )
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/sessions/{session_id}/judge/replies/upload")
async def upload_judge_replies(session_id: str):
    session = registry.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="session not found")
    if not session.is_judge_mode():
        raise HTTPException(status_code=400, detail="session is not in jury_review mode")
    try:
        return await session.play_judge_replies()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/sessions/{session_id}/judge/audio/clear")
async def clear_judge_audio(session_id: str):
    session = registry.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="session not found")
    if not session.is_judge_mode():
        raise HTTPException(status_code=400, detail="session is not in jury_review mode")
    try:
        return await session.clear_judge_upstream_audio()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _require_arena_session(session_id: str) -> MeetingAgentSession:
    session = registry.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="session not found")
    if not session.is_arena_mode():
        raise HTTPException(status_code=400, detail="session is not in arena mode")
    return session


@app.get("/api/sessions/{session_id}/arena/state")
async def get_arena_state(session_id: str, limit: int = 50):
    session = _require_arena_session(session_id)
    return await session.get_arena_state(limit=limit)


@app.get("/api/sessions/{session_id}/arena/sections/{arena_section_id}/transcript")
async def get_arena_section_transcript(session_id: str, arena_section_id: str):
    session = _require_arena_session(session_id)
    return await session.get_section_transcript(arena_section_id)


@app.get("/api/sessions/{session_id}/arena/sections/{arena_section_id}/content")
async def get_arena_section_content(session_id: str, arena_section_id: str):
    session = _require_arena_session(session_id)
    try:
        return await session.get_section_content(arena_section_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.patch("/api/sessions/{session_id}/arena/sections/{arena_section_id}/content")
async def update_arena_section_content(
    session_id: str,
    arena_section_id: str,
    request: ArenaSectionContentRequest,
):
    session = _require_arena_session(session_id)
    try:
        return await session.update_section_content(arena_section_id, request.text)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/sessions/{session_id}/arena/sections")
async def mark_arena_section(session_id: str, request: ArenaSectionRequest):
    session = _require_arena_session(session_id)
    return await session.mark_section(request.label)


@app.post("/api/sessions/{session_id}/arena/mic/start")
async def start_arena_mic(session_id: str, request: ArenaMicRequest):
    session = _require_arena_session(session_id)
    try:
        return await session.start_mic(request.section_ids, request.system_prompt, request.trigger_text)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/sessions/{session_id}/arena/mic/stop")
async def stop_arena_mic(session_id: str):
    session = _require_arena_session(session_id)
    try:
        return await session.stop_mic()
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/sessions/{session_id}/arena/score")
async def score_arena_sections(session_id: str, request: ArenaScoreRequest):
    session = _require_arena_session(session_id)
    try:
        return await session.score_sections(
            request.section_ids,
            request.system_prompt,
            agent_task_prompt=request.agent_task_prompt,
            codex_agent=request.codex_agent,
        )
    except (RuntimeError, ValueError) as exc:
        session.logger.write("app", "arena.score_failed", {"error": f"{type(exc).__name__}: {exc}"}, "tx")
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/sessions/{session_id}/logs")
async def get_session_logs(session_id: str, limit: int = 300):
    if not _session_dir(session_id).exists():
        raise HTTPException(status_code=404, detail="session not found")
    return SessionLogger(session_id).read_tail(limit=limit)


@app.get("/api/sessions/{session_id}/logs/download")
async def download_session_logs(session_id: str):
    path = _session_dir(session_id) / "events.jsonl"
    if not path.exists():
        raise HTTPException(status_code=404, detail="logs not found")
    return FileResponse(path, media_type="application/x-ndjson", filename=f"{session_id}.events.jsonl")


def _session_dir(session_id: str) -> Path:
    return SESSIONS_DIR / session_id


def _ensure_feishu_event_subscriber(config: AppConfig, session: MeetingAgentSession) -> None:
    try:
        status = feishu_event_subscriber.ensure_started(
            config=config,
            dispatcher=registry.dispatch_feishu_meeting_activity,
        )
    except Exception as exc:
        session.logger.write(
            "feishu",
            "event_subscriber.start_failed",
            {"error": f"{type(exc).__name__}: {exc}"},
        )
        return
    session.logger.write("feishu", "event_subscriber.started", status)


def _remember_oauth_state(state: str, redirect_uri: str) -> None:
    _prune_oauth_states()
    _oauth_states[state] = {"redirect_uri": redirect_uri, "created_at": time.time()}


def _consume_oauth_state(state: str) -> dict[str, Any] | None:
    if not state:
        return None
    _prune_oauth_states()
    return _oauth_states.pop(state, None)


def _prune_oauth_states() -> None:
    cutoff = time.time() - _OAUTH_STATE_TTL_SECONDS
    expired = [state for state, value in _oauth_states.items() if float(value.get("created_at", 0)) < cutoff]
    for state in expired:
        _oauth_states.pop(state, None)


def _oauth_callback_html(success: bool, title: str, detail: str, status_code: int = 200) -> HTMLResponse:
    safe_title = html.escape(title)
    safe_detail = html.escape(detail)
    payload = json.dumps(
        {
            "type": "insighttalk:feishu-oauth",
            "ok": success,
            "message": detail,
        },
        ensure_ascii=True,
    )
    close_script = "window.setTimeout(function () { window.close(); }, 900);" if success else ""
    body = f"""<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <title>{safe_title}</title>
    <style>
      body {{
        margin: 0;
        padding: 32px;
        font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        color: #1d2730;
      }}
      p {{ color: #65717c; overflow-wrap: anywhere; }}
    </style>
  </head>
  <body>
    <h1>{safe_title}</h1>
    <p>{safe_detail}</p>
    <script>
      if (window.opener && !window.opener.closed) {{
        window.opener.postMessage({payload}, window.location.origin);
      }}
      {close_script}
    </script>
  </body>
</html>"""
    return HTMLResponse(body, status_code=status_code)


def _preserve_fresh_feishu_token(config: AppConfig) -> AppConfig:
    current = config_store.load()
    for section_name, keys in {
        "feishu": ("app_id", "app_secret", "user_access_token", "openapi_base_url"),
        "asr": ("app_key", "access_key", "api_key", "resource_id", "websocket_url", "language"),
        "doubao": ("app_id", "access_key", "app_key", "resource_id", "websocket_url", "model", "speaker"),
        "ai_judge": ("ark_api_key", "responses_base_url", "control_model", "text_model", "trigger_mode"),
    }.items():
        incoming_section = getattr(config, section_name)
        current_section = getattr(current, section_name)
        for key in keys:
            incoming_value = str(getattr(incoming_section, key) or "").strip()
            current_value = str(getattr(current_section, key) or "").strip()
            if current_value and not incoming_value:
                setattr(incoming_section, key, getattr(current_section, key))
    current_token = current.feishu.user_access_token.strip()
    incoming_token = config.feishu.user_access_token.strip()
    if current_token and incoming_token != current_token and config.updated_at < current.updated_at:
        config.feishu.user_access_token = current.feishu.user_access_token
    return config


def _validate_start_request(request: StartSessionRequest, config: AppConfig) -> None:
    from .clients.doubao import validate_speaker_model

    missing = []
    if not request.meeting_no.strip():
        missing.append("meeting_no")
    if not config.feishu.app_id.strip():
        missing.append("feishu.app_id")
    if not config.feishu.app_secret.strip():
        missing.append("feishu.app_secret")
    if not config.doubao.app_id.strip():
        missing.append("doubao.app_id")
    if not config.doubao.access_key.strip():
        missing.append("doubao.access_key")
    if not config.doubao.speaker.strip():
        missing.append("doubao.speaker")
    if request.mode.value == "ai_judge":
        if not config.ai_judge.ark_api_key.strip():
            missing.append("ai_judge.ark_api_key")
        if not config.ai_judge.control_model.strip():
            missing.append("ai_judge.control_model")
    if missing:
        raise HTTPException(status_code=400, detail="missing required fields: " + ", ".join(missing))
    speaker_error = validate_speaker_model(config.doubao.speaker, config.doubao.model)
    if speaker_error:
        raise HTTPException(status_code=400, detail=speaker_error)
