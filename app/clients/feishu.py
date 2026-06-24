from __future__ import annotations

import asyncio
import hashlib
import re
import ssl
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, Optional
from urllib.parse import quote, urlencode
from uuid import uuid4

import httpx
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

from ..tls import httpx_verify, tls_error_hint, websocket_connect_kwargs


FRONTIER_SERVICE = 33555721
FRONTIER_METHOD = 1
FRONTIER_PAYLOAD_ENCODING = "binary"
FRONTIER_PAYLOAD_TYPE = "application/x-protobuf"
FRONTIER_FRAME_NORMAL = 0
FEISHU_OAUTH_SCOPES = (
    "vc:meeting.bot.realtime:write",
    "vc:meeting.meetingevent:read",
)


class FeishuRealtimeError(RuntimeError):
    pass


@dataclass
class FeishuAudioChunk:
    delta: bytes
    track_id: str = ""
    source: str = ""
    pts_ms: int = 0
    duration_ms: int = 0
    sample_rate: int = 24000
    server_event: Optional[Dict[str, Any]] = None
    frontier_frame: Optional[Dict[str, Any]] = None


@dataclass
class FeishuServerMessage:
    event: Any
    event_summary: Dict[str, Any]
    frame_summary: Dict[str, Any]


class FeishuRealtimeClient:
    def __init__(
        self,
        *,
        app_id: str,
        app_secret: str,
        user_access_token: str = "",
        openapi_base_url: str = "https://open.feishu.cn",
        x_tt_env: str = "",
        x_use_ppe: bool = False,
        websocket_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.app_id = app_id
        self.app_secret = app_secret
        self.user_access_token = user_access_token.strip()
        self.openapi_base_url = openapi_base_url.rstrip("/")
        self.x_tt_env = x_tt_env.strip()
        self.x_use_ppe = x_use_ppe
        self.websocket_headers = self._env_headers()
        self.websocket_headers.update(websocket_headers or {})
        self._tenant_access_token: Optional[str] = None
        self._ws: Any = None
        self._send_lock = asyncio.Lock()
        self._last_server_message: Optional[FeishuServerMessage] = None
        self.session_id: Optional[int] = None

    async def join_bot(self, meeting_no: str) -> Dict[str, Any]:
        normalized_meeting_no = normalize_meeting_no(meeting_no)
        payload = {
            "join_type": 1,
            "join_identify": {"meeting_no": normalized_meeting_no},
        }
        return await self._openapi(
            "POST",
            "/open-apis/vc/v1/bots/join",
            json=payload,
            access_token_type="tenant",
        )

    async def leave_bot(self, meeting_id: str) -> Dict[str, Any]:
        meeting_id = meeting_id.strip()
        if not meeting_id:
            return {}
        return await self._openapi(
            "POST",
            "/open-apis/vc/v1/bots/leave",
            json={"meeting_id": meeting_id},
            access_token_type="tenant",
        )

    async def get_realtime_endpoint(self, meeting_id: str) -> Dict[str, Any]:
        return await self._openapi(
            "GET",
            "/open-apis/vc/v1/realtime/endpoint",
            params={"meeting_id": meeting_id},
            access_token_type="tenant",
        )

    async def get_bot_events(
        self,
        meeting_id: str,
        *,
        page_token: str = "",
        page_size: int = 100,
        start_time: str = "",
        end_time: str = "",
    ) -> Dict[str, Any]:
        meeting_id = meeting_id.strip()
        if not meeting_id:
            raise FeishuRealtimeError("meeting_id is required for bot events")
        page_size = min(max(int(page_size), 20), 100)
        params = {
            "meeting_id": meeting_id,
            "page_size": str(page_size),
        }
        if page_token.strip():
            params["page_token"] = page_token.strip()
        if start_time.strip():
            params["start_time"] = start_time.strip()
        if end_time.strip():
            params["end_time"] = end_time.strip()
        return await self._openapi(
            "GET",
            "/open-apis/vc/v1/bots/events",
            params=params,
            access_token_type="tenant",
        )

    async def connect(self, websocket_url: str) -> "FeishuRealtimeClient":
        ws_connect = _load_websocket_connect()
        connect_kwargs = websocket_connect_kwargs(websocket_url)
        try:
            self._ws = await ws_connect(
                websocket_url,
                additional_headers=self.websocket_headers,
                **connect_kwargs,
            )
        except TypeError:
            self._ws = await ws_connect(
                websocket_url,
                extra_headers=self.websocket_headers,
                **connect_kwargs,
            )
        except ssl.SSLError as exc:
            raise FeishuRealtimeError(f"Feishu realtime websocket TLS failed: {exc}. {tls_error_hint()}") from exc
        return self

    async def create_session(self, timeout: float = 15.0) -> int:
        event_id = _event_id()
        client_event = _client_event("session.create", event_id=event_id, session_id=0)
        session_create = _PROTO.SessionCreate()
        session = session_create.session
        _fill_audio_format(session.media.audio_upstream_format)
        _fill_audio_format(session.media.audio_downstream_format)
        client_event.session_create.CopyFrom(session_create)
        await self._send_client_event(client_event, event_id)

        while True:
            server_message = await asyncio.wait_for(self._recv_server_event(), timeout=timeout)
            server_event = server_message.event
            if server_event.type == "session.created":
                self.session_id = int(server_event.session_id)
                return self.session_id
            if server_event.type == "error":
                raise _server_error(server_event)

    async def iter_downstream_audio(self) -> AsyncIterator[FeishuAudioChunk]:
        while True:
            server_message = await self._recv_server_event()
            server_event = server_message.event
            if server_event.type == "audio.downstream.delta":
                payload = server_event.audio_downstream_delta
                yield FeishuAudioChunk(
                    delta=bytes(payload.delta),
                    track_id=payload.track_id,
                    source=payload.source,
                    pts_ms=int(payload.pts_ms),
                    duration_ms=int(payload.duration_ms),
                    sample_rate=int(payload.format.sample_rate or 24000),
                    server_event=server_message.event_summary,
                    frontier_frame=server_message.frame_summary,
                )
            elif server_event.type == "session.closed":
                break
            elif server_event.type == "error":
                raise _server_error(server_event)

    async def append_upstream_audio(self, pcm_s16le_24k: bytes) -> None:
        if len(pcm_s16le_24k) % 2 != 0:
            raise ValueError("PCM s16le payload must contain an even number of bytes")
        event = _client_event("audio.upstream.append", session_id=self._require_session_id())
        append = _PROTO.AudioUpstreamAppend()
        append.delta = pcm_s16le_24k
        event.audio_upstream_append.CopyFrom(append)
        await self._send_client_event(event, event.event_id)

    async def clear_upstream_audio(self) -> None:
        event = _client_event("audio.upstream.clear", session_id=self._require_session_id())
        event.audio_upstream_clear.CopyFrom(_PROTO.AudioUpstreamClear())
        await self._send_client_event(event, event.event_id)

    async def close_session(self) -> None:
        if self.session_id is None or self._ws is None:
            return
        event = _client_event("session.close", session_id=self.session_id)
        close = _PROTO.SessionClose()
        close.reason = 1
        event.session_close.CopyFrom(close)
        await self._send_client_event(event, event.event_id)
        self.session_id = None

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
        self.session_id = None

    def last_server_message_summary(self) -> Dict[str, Any]:
        if self._last_server_message is None:
            return {}
        return {
            "server_event": self._last_server_message.event_summary,
            "frontier_frame": self._last_server_message.frame_summary,
        }

    async def _openapi(
        self,
        method: str,
        path: str,
        *,
        access_token_type: str = "tenant",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        token = await self._get_api_access_token(access_token_type)
        headers = kwargs.pop("headers", {})
        headers["Authorization"] = "Bearer " + token
        headers.setdefault("Content-Type", "application/json")
        headers.update(self._env_headers())

        try:
            async with httpx.AsyncClient(
                base_url=self.openapi_base_url,
                timeout=20.0,
                verify=httpx_verify(),
            ) as client:
                response = await client.request(method, path, headers=headers, **kwargs)
        except httpx.ConnectError as exc:
            raise FeishuRealtimeError(f"Feishu OpenAPI connect failed: {exc}. {tls_error_hint()}") from exc
        if response.status_code >= 400:
            raise FeishuRealtimeError(_format_http_error(method, path, response))
        payload = response.json()
        if payload.get("code", 0) != 0:
            raise FeishuRealtimeError(
                "Feishu OpenAPI error code={code} msg={msg}".format(
                    code=payload.get("code"),
                    msg=payload.get("msg") or payload.get("message"),
                )
            )
        return payload.get("data") or {}

    async def _get_tenant_access_token(self) -> str:
        if self._tenant_access_token:
            return self._tenant_access_token
        if not self.app_id or not self.app_secret:
            raise FeishuRealtimeError("Feishu app_id/app_secret are required")

        try:
            async with httpx.AsyncClient(
                base_url=self.openapi_base_url,
                timeout=20.0,
                verify=httpx_verify(),
            ) as client:
                response = await client.post(
                    "/open-apis/auth/v3/tenant_access_token/internal",
                    json={"app_id": self.app_id, "app_secret": self.app_secret},
                    headers=self._env_headers(),
                )
        except httpx.ConnectError as exc:
            raise FeishuRealtimeError(f"Feishu token request connect failed: {exc}. {tls_error_hint()}") from exc
        if response.status_code >= 400:
            raise FeishuRealtimeError(
                _format_http_error("POST", "/open-apis/auth/v3/tenant_access_token/internal", response)
            )
        payload = response.json()
        if payload.get("code", 0) != 0:
            raise FeishuRealtimeError(
                "tenant_access_token failed code={code} msg={msg}".format(
                    code=payload.get("code"),
                    msg=payload.get("msg") or payload.get("message"),
                )
            )
        token = payload.get("tenant_access_token")
        if not token:
            raise FeishuRealtimeError("tenant_access_token missing in Feishu response")
        self._tenant_access_token = token
        return token

    async def _get_api_access_token(self, access_token_type: str = "tenant") -> str:
        token_type = access_token_type.strip().lower()
        if token_type in {"tenant", "tat", "app", "application"}:
            return await self._get_tenant_access_token()
        if token_type in {"user", "uat"}:
            if not self.user_access_token:
                raise FeishuRealtimeError("Feishu user_access_token is required for user-token OpenAPI calls")
            return self.user_access_token
        if token_type == "auto":
            if self.user_access_token:
                return self.user_access_token
            return await self._get_tenant_access_token()
        raise FeishuRealtimeError(f"Unsupported Feishu access_token_type: {access_token_type}")

    def _env_headers(self) -> Dict[str, str]:
        return _env_headers(self.x_tt_env, self.x_use_ppe)

    async def _send_client_event(self, event: Any, event_id: str) -> None:
        frame = _PROTO.Frame()
        frame.SeqID = 0
        frame.LogID = 0
        frame.service = FRONTIER_SERVICE
        frame.method = FRONTIER_METHOD
        frame.payload_encoding = FRONTIER_PAYLOAD_ENCODING
        frame.payload_type = FRONTIER_PAYLOAD_TYPE
        frame.payload = event.SerializeToString()
        frame.msg_id = event_id
        frame.frame_type = FRONTIER_FRAME_NORMAL
        async with self._send_lock:
            try:
                await self._require_ws().send(frame.SerializeToString())
            except Exception as exc:
                if _is_websocket_closed_error(exc):
                    self._ws = None
                    self.session_id = None
                    raise FeishuRealtimeError(f"Feishu realtime websocket closed while sending: {exc}") from exc
                raise

    async def _recv_server_event(self) -> FeishuServerMessage:
        ws = self._require_ws()
        while True:
            try:
                message = await ws.recv()
            except Exception as exc:
                if _is_websocket_closed_error(exc):
                    self._ws = None
                    self.session_id = None
                    raise FeishuRealtimeError(f"Feishu realtime websocket closed while receiving: {exc}") from exc
                raise
            if isinstance(message, str):
                message = message.encode("utf-8")
            frame = _PROTO.Frame()
            frame.ParseFromString(message)
            if getattr(frame, "frame_type", FRONTIER_FRAME_NORMAL) != FRONTIER_FRAME_NORMAL:
                continue
            if not frame.payload:
                continue
            server_event = _PROTO.ServerEvent()
            server_event.ParseFromString(frame.payload)
            server_message = FeishuServerMessage(
                event=server_event,
                event_summary=_server_event_summary(server_event),
                frame_summary=_frontier_frame_summary(frame, raw_bytes=message),
            )
            self._last_server_message = server_message
            return server_message

    def _require_ws(self) -> Any:
        if self._ws is None:
            raise FeishuRealtimeError("FeishuRealtimeClient.connect() must be called first")
        return self._ws

    def _require_session_id(self) -> int:
        if self.session_id is None:
            raise FeishuRealtimeError("Feishu realtime session is not created")
        return self.session_id


def _client_event(event_type: str, event_id: Optional[str] = None, session_id: int = 0) -> Any:
    event = _PROTO.ClientEvent()
    event.type = event_type
    event.event_id = event_id or _event_id()
    event.session_id = int(session_id)
    event.created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    return event


def _is_websocket_closed_error(exc: Exception) -> bool:
    return exc.__class__.__name__.startswith("ConnectionClosed")


def normalize_meeting_no(meeting_no: str) -> str:
    """Normalize Feishu's human-readable meeting number display format."""

    return re.sub(r"[\s-]+", "", meeting_no).strip()


def normalize_oauth_scopes(scopes: Any = None) -> tuple[str, ...]:
    if scopes is None:
        return FEISHU_OAUTH_SCOPES
    if isinstance(scopes, str):
        candidates = re.split(r"[\s,]+", scopes.strip())
    else:
        candidates = [str(scope).strip() for scope in scopes]

    normalized = []
    seen = set()
    for scope in candidates:
        if scope and scope not in seen:
            normalized.append(scope)
            seen.add(scope)
    return tuple(normalized)


def build_oauth_authorize_url(
    *,
    app_id: str,
    redirect_uri: str,
    scopes: Any = None,
    state: str = "",
    openapi_base_url: str = "https://open.feishu.cn",
) -> str:
    app_id = app_id.strip()
    redirect_uri = redirect_uri.strip()
    if not app_id:
        raise FeishuRealtimeError("Feishu app_id is required")
    if not redirect_uri:
        raise FeishuRealtimeError("Feishu OAuth redirect_uri is required")

    query = {
        "client_id": app_id,
        "response_type": "code",
        "redirect_uri": redirect_uri,
    }
    scope_text = " ".join(normalize_oauth_scopes(scopes))
    if scope_text:
        query["scope"] = scope_text
    if state.strip():
        query["state"] = state.strip()
    return _auth_base_url(openapi_base_url) + "/open-apis/authen/v1/authorize?" + urlencode(query, quote_via=quote)


async def exchange_oauth_code_for_user_access_token(
    *,
    app_id: str,
    app_secret: str,
    code: str,
    redirect_uri: str = "",
    openapi_base_url: str = "https://open.feishu.cn",
    x_tt_env: str = "",
    x_use_ppe: bool = False,
) -> Dict[str, Any]:
    app_id = app_id.strip()
    app_secret = app_secret.strip()
    code = code.strip()
    if not app_id or not app_secret:
        raise FeishuRealtimeError("Feishu app_id/app_secret are required")
    if not code:
        raise FeishuRealtimeError("Feishu OAuth code is required")

    payload = {
        "grant_type": "authorization_code",
        "client_id": app_id,
        "client_secret": app_secret,
        "code": code,
    }
    if redirect_uri.strip():
        payload["redirect_uri"] = redirect_uri.strip()

    headers = {"Content-Type": "application/json; charset=utf-8"}
    headers.update(_env_headers(x_tt_env, x_use_ppe))

    try:
        async with httpx.AsyncClient(
            base_url=openapi_base_url.rstrip("/"),
            timeout=20.0,
            verify=httpx_verify(),
        ) as client:
            response = await client.post("/open-apis/authen/v2/oauth/token", json=payload, headers=headers)
    except httpx.ConnectError as exc:
        raise FeishuRealtimeError(f"Feishu OAuth token request connect failed: {exc}. {tls_error_hint()}") from exc
    if response.status_code >= 400:
        raise FeishuRealtimeError(_format_http_error("POST", "/open-apis/authen/v2/oauth/token", response))

    body = response.json()
    if body.get("code", 0) != 0:
        raise FeishuRealtimeError(
            "Feishu OAuth token exchange failed code={code} error={error} description={description}".format(
                code=body.get("code"),
                error=body.get("error") or body.get("msg") or body.get("message"),
                description=body.get("error_description") or "",
            )
        )

    data = body.get("data") if isinstance(body.get("data"), dict) else body
    access_token = data.get("access_token")
    if not access_token:
        raise FeishuRealtimeError("user_access_token missing in Feishu OAuth response")
    return data


def _auth_base_url(openapi_base_url: str) -> str:
    if "open.larksuite.com" in openapi_base_url:
        return "https://accounts.larksuite.com"
    return "https://accounts.feishu.cn"


def _env_headers(x_tt_env: str = "", x_use_ppe: bool = False) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    if x_tt_env.strip():
        headers["X-TT-ENV"] = x_tt_env.strip()
    if x_use_ppe:
        headers["X-USE-PPE"] = "1"
    return headers


def _format_http_error(method: str, path: str, response: httpx.Response) -> str:
    body = response.text.strip()
    if len(body) > 2000:
        body = body[:2000] + "...<truncated>"
    log_id = response.headers.get("x-tt-logid") or response.headers.get("x-request-id")
    suffix = f" log_id={log_id}" if log_id else ""
    return (
        "Feishu OpenAPI HTTP error {status} {reason} for {method} {path}{suffix}: {body}".format(
            status=response.status_code,
            reason=response.reason_phrase,
            method=method,
            path=path,
            suffix=suffix,
            body=body or "<empty body>",
        )
    )


def _fill_audio_format(audio_format: Any) -> None:
    audio_format.type = "audio/pcm"
    audio_format.encoding = "s16le"
    audio_format.sample_rate = 24000


def _event_id() -> str:
    return "evt-" + uuid4().hex


def _frontier_frame_summary(frame: Any, *, raw_bytes: bytes) -> Dict[str, Any]:
    payload = bytes(frame.payload)
    return {
        "wire_bytes": len(raw_bytes),
        "wire_sha256": _sha256_hex(raw_bytes),
        "seq_id": int(frame.SeqID),
        "log_id": int(frame.LogID),
        "log_id_new": str(frame.LogIDNew or ""),
        "service": int(frame.service),
        "method": int(frame.method),
        "payload_encoding": str(frame.payload_encoding or ""),
        "payload_type": str(frame.payload_type or ""),
        "payload_bytes": len(payload),
        "payload_sha256": _sha256_hex(payload),
        "msg_id": str(frame.msg_id or ""),
        "frame_type": int(frame.frame_type),
        "server_timing": str(frame.server_timing or ""),
        "headers": _headers_summary(frame.headers),
    }


def _server_event_summary(server_event: Any) -> Dict[str, Any]:
    payload_case = server_event.WhichOneof("payload")
    result: Dict[str, Any] = {
        "type": str(server_event.type or ""),
        "event_id": str(server_event.event_id or ""),
        "session_id": int(server_event.session_id),
        "created_at": str(server_event.created_at or ""),
        "payload_case": payload_case or "",
    }

    if payload_case == "session_created":
        session_created = server_event.session_created
        result["session_created"] = {
            "client_event_id": str(session_created.client_event_id or ""),
            "media": _media_summary(session_created.session.media),
        }
    elif payload_case == "audio_downstream_delta":
        audio = server_event.audio_downstream_delta
        delta = bytes(audio.delta)
        result["audio_downstream_delta"] = {
            "track_id": str(audio.track_id or ""),
            "source": str(audio.source or ""),
            "format": _audio_format_summary(audio.format),
            "pts_ms": int(audio.pts_ms),
            "duration_ms": int(audio.duration_ms),
            "delta_bytes": len(delta),
            "delta_sha256": _sha256_hex(delta),
        }
    elif payload_case == "session_closed":
        closed = server_event.session_closed
        result["session_closed"] = {
            "session_id": int(closed.session_id),
            "reason": int(closed.reason),
        }
    elif payload_case == "error":
        error = server_event.error
        raw_details = error.details
        if hasattr(raw_details, "items"):
            details = dict(raw_details.items())
        else:
            details = {item.key: item.value for item in raw_details}
        result["error"] = {
            "client_event_id": str(error.client_event_id or ""),
            "code": int(error.code),
            "message": str(error.message or ""),
            "retryable": bool(error.retryable),
            "details": details,
        }
    return result


def _media_summary(media: Any) -> Dict[str, Any]:
    return {
        "audio_upstream_format": _audio_format_summary(media.audio_upstream_format),
        "audio_downstream_format": _audio_format_summary(media.audio_downstream_format),
    }


def _audio_format_summary(audio_format: Any) -> Dict[str, Any]:
    return {
        "type": str(audio_format.type or ""),
        "encoding": str(audio_format.encoding or ""),
        "sample_rate": int(audio_format.sample_rate or 0),
    }


def _headers_summary(headers: Any) -> list[Dict[str, str]]:
    return [{"key": str(header.key), "value": str(header.value)} for header in headers]


def _sha256_hex(data: bytes) -> str:
    if not data:
        return ""
    return hashlib.sha256(data).hexdigest()


def _server_error(server_event: Any) -> FeishuRealtimeError:
    error = server_event.error
    raw_details = error.details
    if hasattr(raw_details, "items"):
        details = dict(raw_details.items())
    else:
        details = {item.key: item.value for item in raw_details}
    return FeishuRealtimeError(
        "Feishu realtime error code={code} message={message} retryable={retryable} details={details}".format(
            code=error.code,
            message=error.message,
            retryable=error.retryable,
            details=details,
        )
    )


def _load_websocket_connect() -> Any:
    try:
        from websockets.asyncio.client import connect as ws_connect
    except ImportError:
        try:
            from websockets import connect as ws_connect
        except ImportError as exc:
            raise RuntimeError("websockets package is required for Feishu realtime") from exc
    return ws_connect


class _ProtoTypes:
    def __init__(self) -> None:
        pool = descriptor_pool.DescriptorPool()
        pool.Add(_frontier_file())
        pool.Add(_realtime_file())

        self.Frame = _message_class(pool, "frontier.Frame")
        self.ClientEvent = _message_class(pool, "meeting_realtime.v1.ClientEvent")
        self.ServerEvent = _message_class(pool, "meeting_realtime.v1.ServerEvent")
        self.SessionCreate = _message_class(pool, "meeting_realtime.v1.SessionCreate")
        self.AudioUpstreamAppend = _message_class(pool, "meeting_realtime.v1.AudioUpstreamAppend")
        self.AudioUpstreamClear = _message_class(pool, "meeting_realtime.v1.AudioUpstreamClear")
        self.SessionClose = _message_class(pool, "meeting_realtime.v1.SessionClose")


def _message_class(pool: descriptor_pool.DescriptorPool, name: str) -> Any:
    descriptor = pool.FindMessageTypeByName(name)
    getter = getattr(message_factory, "GetMessageClass", None)
    if getter is not None:
        return getter(descriptor)
    return message_factory.MessageFactory(pool).GetPrototype(descriptor)


def _frontier_file() -> descriptor_pb2.FileDescriptorProto:
    file_proto = descriptor_pb2.FileDescriptorProto()
    file_proto.name = "frontier.proto"
    file_proto.package = "frontier"
    file_proto.syntax = "proto2"

    header = file_proto.message_type.add()
    header.name = "Header"
    _field(header, "key", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING, required=True)
    _field(header, "value", 2, descriptor_pb2.FieldDescriptorProto.TYPE_STRING, required=True)

    frame = file_proto.message_type.add()
    frame.name = "Frame"
    _field(frame, "SeqID", 1, descriptor_pb2.FieldDescriptorProto.TYPE_UINT64, required=True)
    _field(frame, "LogID", 2, descriptor_pb2.FieldDescriptorProto.TYPE_UINT64, required=True)
    _field(frame, "service", 3, descriptor_pb2.FieldDescriptorProto.TYPE_INT32, required=True)
    _field(frame, "method", 4, descriptor_pb2.FieldDescriptorProto.TYPE_INT32, required=True)
    _field(
        frame,
        "headers",
        5,
        descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE,
        repeated=True,
        type_name=".frontier.Header",
    )
    _field(frame, "payload_encoding", 6, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(frame, "payload_type", 7, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(frame, "payload", 8, descriptor_pb2.FieldDescriptorProto.TYPE_BYTES)
    _field(frame, "LogIDNew", 9, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(frame, "server_timing", 10, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(frame, "msg_id", 11, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(frame, "frame_type", 12, descriptor_pb2.FieldDescriptorProto.TYPE_INT32)
    return file_proto


def _realtime_file() -> descriptor_pb2.FileDescriptorProto:
    file_proto = descriptor_pb2.FileDescriptorProto()
    file_proto.name = "feishu_realtime.proto"
    file_proto.package = "meeting_realtime.v1"
    file_proto.syntax = "proto3"

    _enum(file_proto, "ClientCloseReason", [("CLIENT_CLOSE_REASON_UNSPECIFIED", 0), ("USER_LEFT", 1), ("CLIENT_ERROR", 2)])
    _enum(file_proto, "ServerCloseReason", [("SERVER_CLOSE_REASON_UNSPECIFIED", 0), ("SERVER_SHUTDOWN", 1), ("IDLE_TIMEOUT", 2), ("INTERNAL_ERROR", 3)])
    _enum(
        file_proto,
        "ErrorCode",
        [
            ("ERROR_CODE_UNSPECIFIED", 0),
            ("ERROR_CODE_INVALID_REQUEST", 1001),
            ("ERROR_CODE_INVALID_PAYLOAD", 1002),
            ("ERROR_CODE_MEDIA_FORMAT_UNSUPPORTED", 2001),
            ("ERROR_CODE_MEDIA_SUBSCRIPTION_CONFLICT", 2002),
            ("ERROR_CODE_AUTH_FAILED", 4001),
            ("ERROR_CODE_PERMISSION_DENIED", 4002),
            ("ERROR_CODE_SESSION_EXPIRED", 4003),
            ("ERROR_CODE_UNSUPPORTED_PROTOCOL", 4004),
            ("ERROR_CODE_RATE_LIMITED", 4005),
            ("ERROR_CODE_RESUME_FAILED", 4006),
            ("ERROR_CODE_PAYLOAD_TOO_LARGE", 4007),
            ("ERROR_CODE_CONNECTION_REPLACED", 4500),
        ],
    )

    audio_format = _message(file_proto, "AudioFormat")
    _field(audio_format, "type", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(audio_format, "encoding", 2, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(audio_format, "sample_rate", 3, descriptor_pb2.FieldDescriptorProto.TYPE_UINT32)

    media = _message(file_proto, "Media")
    _field(media, "audio_upstream_format", 1, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.AudioFormat")
    _field(media, "audio_downstream_format", 2, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.AudioFormat")

    session = _message(file_proto, "Session")
    _field(session, "media", 1, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.Media")

    session_create = _message(file_proto, "SessionCreate")
    _field(session_create, "session", 1, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.Session")

    session_created = _message(file_proto, "SessionCreated")
    _field(session_created, "client_event_id", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(session_created, "session", 2, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.Session")

    session_close = _message(file_proto, "SessionClose")
    _field(session_close, "reason", 1, descriptor_pb2.FieldDescriptorProto.TYPE_ENUM, type_name=".meeting_realtime.v1.ClientCloseReason")

    session_closed = _message(file_proto, "SessionClosed")
    _field(session_closed, "session_id", 1, descriptor_pb2.FieldDescriptorProto.TYPE_INT64)
    _field(session_closed, "reason", 2, descriptor_pb2.FieldDescriptorProto.TYPE_ENUM, type_name=".meeting_realtime.v1.ServerCloseReason")

    append = _message(file_proto, "AudioUpstreamAppend")
    _field(append, "delta", 1, descriptor_pb2.FieldDescriptorProto.TYPE_BYTES)

    _message(file_proto, "AudioUpstreamClear")

    downstream = _message(file_proto, "AudioDownstreamDelta")
    _field(downstream, "track_id", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(downstream, "source", 2, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(downstream, "format", 3, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.AudioFormat")
    _field(downstream, "pts_ms", 4, descriptor_pb2.FieldDescriptorProto.TYPE_UINT64)
    _field(downstream, "duration_ms", 5, descriptor_pb2.FieldDescriptorProto.TYPE_UINT32)
    _field(downstream, "delta", 6, descriptor_pb2.FieldDescriptorProto.TYPE_BYTES)

    error = _message(file_proto, "Error")
    _field(error, "client_event_id", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(error, "code", 2, descriptor_pb2.FieldDescriptorProto.TYPE_ENUM, type_name=".meeting_realtime.v1.ErrorCode")
    _field(error, "message", 3, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(error, "retryable", 4, descriptor_pb2.FieldDescriptorProto.TYPE_BOOL)
    details = _nested_message(error, "DetailsEntry")
    details.options.map_entry = True
    _field(details, "key", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(details, "value", 2, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(error, "details", 5, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, repeated=True, type_name=".meeting_realtime.v1.Error.DetailsEntry")

    client_event = _message(file_proto, "ClientEvent")
    client_event.oneof_decl.add().name = "payload"
    _field(client_event, "type", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(client_event, "event_id", 2, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(client_event, "session_id", 3, descriptor_pb2.FieldDescriptorProto.TYPE_INT64)
    _field(client_event, "created_at", 4, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(client_event, "session_create", 10, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.SessionCreate", oneof_index=0)
    _field(client_event, "audio_upstream_append", 11, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.AudioUpstreamAppend", oneof_index=0)
    _field(client_event, "audio_upstream_clear", 12, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.AudioUpstreamClear", oneof_index=0)
    _field(client_event, "session_close", 13, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.SessionClose", oneof_index=0)

    server_event = _message(file_proto, "ServerEvent")
    server_event.oneof_decl.add().name = "payload"
    _field(server_event, "type", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(server_event, "event_id", 2, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(server_event, "session_id", 3, descriptor_pb2.FieldDescriptorProto.TYPE_INT64)
    _field(server_event, "created_at", 4, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    _field(server_event, "session_created", 10, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.SessionCreated", oneof_index=0)
    _field(server_event, "audio_downstream_delta", 20, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.AudioDownstreamDelta", oneof_index=0)
    _field(server_event, "session_closed", 30, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.SessionClosed", oneof_index=0)
    _field(server_event, "error", 90, descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE, type_name=".meeting_realtime.v1.Error", oneof_index=0)

    return file_proto


def _message(file_proto: descriptor_pb2.FileDescriptorProto, name: str) -> descriptor_pb2.DescriptorProto:
    message = file_proto.message_type.add()
    message.name = name
    return message


def _nested_message(parent: descriptor_pb2.DescriptorProto, name: str) -> descriptor_pb2.DescriptorProto:
    message = parent.nested_type.add()
    message.name = name
    return message


def _enum(file_proto: descriptor_pb2.FileDescriptorProto, name: str, values: Any) -> None:
    enum = file_proto.enum_type.add()
    enum.name = name
    for value_name, value_number in values:
        value = enum.value.add()
        value.name = value_name
        value.number = value_number


def _field(
    message: descriptor_pb2.DescriptorProto,
    name: str,
    number: int,
    field_type: int,
    *,
    required: bool = False,
    repeated: bool = False,
    type_name: Optional[str] = None,
    oneof_index: Optional[int] = None,
) -> None:
    field = message.field.add()
    field.name = name
    field.number = number
    field.type = field_type
    if required:
        field.label = descriptor_pb2.FieldDescriptorProto.LABEL_REQUIRED
    elif repeated:
        field.label = descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
    else:
        field.label = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
    if type_name:
        field.type_name = type_name
    if oneof_index is not None:
        field.oneof_index = oneof_index


_PROTO = _ProtoTypes()
