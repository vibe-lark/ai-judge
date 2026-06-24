"""Volcengine bidirectional TTS client used by controlled judge replies."""

from __future__ import annotations

import asyncio
import ssl
import uuid
from typing import Any, Mapping

from ..tls import tls_error_hint, websocket_connect_kwargs
from .doubao import (
    EVENT_FINISH_CONNECTION,
    EVENT_FINISH_SESSION,
    EVENT_START_CONNECTION,
    EVENT_START_SESSION,
    EVENT_TASK_REQUEST,
    MSG_FULL_CLIENT,
    SERIALIZATION_JSON,
    DoubaoEvent,
    decode_event,
    encode_frame,
)


TTS_WS_URL = "wss://openspeech.bytedance.com/api/v3/tts/bidirection"
TTS_RESOURCE_ID = "seed-tts-2.0"
TTS_MODEL = "seed-tts-2.0-standard"
TTS_SPEAKER = "zh_female_vv_uranus_bigtts"


class DoubaoTTSClient:
    def __init__(
        self,
        *,
        app_id: str,
        access_key: str,
        speaker: str,
        resource_id: str = TTS_RESOURCE_ID,
        url: str = TTS_WS_URL,
        app_key: str = "",
        model: str = TTS_MODEL,
        connect_id: str | None = None,
        session_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.app_id = app_id
        self.access_key = access_key
        self.speaker = speaker.strip() or TTS_SPEAKER
        self.resource_id = resource_id or TTS_RESOURCE_ID
        self.url = url or TTS_WS_URL
        self.app_key = app_key
        self.model = model
        self.connect_id = connect_id or str(uuid.uuid4())
        self.session_id = session_id or str(uuid.uuid4())
        self.extra_headers = dict(extra_headers or {})
        self._ws: Any = None
        self._send_lock = asyncio.Lock()

    async def connect(self) -> "DoubaoTTSClient":
        ws_connect = _load_websocket_connect()
        connect_kwargs = websocket_connect_kwargs(self.url)
        headers = {
            "X-Api-App-Id": self.app_id,
            "X-Api-Access-Key": self.access_key,
            "X-Api-Resource-Id": self.resource_id,
            "X-Api-Connect-Id": self.connect_id,
        }
        if self.app_key:
            headers["X-Api-App-Key"] = self.app_key
        headers.update(self.extra_headers)
        try:
            self._ws = await ws_connect(self.url, additional_headers=headers, **connect_kwargs)
        except TypeError:
            self._ws = await ws_connect(self.url, extra_headers=headers, **connect_kwargs)
        except ssl.SSLError as exc:
            raise RuntimeError(f"Doubao TTS websocket TLS failed: {exc}. {tls_error_hint()}") from exc
        return self

    async def synthesize_pcm(self, text: str, *, speech_rate: int = 0, loudness_rate: int = 0, timeout: float = 60.0) -> bytes:
        text = text.strip()
        if not text:
            raise ValueError("tts text is empty")
        speaker_error = validate_tts_speaker_resource(self.speaker, self.resource_id)
        if speaker_error:
            raise ValueError(speaker_error)

        await self._send_json_event(EVENT_START_CONNECTION, {})
        await self._wait_for({"ConnectionStarted"}, timeout=15.0)

        await self._send_json_event(EVENT_START_SESSION, self._session_payload(), session_id=self.session_id)
        await self._wait_for({"SessionStarted"}, timeout=15.0)

        await self._send_json_event(
            EVENT_TASK_REQUEST,
            self._task_payload(text, speech_rate=speech_rate, loudness_rate=loudness_rate),
            session_id=self.session_id,
        )
        await self._send_json_event(EVENT_FINISH_SESSION, {}, session_id=self.session_id)

        frames: list[bytes] = []
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            remain = max(1.0, deadline - asyncio.get_running_loop().time())
            event = await self._recv_event(timeout=remain)
            if event.audio:
                frames.append(event.audio)
            if event.name == "SessionFinished":
                break
            if event.name in {"SessionFailed", "ConnectionFailed", "Error"} or event.name.endswith("Error"):
                raise RuntimeError(f"Doubao TTS failed: {event.name} {event.payload}")
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("Doubao TTS timed out")

        return b"".join(frames)

    async def finish_connection(self) -> None:
        await self._send_json_event(EVENT_FINISH_CONNECTION, {})

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def _wait_for(self, names: set[str], *, timeout: float) -> DoubaoEvent:
        while True:
            event = await self._recv_event(timeout=timeout)
            if event.name in names:
                return event
            if event.name in {"ConnectionFailed", "SessionFailed", "Error"} or event.name.endswith("Error"):
                raise RuntimeError(f"Doubao TTS failed: {event.name} {event.payload}")

    async def _recv_event(self, *, timeout: float) -> DoubaoEvent:
        ws = self._require_ws()
        message = await asyncio.wait_for(ws.recv(), timeout=timeout)
        if isinstance(message, str):
            raise RuntimeError(f"Doubao TTS returned text error: {message}")
        return decode_event(message)

    async def _send_json_event(self, event_id: int, payload: Mapping[str, Any], *, session_id: str | None = None) -> None:
        frame = encode_frame(
            message_type=MSG_FULL_CLIENT,
            serialization=SERIALIZATION_JSON,
            event_id=event_id,
            session_id=session_id,
            payload=payload,
        )
        async with self._send_lock:
            await self._require_ws().send(frame)

    def _session_payload(self) -> dict[str, Any]:
        req_params: dict[str, Any] = {
            "speaker": self.speaker,
            "audio_params": {
                "format": "pcm",
                "sample_rate": 24000,
            },
        }
        if self.model:
            req_params["model"] = self.model
        return {"user": {"uid": "insighttalk"}, "req_params": req_params}

    def _task_payload(self, text: str, *, speech_rate: int, loudness_rate: int) -> dict[str, Any]:
        req_params: dict[str, Any] = {
            "text": text,
            "speaker": self.speaker,
            "audio_params": {
                "format": "pcm",
                "sample_rate": 24000,
                "speech_rate": speech_rate,
                "loudness_rate": loudness_rate,
            },
        }
        if self.model:
            req_params["model"] = self.model
        return {"user": {"uid": "insighttalk"}, "req_params": req_params}

    def _require_ws(self) -> Any:
        if self._ws is None:
            raise RuntimeError("DoubaoTTSClient.connect() must be called first")
        return self._ws


def _load_websocket_connect() -> Any:
    try:
        from websockets.asyncio.client import connect as ws_connect
    except ImportError:
        try:
            from websockets import connect as ws_connect
        except ImportError as exc:
            raise RuntimeError("websockets package is required for Doubao TTS") from exc
    return ws_connect


def validate_tts_speaker_resource(speaker: str, resource_id: str) -> str:
    speaker = speaker.strip()
    resource_id = resource_id.strip()
    incompatible_suffixes = ("_jupiter_bigtts", "_mars_bigtts", "_moon_bigtts")
    if resource_id == "seed-tts-2.0" and speaker.endswith(incompatible_suffixes):
        return (
            f"tts_speaker {speaker} is not compatible with seed-tts-2.0; seed-tts-2.0 "
            f"requires a TTS 2.0 voice such as {TTS_SPEAKER}."
        )
    return ""
