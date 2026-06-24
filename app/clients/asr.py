from __future__ import annotations

import asyncio
import gzip
import json
import ssl
import struct
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Mapping

from ..tls import tls_error_hint, websocket_connect_kwargs


ASR_WS_URL = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"
ASR_RESOURCE_ID = "volc.seedasr.sauc.duration"

PROTOCOL_VERSION = 0x01
HEADER_SIZE_WORDS = 0x01
MSG_FULL_CLIENT = 0x01
MSG_AUDIO_ONLY = 0x02
MSG_FULL_SERVER = 0x09
MSG_ERROR = 0x0F
FLAG_NONE = 0x00
FLAG_SEQUENCE_POSITIVE = 0x01
FLAG_SEQUENCE_LAST_NO_SEQUENCE = 0x02
FLAG_SEQUENCE_NEGATIVE = 0x03
SERIALIZATION_RAW = 0x00
SERIALIZATION_JSON = 0x01
COMPRESSION_NONE = 0x00
COMPRESSION_GZIP = 0x01


class AsrProtocolError(RuntimeError):
    pass


@dataclass
class AsrUtterance:
    text: str
    start_time: int = 0
    end_time: int = 0
    definite: bool = False
    speaker: str = ""
    payload: dict[str, Any] | None = None


@dataclass
class AsrResult:
    payload: dict[str, Any]
    text: str
    utterances: list[AsrUtterance]
    sequence: int | None = None


class DoubaoAsrClient:
    def __init__(
        self,
        *,
        app_key: str = "",
        access_key: str = "",
        api_key: str = "",
        resource_id: str = ASR_RESOURCE_ID,
        url: str = ASR_WS_URL,
        request_id: str | None = None,
        connect_id: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.app_key = app_key.strip()
        self.access_key = access_key.strip()
        self.api_key = api_key.strip()
        self.resource_id = resource_id.strip() or ASR_RESOURCE_ID
        self.url = url.strip() or ASR_WS_URL
        self.request_id = request_id or str(uuid.uuid4())
        self.connect_id = connect_id or str(uuid.uuid4())
        self.extra_headers = dict(extra_headers or {})
        self._ws: Any = None
        self._send_lock = asyncio.Lock()

    async def connect(self) -> "DoubaoAsrClient":
        ws_connect = _load_websocket_connect()
        connect_kwargs = websocket_connect_kwargs(self.url)
        headers = {
            "X-Api-Resource-Id": self.resource_id,
            "X-Api-Request-Id": self.request_id,
            "X-Api-Sequence": "-1",
            "X-Api-Connect-Id": self.connect_id,
        }
        if self.api_key:
            headers["X-Api-Key"] = self.api_key
        else:
            headers["X-Api-App-Key"] = self.app_key
            headers["X-Api-Access-Key"] = self.access_key
        headers.update(self.extra_headers)
        try:
            self._ws = await ws_connect(self.url, additional_headers=headers, **connect_kwargs)
        except TypeError:
            self._ws = await ws_connect(self.url, extra_headers=headers, **connect_kwargs)
        except ssl.SSLError as exc:
            raise RuntimeError(f"Doubao ASR websocket TLS failed: {exc}. {tls_error_hint()}") from exc
        return self

    async def start(self, payload: Mapping[str, Any]) -> None:
        await self._send_frame(
            _encode_frame(
                message_type=MSG_FULL_CLIENT,
                flags=FLAG_NONE,
                serialization=SERIALIZATION_JSON,
                compression=COMPRESSION_GZIP,
                payload=payload,
            )
        )

    async def send_audio(self, pcm_s16le_16k: bytes, *, last: bool = False) -> None:
        if len(pcm_s16le_16k) % 2 != 0:
            raise ValueError("PCM int16 audio must contain an even number of bytes")
        flags = FLAG_SEQUENCE_LAST_NO_SEQUENCE if last else FLAG_NONE
        await self._send_frame(
            _encode_frame(
                message_type=MSG_AUDIO_ONLY,
                flags=flags,
                serialization=SERIALIZATION_RAW,
                compression=COMPRESSION_GZIP,
                payload=pcm_s16le_16k,
            )
        )

    async def finish(self) -> None:
        await self.send_audio(b"", last=True)

    async def iter_results(self) -> AsyncIterator[AsrResult]:
        ws = self._require_ws()
        while True:
            try:
                message = await ws.recv()
            except Exception as exc:
                if exc.__class__.__name__.startswith("ConnectionClosed"):
                    break
                raise
            if isinstance(message, str):
                raise AsrProtocolError(f"Doubao ASR returned text error: {message}")
            frame = _decode_frame(message)
            if frame["message_type"] == MSG_ERROR:
                raise AsrProtocolError(f"Doubao ASR error: {frame.get('payload')}")
            if frame["message_type"] != MSG_FULL_SERVER:
                continue
            payload = frame.get("payload")
            if not isinstance(payload, dict):
                continue
            yield _payload_to_result(payload, sequence=frame.get("sequence"))

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def _send_frame(self, frame: bytes) -> None:
        async with self._send_lock:
            await self._require_ws().send(frame)

    def _require_ws(self) -> Any:
        if self._ws is None:
            raise RuntimeError("DoubaoAsrClient.connect() must be called first")
        return self._ws


def build_asr2_request_payload(
    *,
    model_name: str = "bigmodel",
    language: str = "zh-CN",
    enable_nonstream: bool = True,
    enable_speaker_info: bool = True,
    ssd_version: str = "200",
    show_utterances: bool = True,
    show_volume: bool = True,
    show_speech_rate: bool = True,
    enable_punc: bool = True,
    enable_itn: bool = True,
    enable_ddc: bool = True,
    end_window_size: int = 800,
    result_type: str = "single",
) -> dict[str, Any]:
    audio: dict[str, Any] = {
        "format": "pcm",
        "codec": "raw",
        "rate": 16000,
        "bits": 16,
        "channel": 1,
    }
    if language.strip():
        audio["language"] = language.strip()
    return {
        "user": {"uid": "insighttalk"},
        "audio": audio,
        "request": {
            "model_name": model_name or "bigmodel",
            "enable_nonstream": enable_nonstream,
            "enable_speaker_info": enable_speaker_info,
            "ssd_version": ssd_version,
            "show_utterances": show_utterances,
            "show_volume": show_volume,
            "show_speech_rate": show_speech_rate,
            "enable_punc": enable_punc,
            "enable_itn": enable_itn,
            "enable_ddc": enable_ddc,
            "end_window_size": end_window_size,
            "result_type": result_type,
        },
    }


def _encode_frame(
    *,
    message_type: int,
    flags: int,
    serialization: int,
    compression: int,
    payload: bytes | str | Mapping[str, Any] | list[Any] | None = None,
    sequence: int | None = None,
) -> bytes:
    payload_bytes = _payload_bytes(payload, serialization)
    if compression == COMPRESSION_GZIP:
        payload_bytes = gzip.compress(payload_bytes)
    elif compression != COMPRESSION_NONE:
        raise AsrProtocolError(f"unsupported ASR compression: {compression}")

    frame = bytearray(
        [
            (PROTOCOL_VERSION << 4) | HEADER_SIZE_WORDS,
            (message_type << 4) | flags,
            (serialization << 4) | compression,
            0x00,
        ]
    )
    if flags in {FLAG_SEQUENCE_POSITIVE, FLAG_SEQUENCE_NEGATIVE}:
        frame.extend(struct.pack(">i", int(sequence or 0)))
    elif flags == FLAG_SEQUENCE_LAST_NO_SEQUENCE:
        pass
    elif flags != FLAG_NONE:
        raise AsrProtocolError(f"unsupported ASR flags: {flags}")
    frame.extend(struct.pack(">I", len(payload_bytes)))
    frame.extend(payload_bytes)
    return bytes(frame)


def _decode_frame(data: bytes | bytearray | memoryview) -> dict[str, Any]:
    raw = bytes(data)
    if len(raw) < 8:
        raise AsrProtocolError("ASR frame is too short")
    version = raw[0] >> 4
    header_words = raw[0] & 0x0F
    header_size = header_words * 4
    if version != PROTOCOL_VERSION:
        raise AsrProtocolError(f"unsupported ASR protocol version: {version}")
    if header_size < 4 or len(raw) < header_size + 4:
        raise AsrProtocolError("invalid ASR header size")

    message_type = raw[1] >> 4
    flags = raw[1] & 0x0F
    serialization = raw[2] >> 4
    compression = raw[2] & 0x0F
    offset = header_size
    sequence = None

    if message_type == MSG_ERROR:
        if offset + 8 > len(raw):
            raise AsrProtocolError("invalid ASR error frame")
        error_code = struct.unpack(">I", raw[offset : offset + 4])[0]
        error_size = struct.unpack(">I", raw[offset + 4 : offset + 8])[0]
        error_text = raw[offset + 8 : offset + 8 + error_size].decode("utf-8", errors="replace")
        return {
            "message_type": message_type,
            "flags": flags,
            "serialization": serialization,
            "compression": compression,
            "sequence": sequence,
            "payload": {"code": error_code, "message": error_text},
        }

    if flags in {FLAG_SEQUENCE_POSITIVE, FLAG_SEQUENCE_NEGATIVE}:
        if offset + 4 > len(raw):
            raise AsrProtocolError("ASR frame missing sequence")
        sequence = struct.unpack(">i", raw[offset : offset + 4])[0]
        offset += 4

    if offset + 4 > len(raw):
        raise AsrProtocolError("ASR frame missing payload size")
    payload_size = struct.unpack(">I", raw[offset : offset + 4])[0]
    offset += 4
    payload_end = offset + payload_size
    if payload_end > len(raw):
        raise AsrProtocolError("ASR payload exceeds frame length")
    payload = raw[offset:payload_end]
    if compression == COMPRESSION_GZIP:
        payload = gzip.decompress(payload)
    elif compression != COMPRESSION_NONE:
        raise AsrProtocolError(f"unsupported ASR compression: {compression}")

    decoded_payload: Any
    if serialization == SERIALIZATION_JSON:
        decoded_payload = json.loads(payload.decode("utf-8")) if payload else {}
    else:
        decoded_payload = payload

    return {
        "message_type": message_type,
        "flags": flags,
        "serialization": serialization,
        "compression": compression,
        "sequence": sequence,
        "payload": decoded_payload,
    }


def _payload_to_result(payload: dict[str, Any], *, sequence: int | None) -> AsrResult:
    utterances: list[AsrUtterance] = []
    text_parts: list[str] = []
    result = payload.get("result")
    result_items: list[Any]
    if isinstance(result, list):
        result_items = result
    elif isinstance(result, dict):
        result_items = [result]
    else:
        result_items = []

    for item in result_items:
        if not isinstance(item, dict):
            continue
        item_text = str(item.get("text") or "").strip()
        if item_text:
            text_parts.append(item_text)
        for utterance in item.get("utterances") or []:
            if not isinstance(utterance, dict):
                continue
            text = str(utterance.get("text") or "").strip()
            if not text:
                continue
            utterances.append(
                AsrUtterance(
                    text=text,
                    start_time=_int_value(utterance.get("start_time")),
                    end_time=_int_value(utterance.get("end_time")),
                    definite=utterance.get("definite") is True,
                    speaker=_speaker_value(utterance),
                    payload=utterance,
                )
            )
    if not text_parts:
        text = str(payload.get("text") or "").strip()
    else:
        text = "\n".join(text_parts).strip()
    return AsrResult(payload=payload, text=text, utterances=utterances, sequence=sequence)


def _payload_bytes(payload: bytes | str | Mapping[str, Any] | list[Any] | None, serialization: int) -> bytes:
    if payload is None:
        return b""
    if isinstance(payload, bytes):
        return payload
    if isinstance(payload, str):
        return payload.encode("utf-8")
    if serialization == SERIALIZATION_JSON:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    raise TypeError(f"unsupported ASR payload type: {type(payload)!r}")


def _speaker_value(utterance: dict[str, Any]) -> str:
    for key in ("speaker", "speaker_id", "speaker_label", "speaker_cluster"):
        value = utterance.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    speaker_info = utterance.get("speaker_info")
    if isinstance(speaker_info, dict):
        for key in ("speaker", "speaker_id", "speaker_label", "cluster_id", "id"):
            value = speaker_info.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
    return ""


def _int_value(value: Any) -> int:
    try:
        return int(value)
    except Exception:
        return 0


def _load_websocket_connect() -> Any:
    try:
        from websockets.asyncio.client import connect as ws_connect
    except ImportError:
        try:
            from websockets import connect as ws_connect
        except ImportError as exc:
            raise RuntimeError("websockets package is required for Doubao ASR") from exc
    return ws_connect
