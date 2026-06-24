"""Doubao realtime speech client for Volcengine Realtime Dialogue."""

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


WS_URL = "wss://openspeech.bytedance.com/api/v3/realtime/dialogue"
RESOURCE_ID = "volc.speech.dialog"
APP_KEY = "PlgvMymc7f3tQnJ6"
DEFAULT_MODEL = "1.2.1.1"
DEFAULT_SPEAKER = "zh_female_vv_jupiter_bigtts"

O2_BUILTIN_SPEAKERS = {
    "zh_female_vv_jupiter_bigtts",
    "zh_female_xiaohe_jupiter_bigtts",
    "zh_male_yunzhou_jupiter_bigtts",
    "zh_male_xiaotian_jupiter_bigtts",
    "en_male_tim_uranus_bigtts",
    "en_female_dacey_uranus_bigtts",
    "en_female_stokie_uranus_bigtts",
}

SC20_CLONE_MODELS = {"2.2.0.0"}

PROTOCOL_VERSION = 0b0001
HEADER_SIZE_WORDS = 0b0001

MSG_FULL_CLIENT = 0b0001
MSG_AUDIO_REQUEST = 0b0010
MSG_FULL_SERVER = 0b1001
MSG_AUDIO_RESPONSE = 0b1011
MSG_ERROR = 0b1111

FLAG_NONE = 0b0000
FLAG_SEQUENCE_POSITIVE = 0b0001
FLAG_SEQUENCE_LAST = 0b0010
FLAG_SEQUENCE_NEGATIVE = 0b0011
FLAG_EVENT = 0b0100
FLAG_ERROR = 0b1111

SERIALIZATION_RAW = 0b0000
SERIALIZATION_JSON = 0b0001

COMPRESSION_NONE = 0b0000
COMPRESSION_GZIP = 0b0001

EVENT_START_CONNECTION = 1
EVENT_FINISH_CONNECTION = 2
EVENT_START_SESSION = 100
EVENT_FINISH_SESSION = 102
EVENT_TASK_REQUEST = 200
EVENT_CHAT_TEXT_QUERY = 501
EVENT_CLIENT_INTERRUPT = 515

EVENT_TTS_RESPONSE = 352

CLIENT_EVENT_NAMES = {
    1: "StartConnection",
    2: "FinishConnection",
    100: "StartSession",
    102: "FinishSession",
    200: "TaskRequest",
    201: "UpdateConfig",
    300: "SayHello",
    400: "EndASR",
    500: "ChatTTSText",
    501: "ChatTextQuery",
    502: "ChatRAGText",
    510: "ConversationCreate",
    511: "ConversationUpdate",
    512: "ConversationRetrieve",
    513: "ConversationTruncate",
    514: "ConversationDelete",
    515: "ClientInterrupt",
}

SERVER_EVENT_NAMES = {
    50: "ConnectionStarted",
    51: "ConnectionFailed",
    52: "ConnectionFinished",
    150: "SessionStarted",
    152: "SessionFinished",
    153: "SessionFailed",
    154: "UsageResponse",
    251: "ConfigUpdated",
    350: "TTSSentenceStart",
    351: "TTSSentenceEnd",
    352: "TTSResponse",
    359: "TTSEnded",
    450: "ASRInfo",
    451: "ASRResponse",
    459: "ASREnded",
    550: "ChatResponse",
    553: "ChatTextQueryAck",
    559: "ChatEnded",
    567: "ConversationCreated",
    568: "ConversationUpdated",
    569: "ConversationRetrieved",
    570: "ConversationTruncated",
    571: "ConversationDeleted",
    599: "DialogCommonError",
}

SESSION_EVENT_IDS = {
    100,
    102,
    150,
    152,
    153,
    154,
    200,
    201,
    251,
    300,
    350,
    351,
    352,
    359,
    400,
    450,
    451,
    459,
    500,
    501,
    502,
    510,
    511,
    512,
    513,
    514,
    515,
    550,
    553,
    559,
    567,
    568,
    569,
    570,
    571,
    599,
}


class DoubaoProtocolError(ValueError):
    """Raised when a Doubao binary frame is malformed."""


@dataclass
class DoubaoFrame:
    message_type: int
    flags: int
    serialization: int
    compression: int
    payload: bytes
    raw: bytes
    event_id: int | None = None
    session_id: str | None = None
    sequence: int | None = None
    error_code: int | None = None


@dataclass
class DoubaoEvent:
    event_id: int | None
    name: str
    session_id: str | None
    payload: Any
    audio: bytes | None
    raw: bytes
    message_type: int
    flags: int
    serialization: int
    compression: int
    payload_bytes: int
    error_code: int | None = None


@dataclass
class _PayloadCandidate:
    identifier: str | None
    payload_offset: int
    exact: bool


def event_name(event_id: int | None) -> str:
    if event_id is None:
        return "Unknown"
    return SERVER_EVENT_NAMES.get(
        event_id,
        CLIENT_EVENT_NAMES.get(event_id, f"Event{event_id}"),
    )


def encode_frame(
    *,
    message_type: int,
    payload: bytes | str | Mapping[str, Any] | list[Any] | None = None,
    event_id: int | None = None,
    session_id: str | None = None,
    serialization: int | None = None,
    compression: int = COMPRESSION_NONE,
    flags: int | None = None,
    sequence: int | None = None,
) -> bytes:
    payload_bytes, resolved_serialization = _coerce_payload(payload, serialization)
    if compression == COMPRESSION_GZIP:
        payload_bytes = gzip.compress(payload_bytes)
    elif compression != COMPRESSION_NONE:
        raise DoubaoProtocolError(f"unsupported compression method: {compression}")

    if flags is None:
        flags = FLAG_EVENT if event_id is not None else FLAG_NONE

    if not 0 <= message_type <= 0x0F:
        raise DoubaoProtocolError(f"invalid message type: {message_type}")
    if not 0 <= flags <= 0x0F:
        raise DoubaoProtocolError(f"invalid message flags: {flags}")

    frame = bytearray(
        [
            (PROTOCOL_VERSION << 4) | HEADER_SIZE_WORDS,
            (message_type << 4) | flags,
            (resolved_serialization << 4) | compression,
            0x00,
        ]
    )

    if flags in {FLAG_SEQUENCE_POSITIVE, FLAG_SEQUENCE_LAST, FLAG_SEQUENCE_NEGATIVE}:
        if sequence is None:
            sequence = -1 if flags == FLAG_SEQUENCE_NEGATIVE else 0
        frame.extend(struct.pack(">i", sequence))
    elif flags == FLAG_EVENT:
        if event_id is None:
            raise DoubaoProtocolError("event flag requires event_id")
        frame.extend(struct.pack(">i", event_id))
        if session_id is not None:
            session_bytes = session_id.encode("utf-8")
            frame.extend(struct.pack(">I", len(session_bytes)))
            frame.extend(session_bytes)
    elif flags == FLAG_ERROR:
        frame.extend(struct.pack(">i", 0 if sequence is None else sequence))

    frame.extend(struct.pack(">I", len(payload_bytes)))
    frame.extend(payload_bytes)
    return bytes(frame)


def decode_frame(data: bytes | bytearray | memoryview) -> DoubaoFrame:
    raw = bytes(data)
    if len(raw) < 8:
        raise DoubaoProtocolError("frame is too short")

    version = raw[0] >> 4
    header_words = raw[0] & 0x0F
    header_size = header_words * 4
    if version != PROTOCOL_VERSION:
        raise DoubaoProtocolError(f"unsupported protocol version: {version}")
    if header_size < 4 or len(raw) < header_size + 4:
        raise DoubaoProtocolError("invalid header size")

    message_type = raw[1] >> 4
    flags = raw[1] & 0x0F
    serialization = raw[2] >> 4
    compression = raw[2] & 0x0F
    offset = header_size

    event_id: int | None = None
    session_id: str | None = None
    sequence: int | None = None
    error_code: int | None = None

    if message_type == MSG_ERROR:
        if flags == FLAG_EVENT:
            event_id, offset = _read_i32(raw, offset, "event")
            session_id, offset = _read_optional_event_identifier(raw, offset, event_id)
        if offset + 8 <= len(raw):
            error_code, offset = _read_i32(raw, offset, "error code")
        elif flags == FLAG_ERROR:
            error_code, offset = _read_i32(raw, offset, "error code")
    else:
        if flags in {FLAG_SEQUENCE_POSITIVE, FLAG_SEQUENCE_NEGATIVE}:
            sequence, offset = _read_i32(raw, offset, "sequence")
        elif flags == FLAG_SEQUENCE_LAST:
            sequence = None
        elif flags == FLAG_EVENT:
            event_id, offset = _read_i32(raw, offset, "event")
            session_id, offset = _read_optional_event_identifier(raw, offset, event_id)
        elif flags not in {FLAG_NONE, FLAG_ERROR}:
            raise DoubaoProtocolError(f"unsupported message flags: {flags}")

    payload_size, offset = _read_u32(raw, offset, "payload size")
    payload_end = offset + payload_size
    if payload_end > len(raw):
        recovered = _recover_event_frame(raw, header_size, message_type, flags, serialization, compression)
        if recovered is None:
            raise DoubaoProtocolError(
                "payload exceeds frame length "
                f"(event_id={event_id}, payload_size={payload_size}, remaining={len(raw) - offset})"
            )
        event_id = recovered.event_id
        session_id = recovered.session_id
        sequence = recovered.sequence
        error_code = recovered.error_code
        payload_size = len(recovered.payload)
        payload = recovered.payload
    else:
        payload = raw[offset:payload_end]

    if compression == COMPRESSION_GZIP:
        payload = gzip.decompress(payload)
    elif compression != COMPRESSION_NONE:
        raise DoubaoProtocolError(f"unsupported compression method: {compression}")

    return DoubaoFrame(
        message_type=message_type,
        flags=flags,
        serialization=serialization,
        compression=compression,
        payload=payload,
        raw=raw,
        event_id=event_id,
        session_id=session_id,
        sequence=sequence,
        error_code=error_code,
    )


def _recover_event_frame(
    raw: bytes,
    header_size: int,
    message_type: int,
    flags: int,
    serialization: int,
    compression: int,
) -> DoubaoFrame | None:
    # Some server frames combine sequence/end flags with event fields. Recover by
    # locating the only payload-size field that exactly reaches the websocket frame end.
    for payload_size_offset in range(header_size, max(header_size, len(raw) - 3)):
        payload_size = struct.unpack(">I", raw[payload_size_offset : payload_size_offset + 4])[0]
        payload_start = payload_size_offset + 4
        payload_end = payload_start + payload_size
        if payload_end != len(raw):
            continue

        prefix = raw[header_size:payload_size_offset]
        event_id, event_offset = _find_event_id(prefix)
        if event_id is None:
            continue

        sequence = _recover_sequence(prefix, event_offset)
        session_id = _recover_identifier(prefix[event_offset + 4 :])
        return DoubaoFrame(
            message_type=message_type,
            flags=flags,
            serialization=serialization,
            compression=compression,
            payload=raw[payload_start:payload_end],
            raw=raw,
            event_id=event_id,
            session_id=session_id,
            sequence=sequence,
            error_code=None,
        )
    return None


def decode_event(data: bytes | bytearray | memoryview) -> DoubaoEvent:
    return frame_to_event(decode_frame(data))


def frame_to_event(frame: DoubaoFrame) -> DoubaoEvent:
    audio = frame.payload if _is_audio_frame(frame) else None
    payload: Any
    if audio is not None:
        payload = None
    elif frame.serialization == SERIALIZATION_JSON or frame.message_type == MSG_ERROR:
        payload = _decode_json_payload(frame.payload)
    else:
        payload = frame.payload

    name = event_name(frame.event_id)
    if frame.message_type == MSG_ERROR:
        name = "Error"

    return DoubaoEvent(
        event_id=frame.event_id,
        name=name,
        session_id=frame.session_id,
        payload=payload,
        audio=audio,
        raw=frame.raw,
        message_type=frame.message_type,
        flags=frame.flags,
        serialization=frame.serialization,
        compression=frame.compression,
        payload_bytes=len(frame.payload),
        error_code=frame.error_code,
    )


class DoubaoRealtimeClient:
    """Async WebSocket client for Doubao realtime dialogue."""

    def __init__(
        self,
        *,
        app_id: str,
        access_key: str,
        speaker: str,
        app_key: str = APP_KEY,
        resource_id: str = RESOURCE_ID,
        session_id: str | None = None,
        connect_id: str | None = None,
        model: str = DEFAULT_MODEL,
        url: str = WS_URL,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        self.app_id = app_id
        self.access_key = access_key
        self.speaker = speaker
        self.app_key = app_key
        self.resource_id = resource_id
        self.session_id = session_id or str(uuid.uuid4())
        self.connect_id = connect_id or str(uuid.uuid4())
        self.model = model
        self.url = url
        self.extra_headers = dict(extra_headers or {})
        self._ws: Any = None
        self._send_lock = asyncio.Lock()

    async def connect(self) -> "DoubaoRealtimeClient":
        ws_connect = _load_websocket_connect()
        connect_kwargs = websocket_connect_kwargs(self.url)
        headers = {
            "X-Api-App-ID": self.app_id,
            "X-Api-Access-Key": self.access_key,
            "X-Api-Resource-Id": self.resource_id,
            "X-Api-App-Key": self.app_key,
            "X-Api-Connect-Id": self.connect_id,
        }
        headers.update(self.extra_headers)
        try:
            self._ws = await ws_connect(self.url, additional_headers=headers, **connect_kwargs)
        except TypeError:
            self._ws = await ws_connect(self.url, extra_headers=headers, **connect_kwargs)
        except ssl.SSLError as exc:
            raise RuntimeError(f"Doubao realtime websocket TLS failed: {exc}. {tls_error_hint()}") from exc
        return self

    async def start_connection(self) -> None:
        await self._send_json_event(EVENT_START_CONNECTION, {})

    async def start_session(
        self,
        *,
        session_id: str | None = None,
        speaker: str | None = None,
        model: str | None = None,
        payload: Mapping[str, Any] | None = None,
        asr_extra: Mapping[str, Any] | None = None,
        tts_extra: Mapping[str, Any] | None = None,
        dialog_extra: Mapping[str, Any] | None = None,
    ) -> str:
        if session_id is not None:
            self.session_id = session_id

        start_payload = build_start_session_payload(
            speaker=speaker or self.speaker,
            model=model or self.model,
            payload=payload,
            asr_extra=asr_extra,
            tts_extra=tts_extra,
            dialog_extra=dialog_extra,
        )
        await self._send_json_event(
            EVENT_START_SESSION,
            start_payload,
            session_id=self.session_id,
        )
        return self.session_id

    async def send_audio(self, pcm_s16le_16k: bytes) -> None:
        if len(pcm_s16le_16k) % 2 != 0:
            raise ValueError("PCM int16 audio must contain an even number of bytes")
        await self._send_frame(
            encode_frame(
                message_type=MSG_AUDIO_REQUEST,
                serialization=SERIALIZATION_RAW,
                event_id=EVENT_TASK_REQUEST,
                session_id=self.session_id,
                payload=pcm_s16le_16k,
            )
        )

    async def iter_events(self) -> AsyncIterator[DoubaoEvent]:
        ws = self._require_ws()
        while True:
            try:
                message = await ws.recv()
            except Exception as exc:
                if exc.__class__.__name__.startswith("ConnectionClosed"):
                    break
                raise
            if isinstance(message, str):
                message = message.encode("utf-8")
            yield decode_event(message)

    async def client_interrupt(self) -> None:
        await self._send_json_event(
            EVENT_CLIENT_INTERRUPT,
            {},
            session_id=self.session_id,
        )

    async def send_chat_text_query(self, content: str) -> None:
        await self._send_json_event(
            EVENT_CHAT_TEXT_QUERY,
            {"content": str(content).strip()},
            session_id=self.session_id,
        )

    async def finish_session(self) -> None:
        await self._send_json_event(
            EVENT_FINISH_SESSION,
            {},
            session_id=self.session_id,
        )

    async def finish_connection(self) -> None:
        await self._send_json_event(EVENT_FINISH_CONNECTION, {})

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None

    async def _send_json_event(
        self,
        event_id: int,
        payload: Mapping[str, Any],
        *,
        session_id: str | None = None,
    ) -> None:
        await self._send_frame(
            encode_frame(
                message_type=MSG_FULL_CLIENT,
                serialization=SERIALIZATION_JSON,
                event_id=event_id,
                session_id=session_id,
                payload=payload,
            )
        )

    async def _send_frame(self, frame: bytes) -> None:
        async with self._send_lock:
            await self._require_ws().send(frame)

    def _require_ws(self) -> Any:
        if self._ws is None:
            raise RuntimeError("DoubaoRealtimeClient.connect() must be called first")
        return self._ws


def validate_speaker_model(speaker: str, model: str) -> str:
    speaker = speaker.strip()
    model = model.strip()
    if model in SC20_CLONE_MODELS and speaker in O2_BUILTIN_SPEAKERS:
        return (
            f"speaker {speaker} is an O/O2 built-in voice, "
            f"but model {model} is SC2.0. Use a SC2.0 clone voice from the "
            "SC-2.0 voice list or the speaker_id registered in Doubao Voice Clone 2.0, "
            "or switch model to 1.2.1.1 to use built-in voices."
        )
    return ""


def build_start_session_payload(
    *,
    speaker: str,
    model: str = DEFAULT_MODEL,
    payload: Mapping[str, Any] | None = None,
    asr_extra: Mapping[str, Any] | None = None,
    tts_extra: Mapping[str, Any] | None = None,
    dialog_extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    default_tts_audio_config = {
        "format": "pcm_s16le",
        "sample_rate": 24000,
        "channel": 1,
    }
    default_asr_audio_info = {
        "format": "pcm_s16le",
        "sample_rate": 16000,
        "channel": 1,
    }
    result: dict[str, Any] = {
        "tts": {
            "speaker": speaker,
            "audio_config": dict(default_tts_audio_config),
            "extra": dict(tts_extra or {}),
        },
        "asr": {
            "audio_info": dict(default_asr_audio_info),
            "extra": dict(asr_extra or {}),
        },
        "dialog": {
            "extra": {"model": model, **dict(dialog_extra or {})},
        },
    }
    if payload:
        _deep_update(result, payload)

    if not isinstance(result.get("tts"), dict):
        result["tts"] = {}
    if not isinstance(result.get("asr"), dict):
        result["asr"] = {}
    if not isinstance(result.get("dialog"), dict):
        result["dialog"] = {}

    if not isinstance(result["tts"].get("extra"), dict):
        result["tts"]["extra"] = {}
    if not isinstance(result["asr"].get("extra"), dict):
        result["asr"]["extra"] = {}
    if not isinstance(result["dialog"].get("extra"), dict):
        result["dialog"]["extra"] = {}

    result["dialog"]["extra"].setdefault("model", model)
    result["tts"].setdefault("speaker", speaker)
    if not isinstance(result["tts"].get("audio_config"), dict):
        result["tts"]["audio_config"] = dict(default_tts_audio_config)
    else:
        for key, value in default_tts_audio_config.items():
            result["tts"]["audio_config"].setdefault(key, value)
    if not isinstance(result["asr"].get("audio_info"), dict):
        result["asr"]["audio_info"] = dict(default_asr_audio_info)
    else:
        for key, value in default_asr_audio_info.items():
            result["asr"]["audio_info"].setdefault(key, value)
    return result


def _coerce_payload(
    payload: bytes | str | Mapping[str, Any] | list[Any] | None,
    serialization: int | None,
) -> tuple[bytes, int]:
    if payload is None:
        return b"", SERIALIZATION_RAW if serialization is None else serialization
    if isinstance(payload, bytes):
        return payload, SERIALIZATION_RAW if serialization is None else serialization
    if isinstance(payload, str):
        return payload.encode("utf-8"), SERIALIZATION_JSON if serialization is None else serialization
    if isinstance(payload, (dict, list)):
        return (
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            SERIALIZATION_JSON if serialization is None else serialization,
        )
    raise TypeError(f"unsupported payload type: {type(payload)!r}")


def _decode_json_payload(payload: bytes) -> Any:
    if not payload:
        return {}
    try:
        return json.loads(payload.decode("utf-8"))
    except json.JSONDecodeError:
        return payload.decode("utf-8", errors="replace")


def _is_audio_frame(frame: DoubaoFrame) -> bool:
    return frame.message_type == MSG_AUDIO_RESPONSE or frame.event_id == EVENT_TTS_RESPONSE


def _read_i32(data: bytes, offset: int, label: str) -> tuple[int, int]:
    if offset + 4 > len(data):
        raise DoubaoProtocolError(f"missing {label}")
    return struct.unpack(">i", data[offset : offset + 4])[0], offset + 4


def _read_u32(data: bytes, offset: int, label: str) -> tuple[int, int]:
    if offset + 4 > len(data):
        raise DoubaoProtocolError(f"missing {label}")
    return struct.unpack(">I", data[offset : offset + 4])[0], offset + 4


def _find_event_id(prefix: bytes) -> tuple[int | None, int]:
    known_event_ids = set(CLIENT_EVENT_NAMES) | set(SERVER_EVENT_NAMES)
    matched_event_id: int | None = None
    matched_offset = -1
    for offset in range(0, len(prefix) - 3, 4):
        candidate = struct.unpack(">i", prefix[offset : offset + 4])[0]
        if candidate in known_event_ids:
            matched_event_id = candidate
            matched_offset = offset
    return matched_event_id, matched_offset


def _recover_sequence(prefix: bytes, event_offset: int) -> int | None:
    if event_offset < 4:
        return None
    return struct.unpack(">i", prefix[0:4])[0]


def _recover_identifier(data: bytes) -> str | None:
    if len(data) < 4:
        return None
    size = struct.unpack(">I", data[0:4])[0]
    if size <= 0 or size > 128 or 4 + size != len(data):
        return None
    try:
        value = data[4 : 4 + size].decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not _looks_like_identifier(value):
        return None
    return value


def _read_optional_event_identifier(data: bytes, offset: int, event_id: int | None) -> tuple[str | None, int]:
    without_identifier = _payload_candidate_without_identifier(data, offset)
    with_identifier = _payload_candidate_with_identifier(data, offset)

    if event_id in SESSION_EVENT_IDS and with_identifier is not None:
        return with_identifier.identifier, with_identifier.payload_offset

    if with_identifier is not None and with_identifier.exact:
        if without_identifier is None or not without_identifier.exact:
            return with_identifier.identifier, with_identifier.payload_offset

    return None, offset


def _payload_candidate_without_identifier(data: bytes, offset: int) -> _PayloadCandidate | None:
    if offset + 4 > len(data):
        return None
    payload_size = struct.unpack(">I", data[offset : offset + 4])[0]
    payload_end = offset + 4 + payload_size
    if payload_end > len(data):
        return None
    return _PayloadCandidate(identifier=None, payload_offset=offset, exact=payload_end == len(data))


def _payload_candidate_with_identifier(data: bytes, offset: int) -> _PayloadCandidate | None:
    if offset + 8 > len(data):
        return None

    identifier_size = struct.unpack(">I", data[offset : offset + 4])[0]
    identifier_start = offset + 4
    identifier_end = identifier_start + identifier_size
    if identifier_size <= 0 or identifier_size > 128 or identifier_end + 4 > len(data):
        return None

    try:
        identifier = data[identifier_start:identifier_end].decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not _looks_like_identifier(identifier):
        return None

    payload_size = struct.unpack(">I", data[identifier_end : identifier_end + 4])[0]
    payload_end = identifier_end + 4 + payload_size
    if payload_end > len(data):
        return None

    return _PayloadCandidate(identifier=identifier, payload_offset=identifier_end, exact=payload_end == len(data))


def _looks_like_identifier(value: str) -> bool:
    return bool(value) and all(char.isprintable() and not char.isspace() for char in value)


def _deep_update(target: dict[str, Any], source: Mapping[str, Any]) -> None:
    for key, value in source.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value


def _load_websocket_connect() -> Any:
    try:
        from websockets.asyncio.client import connect as ws_connect
    except ImportError:
        try:
            from websockets import connect as ws_connect
        except ImportError as exc:
            raise RuntimeError(
                "websockets package is required to connect to Doubao realtime API"
            ) from exc
    return ws_connect
