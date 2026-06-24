from __future__ import annotations

import base64
import io
import json
import wave
from typing import Any, Mapping

import httpx

from ..tls import httpx_verify, tls_error_hint


RESPONSES_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"


class ResponsesAPIError(RuntimeError):
    pass


class DoubaoResponsesClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = RESPONSES_BASE_URL,
        timeout_seconds: float = 45.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.rstrip("/") or RESPONSES_BASE_URL
        self.timeout_seconds = timeout_seconds

    async def create(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            raise ResponsesAPIError("responses api_key is required")
        url = f"{self.base_url}/responses"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                verify=httpx_verify(),
            ) as client:
                response = await client.post(url, headers=headers, json=dict(payload))
        except httpx.ConnectError as exc:
            raise ResponsesAPIError(f"Responses API TLS/network failed: {exc}. {tls_error_hint()}") from exc
        except httpx.HTTPError as exc:
            raise ResponsesAPIError(f"Responses API request failed: {type(exc).__name__}: {exc}") from exc
        if response.status_code >= 400:
            raise ResponsesAPIError(_format_response_error(response))
        try:
            data = response.json()
        except ValueError as exc:
            raise ResponsesAPIError("Responses API returned non-JSON response") from exc
        if not isinstance(data, dict):
            raise ResponsesAPIError("Responses API returned unexpected response shape")
        return data


def pcm_s16le_wav_data_url(pcm: bytes, *, sample_rate: int = 16000) -> str:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{encoded}"


def extract_response_text(response: Mapping[str, Any]) -> str:
    top_level = response.get("output_text")
    if isinstance(top_level, str) and top_level.strip():
        return top_level.strip()

    parts: list[str] = []
    output = response.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, Mapping):
                continue
            content = item.get("content")
            if isinstance(content, str):
                parts.append(content)
                continue
            if not isinstance(content, list):
                continue
            for content_item in content:
                if not isinstance(content_item, Mapping):
                    continue
                text = content_item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                    continue
                value = content_item.get("content")
                if isinstance(value, str):
                    parts.append(value)
    return "\n".join(part.strip() for part in parts if part and part.strip()).strip()


def parse_json_text(text: str) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`").strip()
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("response JSON must be an object")
    return data


def _format_response_error(response: httpx.Response) -> str:
    body = response.text[:2000]
    try:
        data = response.json()
    except ValueError:
        data = None
    if isinstance(data, dict):
        message = data.get("message") or data.get("error") or data.get("detail")
        if isinstance(message, dict):
            message = message.get("message") or message.get("code")
        if message:
            return f"Responses API HTTP {response.status_code}: {message}"
    return f"Responses API HTTP {response.status_code}: {body}"
