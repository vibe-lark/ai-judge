from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import importlib.util
import logging
import threading
from typing import Any, Callable, Dict

from ..models import AppConfig
from .feishu import _env_headers


MEETING_ACTIVITY_EVENT_TYPES = ("bot.meeting_activity_v1", "vc.bot.meeting_activity_v1")

logger = logging.getLogger(__name__)


class FeishuEventSubscriber:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._app_id = ""
        self._domain = ""
        self._error = ""

    def ensure_started(
        self,
        *,
        config: AppConfig,
        dispatcher: Callable[[Dict[str, Any], Dict[str, Any]], int],
    ) -> Dict[str, Any]:
        app_id = config.feishu.app_id.strip()
        app_secret = _secret_value(config.feishu.app_secret).strip()
        domain = config.feishu.openapi_base_url.rstrip("/") or "https://open.feishu.cn"
        headers = _env_headers(config.feishu.x_tt_env, config.feishu.x_use_ppe)

        if not app_id or not app_secret:
            raise RuntimeError("feishu.app_id/app_secret are required for long-connection events")
        if importlib.util.find_spec("lark_oapi") is None:
            raise RuntimeError("lark-oapi package is required for Feishu long-connection events")

        loop = asyncio.get_running_loop()
        with self._lock:
            if self._thread and self._thread.is_alive():
                if self._app_id != app_id or self._domain != domain:
                    raise RuntimeError("Feishu event subscriber is already running with another app_id/domain")
                status = self.status()
                status["reused"] = True
                return status

            self._app_id = app_id
            self._domain = domain
            self._error = ""
            self._thread = threading.Thread(
                target=self._run,
                args=(loop, app_id, app_secret, domain, headers, dispatcher),
                name="feishu-event-subscriber",
                daemon=True,
            )
            self._thread.start()
            status = self.status()
            status["reused"] = False
            return status

    def status(self) -> Dict[str, Any]:
        thread = self._thread
        return {
            "running": bool(thread and thread.is_alive()),
            "app_id": self._app_id,
            "domain": self._domain,
            "error": self._error,
            "event_types": list(MEETING_ACTIVITY_EVENT_TYPES),
        }

    def _run(
        self,
        loop: asyncio.AbstractEventLoop,
        app_id: str,
        app_secret: str,
        domain: str,
        headers: Dict[str, str],
        dispatcher: Callable[[Dict[str, Any], Dict[str, Any]], int],
    ) -> None:
        event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(event_loop)
        try:
            import lark_oapi as lark
            from lark_oapi import ws
            from lark_oapi.core.enum import LogLevel
            from lark_oapi.ws import client as ws_client_module

            # The SDK stores its asyncio loop at module scope. Bind it to this
            # subscriber thread so callbacks do not depend on import order.
            ws_client_module.loop = event_loop

            def on_meeting_activity(custom_event: Any) -> None:
                received_at = _utc_iso()
                event = _plain_dict(getattr(custom_event, "event", None))
                header = _event_header_to_dict(getattr(custom_event, "header", None))
                logger.info(
                    "received Feishu meeting activity event received_at=%s event_id=%s event_type=%s create_time=%s keys=%s",
                    received_at,
                    header.get("event_id", ""),
                    header.get("event_type", ""),
                    header.get("create_time", ""),
                    sorted(event.keys()),
                )
                try:
                    loop.call_soon_threadsafe(_dispatch_event, dispatcher, event, header)
                except RuntimeError:
                    logger.warning("dropped Feishu meeting activity event because app loop is closed")

            builder = lark.EventDispatcherHandler.builder("", "")
            for event_type in MEETING_ACTIVITY_EVENT_TYPES:
                builder.register_p2_customized_event(event_type, on_meeting_activity)

            client = ws.Client(
                app_id,
                app_secret,
                log_level=LogLevel.INFO,
                event_handler=builder.build(),
                domain=domain,
                headers=headers,
                source="insighttalk",
            )
            logger.info("starting Feishu long-connection event subscriber")
            client.start()
        except BaseException as exc:
            self._set_error(f"{type(exc).__name__}: {exc}")
            logger.exception("Feishu long-connection event subscriber stopped")
        finally:
            with self._lock:
                self._thread = None
            event_loop.close()

    def _set_error(self, error: str) -> None:
        with self._lock:
            self._error = error


def _dispatch_event(
    dispatcher: Callable[[Dict[str, Any], Dict[str, Any]], int],
    event: Dict[str, Any],
    header: Dict[str, Any],
) -> None:
    try:
        delivered = dispatcher(event, header)
    except Exception:
        logger.exception("failed to dispatch Feishu meeting activity event")
        return
    logger.info(
        "dispatched Feishu meeting activity event dispatched_at=%s event_id=%s delivered_sessions=%s",
        _utc_iso(),
        header.get("event_id", ""),
        delivered,
    )


def _event_header_to_dict(header: Any) -> Dict[str, Any]:
    if header is None:
        return {}
    if isinstance(header, dict):
        return {
            "event_id": str(header.get("event_id") or ""),
            "event_type": str(header.get("event_type") or ""),
            "create_time": str(header.get("create_time") or ""),
            "tenant_key": str(header.get("tenant_key") or ""),
            "app_id": str(header.get("app_id") or ""),
        }
    return {
        "event_id": str(getattr(header, "event_id", "") or ""),
        "event_type": str(getattr(header, "event_type", "") or ""),
        "create_time": str(getattr(header, "create_time", "") or ""),
        "tenant_key": str(getattr(header, "tenant_key", "") or ""),
        "app_id": str(getattr(header, "app_id", "") or ""),
    }


def _plain_dict(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        return {str(key): _plain_value(item) for key, item in value.items()}
    if value is None:
        return {}
    result: Dict[str, Any] = {}
    for key in dir(value):
        if key.startswith("_"):
            continue
        try:
            item = getattr(value, key, None)
        except Exception:
            continue
        if callable(item):
            continue
        result[key] = _plain_value(item)
    return result


def _plain_value(value: Any) -> Any:
    return _plain_value_depth(value, 0)


def _plain_value_depth(value: Any, depth: int) -> Any:
    if depth > 6:
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _plain_value_depth(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain_value_depth(item, depth + 1) for item in value]
    if hasattr(value, "model_dump"):
        return _plain_value_depth(value.model_dump(), depth + 1)
    if hasattr(value, "to_dict"):
        return _plain_value_depth(value.to_dict(), depth + 1)
    result: Dict[str, Any] = {}
    for key in dir(value):
        if key.startswith("_"):
            continue
        try:
            item = getattr(value, key, None)
        except Exception:
            continue
        if callable(item):
            continue
        result[key] = _plain_value_depth(item, depth + 1)
    return result or str(value)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _secret_value(value: Any) -> str:
    if hasattr(value, "get_secret_value"):
        return value.get_secret_value()
    return str(value)


feishu_event_subscriber = FeishuEventSubscriber()
