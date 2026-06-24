from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, IO, List, Optional

from .models import EventLog
from .store import SESSIONS_DIR


def _safe(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"bytes": len(value)}
    return value


class SessionLogger:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.dir = SESSIONS_DIR / session_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.dir / "events.jsonl"
        self._fh: Optional[IO[str]] = None

    def write(self, side: str, event: str, data: Optional[Dict[str, Any]] = None, direction: str = "internal") -> None:
        log = EventLog(
            session_id=self.session_id,
            side=side,  # type: ignore[arg-type]
            direction=direction,  # type: ignore[arg-type]
            event=event,
            data=data or {},
        )
        payload = log.model_dump(mode="json")
        payload["data"] = {k: _safe(v) for k, v in payload["data"].items()}
        if self._fh is None or self._fh.closed:
            self._fh = self.events_path.open("a", encoding="utf-8", buffering=1)
        self._fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def read_tail(self, limit: int = 300) -> List[Dict[str, Any]]:
        if self._fh is not None and not self._fh.closed:
            self._fh.flush()
        if not self.events_path.exists():
            return []
        lines = self.events_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines[-limit:] if line.strip()]

    def close(self) -> None:
        if self._fh is not None and not self._fh.closed:
            self._fh.flush()
            self._fh.close()
