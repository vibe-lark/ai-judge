from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4


from .models import AppConfig, utc_now


DATA_DIR = Path("data")
CONFIG_PATH = DATA_DIR / "config.json"
SESSIONS_DIR = DATA_DIR / "sessions"
ARENA_MEETINGS_DIR = DATA_DIR / "arena_meetings"


class ConfigStore:
    def __init__(self, path: Path = CONFIG_PATH) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> AppConfig:
        if not self.path.exists():
            return AppConfig()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        return AppConfig.model_validate(data)

    def save(self, config: AppConfig) -> AppConfig:
        config.updated_at = utc_now()
        payload = config.model_dump(mode="json")
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return config


config_store = ConfigStore()


class ArenaStore:
    """Per-session SQLite store for the arena edition.

    Holds the ASR transcript (speaker-aware, append-only), the manual section
    markers, and the codex scoring records. All methods are synchronous and
    guarded by a lock; callers in async code should wrap them with
    ``asyncio.to_thread`` so the event loop is never blocked.
    """

    def __init__(self, session_dir: Path) -> None:
        session_dir.mkdir(parents=True, exist_ok=True)
        self._path = session_dir / "arena.db"
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sections (
                    id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT
                );
                CREATE TABLE IF NOT EXISTS transcript (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    audio_start_ms INTEGER NOT NULL DEFAULT 0,
                    audio_end_ms INTEGER NOT NULL DEFAULT 0,
                    speaker TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    section_id TEXT,
                    source TEXT NOT NULL DEFAULT 'asr'
                );
                CREATE INDEX IF NOT EXISTS idx_transcript_section ON transcript(section_id);
                CREATE INDEX IF NOT EXISTS idx_transcript_source ON transcript(source);
                CREATE TABLE IF NOT EXISTS section_contents (
                    section_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS scores (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    section_ids TEXT NOT NULL,
                    section_labels TEXT NOT NULL DEFAULT '',
                    system_prompt TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    output TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT ''
                );
                """
            )
            self._conn.commit()

    # --- sections -------------------------------------------------------
    def mark_section(self, label: str) -> Dict[str, Any]:
        now = utc_now().isoformat()
        section_id = uuid4().hex
        with self._lock:
            self._conn.execute(
                "UPDATE sections SET ended_at = ? WHERE ended_at IS NULL",
                (now,),
            )
            self._conn.execute(
                "INSERT INTO sections (id, label, started_at, ended_at) VALUES (?, ?, ?, NULL)",
                (section_id, label, now),
            )
            self._conn.commit()
        return {"id": section_id, "label": label, "started_at": now, "ended_at": None}

    def current_section(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sections WHERE ended_at IS NULL ORDER BY started_at DESC LIMIT 1"
            ).fetchone()
        return _row_to_dict(row)

    def list_sections(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sections ORDER BY started_at ASC"
            ).fetchall()
            counts: Dict[str, Dict[str, int]] = {}
            for r in self._conn.execute(
                "SELECT section_id, source, COUNT(*) AS n FROM transcript GROUP BY section_id, source"
            ).fetchall():
                if r["section_id"] is None:
                    continue
                bucket = counts.setdefault(str(r["section_id"]), {})
                bucket[str(r["source"])] = int(r["n"])
        result = []
        for row in rows:
            item = _row_to_dict(row) or {}
            bucket = counts.get(str(item.get("id")), {})
            item["asr_count"] = bucket.get("asr", 0)
            item["feishu_count"] = bucket.get("feishu", 0)
            item["transcript_count"] = sum(bucket.values())
            result.append(item)
        return result

    def get_section(self, section_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sections WHERE id = ?",
                (section_id,),
            ).fetchone()
        return _row_to_dict(row)

    def import_sections(
        self,
        sections: List[Dict[str, Any]],
        contents: List[Dict[str, Any]],
    ) -> int:
        if not sections:
            return 0
        with self._lock:
            existing = self._conn.execute("SELECT COUNT(*) AS n FROM sections").fetchone()
            if existing and int(existing["n"]) > 0:
                return 0
            imported_ids = set()
            for section in sections:
                section_id = str(section.get("id") or "").strip()
                label = str(section.get("label") or "").strip()
                started_at = str(section.get("started_at") or "").strip()
                if not section_id or not label or not started_at:
                    continue
                self._conn.execute(
                    "INSERT OR IGNORE INTO sections (id, label, started_at, ended_at) VALUES (?, ?, ?, ?)",
                    (section_id, label, started_at, section.get("ended_at")),
                )
                imported_ids.add(section_id)
            for content in contents:
                section_id = str(content.get("section_id") or "").strip()
                if section_id not in imported_ids:
                    continue
                updated_at = str(content.get("updated_at") or "").strip() or utc_now().isoformat()
                self._conn.execute(
                    "INSERT OR REPLACE INTO section_contents (section_id, text, updated_at) VALUES (?, ?, ?)",
                    (section_id, str(content.get("text") or ""), updated_at),
                )
            self._conn.commit()
        return len(imported_ids)

    def export_sections_and_contents(self) -> Dict[str, Any]:
        with self._lock:
            section_rows = self._conn.execute(
                "SELECT * FROM sections ORDER BY started_at ASC"
            ).fetchall()
            content_rows = self._conn.execute(
                "SELECT * FROM section_contents ORDER BY updated_at ASC"
            ).fetchall()
        return {
            "sections": [item for item in (_row_to_dict(row) for row in section_rows) if item],
            "contents": [item for item in (_row_to_dict(row) for row in content_rows) if item],
        }

    # --- transcript -----------------------------------------------------
    def add_transcript(
        self,
        *,
        speaker: str,
        text: str,
        audio_start_ms: int,
        audio_end_ms: int,
        section_id: Optional[str],
        source: str = "asr",
    ) -> Dict[str, Any]:
        now = utc_now().isoformat()
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO transcript (created_at, audio_start_ms, audio_end_ms, speaker, text, section_id, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (now, audio_start_ms, audio_end_ms, speaker, text, section_id, source),
            )
            self._conn.commit()
            row_id = cursor.lastrowid
        return {
            "id": row_id,
            "created_at": now,
            "audio_start_ms": audio_start_ms,
            "audio_end_ms": audio_end_ms,
            "speaker": speaker,
            "text": text,
            "section_id": section_id,
            "source": source,
        }

    def tail_transcript(self, limit: int = 50, source: Optional[str] = None) -> List[Dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        with self._lock:
            if source:
                rows = self._conn.execute(
                    "SELECT * FROM transcript WHERE source = ? ORDER BY id DESC LIMIT ?",
                    (source, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM transcript ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [item for item in (_row_to_dict(row) for row in reversed(rows)) if item]

    def transcript_by_sections(
        self, section_ids: List[str], source: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if not section_ids:
            return []
        placeholders = ",".join("?" for _ in section_ids)
        params: List[Any] = list(section_ids)
        sql = f"SELECT * FROM transcript WHERE section_id IN ({placeholders})"
        if source:
            sql += " AND source = ?"
            params.append(source)
        sql += " ORDER BY id ASC"
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [item for item in (_row_to_dict(row) for row in rows) if item]

    def transcript_count(self, source: Optional[str] = None) -> int:
        with self._lock:
            if source:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM transcript WHERE source = ?", (source,)
                ).fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) AS n FROM transcript").fetchone()
        return int(row["n"]) if row else 0

    def get_section_content(self, section_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM section_contents WHERE section_id = ?",
                (section_id,),
            ).fetchone()
        return _row_to_dict(row)

    def section_contents_by_sections(self, section_ids: List[str]) -> List[Dict[str, Any]]:
        if not section_ids:
            return []
        placeholders = ",".join("?" for _ in section_ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM section_contents WHERE section_id IN ({placeholders})",
                tuple(section_ids),
            ).fetchall()
        return [item for item in (_row_to_dict(row) for row in rows) if item]

    def upsert_section_content(self, section_id: str, text: str) -> Optional[Dict[str, Any]]:
        now = utc_now().isoformat()
        with self._lock:
            section = self._conn.execute(
                "SELECT id FROM sections WHERE id = ?",
                (section_id,),
            ).fetchone()
            if section is None:
                return None
            self._conn.execute(
                "INSERT INTO section_contents (section_id, text, updated_at) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(section_id) DO UPDATE SET text = excluded.text, updated_at = excluded.updated_at",
                (section_id, text, now),
            )
            self._conn.commit()
        return self.get_section_content(section_id)

    # --- scores ---------------------------------------------------------
    def add_score(
        self,
        *,
        section_ids: List[str],
        section_labels: List[str],
        system_prompt: str,
        status: str = "running",
    ) -> Dict[str, Any]:
        now = utc_now().isoformat()
        score_id = uuid4().hex
        with self._lock:
            self._conn.execute(
                "INSERT INTO scores (id, created_at, section_ids, section_labels, system_prompt, status, output, error) "
                "VALUES (?, ?, ?, ?, ?, ?, '', '')",
                (
                    score_id,
                    now,
                    json.dumps(section_ids, ensure_ascii=False),
                    json.dumps(section_labels, ensure_ascii=False),
                    system_prompt,
                    status,
                ),
            )
            self._conn.commit()
        return self.get_score(score_id) or {}

    def update_score(
        self,
        score_id: str,
        *,
        status: str,
        output: str = "",
        error: str = "",
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            self._conn.execute(
                "UPDATE scores SET status = ?, output = ?, error = ? WHERE id = ?",
                (status, output[:4000], error[:2000], score_id),
            )
            self._conn.commit()
        return self.get_score(score_id)

    def get_score(self, score_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM scores WHERE id = ?", (score_id,)
            ).fetchone()
        return _score_row_to_dict(row)

    def list_scores(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM scores ORDER BY created_at ASC"
            ).fetchall()
        return [item for item in (_score_row_to_dict(row) for row in rows) if item]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class ArenaMeetingArchive:
    def __init__(self, directory: Path = ARENA_MEETINGS_DIR) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, meeting_no: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        key = _arena_meeting_key(meeting_no)
        if not key:
            return None
        sections = payload.get("sections") if isinstance(payload, dict) else []
        if not isinstance(sections, list) or not sections:
            return None
        contents = payload.get("contents") if isinstance(payload, dict) else []
        if not isinstance(contents, list):
            contents = []
        data = {
            "meeting_no": str(meeting_no or "").strip(),
            "meeting_key": key,
            "updated_at": utc_now().isoformat(),
            "sections": sections,
            "contents": contents,
        }
        self._path_for_key(key).write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return data

    def load(self, meeting_no: str) -> Optional[Dict[str, Any]]:
        key = _arena_meeting_key(meeting_no)
        if not key:
            return None
        path = self._path_for_key(key)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None

    def restore_to_store(self, meeting_no: str, store: ArenaStore) -> Dict[str, Any]:
        try:
            data = self.load(meeting_no)
        except Exception as exc:
            return {"restored": 0, "error": f"{type(exc).__name__}: {exc}"}
        if not data:
            return {"restored": 0}
        sections = data.get("sections") if isinstance(data.get("sections"), list) else []
        contents = data.get("contents") if isinstance(data.get("contents"), list) else []
        try:
            restored = store.import_sections(sections, contents)
        except Exception as exc:
            return {"restored": 0, "error": f"{type(exc).__name__}: {exc}"}
        return {
            "restored": restored,
            "updated_at": data.get("updated_at"),
        }

    def _path_for_key(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.directory / f"{digest}.json"


def _arena_meeting_key(meeting_no: str) -> str:
    return re.sub(r"[\s-]+", "", str(meeting_no or "")).strip()


arena_meeting_archive = ArenaMeetingArchive()


def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    return {key: row[key] for key in row.keys()}


def _score_row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    item = _row_to_dict(row)
    if item is None:
        return None
    for key in ("section_ids", "section_labels"):
        raw = item.get(key)
        try:
            item[key] = json.loads(raw) if raw else []
        except (TypeError, ValueError):
            item[key] = []
    return item
