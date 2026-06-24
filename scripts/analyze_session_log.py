#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
SESSIONS_DIR = ROOT / "data" / "sessions"
ZERO_24K_100MS_SHA256 = hashlib.sha256(b"\x00" * 4800).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze InsightTalk session events.jsonl.")
    parser.add_argument(
        "target",
        nargs="?",
        help="session_id, events.jsonl path, or omitted for latest session",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=8,
        help="number of top outliers to print",
    )
    args = parser.parse_args()

    path = resolve_events_path(args.target)
    events = load_events(path)
    if not events:
        raise SystemExit(f"No events found: {path}")

    report(path, events, top=max(1, args.top))
    return 0


def resolve_events_path(target: str | None) -> Path:
    if not target:
        candidates = sorted(SESSIONS_DIR.glob("*/events.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            raise SystemExit(f"No session logs found under {SESSIONS_DIR}")
        return candidates[0]

    path = Path(target)
    if path.exists():
        return path

    session_path = SESSIONS_DIR / target / "events.jsonl"
    if session_path.exists():
        return session_path

    raise SystemExit(f"Cannot find events.jsonl for target: {target}")


def load_events(path: Path) -> list[dict[str, Any]]:
    events = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return events


def report(path: Path, events: list[dict[str, Any]], *, top: int) -> None:
    print(f"Session log: {path}")
    print()
    print_session_summary(events)
    print_event_counts(events)
    print_feishu_downstream(events, top=top)
    print_doubao_upstream(events, top=top)
    print_doubao_tts(events, top=top)
    print_feishu_upstream(events, top=top)
    print_interrupts(events, top=top)
    print_recommendations(events)


def print_session_summary(events: list[dict[str, Any]]) -> None:
    first = events[0]
    last = events[-1]
    duration = ts_seconds(last["ts"]) - ts_seconds(first["ts"])
    session_start = first_event(events, "session.start")
    start_payload = first_event(events, "session.start_payload")

    print("== Session ==")
    print(f"session_id: {first.get('session_id', '')}")
    print(f"start/end: {first['ts']} -> {last['ts']} ({duration:.3f}s)")
    if session_start:
        data = session_start.get("data", {})
        print(f"meeting_no: {data.get('meeting_no', '')}")
        print(f"bridge: {json.dumps(data.get('bridge', {}), ensure_ascii=False)}")
    if start_payload:
        data = start_payload.get("data", {})
        dialog_extra = data.get("dialog", {}).get("extra", {})
        tts = data.get("tts", {})
        print(f"doubao_model: {dialog_extra.get('model', '')}")
        print(f"speaker: {tts.get('speaker', '')}")
    print()


def print_event_counts(events: list[dict[str, Any]]) -> None:
    counts = Counter(event.get("event", "") for event in events)
    errors = [
        event
        for event in events
        if "error" in event.get("event", "").lower()
        or "failed" in event.get("event", "").lower()
        or event.get("data", {}).get("protocol", {}).get("error_code")
    ]
    print("== Events ==")
    for name, count in counts.most_common(12):
        print(f"{name}: {count}")
    print(f"errors: {len(errors)}")
    for event in errors[:5]:
        print(f"  {event['ts']} {event.get('side')}.{event.get('event')} {compact(event.get('data', {}), 180)}")
    print()


def print_feishu_downstream(events: list[dict[str, Any]], *, top: int) -> None:
    rows = [event for event in events if event.get("event") == "audio.downstream.delta"]
    print("== Feishu Downstream: meeting -> glue ==")
    if not rows:
        print("unavailable")
        print()
        return

    pts = [row.get("data", {}).get("pts_ms") for row in rows]
    pts = [int(value) for value in pts if value is not None]
    pts_gaps = [pts[i] - pts[i - 1] for i in range(1, len(pts))]
    bad_pts = [(i, pts[i - 1], pts[i], gap) for i, gap in enumerate(pts_gaps, 1) if gap != 100]

    local_gaps = pair_gaps_ms(rows, lambda event: event["ts"])
    server_rows = [row for row in rows if row.get("data", {}).get("server_event", {}).get("created_at")]
    server_gaps = pair_gaps_ms(server_rows, lambda event: event["data"]["server_event"]["created_at"])
    silence = sum(
        1
        for row in rows
        if row.get("data", {})
        .get("server_event", {})
        .get("audio_downstream_delta", {})
        .get("delta_sha256")
        == ZERO_24K_100MS_SHA256
    )

    print(f"frames: {len(rows)}")
    print(f"bytes: {sorted_values(row.get('data', {}).get('bytes') for row in rows)}")
    print(f"duration_ms: {sorted_values(row.get('data', {}).get('duration_ms') for row in rows)}")
    if pts:
        print(f"pts: {pts[0]} -> {pts[-1]}, bad_gaps={len(bad_pts)}")
    print(f"silence/nonzero: {silence}/{len(rows) - silence}")
    print_stats("local_gap_ms", local_gaps)
    print_stats("server_created_gap_ms", server_gaps)
    print_outliers("local gap >120ms", local_gaps, rows, top=top, threshold=120)
    if server_rows:
        print_outliers("server gap >120ms", server_gaps, server_rows, top=top, threshold=120, server_time=True)
    print()


def print_doubao_upstream(events: list[dict[str, Any]], *, top: int) -> None:
    rows = [event for event in events if event.get("event") == "audio.upstream.send" and event.get("side") == "doubao"]
    print("== Doubao Upstream: glue -> doubao ASR ==")
    if not rows:
        print("unavailable: current log has no doubao audio.upstream.send trace")
        print()
        return

    print(f"frames: {len(rows)}")
    print(f"bytes: {sorted_values(row.get('data', {}).get('bytes') for row in rows)}")
    print(f"frame_ms: {sorted_values(row.get('data', {}).get('frame_ms') for row in rows)}")
    print_stats("event_gap_ms", pair_gaps_ms(rows, lambda event: event["ts"]))
    print_metric(rows, "scheduled_drift_ms")
    print_metric(rows, "send_cost_ms")
    print_metric(rows, "next_delay_ms")
    print_metric_outliers(rows, "send_cost_ms", top=top)
    print_metric_outliers(rows, "scheduled_drift_ms", top=top, abs_value=True)
    print()


def print_doubao_tts(events: list[dict[str, Any]], *, top: int) -> None:
    rows = [event for event in events if event.get("event") == "TTSResponse"]
    print("== Doubao TTS: doubao -> glue ==")
    if not rows:
        print("unavailable")
        print()
        return

    print(f"responses: {len(rows)}")
    print_metric(rows, "bytes")
    print_metric(rows, "frames_enqueued")
    print_metric(rows, "queued_frames")
    print_stats("event_gap_ms", pair_gaps_ms(rows, lambda event: event["ts"]))
    print_metric_outliers(rows, "queued_frames", top=top)
    print_top_tts_bins(rows, top=top)
    print()


def print_feishu_upstream(events: list[dict[str, Any]], *, top: int) -> None:
    rows = [event for event in events if event.get("event") == "audio.upstream.append" and event.get("side") == "feishu"]
    print("== Feishu Upstream: glue -> meeting playback ==")
    if not rows:
        print("unavailable: current log has no feishu audio.upstream.append trace")
        print()
        return

    print(f"frames: {len(rows)}")
    print(f"bytes: {sorted_values(row.get('data', {}).get('bytes') for row in rows)}")
    print(f"frame_ms: {sorted_values(row.get('data', {}).get('frame_ms') for row in rows)}")
    print_stats("event_gap_ms", pair_gaps_ms(rows, lambda event: event["ts"]))
    print_metric(rows, "queue_frames_after_get")
    print_metric(rows, "queue_wait_ms")
    print_metric(rows, "scheduled_drift_ms")
    print_metric(rows, "send_cost_ms")
    print_metric(rows, "next_delay_ms")
    print_metric_outliers(rows, "send_cost_ms", top=top)
    print_metric_outliers(rows, "scheduled_drift_ms", top=top, abs_value=True)
    print_metric_outliers(rows, "queue_wait_ms", top=top)
    print()


def print_interrupts(events: list[dict[str, Any]], *, top: int) -> None:
    detected = [event for event in events if event.get("event") == "interrupt.detected"]
    completed = [event for event in events if event.get("event") == "interrupt.completed"]
    legacy = [event for event in events if event.get("event") == "ASRInfo.interrupt"]
    dropped_frames = [number(event.get("data", {}).get("dropped_playback_frames")) for event in legacy]
    dropped_frames = [value for value in dropped_frames if value is not None]

    print("== Interrupts ==")
    print(f"detected/completed/legacy: {len(detected)}/{len(completed)}/{len(legacy)}")
    if dropped_frames:
        print_stats("legacy_dropped_frames", dropped_frames)
        print(f"legacy_dropped_ms_total: {sum(dropped_frames) * 20:.0f}")
    if completed:
        print_metric(completed, "dropped_playback_ms")
        print_metric(completed, "feishu_clear_cost_ms")
        print_metric(completed, "doubao_interrupt_cost_ms")
        print_metric(completed, "total_interrupt_cost_ms")
        print_metric_outliers(completed, "total_interrupt_cost_ms", top=top)
    print()


def print_recommendations(events: list[dict[str, Any]]) -> None:
    print("== Next checks ==")
    notes = []

    feishu_append = [event for event in events if event.get("event") == "audio.upstream.append" and event.get("side") == "feishu"]
    doubao_send = [event for event in events if event.get("event") == "audio.upstream.send" and event.get("side") == "doubao"]
    if not feishu_append:
        notes.append("Run one new session with this trace build; current log cannot prove Feishu append pacing.")
    if not doubao_send:
        notes.append("Run one new session with this trace build; current log cannot prove Doubao input pacing.")

    downstream = [event for event in events if event.get("event") == "audio.downstream.delta"]
    local_gaps = pair_gaps_ms(downstream, lambda event: event["ts"])
    if local_gaps and max(local_gaps) > 200:
        notes.append(f"Feishu downstream has wall-clock jitter max={max(local_gaps):.1f}ms; correlate with TTS/append outliers.")

    if feishu_append:
        frame_ms = first_number(feishu_append, "frame_ms") or 20
        send_cost = metric_values(feishu_append, "send_cost_ms")
        drift = [abs(value) for value in metric_values(feishu_append, "scheduled_drift_ms")]
        queue_wait = metric_values(feishu_append, "queue_wait_ms")
        if percentile(send_cost, 95) > frame_ms:
            notes.append("Feishu append p95 send_cost is above one frame; try 40/60/100ms output frames or reduce event-loop contention.")
        if percentile(drift, 95) > frame_ms:
            notes.append("Feishu append p95 drift is above one frame; inspect event-loop blocking and WebSocket send latency.")
        if max_or_zero(queue_wait) > 10000:
            notes.append("Playback queue wait exceeds 10s; shorten agent replies or tune interruption/response length.")

    completed = [event for event in events if event.get("event") == "interrupt.completed"]
    if completed and percentile(metric_values(completed, "total_interrupt_cost_ms"), 95) > 300:
        notes.append("Interrupt completion p95 exceeds 300ms; inspect Feishu clear and Doubao ClientInterrupt costs separately.")

    if not notes:
        notes.append("No obvious trace-level blocker. Compare audio subjective issues against append send_cost/drift outliers.")

    for note in notes:
        print(f"- {note}")
    print()


def first_event(events: Iterable[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for event in events:
        if event.get("event") == name:
            return event
    return None


def pair_gaps_ms(rows: list[dict[str, Any]], ts_getter: Any) -> list[float]:
    gaps = []
    for prev, cur in zip(rows, rows[1:]):
        gaps.append((ts_seconds(ts_getter(cur)) - ts_seconds(ts_getter(prev))) * 1000)
    return gaps


def ts_seconds(value: str) -> float:
    value = value.replace("Z", "+00:00")
    if "." in value:
        head, tail = value.split(".", 1)
        tz_pos = len(tail)
        for marker in ("+", "-"):
            pos = tail.find(marker)
            if pos >= 0:
                tz_pos = min(tz_pos, pos)
        fraction = (tail[:tz_pos] + "000000")[:6]
        value = f"{head}.{fraction}{tail[tz_pos:]}"
    return datetime.fromisoformat(value).timestamp()


def sorted_values(values: Iterable[Any]) -> list[Any]:
    return sorted({value for value in values if value is not None})


def metric_values(rows: Iterable[dict[str, Any]], key: str) -> list[float]:
    values = []
    for row in rows:
        value = number(row.get("data", {}).get(key))
        if value is not None:
            values.append(value)
    return values


def first_number(rows: Iterable[dict[str, Any]], key: str) -> float | None:
    for row in rows:
        value = number(row.get("data", {}).get(key))
        if value is not None:
            return value
    return None


def number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def print_metric(rows: list[dict[str, Any]], key: str) -> None:
    print_stats(key, metric_values(rows, key))


def print_stats(name: str, values: list[float]) -> None:
    if not values:
        print(f"{name}: unavailable")
        return
    print(
        f"{name}: min={min(values):.3f} p50={percentile(values, 50):.3f} "
        f"mean={mean(values):.3f} p95={percentile(values, 95):.3f} "
        f"p99={percentile(values, 99):.3f} max={max(values):.3f}"
    )


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def print_outliers(
    title: str,
    gaps: list[float],
    rows: list[dict[str, Any]],
    *,
    top: int,
    threshold: float,
    server_time: bool = False,
) -> None:
    outliers = []
    for index, gap in enumerate(gaps, 1):
        if gap > threshold:
            prev = rows[index - 1]
            cur = rows[index]
            prev_data = prev.get("data", {})
            cur_data = cur.get("data", {})
            prev_ts = prev_data.get("server_event", {}).get("created_at") if server_time else prev.get("ts")
            cur_ts = cur_data.get("server_event", {}).get("created_at") if server_time else cur.get("ts")
            outliers.append((gap, prev_ts, cur_ts, prev_data.get("pts_ms"), cur_data.get("pts_ms")))
    if not outliers:
        print(f"{title}: none")
        return
    print(f"{title}:")
    for gap, prev_ts, cur_ts, prev_pts, cur_pts in sorted(outliers, reverse=True)[:top]:
        print(f"  gap={gap:.1f}ms {prev_ts} -> {cur_ts} pts={prev_pts}->{cur_pts}")


def print_metric_outliers(rows: list[dict[str, Any]], key: str, *, top: int, abs_value: bool = False) -> None:
    values = []
    for row in rows:
        value = number(row.get("data", {}).get(key))
        if value is None:
            continue
        score = abs(value) if abs_value else value
        values.append((score, value, row))
    if not values:
        return
    print(f"top {key}:")
    for _, value, row in sorted(values, key=lambda item: item[0], reverse=True)[:top]:
        data = row.get("data", {})
        bits = [
            f"{row.get('ts')} {key}={value:.3f}",
            f"frame_seq={data.get('frame_seq', '')}",
            f"queue={data.get('queue_frames_after_get', data.get('queued_frames', ''))}",
            f"reply_id={data.get('reply_id', '')}",
        ]
        print("  " + " ".join(bits))


def print_top_tts_bins(rows: list[dict[str, Any]], *, top: int) -> None:
    if not rows:
        return
    start = ts_seconds(rows[0]["ts"])
    bins: Counter[int] = Counter()
    for row in rows:
        sec = int(ts_seconds(row["ts"]) - start)
        bins[sec] += int(number(row.get("data", {}).get("bytes")) or 0)
    print("top tts bytes / 1s bin:")
    for sec, total in bins.most_common(top):
        print(f"  +{sec}s {total} bytes ({total / 1024:.1f} KiB)")


def max_or_zero(values: list[float]) -> float:
    return max(values) if values else 0.0


def compact(value: Any, limit: int) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


if __name__ == "__main__":
    raise SystemExit(main())
