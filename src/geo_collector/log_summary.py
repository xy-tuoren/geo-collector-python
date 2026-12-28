"""Compact, token-efficient execution log summarizer for Agent & human review."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
import platform
import statistics
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from .storage import read_json
from .tasks import intervention_counts


_NOISY_EVENTS = frozenset({
    "frame_settled",
    "product_images_ready",
    "question_top_not_confirmed",
    "submission_read_scroll",
    "products_end_probe",
})

_ISSUE_EVENTS = frozenset({
    "repair_requested",
    "step_failed",
    "binding_rejected",
    "answer_capture_failed",
    "question_incomplete",
    "question_failed_continued",
    "entry_quota_exhausted_skipped",
    "batch_stopped_consecutive_failures",
    "recovery_started",
    "recovery_dispatched",
    "guide_overlay_detected",
    "existing_products_drawer_detected",
    "product_seam_retry",
    "frame_settle_extended",
    "teach_action_failed",
    "teach_left_app",
})

_PROMOTE_EVENTS = frozenset({
    "rule_promoted",
    "flow_rule_promoted",
    "layout_rule_promoted",
    "profile_rule_promoted",
    "interrupt_rule_promoted",
    "lesson_promoted",
})


def _fmt_ts(ts: float | None) -> str | None:
    if not isinstance(ts, (int, float)):
        return None
    return datetime.fromtimestamp(ts).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _fmt_hms(ts: float | None) -> str | None:
    if not isinstance(ts, (int, float)):
        return None
    return datetime.fromtimestamp(ts).astimezone().strftime("%H:%M:%S")


def resolve_log_target(target: Path | None = None, *, captures_root: Path = Path("captures")) -> Path:
    """Resolve an explicit run/fleet directory or auto-pick the newest under captures/."""
    if target is not None:
        resolved = Path(target).resolve()
        if not ((resolved / "调试产物" / "run.json").is_file() or (resolved / "fleet.json").is_file()):
            raise ValueError(f"未找到有效批次或多机目录：{resolved}")
        return resolved
    base = Path(captures_root).resolve()
    if not base.is_dir():
        raise ValueError(f"未指定批次目录，且默认目录不存在：{base}")
    candidates: list[tuple[float, Path]] = []
    for child in base.iterdir():
        if not child.is_dir():
            continue
        run_json = child / "调试产物" / "run.json"
        events_file = child / "调试产物" / "events.jsonl"
        fleet_json = child / "fleet.json"
        if events_file.is_file():
            candidates.append((events_file.stat().st_mtime, child))
        elif run_json.is_file():
            candidates.append((run_json.stat().st_mtime, child))
        elif fleet_json.is_file():
            candidates.append((fleet_json.stat().st_mtime, child))
    if not candidates:
        raise ValueError(f"在 {base} 下未找到任何采集批次目录")
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _load_events(events_file: Path) -> list[dict]:
    if not events_file.is_file():
        return []
    rows = []
    with events_file.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if isinstance(row, dict) and "event" in row:
                    rows.append(row)
            except ValueError:
                continue
    return rows


def run_statistics(directory):
    """Count requests across retries, but count completed questions only once."""
    root = Path(directory) / "调试产物"
    state = read_json(root / "run.json")
    timings = {}
    durations = {}
    requests, resumed, restored = Counter(), Counter(), Counter()
    with (root / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            event, entry = row.get("event"), row.get("entry")
            if isinstance(row.get("seconds"), (int, float)):
                timings.setdefault(event, []).append(row["seconds"])
            if event == "repair_requested":
                requests[entry, row.get("question_index")] += 1
            elif event == "question_complete":
                durations[entry, row.get("question_index")] = row.get("uninterrupted_seconds")
            elif event == "goal_route_replayed" and row.get("resumed"):
                resumed[entry] += 1
            elif event == "restore_navigation":
                restored[entry] += 1
    tasks = state.get("tasks", [])
    counts = {(t["entry"], t["index"]): max(t.get("repair_requests", 0), requests[t["entry"], t["index"]])
              for t in tasks}
    accounted = bool(state.get("batch_id")) and sum(counts.values()) == state.get("agent_requests", 0)
    entries = {}
    samples = defaultdict(list)
    for task in tasks:
        entry = task["entry"]
        row = entries.setdefault(entry, {
            "tasks": 0, "captured": 0, "entry_not_found": 0, "agent_requests": 0,
            "completed_without_handoff": 0, "completed_after_handoff": 0,
            "host_interventions": 0, "user_assists": 0, "saved_rule_reuses": 0,
            "resumed_route_steps": resumed[entry], "automatic_restore_steps": restored[entry]})
        row["tasks"] += 1
        n = counts[entry, task["index"]]
        row["agent_requests"] += n
        for key in ("host_interventions", "user_assists"):
            row[key] += task.get(key, 0)
        if task.get("status") == "complete":
            row["entry_not_found" if task.get("outcome") == "entry_not_found" else "captured"] += 1
            row["saved_rule_reuses"] += len(task.get("verified_reuses", ()))
            assisted = n or task.get("host_interventions") or task.get("user_assists")
            row["completed_after_handoff" if assisted else "completed_without_handoff"] += 1
            elapsed = durations.get((entry, task["index"]))
            if (accounted and not assisted and task.get("outcome") == "captured"
                    and type(elapsed) in (float, int) and isfinite(elapsed) and elapsed >= 0):
                samples[entry].append(elapsed)
    for entry, row in entries.items():
        values = samples[entry]
        row["timed_captures"] = len(values)
        row["median_uninterrupted_seconds"] = round(statistics.median(values), 3) if values else None
        if not accounted:
            row.update(completed_without_handoff=None, completed_after_handoff=None, agent_requests=None)
    return {"timings": {key: {"samples": len(items), "median_seconds": round(statistics.median(items), 3)}
                        for key, items in timings.items()},
            **intervention_counts(state), "agent_requests": state.get("agent_requests", 0),
            "recovery_actions": len(state.get("recovery_actions", [])), "by_entry": entries}


def _compact_issue(row: dict) -> dict:
    item = {
        "time": _fmt_hms(row.get("time")),
        "event": row.get("event"),
    }
    if row.get("entry") is not None:
        item["entry"] = row["entry"]
    if row.get("question_index") is not None:
        item["index"] = row["question_index"]
    for key in ("step", "source", "action", "method", "probe"):
        if row.get(key) is not None:
            item[key] = row[key]
    for msg_key in ("error", "reason"):
        if row.get(msg_key):
            item[msg_key] = str(row[msg_key])[:180]
    if row.get("request"):
        item["request_id"] = Path(str(row["request"])).parent.name
    return item


def _task_timeline(events: list[dict], *, verbose: bool = False) -> list[dict]:
    """Build a compact milestone timeline for a single (entry, index) task."""
    timeline: list[dict] = []
    grouped_name = None
    grouped_count = 0
    grouped_seconds = 0.0
    grouped_start = None

    def flush_group():
        nonlocal grouped_name, grouped_count, grouped_seconds, grouped_start
        if grouped_name and grouped_count:
            entry = {"time": _fmt_hms(grouped_start), "event": f"{grouped_name} x{grouped_count}"}
            if grouped_seconds > 0:
                entry["seconds"] = round(grouped_seconds, 2)
            timeline.append(entry)
        grouped_name, grouped_count, grouped_seconds, grouped_start = None, 0, 0.0, None

    for row in events:
        ev = row.get("event", "")
        if not verbose and ev in _NOISY_EVENTS:
            continue
        if not verbose and ev in {"answer_frame_captured", "product_frame_captured"}:
            if grouped_name == ev:
                grouped_count += 1
                grouped_seconds += float(row.get("seconds") or 0.0)
            else:
                flush_group()
                grouped_name = ev
                grouped_count = 1
                grouped_seconds = float(row.get("seconds") or 0.0)
                grouped_start = row.get("time")
            continue
        flush_group()
        item: dict = {"time": _fmt_hms(row.get("time")), "event": ev}
        for key in ("step", "source", "revision", "outcome", "frames", "seams", "scrolls", "seconds", "method", "action"):
            if row.get(key) is not None:
                val = row[key]
                if key == "seams" and isinstance(val, list):
                    item["seams"] = len(val)
                elif key == "seconds" and isinstance(val, (int, float)):
                    item["seconds"] = round(val, 2)
                else:
                    item[key] = val
        for msg_key in ("error", "reason"):
            if row.get(msg_key):
                item[msg_key] = str(row[msg_key])[:160]
        timeline.append(item)
    flush_group()
    return timeline


def summarize_run_log(
    run_directory: Path,
    *,
    entry: str | None = None,
    index: int | None = None,
    issues_only: bool = False,
    tail: int | None = None,
    verbose: bool = False,
) -> dict:
    """Summarize a single batch directory's execution log without loading PNG/XML."""
    root = Path(run_directory).resolve()
    from .fleet import is_fleet_directory

    if is_fleet_directory(root):
        return summarize_fleet_log(
            root, entry=entry, index=index, issues_only=issues_only, tail=tail, verbose=verbose
        )

    state = read_json(root / "调试产物" / "run.json")
    events = _load_events(root / "调试产物" / "events.jsonl")

    active_seconds = 0.0
    paused_seconds = 0.0
    task_active: dict[tuple[str, int], float] = {}
    for prev, curr in zip(events, events[1:]):
        t0, t1 = prev.get("time"), curr.get("time")
        if not (isinstance(t0, (int, float)) and isinstance(t1, (int, float)) and t1 >= t0):
            continue
        dt = t1 - t0
        key = (str(curr.get("entry") or prev.get("entry") or ""), int(curr.get("question_index") or prev.get("question_index") or 0))
        if dt <= 60.0:
            active_seconds += dt
            if key[0] and key[1] > 0:
                task_active[key] = task_active.get(key, 0.0) + dt
        else:
            paused_seconds += dt

    started_ts = state.get("started_at") or (events[0].get("time") if events else None)
    finished_ts = state.get("finished_at") or (events[-1].get("time") if events else None)

    saved_reuses = 0
    promotions = 0
    timings_raw: dict[str, list[float]] = {}
    per_task_events: dict[tuple[str, int], list[dict]] = {}
    issues: list[dict] = []

    for row in events:
        ev = row.get("event", "")
        if isinstance(row.get("seconds"), (int, float)):
            timings_raw.setdefault(ev, []).append(float(row["seconds"]))
        if (ev in {"step_verified", "layout_rule_used"} and row.get("source") == "saved") or ev == "goal_route_replayed":
            saved_reuses += 1
        if ev in _PROMOTE_EVENTS:
            promotions += 1
        if ev in _ISSUE_EVENTS or ev in _PROMOTE_EVENTS or ev == "submission_confirmed_without_replay" or ev.endswith("_submission_confirmed_by_scroll"):
            if entry and row.get("entry") != entry:
                pass
            elif index is not None and row.get("question_index") != index:
                pass
            else:
                issues.append(_compact_issue(row))
        en, q_idx = row.get("entry"), row.get("question_index")
        if en and isinstance(q_idx, int):
            per_task_events.setdefault((en, q_idx), []).append(row)

    tasks_state = state.get("tasks", [])
    if state.get("batch_id"):
        saved_reuses = sum(len(t.get("verified_reuses", [])) for t in tasks_state if t.get("status") == "complete")
    captured = sum(1 for t in tasks_state if t.get("status") == "complete" and t.get("outcome") == "captured")
    not_found = sum(1 for t in tasks_state if t.get("status") == "complete" and t.get("outcome") == "entry_not_found")
    failed = sum(1 for t in tasks_state if t.get("status") == "failed")
    needs_repair = sum(1 for t in tasks_state if t.get("status") == "needs_repair")
    pending = len(tasks_state) - captured - not_found - failed - needs_repair

    result: dict = {
        "mode": state.get("mode", "batch"),
        "run_directory": str(root),
        "status": state.get("status", "unknown"),
        "serial": state.get("serial"),
        "started_at": _fmt_ts(started_ts),
        "finished_at": _fmt_ts(finished_ts) if state.get("status") == "complete" else None,
        "active_seconds": round(active_seconds, 1),
        "paused_seconds": round(paused_seconds, 1),
        "summary": {
            "total": len(tasks_state),
            "captured": captured,
            "entry_not_found": not_found,
            "pending": pending,
            "failed": failed,
            "needs_repair": needs_repair,
            "agent_requests": state.get("agent_requests", 0),
            **intervention_counts(state),
            "saved_rule_reuses": saved_reuses,
            "rules_promoted": promotions,
            "recovery_actions": len(state.get("recovery_actions", [])),
        },
        "timings_median_seconds": {
            k: round(statistics.median(v), 3)
            for k, v in timings_raw.items()
            if k in {"frame_settled", "answer_frame_captured", "product_frame_captured"} and v
        },
    }

    if not issues_only:
        task_rows = []
        for t in tasks_state:
            t_entry, t_idx = t.get("entry"), t.get("index")
            if entry and t_entry != entry:
                continue
            if index is not None and t_idx != index:
                continue
            t_evs = per_task_events.get((t_entry, t_idx), [])
            body_frames = sum(1 for r in t_evs if r.get("event") == "answer_frame_captured")
            # Frame 1 is initial top frame when answer_capture_complete records total frames.
            complete_ev = next((r for r in reversed(t_evs) if r.get("event") == "answer_capture_complete"), None)
            if complete_ev and isinstance(complete_ev.get("frames"), int):
                body_frames = complete_ev["frames"]
            prod_complete = next((r for r in reversed(t_evs) if r.get("event") == "products_capture_complete"), None)
            prod_frames = prod_complete["frames"] if prod_complete and isinstance(prod_complete.get("frames"), int) else sum(1 for r in t_evs if r.get("event") == "product_frame_captured")
            cit_expanded = any(r.get("event") == "citations_expanded" for r in t_evs)
            cit_details = sum(1 for r in t_evs if r.get("event") == "citation_detail_captured")
            repairs = [r.get("step") for r in t_evs if r.get("event") == "repair_requested"]
            notes = []
            if cit_expanded:
                notes.append("citations_expanded")
            if cit_details:
                notes.append(f"citation_details:{cit_details}")
            if any(r.get("event") == "guide_overlay_dismissed" for r in t_evs):
                notes.append("guide_dismissed")
            if any(r.get("event") == "product_horizontal_complete" for r in t_evs):
                notes.append("horizontal_carousel")
            for step_name in repairs:
                notes.append(f"repair:{step_name}")
            row_summary: dict = {
                "entry": t_entry,
                "index": t_idx,
                "question": str(t.get("text") or "")[:80],
                "status": t.get("status"),
                "outcome": t.get("outcome") or t.get("phase"),
                "active_seconds": round(task_active.get((t_entry, t_idx), 0.0), 1),
                "body_frames": body_frames,
                "product_frames": prod_frames,
            }
            if notes:
                row_summary["notes"] = notes
            if entry and index is not None:
                row_summary["timeline"] = _task_timeline(t_evs, verbose=verbose)
            task_rows.append(row_summary)
        result["tasks"] = task_rows

    result["issues"] = issues[-50:]

    if tail is not None and tail > 0:
        filtered = [r for r in events if (verbose or r.get("event") not in _NOISY_EVENTS)]
        if entry:
            filtered = [r for r in filtered if r.get("entry") == entry]
        if index is not None:
            filtered = [r for r in filtered if r.get("question_index") == index]
        result["tail"] = _task_timeline(filtered[-tail:], verbose=True)

    return result


def summarize_fleet_log(
    fleet_directory: Path,
    *,
    entry: str | None = None,
    index: int | None = None,
    issues_only: bool = False,
    tail: int | None = None,
    verbose: bool = False,
) -> dict:
    root = Path(fleet_directory).resolve()
    manifest = read_json(root / "fleet.json")
    workers = []
    totals = {
        "total": 0,
        "captured": 0,
        "entry_not_found": 0,
        "pending": 0,
        "failed": 0,
        "needs_repair": 0,
        "agent_requests": 0,
        "host_interventions": 0,
        "user_assists": 0,
        "saved_rule_reuses": 0,
        "rules_promoted": 0,
        "recovery_actions": 0,
    }
    all_issues = []
    for worker in manifest.get("workers", []):
        run_dir = worker.get("run_directory")
        if not run_dir or not (Path(run_dir) / "调试产物" / "run.json").is_file():
            workers.append({"serial": worker.get("serial"), "status": worker.get("status", "missing")})
            continue
        sub = summarize_run_log(
            Path(run_dir), entry=entry, index=index, issues_only=issues_only, tail=tail, verbose=verbose
        )
        for k in totals:
            totals[k] += int(sub["summary"].get(k, 0))
        for iss in sub.get("issues", []):
            all_issues.append({"serial": worker.get("serial"), **iss})
        workers.append(sub)
    return {
        "mode": "fleet",
        "fleet_directory": str(root),
        "status": manifest.get("status", "unknown"),
        "worker_count": len(manifest.get("workers", [])),
        "summary": totals,
        "issues": all_issues[-60:],
        "workers": workers,
    }


def _collect_batch_debug_files(batch_root: Path, *, include_images: bool = True) -> list[tuple[Path, str]]:
    """Select only high-signal logs, metadata, and error/handoff scenes (never normal frames or deliveries)."""
    debug_dir = batch_root / "调试产物"
    items: list[tuple[Path, str]] = []
    if not debug_dir.is_dir():
        return items

    for name in ("run.json", "events.jsonl", "screen.log"):
        path = debug_dir / name
        if path.is_file():
            items.append((path, f"调试产物/{name}"))

    repairs_dir = debug_dir / "repairs"
    if repairs_dir.is_dir():
        for path in sorted(repairs_dir.rglob("*")):
            if not path.is_file():
                continue
            if not include_images and path.suffix.lower() == ".png":
                continue
            items.append((path, path.relative_to(batch_root).as_posix()))

    # Include per-task failure diagnostics and tiny JSON outcome records, skipping capture-* frame folders.
    for entry_dir in sorted(debug_dir.iterdir()):
        if not entry_dir.is_dir() or entry_dir.name == "repairs":
            continue
        for task_dir in sorted(entry_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            for meta_name in ("answer.json", "entry-not-found.json", "failure.json", "failure.png"):
                if meta_name.endswith(".png") and not include_images:
                    continue
                meta_path = task_dir / meta_name
                if meta_path.is_file():
                    items.append((meta_path, meta_path.relative_to(batch_root).as_posix()))
            failure_dir = task_dir / "failure"
            if failure_dir.is_dir():
                for path in sorted(failure_dir.rglob("*")):
                    if not path.is_file():
                        continue
                    if not include_images and path.suffix.lower() == ".png":
                        continue
                    items.append((path, path.relative_to(batch_root).as_posix()))

    return items


def _collect_rule_store_files(rule_root: Path | None) -> list[tuple[Path, str]]:
    if not rule_root or not rule_root.is_dir():
        return []
    items: list[tuple[Path, str]] = []
    for name in ("rules.json", "lessons.json"):
        path = rule_root / name
        if path.is_file():
            items.append((path, f"rule_store/{name}"))
    return items


def export_log_bundle(
    run_directory: Path,
    output: Path | None = None,
    *,
    include_images: bool = True,
) -> dict:
    """Export a compact, shareable debug ZIP for developer troubleshooting."""
    from .fleet import is_fleet_directory
    from .setup import package_version

    root = Path(run_directory).resolve()
    fleet = is_fleet_directory(root)
    summary = summarize_run_log(root)

    if output is not None:
        target = Path(output).expanduser().resolve()
        if target.is_dir() or (not target.suffix and not target.exists() and str(output).endswith(("/", "\\"))):
            target.mkdir(parents=True, exist_ok=True)
            target = target / f"debug-{root.name}.zip"
        elif target.suffix.lower() != ".zip":
            target = target.with_suffix(".zip")
    else:
        target = root.parent / f"debug-{root.name}.zip"
    target.parent.mkdir(parents=True, exist_ok=True)

    prefix = f"{root.name}-debug"
    files_to_pack: list[tuple[Path, str]] = []
    rule_roots: list[Path] = []

    if fleet:
        manifest = read_json(root / "fleet.json")
        files_to_pack.append((root / "fleet.json", "fleet.json"))
        logs_dir = root / "logs"
        if logs_dir.is_dir():
            for path in sorted(logs_dir.iterdir()):
                if path.is_file():
                    files_to_pack.append((path, f"logs/{path.name}"))
        for worker in manifest.get("workers", []):
            w_dir = Path(worker["run_directory"]).resolve() if worker.get("run_directory") else None
            if not w_dir or not w_dir.is_dir():
                continue
            for src, rel in _collect_batch_debug_files(w_dir, include_images=include_images):
                files_to_pack.append((src, f"workers/{w_dir.name}/{rel}"))
            w_state_file = w_dir / "调试产物" / "run.json"
            if w_state_file.is_file():
                w_root = read_json(w_state_file).get("rule_root")
                if isinstance(w_root, str) and w_root:
                    rule_roots.append(Path(w_root).resolve())
    else:
        files_to_pack.extend(_collect_batch_debug_files(root, include_images=include_images))
        state = read_json(root / "调试产物" / "run.json")
        r_root = state.get("rule_root")
        if isinstance(r_root, str) and r_root:
            rule_roots.append(Path(r_root).resolve())

    seen_rules: set[Path] = set()
    for rr in rule_roots:
        if rr in seen_rules:
            continue
        seen_rules.add(rr)
        for src, rel in _collect_rule_store_files(rr):
            if len(seen_rules) > 1:
                rel = f"rule_store/{rr.name}_{Path(rel).name}"
            files_to_pack.append((src, rel))

    meta = {
        "exported_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z"),
        "cli_version": package_version(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "source_name": root.name,
        "mode": "fleet" if fleet else "batch",
        "include_images": include_images,
        "file_count": len(files_to_pack) + 2,
    }

    with tempfile.TemporaryDirectory(dir=target.parent) as tmp_dir:
        tmp_zip = Path(tmp_dir) / target.name
        with ZipFile(tmp_zip, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr(f"{prefix}/meta.json", json.dumps(meta, ensure_ascii=False, indent=2))
            archive.writestr(f"{prefix}/summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
            for src, rel in files_to_pack:
                if src.is_file():
                    archive.write(src, f"{prefix}/{rel}")
        tmp_zip.replace(target)

    size_bytes = target.stat().st_size
    return {
        "status": "exported",
        "bundle": str(target),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 2),
        "files": meta["file_count"],
        "include_images": include_images,
        "source": str(root),
        "summary": summary["summary"],
        "issue_count": len(summary.get("issues", [])),
    }
