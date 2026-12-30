"""Offline single-file interactive HTML Visual Report for geo-collector runs and fleets.

Pure Python standard library; zero external CDN/JS dependencies. Escapes all screen/app text
strictly (`html.escape`) because screen text is untrusted data.
"""
from __future__ import annotations

from datetime import datetime
import html
import json
import os
from pathlib import Path
from typing import Any

from .log_summary import _load_events, resolve_log_target, run_statistics
from .storage import read_json


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _fmt_ts(ts: float | int | None) -> str:
    if not isinstance(ts, (int, float)) or ts <= 0:
        return "-"
    return datetime.fromtimestamp(ts).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _rel_href(base_dir: Path, target: Path) -> str:
    try:
        rel = os.path.relpath(target.resolve(), base_dir.resolve())
        return Path(rel).as_posix()
    except ValueError:
        return target.resolve().as_uri()


def _collect_task_artifacts(run_dir: Path, entry: str, index: int) -> dict[str, Any]:
    debug = run_dir / "调试产物" / entry / f"{index:03d}"
    delivery = run_dir / "交付图片" / entry / f"{index:03d}"
    images: list[dict[str, str]] = []
    seams: list[dict[str, Any]] = []

    if delivery.is_dir():
        for png in sorted(delivery.rglob("*.png")):
            images.append({"label": f"交付/{png.name}", "path": str(png), "kind": "delivery"})

    if debug.is_dir():
        for sub_name, label in (
            ("submission/draft/screen.png", "发送草稿"),
            ("submission/confirmation/screen.png", "发送回执"),
            ("failure/screen.png", "异常现场"),
            ("failure.png", "异常截图"),
        ):
            cand = debug / sub_name
            if cand.is_file():
                images.append({"label": label, "path": str(cand), "kind": "debug"})
        for cap_dir in sorted(debug.glob("capture-*")):
            for seam_dir in sorted(cap_dir.glob("seam-*")):
                diag_file = seam_dir / "diagnostic.json"
                if not diag_file.is_file():
                    continue
                try:
                    diag = read_json(diag_file)
                except (OSError, ValueError):
                    continue
                prev_img = seam_dir / "previous.png"
                curr_img = seam_dir / "current.png"
                seams.append({
                    "code": diag.get("code"),
                    "scope": diag.get("scope"),
                    "expected_shift": diag.get("expected_shift"),
                    "details": diag.get("details") or {},
                    "media_regions": diag.get("media_regions") or [],
                    "previous": str(prev_img) if prev_img.is_file() else None,
                    "current": str(curr_img) if curr_img.is_file() else None,
                })
            first_obs = sorted(cap_dir.glob("*-first-frame/screen.png"))
            if first_obs:
                images.append({"label": "回答首帧", "path": str(first_obs[0]), "kind": "frame"})

    # Collect matching repair requests and agent takeover scenes.
    repairs_dir = run_dir / "调试产物" / "repairs"
    if repairs_dir.is_dir():
        for req_dir in sorted(repairs_dir.iterdir()):
            req_file = req_dir / "request.json"
            if not req_file.is_file():
                continue
            try:
                req = read_json(req_file)
            except (OSError, ValueError):
                continue
            if req.get("entry") != entry or req.get("question_index") != index:
                continue
            som = req_dir / "screen-som.png"
            raw = req_dir / "screen.png"
            img = som if som.is_file() else raw
            if img.is_file():
                images.append({
                    "label": f"接管/{req.get('step', 'repair')} ({req.get('status', '')})",
                    "path": str(img),
                    "kind": "repair",
                })

    return {"images": images, "seams": seams}


def _collect_agent_scenes(run_dir: Path) -> list[dict[str, str]]:
    agent_dir = run_dir / "调试产物" / "agent"
    if not agent_dir.is_dir():
        return []
    scenes = []
    for sub in sorted(agent_dir.iterdir()):
        if not sub.is_dir():
            continue
        som = sub / "screen-som.png"
        raw = sub / "screen.png"
        img = som if som.is_file() else raw
        if img.is_file():
            scenes.append({"label": sub.name, "path": str(img), "annotated": str(som.is_file())})
    return scenes


def _render_single_run_html(run_dir: Path, out_file: Path) -> tuple[str, dict[str, Any]]:
    root = run_dir / "调试产物"
    state = read_json(root / "run.json")
    events = _load_events(root / "events.jsonl")
    try:
        stats = run_statistics(run_dir)
    except Exception:
        stats = {}
    tasks = state.get("tasks") or []
    events_by_task: dict[tuple[str, int], list[dict]] = {}
    for ev in events:
        key = (str(ev.get("entry") or ""), int(ev.get("question_index") or 0))
        events_by_task.setdefault(key, []).append(ev)

    total = len(tasks)
    complete_tasks = [t for t in tasks if t.get("status") == "complete"]
    failed_tasks = [t for t in tasks if t.get("status") == "failed"]
    paused_tasks = [t for t in tasks if t.get("status") == "needs_repair"]
    by_entry = stats.get("by_entry") or {}
    no_handoff = sum(int(v.get("completed_without_handoff") or 0) for v in by_entry.values()) if by_entry else 0
    auto_rate = round(no_handoff / len(complete_tasks) * 100.0, 1) if complete_tasks else 0.0
    total_reuses = sum(len(t.get("verified_reuses") or ()) for t in complete_tasks)
    agent_requests = int(state.get("agent_requests") or 0)
    host_interventions = sum(int(t.get("host_interventions") or 0) for t in tasks)
    user_assists = sum(int(t.get("user_assists") or 0) for t in tasks)

    base_dir = out_file.parent
    entry_rows_html = []
    for entry_name, row in sorted(by_entry.items()):
        med = row.get("median_uninterrupted_seconds")
        med_str = f"{med:.1f}s" if isinstance(med, (int, float)) else "-"
        entry_rows_html.append(
            "<tr>"
            f"<td><code>{_esc(entry_name)}</code></td>"
            f"<td>{_esc(row.get('tasks', 0))}</td>"
            f"<td>{_esc(row.get('captured', 0))}</td>"
            f"<td>{_esc(row.get('entry_not_found', 0))}</td>"
            f"<td>{_esc(row.get('completed_without_handoff'))}</td>"
            f"<td>{_esc(row.get('agent_requests'))}</td>"
            f"<td>{_esc(row.get('saved_rule_reuses', 0))}</td>"
            f"<td>{_esc(med_str)}</td>"
            "</tr>"
        )

    task_cards_html = []
    for task in tasks:
        entry = str(task.get("entry") or "")
        index = int(task.get("index") or 0)
        status = str(task.get("status") or "pending")
        phase = str(task.get("phase") or "start")
        outcome = str(task.get("outcome") or "-")
        sub_status = str((task.get("submission") or {}).get("status") or "-")
        q_text = str(task.get("text") or "")
        err = str(task.get("error") or "")
        reuses = task.get("verified_reuses") or []
        t_events = events_by_task.get((entry, index), [])
        artifacts = _collect_task_artifacts(run_dir, entry, index)

        badge_cls = {
            "complete": "ok",
            "needs_repair": "warn",
            "failed": "err",
        }.get(status, "muted")

        thumbs = []
        for img in artifacts["images"]:
            href = _rel_href(base_dir, Path(img["path"]))
            thumbs.append(
                f'<figure class="thumb {img["kind"]}">'
                f'<a href="{_esc(href)}" target="_blank"><img loading="lazy" src="{_esc(href)}" alt="{_esc(img["label"])}"/></a>'
                f'<figcaption>{_esc(img["label"])}</figcaption></figure>'
            )

        seams_html = []
        for s in artifacts["seams"]:
            det = s.get("details") or {}
            prev_h = _rel_href(base_dir, Path(s["previous"])) if s.get("previous") else ""
            curr_h = _rel_href(base_dir, Path(s["current"])) if s.get("current") else ""
            seams_html.append(
                '<div class="seam-box">'
                f'<div><strong>Seam { _esc(s.get("code")) }</strong> (scope={_esc(s.get("scope"))}, '
                f'suspected_dynamic_media={_esc(det.get("suspected_dynamic_media"))}, '
                f'diff_bbox={_esc(det.get("diff_bbox"))}, outside_diff_mean={_esc(det.get("outside_diff_mean"))}, '
                f'band_errors={_esc(det.get("band_errors"))})</div>'
                '<div class="seam-pair">'
                + (f'<figure class="thumb"><a href="{_esc(prev_h)}" target="_blank"><img loading="lazy" src="{_esc(prev_h)}"/></a><figcaption>previous</figcaption></figure>' if prev_h else "")
                + (f'<figure class="thumb"><a href="{_esc(curr_h)}" target="_blank"><img loading="lazy" src="{_esc(curr_h)}"/></a><figcaption>current</figcaption></figure>' if curr_h else "")
                + "</div></div>"
            )

        ev_rows = []
        for ev in t_events[-40:]:
            sec = ev.get("seconds")
            sec_s = f"{sec:.2f}s" if isinstance(sec, (int, float)) else ""
            ev_rows.append(
                f'<tr><td>{_esc(_fmt_ts(ev.get("time")))}</td>'
                f'<td><code>{_esc(ev.get("event"))}</code></td>'
                f'<td>{_esc(sec_s)}</td>'
                f'<td><code>{_esc(json.dumps({k: v for k, v in ev.items() if k not in {"time", "event", "entry", "question_index", "seconds"}}, ensure_ascii=False)[:180])}</code></td></tr>'
            )

        reuse_tags = " ".join(
            f'<span class="pill ok">{_esc(r.get("source", "rule"))}:{_esc(r.get("step") or r.get("mask_id"))}</span>'
            for r in reuses
        )
        open_attr = " open" if status in {"failed", "needs_repair"} else ""
        task_cards_html.append(
            f'<details class="task-card"{open_attr}>'
            f'<summary><span class="pill {badge_cls}">{_esc(status)}</span> '
            f'<code>{_esc(entry)}/{index:03d}</code> '
            f'<span class="qtext">{_esc(q_text[:90])}</span> '
            f'<span class="meta">phase={_esc(phase)} | outcome={_esc(outcome)} | send={_esc(sub_status)}</span></summary>'
            '<div class="task-body">'
            + (f'<div class="err-banner">{_esc(err)}</div>' if err else "")
            + (f'<div class="reuses">已验证复用：{reuse_tags}</div>' if reuse_tags else "")
            + (f'<div class="filmstrip">{"".join(thumbs)}</div>' if thumbs else "")
            + "".join(seams_html)
            + (
                '<details class="events-box"><summary>事件时间线（最近 '
                f'{len(ev_rows)} 条 / 共 {len(t_events)} 条）</summary>'
                '<table class="ev-table"><thead><tr><th>时间</th><th>事件</th><th>耗时</th><th>摘要</th></tr></thead>'
                f'<tbody>{"".join(ev_rows)}</tbody></table></details>'
                if ev_rows else ""
            )
            + "</div></details>"
        )

    agent_scenes = _collect_agent_scenes(run_dir)
    agent_strip = "".join(
        f'<figure class="thumb repair"><a href="{_esc(_rel_href(base_dir, Path(s["path"])))} " target="_blank">'
        f'<img loading="lazy" src="{_esc(_rel_href(base_dir, Path(s["path"])))}"/></a>'
        f'<figcaption>{_esc(s["label"])}</figcaption></figure>'
        for s in agent_scenes[-24:]
    )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>geo-collector Visual Report — {_esc(run_dir.name)}</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f8fafc; --border:#334155; --ok:#22c55e; --warn:#f59e0b; --err:#ef4444; --accent:#38bdf8; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
  main {{ max-width:1280px; margin:0 auto; padding:24px; }}
  h1,h2 {{ margin:0 0 12px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:20px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:24px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .kpi .v {{ font-size:24px; font-weight:700; color:var(--accent); }}
  .kpi .l {{ font-size:12px; color:var(--muted); }}
  table {{ width:100%; border-collapse:collapse; margin-bottom:24px; background:var(--card); border-radius:8px; overflow:hidden; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; font-size:13px; }}
  th {{ background:#0b1220; color:var(--muted); }}
  .task-card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; margin-bottom:12px; overflow:hidden; }}
  .task-card > summary {{ padding:12px 16px; cursor:pointer; display:flex; flex-wrap:wrap; align-items:center; gap:8px; }}
  .task-body {{ padding:12px 16px 16px; border-top:1px solid var(--border); }}
  .pill {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }}
  .pill.ok {{ background:rgba(34,197,94,.2); color:#86efac; }}
  .pill.warn {{ background:rgba(245,158,11,.2); color:#fde68a; }}
  .pill.err {{ background:rgba(239,68,68,.2); color:#fca5a5; }}
  .pill.muted {{ background:rgba(148,163,184,.2); color:#cbd5e1; }}
  .meta {{ color:var(--muted); font-size:12px; margin-left:auto; }}
  .err-banner {{ background:rgba(239,68,68,.15); border:1px solid rgba(239,68,68,.4); color:#fecaca; padding:8px 12px; border-radius:6px; margin-bottom:12px; font-size:13px; }}
  .filmstrip {{ display:flex; gap:10px; overflow-x:auto; padding:8px 0; }}
  .thumb {{ margin:0; flex:0 0 auto; width:150px; background:#0b1220; border:1px solid var(--border); border-radius:6px; padding:6px; }}
  .thumb img {{ width:100%; height:220px; object-fit:contain; display:block; background:#020617; }}
  .thumb figcaption {{ font-size:11px; color:var(--muted); margin-top:4px; word-break:break-all; }}
  .seam-box {{ background:#0b1220; border:1px solid var(--warn); border-radius:8px; padding:10px; margin:10px 0; font-size:12px; }}
  .seam-pair {{ display:flex; gap:12px; margin-top:8px; }}
  .events-box {{ margin-top:10px; }}
  .events-box > summary {{ cursor:pointer; color:var(--muted); font-size:12px; }}
  .ev-table td {{ font-size:11px; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; }}
</style>
</head>
<body>
<main>
  <h1>geo-collector 离线可视化执行报告</h1>
  <div class="sub">批次：<code>{_esc(run_dir)}</code> · 设备：<code>{_esc(state.get('serial') or '-')}</code> · 状态：<code>{_esc(state.get('status'))}</code> · 生成时间：{_esc(_fmt_ts(datetime.now().timestamp()))}</div>
  <section class="kpis">
    <div class="kpi"><div class="v">{len(complete_tasks)}/{total}</div><div class="l">完成题数</div></div>
    <div class="kpi"><div class="v">{auto_rate}%</div><div class="l">0-Token 自主完成率</div></div>
    <div class="kpi"><div class="v">{total_reuses}</div><div class="l">已验证规则/Playbook 复用</div></div>
    <div class="kpi"><div class="v">{agent_requests}</div><div class="l">Agent 接管请求</div></div>
    <div class="kpi"><div class="v">{host_interventions}</div><div class="l">宿主干预次数</div></div>
    <div class="kpi"><div class="v">{user_assists}</div><div class="l">人工协助次数</div></div>
    <div class="kpi"><div class="v">{len(paused_tasks)} / {len(failed_tasks)}</div><div class="l">暂停 / 失败题数</div></div>
  </section>
  <h2>入口汇总</h2>
  <table>
    <thead><tr><th>入口</th><th>题数</th><th>成功采集</th><th>无入口</th><th>0-Token 完成</th><th>接管请求</th><th>规则复用</th><th>中位耗时</th></tr></thead>
    <tbody>{"".join(entry_rows_html) or '<tr><td colspan="8">暂无统计</td></tr>'}</tbody>
  </table>
  {"<h2>Agent 接管轨迹（SoM 标注帧）</h2><div class='filmstrip'>" + agent_strip + "</div>" if agent_strip else ""}
  <h2>单题执行与视觉明细</h2>
  {"".join(task_cards_html)}
</main>
</body>
</html>
"""
    summary = {
        "mode": "single",
        "run_directory": str(run_dir),
        "report": str(out_file),
        "tasks": total,
        "complete": len(complete_tasks),
        "failed": len(failed_tasks),
        "needs_repair": len(paused_tasks),
        "autonomous_rate_pct": auto_rate,
        "saved_rule_reuses": total_reuses,
        "agent_requests": agent_requests,
    }
    return page, summary


def generate_report(
    target: Path | None = None,
    *,
    output: Path | None = None,
    captures_root: Path = Path("captures"),
) -> dict[str, Any]:
    """Generate a self-contained offline HTML Visual Report for a batch or fleet directory."""
    resolved = resolve_log_target(target, captures_root=captures_root)
    fleet_file = resolved / "fleet.json"
    if fleet_file.is_file():
        fleet_state = read_json(fleet_file)
        out_file = Path(output).resolve() if output else (resolved / "report.html").resolve()
        out_file.parent.mkdir(parents=True, exist_ok=True)
        device_links = []
        sub_reports = []
        for row in fleet_state.get("devices") or []:
            rdir = row.get("run_directory")
            sub_href = ""
            if isinstance(rdir, str) and (Path(rdir) / "调试产物" / "run.json").is_file():
                sub_out = Path(rdir).resolve() / "调试产物" / "report.html"
                sub_html, sub_meta = _render_single_run_html(Path(rdir).resolve(), sub_out)
                sub_out.write_text(sub_html, encoding="utf-8")
                sub_reports.append(sub_meta)
                sub_href = _rel_href(out_file.parent, sub_out)
            link_html = f'<a href="{_esc(sub_href)}">查看单机报告</a>' if sub_href else "-"
            device_links.append(
                "<tr>"
                f"<td><code>{_esc(row.get('serial'))}</code></td>"
                f"<td>{_esc(row.get('status'))}</td>"
                f"<td>{_esc(row.get('captured', 0))}</td>"
                f"<td>{_esc(row.get('entry_not_found', 0))}</td>"
                f"<td>{link_html}</td>"
                "</tr>"
            )
        fleet_html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/><title>geo-collector Fleet Report — {_esc(resolved.name)}</title>
<style>body{{font-family:-apple-system,sans-serif;background:#0f172a;color:#f8fafc;padding:24px;}}table{{width:100%;border-collapse:collapse;background:#1e293b;}}th,td{{padding:10px;border-bottom:1px solid #334155;text-align:left;}}a{{color:#38bdf8;}}</style>
</head><body><h1>多机批次可视化报告：{_esc(resolved.name)}</h1>
<p>状态：<code>{_esc(fleet_state.get('status'))}</code> · 设备数：{len(fleet_state.get('devices') or [])}</p>
<table><thead><tr><th>设备</th><th>状态</th><th>采集成功</th><th>无入口</th><th>明细报告</th></tr></thead>
<tbody>{"".join(device_links)}</tbody></table></body></html>"""
        out_file.write_text(fleet_html, encoding="utf-8")
        return {
            "mode": "fleet",
            "fleet_directory": str(resolved),
            "report": str(out_file),
            "device_reports": len(sub_reports),
        }

    out_file = Path(output).resolve() if output else (resolved / "调试产物" / "report.html").resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    html_text, summary = _render_single_run_html(resolved, out_file)
    out_file.write_text(html_text, encoding="utf-8")
    return summary
