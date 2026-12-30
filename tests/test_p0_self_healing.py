"""Comprehensive tests for P0 self-healing, SoM/ref grounding, cross-task media_masks,
device raw screencap, store caching, OCR singleton, fleet circuit breaker, and offline HTML report."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import pytest

from geo_collector import cli, device as device_mod, fleet
from geo_collector.actions import guard_dispatch
from geo_collector.agent_session import AgentTakeoverSession
from geo_collector.capture_verify import verify_capture_images
from geo_collector.device import Observation, decode_raw_screencap
from geo_collector.handoff import build_handoff, freeze_scene, frozen_table, handoff_summary
from geo_collector.lessons import LessonStore
from geo_collector.mcp_server import CollectorMCPServer
from geo_collector.playbook import PlaybookStore
from geo_collector.recovery import NeedsRepair, StepEngine, save_observation
from geo_collector.report import generate_report
from geo_collector.rules import LocateError, RuleStore
from geo_collector.som import build_interactive_refs, render_som_image
from geo_collector.storage import read_json, write_json
from geo_collector.tasks import activate, bind_tasks, save_run
from test_capture import FakeDevice, fast_capture
from test_doubao import DOUBAO_PKG, H, W, _base_doubao_nodes, _make_obs, _node, _toolbar_nodes
from test_images import png, texture


# ---------------------------------------------------------------------------
# 1. Send-Button Self-Healing (Unblocking Redesigned Send Icons Safely)
# ---------------------------------------------------------------------------

def _redesigned_doubao_obs(*, draft: str, include_builtin_send: bool = False, extra_nodes=(), sent_text: str | None = None):
    nodes = [
        _node("title_container", cls="android.widget.FrameLayout", bounds=(0, 40, W, 130)),
        _node("message_list", cls="androidx.recyclerview.widget.RecyclerView", bounds=(0, 130, W, 1040), scrollable=True),
        _node("input_text", text=draft, cls="android.widget.EditText", bounds=(60, 1070, 420, 1170), clickable=True, focused=not sent_text),
    ]
    if not sent_text:
        nodes.append(_node("larus_mode_switch_welcome_title", text="有什么我能帮你的吗？", cls="android.widget.TextView", bounds=(100, 420, 440, 480)))
    if include_builtin_send:
        nodes.append(_node("action_send", desc="发送", cls="android.widget.ImageView", bounds=(455, 1088, 520, 1152), clickable=True))
    else:
        # App redesigned its send button: completely new obfuscated ID and pure icon (no text/desc).
        nodes.append(_node("paper_plane_v2", text="", desc="", cls="android.widget.ImageView", bounds=(455, 1088, 520, 1152), clickable=True))
    nodes.extend(extra_nodes)
    if sent_text:
        nodes.append(_node("", text=sent_text, cls="android.widget.TextView", bounds=(210, 220, 515, 290), clickable=True))
    im = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(im)
    # Draw high-contrast icon on redesigned send button (455..520, 1088..1152)
    draw.ellipse((460, 1092, 515, 1148), fill=(25, 118, 210), outline="black", width=2)
    draw.polygon([(475, 1110), (505, 1120), (475, 1132)], fill="white")
    if sent_text:
        draw.rectangle((210, 220, 515, 290), fill=(30, 120, 240))
    return _make_obs(nodes, image=im)


def test_send_button_self_healing_allows_redesigned_icon_and_blocks_unsafe_targets(tmp_path):
    store = RuleStore(tmp_path / "rules")
    question = "儿童发热38.5度怎么处理？"
    task = {"entry": "doubao", "index": 1, "text": question, "phase": "input", "status": "running"}
    state = {"mode": "batch", "entry": "doubao", "index": 1, "phase": "input",
             "entries": ["doubao"], "questions": [{"index": 1, "text": question}], "tasks": [task]}

    # 1) Redesigned pure-icon send button (when built-in send_defaults fail) passes guard_dispatch!
    obs = _redesigned_doubao_obs(
        draft=question,
        include_builtin_send=False,
        extra_nodes=(
            _node("btn_clear", desc="清空", cls="android.widget.ImageView", bounds=(425, 1090, 452, 1148), clickable=True),
            _node("btn_buy", text="立即购买", cls="android.widget.Button", bounds=(455, 1000, 530, 1060), clickable=True),
        ),
    )
    guard_dispatch("doubao.send", (488, 1120), obs, state, store.assets)

    # 2) Unsafe adjacent controls MUST be hard-rejected!
    with pytest.raises(LocateError):
        guard_dispatch("doubao.send", (438, 1120), obs, state, store.assets)  # 清空
    with pytest.raises(LocateError):
        guard_dispatch("doubao.send", (490, 1030), obs, state, store.assets)  # 立即购买
    with pytest.raises(LocateError):
        guard_dispatch("doubao.send", (200, 1120), obs, state, store.assets)  # inside EditText!
    with pytest.raises(LocateError):
        guard_dispatch("doubao.send", (490, 700), obs, state, store.assets)   # blank whitespace far from composer!

    # 3) Mismatched draft text MUST be rejected!
    obs_wrong_draft = _redesigned_doubao_obs(draft="别的草稿", include_builtin_send=False)
    with pytest.raises(LocateError):
        guard_dispatch("doubao.send", (488, 1120), obs_wrong_draft, state, store.assets)

    # 4) When built-in send_defaults STILL works, clicking a different non-send icon MUST be rejected!
    obs_with_builtin = _redesigned_doubao_obs(
        draft=question,
        include_builtin_send=True,
        extra_nodes=(_node("random_icon", text="", desc="", cls="android.widget.ImageView", bounds=(422, 1088, 452, 1152), clickable=True),),
    )
    with pytest.raises(LocateError):
        guard_dispatch("doubao.send", (435, 1120), obs_with_builtin, state, store.assets)
    # Clicking the real built-in send button still succeeds.
    guard_dispatch("doubao.send", (488, 1120), obs_with_builtin, state, store.assets)


def test_agent_dispatch_send_heals_redesigned_send_button_via_ref_and_replays_zero_token(tmp_path):
    store = RuleStore(tmp_path / "rules")
    question = "布洛芬和对乙酰氨基酚可以交替吃吗？"

    class RedesignedSendPhone:
        serial = "phone-send-heal"

        def __init__(self, q: str):
            self.q = q
            self.sent = False
            self.taps = []

        def observe(self, ocr=False):
            if self.sent:
                return _redesigned_doubao_obs(draft="发消息或按住说话...", include_builtin_send=False, sent_text=self.q)
            return _redesigned_doubao_obs(draft=self.q, include_builtin_send=False)

        def recognize(self, obs):
            return obs.texts

        def tap(self, point, expected_package):
            assert expected_package == DOUBAO_PKG
            self.taps.append(point)
            if 455 <= point[0] <= 520 and 1088 <= point[1] <= 1152:
                self.sent = True

    phone1 = RedesignedSendPhone(question)
    run_dir1 = tmp_path / "run1"
    task1 = {"entry": "doubao", "index": 1, "text": question, "phase": "input", "status": "running"}
    state1 = {"mode": "batch", "entries": ["doubao"], "questions": [{"index": 1, "text": question}],
              "tasks": [task1], "cursor": 0, "status": "running", "rule_root": str(store.root)}
    bind_tasks(state1, phone1.serial, new=True)
    activate(state1, task1)
    save_run(run_dir1, state1)

    session = AgentTakeoverSession(phone1, store, run_dir1, state1)
    obs_res = session.observe()
    send_ctrl = next(c for c in obs_res["page"]["controls"] if str(c.get("resource_id") or "").endswith("paper_plane_v2"))
    assert send_ctrl["ref"].startswith("e")
    assert Path(obs_res["annotated_screenshot"]).is_file()

    # Self-heal dispatch via short handle ref!
    res = session.dispatch_send(ref=send_ctrl["ref"])
    assert res["dispatched"] is True and res["confirmed"] is True
    assert res["resolved_target"]["value"] == f"{DOUBAO_PKG}:id/paper_plane_v2"
    assert len(phone1.taps) == 1

    # Promote after task acceptance -> rule stored in RuleStore.
    task1.update(phase="publishing", acceptance_sha256="ok")
    session.engine.commit_flows({"outcome": "captured"})
    assert store.get(DOUBAO_PKG, "doubao.send", entry="doubao") is not None

    # Question 2 runs autonomously at 0-token reusing the promoted send rule!
    q2 = "阿莫西林空腹吃还是饭后吃？"
    phone2 = RedesignedSendPhone(q2)
    run_dir2 = tmp_path / "run2"
    task2 = {"entry": "doubao", "index": 1, "text": q2, "phase": "input", "status": "running"}
    state2 = {"mode": "batch", "entries": ["doubao"], "questions": [{"index": 1, "text": q2}],
              "tasks": [task2], "cursor": 0, "status": "running", "rule_root": str(store.root)}
    bind_tasks(state2, phone2.serial, new=True)
    activate(state2, task2)
    save_run(run_dir2, state2)
    engine2 = StepEngine(phone2, store, run_dir2, state2)
    engine2.send_question(task2, lambda: engine2.observe())
    assert phone2.sent is True and len(phone2.taps) == 1
    assert state2.get("agent_requests", 0) == 0


# ---------------------------------------------------------------------------
# 2. SoM Visual Overlay, Short Handles (`ref`), Pure Icons, Triage & MCP Lock
# ---------------------------------------------------------------------------

def test_som_refs_pure_icon_triage_lessons_and_mcp_lock(tmp_path):
    store = RuleStore(tmp_path / "rules")
    LessonStore(store.root).add({
        "entry": "doubao",
        "package": DOUBAO_PKG,
        "step": "doubao.new_session",
        "strategy": "explore_nav",
        "note": "新版豆包左上角是纯图标新建按钮",
        "source": "agent",
    })

    # Scene with NO new-chat XML node, only a crisp drawn '+' pure canvas icon at (95, 85)!
    nodes = _base_doubao_nodes(include_new_btn=False) + _toolbar_nodes()
    im = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(im)
    draw.rectangle((72, 62, 118, 108), outline="black", width=3)
    draw.line((82, 85, 108, 85), fill="blue", width=4)
    draw.line((95, 72, 95, 98), fill="blue", width=4)
    obs = _make_obs(nodes, image=im)
    orig_sha = hashlib.sha256(obs.png).hexdigest()

    items = build_interactive_refs(obs)
    assert any(item["ref"].startswith("e") for item in items)
    icon_items = [item for item in items if item["ref"].startswith("ic")]
    assert icon_items, "pure canvas icon should be assigned an icN ref"
    som_png = render_som_image(obs.png, items)
    assert som_png.startswith(b"\x89PNG\r\n\x1a\n") and som_png != obs.png

    class IconPhone:
        serial = "phone-som"
        def __init__(self):
            self.opened = False
        def observe(self, ocr=False):
            if self.opened:
                n2 = _base_doubao_nodes(include_new_btn=False) + [
                    _node("larus_mode_switch_welcome_title", text="有什么我能帮你的吗？", cls="android.widget.TextView", bounds=(100, 420, 440, 480))
                ]
                return _make_obs(n2, image=im)
            return obs
        def recognize(self, o):
            return o.texts
        def tap(self, point, expected_package):
            if 60 <= point[0] <= 130 and 50 <= point[1] <= 120:
                self.opened = True

    phone = IconPhone()
    run_dir = tmp_path / "som_run"
    task = {"entry": "doubao", "index": 1, "text": "测试", "phase": "open", "status": "running"}
    state = {"mode": "batch", "entries": ["doubao"], "questions": [{"index": 1, "text": "测试"}],
             "tasks": [task], "cursor": 0, "status": "running", "rule_root": str(store.root)}
    bind_tasks(state, phone.serial, new=True)
    activate(state, task)
    save_run(run_dir, state)

    from geo_collector.platforms import doubao
    engine = StepEngine(phone, store, run_dir, state)
    with pytest.raises(NeedsRepair):
        doubao.open(engine, task)

    # handoff_summary generates screen-som.png without invalidating frozen_table hashes!
    hs = handoff_summary(run_dir)
    assert hs.get("annotated_screenshot") and Path(hs["annotated_screenshot"]).is_file()
    req_path = Path(hs["request"])
    frozen_table(read_json(req_path), req_path.parent)  # Must still pass SHA256 verification!

    # MCP observe returns annotated image by default, triage, prior_lessons, and icN ref.
    server = CollectorMCPServer(phone, store, run_dir)
    obs_resp = server.call_tool("phone_observe", {"include_image": True, "annotated": True})
    assert obs_resp["isError"] is False and len(obs_resp["content"]) == 2
    obs_payload = json.loads(obs_resp["content"][0]["text"])
    assert obs_payload["triage"]["failure_class"] == "ui_drift"
    assert obs_payload["prior_lessons"] and "纯图标" in obs_payload["prior_lessons"][0]["note"]
    assert hashlib.sha256(Path(obs_payload["screenshot"]).read_bytes()).hexdigest() == orig_sha
    assert Path(obs_payload["annotated_screenshot"]).is_file()
    ic_ref = next(c["ref"] for c in obs_payload["page"]["controls"] if c.get("icon"))

    # If an offline repair response.json is staged concurrently, MCP mutating tool MUST reject it under claim_request!
    resp_file = req_path.parent / "response.json"
    write_json(resp_file, {"request_id": "staged"})
    with pytest.raises(ValueError, match="已提交修复方案"):
        server.call_tool("phone_tap", {"ref": ic_ref, "intent": "并发点击"})
    resp_file.unlink()

    # Tapping via pure-icon ref compiles to SHA256 visual template & reaches goal!
    tap_resp = server.call_tool("phone_tap", {"ref": ic_ref, "intent": "点击纯图标新建会话"})
    tap_payload = json.loads(tap_resp["content"][0]["text"])
    assert tap_payload["resolved_target"]["kind"] == "template"
    assert tap_payload["goal_reached"] is True
    assert Path(tap_payload["annotated_screenshot"]).is_file()


# ---------------------------------------------------------------------------
# 3. Cross-Task Reusable `media_masks` (Learn Once, 0-Token Replay Thereafter)
# ---------------------------------------------------------------------------

def test_cross_task_media_masks_auto_reuse_at_different_vertical_position_and_sync(tmp_path):
    class ShiftedVideoPhone(FakeDevice):
        serial = "phone-video-reuse"

        def __init__(self, *, card_y_start: int):
            super().__init__(references=False)
            from geo_collector.platforms import PACKAGES
            self.package = PACKAGES["xiaohe"]
            self.card_y_start = card_y_start

        def observe(self, ocr=False):
            obs = super().observe(ocr)
            if self.offset < 0:
                return obs
            im = Image.open(io.BytesIO(obs.png)).convert("RGB")
            vp_top, vp_bottom = 110, 680
            off = int(round(self.offset))
            vis_top = max(vp_top, vp_top + (self.card_y_start - off))
            vis_bottom = min(vp_bottom, vp_top + (self.card_y_start + 320 - off))
            if vis_bottom > vis_top + 20:
                patch = texture(170, int(vis_bottom - vis_top), seed=700 + off)
                im.paste(patch, (20, int(vis_top)))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return replace(obs, png=buf.getvalue())

    store = RuleStore(tmp_path / "rules")

    # Task 1: video card at y=260 -> pauses once -> Agent verifies via capture_scroll -> promoted on commit!
    phone1 = ShiftedVideoPhone(card_y_start=260)
    cap1, _ = fast_capture(phone1)
    run1 = tmp_path / "run1"
    task1 = {"entry": "xiaohe", "index": 1, "text": phone1.question, "phase": "capture", "status": "running"}
    state1 = {"mode": "current", "entries": ["xiaohe"], "questions": [{"index": 1, "text": phone1.question}],
              "tasks": [task1], "cursor": 0, "status": "running", "rule_root": str(store.root)}
    bind_tasks(state1, phone1.serial, new=True)
    activate(state1, task1)
    save_run(run1, state1)
    cap1.engine = StepEngine(phone1, store, run1, state1)
    debug1, delivery1 = run1 / "调试产物" / "xiaohe" / "001", run1 / "交付图片" / "xiaohe" / "001"
    with pytest.raises(NeedsRepair):
        cap1.run(phone1.question, phone1.package, delivery1, debug1)

    state1 = read_json(run1 / "调试产物" / "run.json")
    bind_tasks(state1, phone1.serial)
    sess1 = AgentTakeoverSession(phone1, store, run1, state1)
    diff_bbox = sess1.observe()["seam"]["diff_bbox"]
    assert sess1.capture_scroll(kind="answer", media_boxes=[diff_bbox])["pair_verified"] is True

    state1 = read_json(run1 / "调试产物" / "run.json")
    bind_tasks(state1, phone1.serial)
    cap1b, _ = fast_capture(phone1)
    cap1b.engine = StepEngine(phone1, store, run1, state1)
    res1 = cap1b.run(phone1.question, phone1.package, delivery1, debug1)
    verify_capture_images(res1, debug1, delivery1)
    state1["tasks"][0].update(phase="publishing", acceptance_sha256="ok")
    cap1b.engine.commit_flows(res1)

    pb_store = PlaybookStore(store.root)
    assert len(pb_store.media_masks_health()) == 1

    # Sync to a second machine's rule directory!
    peer_dir = tmp_path / "peer_rules"
    sync_res = store.sync_to(peer_dir)
    assert sync_res["media_masks_added"] == 1

    # Task 2 on peer machine: video card at DIFFERENT vertical y=360 (same left column) -> 0-token, ZERO pauses!
    phone2 = ShiftedVideoPhone(card_y_start=360)
    peer_store = RuleStore(peer_dir)
    cap2, _ = fast_capture(phone2)
    run2 = tmp_path / "run2"
    task2 = {"entry": "xiaohe", "index": 1, "text": phone2.question, "phase": "capture", "status": "running"}
    state2 = {"mode": "current", "entries": ["xiaohe"], "questions": [{"index": 1, "text": phone2.question}],
              "tasks": [task2], "cursor": 0, "status": "running", "rule_root": str(peer_store.root)}
    bind_tasks(state2, phone2.serial, new=True)
    activate(state2, task2)
    save_run(run2, state2)
    cap2.engine = StepEngine(phone2, peer_store, run2, state2)
    debug2, delivery2 = run2 / "调试产物" / "xiaohe" / "001", run2 / "交付图片" / "xiaohe" / "001"
    res2 = cap2.run(phone2.question, phone2.package, delivery2, debug2)
    assert res2["end_confirmed"] is True and any(s.get("media_regions") for s in res2["seams"])
    assert state2.get("agent_requests", 0) == 0
    verify_capture_images(res2, debug2, delivery2)

    state2["tasks"][0].update(phase="publishing", acceptance_sha256="ok")
    cap2.engine.commit_flows(res2)
    assert PlaybookStore(peer_dir).media_masks_health()[0]["successes"] == 1


# ---------------------------------------------------------------------------
# 4. Device Raw Screencap, Store mtime Cache, OCR Singleton & Fleet Forwarding
# ---------------------------------------------------------------------------

def test_decode_raw_screencap_12_and_16_byte_headers_and_fallback():
    im = Image.new("RGBA", (32, 48), (12, 134, 240, 255))
    im.putpixel((5, 7), (255, 0, 128, 255))
    raw_rgba = im.tobytes()

    # 12-byte header (Android <= 7)
    raw12 = struct.pack("<3I", 32, 48, 1) + raw_rgba
    out12 = decode_raw_screencap(raw12)
    assert out12 is not None and out12.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(io.BytesIO(out12)) as dec:
        assert dec.size == (32, 48) and dec.getpixel((5, 7)) == (255, 0, 128) and dec.getpixel((0, 0)) == (12, 134, 240)

    # 16-byte header (Android 8+ with colorspace)
    raw16 = struct.pack("<4I", 32, 48, 1, 0) + raw_rgba
    out16 = decode_raw_screencap(raw16)
    assert out16 is not None
    with Image.open(io.BytesIO(out16)) as dec:
        assert dec.getpixel((5, 7)) == (255, 0, 128)

    # Unsupported pixel format (RGB_565 = 4), invalid colorspace, or truncated payloads -> returns None cleanly
    assert decode_raw_screencap(struct.pack("<4I", 32, 48, 4, 0) + raw_rgba) is None
    assert decode_raw_screencap(struct.pack("<4I", 32, 48, 1, 99) + raw_rgba) is None
    assert decode_raw_screencap(raw12[:-4]) is None
    assert decode_raw_screencap(raw16[:-8]) is None
    assert decode_raw_screencap(raw16[:-1]) is None
    assert decode_raw_screencap(b"short") is None


def test_rule_and_playbook_store_mtime_cache_invalidates_on_write(tmp_path, monkeypatch):
    store = RuleStore(tmp_path / "rules")
    obs = Observation(b"", "<hierarchy/>", "com.demo", "Main", (720, 1600), (720, 1600), "1.0")
    store.promote("com.demo", "demo.step", {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "text", "value": "OK"}}]}, obs, "test")

    reads = {"n": 0}
    orig_read = read_json

    def counting_read(path):
        reads["n"] += 1
        return orig_read(path)

    monkeypatch.setattr("geo_collector.rules.read_json", counting_read)
    d1 = store.all()
    d2 = store.all()
    assert reads["n"] == 1  # Second call hit mtime cache!
    # Mutating returned copy must not corrupt cache
    d1["rules"].clear()
    assert "com.demo:demo.step" in store.all()["rules"]

    # Invalidate flushes cache cleanly
    store.invalidate("com.demo", "demo.step", "err", version="1.0", immediate=True)
    assert store.all()["rules"]["com.demo:demo.step"]["active"] is False


def test_fleet_forwards_max_repairs_per_task_and_surfaces_mixed_needs_repair(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    qfile = tmp_path / "q.txt"
    qfile.write_text("一\n二\n", encoding="utf-8")
    monkeypatch.setattr(fleet, "select_adb_devices", lambda **kw: ("/opt/adb", ["DEV-A", "DEV-B"]))

    cmds = []

    def fake_spawn(cmd, spec):
        cmds.append(cmd)
        if spec["shard"]["serial"] == "DEV-A":
            return 20, json.dumps({"status": "needs_repair", "exit_code": 20}), ""
        return 1, json.dumps({"status": "failed", "error": "boom"}), ""

    args = cli.parser().parse_args([
        "run", "--all-devices", "--questions-file", str(qfile),
        "--entry", "xiaohe", "--output", str(tmp_path / "out"),
        "--rule-dir", str(tmp_path / "rules"), "--no-screen",
        "--max-repairs-per-task", "3",
    ])
    res = fleet.run_fleet(args, spawn=fake_spawn)
    assert all("--max-repairs-per-task" in c and "3" in c for c in cmds)
    assert res["needs_repair_devices"] == ["DEV-A"]
    assert res["failed_devices"] == ["DEV-B"]


# ---------------------------------------------------------------------------
# 5. Offline Single-File HTML Visual Report (XSS-Safe)
# ---------------------------------------------------------------------------

def test_offline_html_visual_report_escapes_untrusted_text_and_renders_seams(tmp_path, capsys):
    run_dir = tmp_path / "batch_20261230-120000"
    debug = run_dir / "调试产物"
    debug.mkdir(parents=True)
    evil_q = "<script>alert('xss')</script> 阿莫西林怎么吃？"
    write_json(debug / "run.json", {
        "batch_id": "b1",
        "status": "complete",
        "serial": "DEV-1",
        "entries": ["xiaohe"],
        "questions": [{"index": 1, "text": evil_q}],
        "tasks": [{
            "entry": "xiaohe",
            "index": 1,
            "text": evil_q,
            "status": "complete",
            "phase": "done",
            "outcome": "captured",
            "submission": {"status": "confirmed"},
            "verified_reuses": [{"step": "xiaohe.new_session", "source": "playbook"}],
        }],
        "agent_requests": 0,
    })
    (debug / "events.jsonl").write_text(
        json.dumps({"time": 1700000000.0, "event": "question_complete", "entry": "xiaohe", "question_index": 1, "uninterrupted_seconds": 12.5}) + "\n",
        encoding="utf-8",
    )
    seam_dir = debug / "xiaohe" / "001" / "capture-test" / "seam-abc"
    seam_dir.mkdir(parents=True)
    png_bytes = png(Image.new("RGB", (100, 180), "white"))
    (seam_dir / "previous.png").write_bytes(png_bytes)
    (seam_dir / "current.png").write_bytes(png_bytes)
    write_json(seam_dir / "diagnostic.json", {
        "code": "weak_bands",
        "scope": "body",
        "expected_shift": 80,
        "details": {"suspected_dynamic_media": True, "diff_bbox": [10, 20, 60, 120], "outside_diff_mean": 0.1},
    })

    out_html = tmp_path / "custom-report.html"
    rc = cli.main(["report", str(run_dir), "-o", str(out_html)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["report"] == str(out_html.resolve())
    assert payload["autonomous_rate_pct"] == 100.0
    html_text = out_html.read_text(encoding="utf-8")
    assert "<script>alert" not in html_text
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in html_text
    assert "suspected_dynamic_media=True" in html_text
    assert "playbook:xiaohe.new_session" in html_text


def test_compact_inline_text_only_product_card_beside_purchase_cta():
    """Real Douyin Xiaohe KMP MiniApp single-drug inline card (no photo thumbnail) passes text-only."""
    from geo_collector.capture_state import product_state

    pkg = "com.ss.android.ugc.aweme"
    vp = (0, 320, 1080, 1958)
    base_img = png(Image.new("RGB", (1080, 2400), "white"))
    obs = Observation(
        png=base_img,
        xml="<hierarchy/>",
        package=pkg,
        activity="MiniAppHostActivity0",
        logical_size=(1080, 2400),
        physical_size=(1080, 2400),
        version="40.5.0",
        nodes=[
            {"package": pkg, "class_name": "android.view.ViewGroup", "text": "聚维酮碘含漱液", "description": "",
             "resource_id": "", "bounds": (121, 1627, 408, 1685), "clickable": True, "enabled": True},
        ],
        texts=[
            {"text": "参考药品", "confidence": 0.99, "bounds": (70, 1530, 249, 1590)},
            {"text": "聚维酮碘含漱液>", "confidence": 0.99, "bounds": (119, 1632, 453, 1676)},
            {"text": "去购买", "confidence": 0.99, "bounds": (800, 1660, 936, 1718)},
            {"text": "口腔炎|咽喉炎|口腔溃疡|牙周炎|...", "confidence": 0.99, "bounds": (119, 1701, 723, 1743)},
        ],
    )
    ps = product_state(obs, vp)
    assert ps["present"] is True and ps["mode"] == "inline"
    assert ps["complete"] is True and ps["text_only"] is True and ps["images_ready"] is True

    # Subtitle split into 2 horizontal OCR fragments by a centered floating scroll-to-bottom button
    split_obs = replace(
        obs,
        texts=[
            {"text": "参考药品", "confidence": 0.99, "bounds": (70, 1626, 249, 1685)},
            {"text": "聚维酮碘含漱液>", "confidence": 0.99, "bounds": (118, 1726, 455, 1775)},
            {"text": "去购买", "confidence": 0.99, "bounds": (799, 1753, 938, 1815)},
            {"text": "口腔炎咽喉炎口腔溃", "confidence": 0.99, "bounds": (119, 1797, 487, 1841)},
            {"text": "周炎|...", "confidence": 0.99, "bounds": (589, 1791, 729, 1847)},
        ],
    )
    ps_split = product_state(split_obs, vp)
    assert ps_split["complete"] is True and ps_split["text_only"] is True and ps_split["images_ready"] is True

    # Negative guard: a card whose text is indented >= 25% from the left (reserving room for a left photo
    # thumbnail that failed to load) MUST remain incomplete!
    indented_obs = replace(
        obs,
        nodes=[],
        texts=[
            {"text": "参考药品", "confidence": 0.99, "bounds": (70, 1530, 249, 1590)},
            {"text": "聚维酮碘含漱液>", "confidence": 0.99, "bounds": (300, 1632, 650, 1676)},
            {"text": "去购买", "confidence": 0.99, "bounds": (800, 1660, 936, 1718)},
            {"text": "口腔炎|咽喉炎|口腔溃疡", "confidence": 0.99, "bounds": (300, 1701, 750, 1743)},
        ],
    )
    ps_indented = product_state(indented_obs, vp)
    assert ps_indented["complete"] is False and ps_indented["text_only"] is False and ps_indented["images_ready"] is False


def test_extract_compact_inline_text_only_product_card():
    """extract._extract_inline_cards parses compact left-aligned 参考药品 cards, merges arrow-split rows, and ignores thumbnail OCR noise."""
    from geo_collector.extract import _extract_inline_cards

    # Frame 1: arrow-split subtitle; Frame 2: clean unsplit subtitle -> deduplicated into 1 clean card
    body_steps = [
        {
            "physical_size": [1080, 2400],
            "logical_size": [1080, 2400],
            "nodes": [],
            "texts": [
                {"text": "参考药品", "bounds": [70, 1626, 249, 1685]},
                {"text": "聚维酮碘含漱液>", "bounds": [118, 1726, 455, 1775]},
                {"text": "去购买", "bounds": [799, 1753, 938, 1815]},
                {"text": "口腔炎咽喉炎口腔溃", "bounds": [119, 1797, 487, 1841]},
                {"text": "周炎|...", "bounds": [589, 1791, 729, 1847]},
            ],
        },
        {
            "physical_size": [1080, 2400],
            "logical_size": [1080, 2400],
            "nodes": [],
            "texts": [
                {"text": "参考药品", "bounds": [72, 466, 247, 521]},
                {"text": "聚维酮碘含漱液>", "bounds": [118, 564, 456, 612]},
                {"text": "去购买", "bounds": [800, 594, 935, 651]},
                {"text": "口腔炎咽喉炎口腔溃疡|牙周炎...", "bounds": [119, 636, 726, 678]},
            ],
        },
    ]
    cards, heading_y = _extract_inline_cards(body_steps)
    assert heading_y == 521
    assert len(cards) == 1
    assert cards[0]["raw_title"] == "聚维酮碘含漱液"
    assert cards[0]["generic_name"] == "聚维酮碘含漱液"
    assert cards[0]["spec"] == "口腔炎咽喉炎口腔溃疡|牙周炎..."
    assert cards[0]["truncated"] is False

    # Classic thumbnail card: noisy OCR inside thumbnail box [80..180] must still be ignored
    thumb_steps = [
        {
            "physical_size": [1080, 2400],
            "logical_size": [1080, 2400],
            "nodes": [],
            "texts": [
                {"text": "参考药品", "bounds": [72, 466, 247, 521]},
                {"text": "OTC", "bounds": [90, 570, 170, 610]},
                {"text": "怡速欣·聚维酮碘含漱液", "bounds": [290, 560, 740, 610]},
                {"text": "250ml:2.5g", "bounds": [290, 625, 520, 665]},
                {"text": "去购买", "bounds": [800, 594, 935, 651]},
            ],
        },
    ]
    thumb_cards, _ = _extract_inline_cards(thumb_steps)
    assert len(thumb_cards) == 1
    assert thumb_cards[0]["brand"] == "怡速欣"
    assert thumb_cards[0]["generic_name"] == "聚维酮碘含漱液"
    assert thumb_cards[0]["spec"] == "250ml:2.5g"
