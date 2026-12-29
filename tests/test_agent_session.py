"""Unit tests for Phase 2: Fast-Path Playbooks, 7-tool AgentTakeoverSession, MCP Server, and Team Sync."""
from __future__ import annotations

from dataclasses import replace
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from geo_collector.agent_session import AgentTakeoverSession
from geo_collector.capture import AnswerCapture
from geo_collector.capture_verify import verify_capture_images
from geo_collector.cli import main as cli_main
from geo_collector.device import Observation
from geo_collector.mcp_server import CollectorMCPServer
from geo_collector.platforms import doubao
from geo_collector.playbook import PlaybookStore, compile_playbook
from geo_collector.recovery import NeedsRepair, StepEngine
from geo_collector.rules import RuleStore
from geo_collector.storage import read_json, write_json
from geo_collector.tasks import activate, bind_tasks, save_run
from test_capture import FakeDevice, fast_capture
from test_doubao import DOUBAO_PKG, H, W, _base_doubao_nodes, _make_obs, _node, _toolbar_nodes
from test_images import document, png, texture


def _doubao_chat_obs(*, input_text="发消息或按住说话...", focused=False, welcome=False, existing=False, new_btn_id="custom_new_chat_btn", sent_text=None):
    nodes = _base_doubao_nodes(input_text=input_text, focused=focused, include_new_btn=False)
    if new_btn_id:
        nodes.append(_node(new_btn_id, desc="新建会话入口", cls="android.widget.ImageView", bounds=(65, 58, 130, 118), clickable=True))
    if welcome:
        nodes.append(_node("larus_mode_switch_welcome_title", text="有什么我能帮你的吗？",
                           cls="android.widget.TextView", bounds=(100, 420, 440, 480)))
    if existing:
        nodes.extend(_toolbar_nodes())
    if sent_text:
        nodes.append(_node("", text=sent_text, cls="android.widget.TextView", bounds=(210, 220, 515, 290), clickable=True))
    im = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(im)
    # Draw distinct icon texture at (65..130, 58..118) so template extraction also works if needed.
    draw.rectangle((70, 62, 125, 114), outline="black", width=3)
    draw.line((82, 88, 113, 88), fill="blue", width=4)
    draw.line((97, 73, 97, 103), fill="blue", width=4)
    if sent_text:
        draw.rectangle((210, 220, 515, 290), fill=(30, 120, 240))
    return _make_obs(nodes, image=im)


class StatefulDoubaoPhone:
    serial = "phone-agent-1"

    def __init__(self, *, question="测试问题", new_btn_id="custom_new_chat_btn"):
        self.question = question
        self.new_btn_id = new_btn_id
        self.screen = "old_chat"
        self.draft = "发消息或按住说话..."
        self.focused = False
        self.taps = []
        self.inputs = []
        self.swipes = []
        self.presses = []
        self.launches = []

    def observe(self, ocr=False):
        if self.screen == "old_chat":
            return _doubao_chat_obs(existing=True, new_btn_id=self.new_btn_id)
        if self.screen == "welcome":
            return _doubao_chat_obs(input_text=self.draft, focused=self.focused, welcome=True, new_btn_id=self.new_btn_id)
        if self.screen == "sent":
            return _doubao_chat_obs(input_text="发消息或按住说话...", welcome=False, new_btn_id=self.new_btn_id, sent_text=self.question)
        raise AssertionError(f"unknown screen {self.screen}")

    def recognize(self, obs):
        return obs.texts

    def tap(self, point, expected_package):
        assert expected_package == DOUBAO_PKG
        self.taps.append(point)
        x, y = point
        # Top-left new chat button
        if 50 <= x <= 145 and 45 <= y <= 130:
            self.screen = "welcome"
            self.draft = "发消息或按住说话..."
            self.focused = False
        # Input editor
        elif 60 <= x <= 420 and 1070 <= y <= 1170:
            self.focused = True
        # Send button
        elif 445 <= x <= 530 and 1080 <= y <= 1170:
            self.screen = "sent"
            self.draft = "发消息或按住说话..."
            self.focused = False

    def input_text(self, text, expected_package, clear=True, prefer_accessibility=False):
        assert expected_package == DOUBAO_PKG
        self.inputs.append((text, clear))
        self.draft = text
        self.focused = True

    def swipe(self, start, end, duration=0.4, *, expected_package):
        assert expected_package == DOUBAO_PKG
        self.swipes.append((start, end))

    def press(self, key, expected_package):
        assert expected_package == DOUBAO_PKG
        self.presses.append(key)

    def launch(self, package, restart=False):
        self.launches.append((package, restart))

    def foreground(self):
        return DOUBAO_PKG, "AliasActivity1"


def test_playbook_compile_promote_replay_and_three_failure_demotion(tmp_path):
    store = RuleStore(tmp_path / "rules")
    pb_store = PlaybookStore(store.root)
    old_obs = _doubao_chat_obs(existing=True)
    welcome_obs = _doubao_chat_obs(welcome=True)
    from geo_collector.goals import page_guard

    hop = {
        "action": {"type": "tap", "target": {"kind": "node", "attr": "resource_id", "value": f"{DOUBAO_PKG}:id/custom_new_chat_btn"}},
        "before": page_guard(old_obs),
        "after": page_guard(welcome_obs),
        "intent": "点击新版新会话按钮",
    }
    ctx = {"package": DOUBAO_PKG, "version": "15.1.0", "activity": "AliasActivity1", "logical_size": [W, H]}

    # 1) Send steps cannot be compiled into playbooks.
    with pytest.raises(ValueError, match="发送"):
        compile_playbook(DOUBAO_PKG, "doubao.send", [hop], ctx, entry="doubao")

    # 2) Promote valid navigation Playbook & verify lookup + 0-token replay via StepEngine.
    saved = pb_store.promote(DOUBAO_PKG, "doubao.new_session", [hop], ctx, entry="doubao", source="agent_session")
    assert saved["active"] is True and saved["steps"][0]["intent"] == "点击新版新会话按钮"
    assert len(pb_store.candidates(DOUBAO_PKG, "doubao.new_session", old_obs, entry="doubao")) == 1

    phone = StatefulDoubaoPhone()
    run_dir = tmp_path / "run_replay"
    task = {"entry": "doubao", "index": 1, "text": "测试问题", "phase": "open", "status": "running"}
    state = {"mode": "batch", "entries": ["doubao"], "questions": [{"index": 1, "text": "测试问题"}],
             "tasks": [task], "cursor": 0, "status": "running", "rule_root": str(store.root)}
    bind_tasks(state, phone.serial, new=True)
    activate(state, task)
    save_run(run_dir, state)

    engine = StepEngine(phone, store, run_dir, state)
    doubao.open(engine, task)
    assert phone.screen == "welcome"
    assert len(phone.taps) == 1
    assert state.get("agent_requests", 0) == 0
    assert state.get("playbook_uses")

    # Commit after simulated acceptance -> successes increments to 1!
    task.update(phase="publishing", acceptance_sha256="ok")
    engine.commit_flows({"outcome": "captured"})
    reloaded = pb_store.candidates(DOUBAO_PKG, "doubao.new_session", old_obs, entry="doubao")
    assert reloaded[0]["successes"] == 1
    assert any(r.get("source") == "playbook" for r in task["verified_reuses"])

    # 3) Three consecutive failures automatically demote/disable the Playbook.
    pb_id = saved["id"]
    for i in range(3):
        pb_store.invalidate(DOUBAO_PKG, "doubao.new_session", f"fail-{i}", pb_id, "15.1.0")
    assert pb_store.candidates(DOUBAO_PKG, "doubao.new_session", old_obs, entry="doubao") == []
    assert pb_store.health()[0]["active"] is False
    assert pb_store.health()[0]["failures"] == 3


def test_agent_session_7_tools_navigation_and_playbook_promotion(tmp_path):
    store = RuleStore(tmp_path / "rules")
    phone = StatefulDoubaoPhone(question="布洛芬退烧用法用量？")
    run_dir = tmp_path / "batch1"
    task = {"entry": "doubao", "index": 1, "text": "布洛芬退烧用法用量？", "phase": "open", "status": "running"}
    state = {"mode": "batch", "entries": ["doubao"], "questions": [{"index": 1, "text": "布洛芬退烧用法用量？"}],
             "tasks": [task], "cursor": 0, "status": "running", "rule_root": str(store.root)}
    bind_tasks(state, phone.serial, new=True)
    activate(state, task)
    save_run(run_dir, state)

    # Built-in doubao.open fails because custom_new_chat_btn replaced larus_chat_top_left_create_new_cvs -> NeedsRepair!
    engine = StepEngine(phone, store, run_dir, state)
    with pytest.raises(NeedsRepair):
        doubao.open(engine, task)

    # Take over via 7-tool AgentTakeoverSession using ONLY raw physical point (97, 88)!
    state = read_json(run_dir / "调试产物" / "run.json")
    bind_tasks(state, phone.serial)
    session = AgentTakeoverSession(phone, store, run_dir, state, source="agent_session")
    obs_info = session.observe()
    assert obs_info["step"] == "doubao.new_session"
    assert obs_info["goal_reached"] is False
    assert obs_info["send_lock"]["can_send"] is True
    assert Path(obs_info["screenshot"]).is_file()

    # Tap using physical coordinates -> automatically compiles to semantic resource_id selector (never raw coords!)
    tap_res = session.tap(point=(97, 88), intent="点击自定义新建对话按钮")
    assert tap_res["resolved_target"]["kind"] == "node"
    assert tap_res["resolved_target"]["attr"] == "resource_id"
    assert tap_res["resolved_target"]["value"] == f"{DOUBAO_PKG}:id/custom_new_chat_btn"
    assert tap_res["goal_reached"] is True

    fin = session.finish()
    assert fin["goal_reached"] is True and fin["playbook_ready"] is True

    # Resume verifies goal -> stages playbook_candidates -> commit_flows promotes into playbooks.json!
    state = read_json(run_dir / "调试产物" / "run.json")
    bind_tasks(state, phone.serial)
    engine2 = StepEngine(phone, store, run_dir, state)
    doubao.open(engine2, state["tasks"][0])
    assert "doubao.new_session" in state.get("playbook_candidates", {})
    state["tasks"][0].update(phase="publishing", acceptance_sha256="verified")
    engine2.commit_flows({"outcome": "captured"})

    pb_store = PlaybookStore(store.root)
    assert len(pb_store.health()) == 1
    assert pb_store.health()[0]["source"] == "agent_session"

    # Fresh run on a new batch replays Playbook with 0 Agent requests!
    phone2 = StatefulDoubaoPhone(question="第二道新问题")
    run_dir2 = tmp_path / "batch2"
    task2 = {"entry": "doubao", "index": 1, "text": "第二道新问题", "phase": "open", "status": "running"}
    state2 = {"mode": "batch", "entries": ["doubao"], "questions": [{"index": 1, "text": "第二道新问题"}],
              "tasks": [task2], "cursor": 0, "status": "running", "rule_root": str(store.root)}
    bind_tasks(state2, phone2.serial, new=True)
    activate(state2, task2)
    save_run(run_dir2, state2)
    engine3 = StepEngine(phone2, store, run_dir2, state2)
    doubao.open(engine3, task2)
    assert phone2.screen == "welcome"
    assert state2.get("agent_requests", 0) == 0


def test_agent_session_send_lock_prevents_duplicate_send_and_mutation(tmp_path):
    store = RuleStore(tmp_path / "rules")
    phone = StatefulDoubaoPhone(question="烫伤膏哪个品牌好？")
    phone.screen = "welcome"
    run_dir = tmp_path / "send_lock_run"
    task = {"entry": "doubao", "index": 1, "text": "烫伤膏哪个品牌好？", "phase": "input", "status": "running"}
    state = {"mode": "batch", "entries": ["doubao"], "questions": [{"index": 1, "text": "烫伤膏哪个品牌好？"}],
             "tasks": [task], "cursor": 0, "status": "running", "rule_root": str(store.root)}
    bind_tasks(state, phone.serial, new=True)
    activate(state, task)
    save_run(run_dir, state)

    session = AgentTakeoverSession(phone, store, run_dir, state)
    # 1) Rejects mutated question text!
    with pytest.raises(ValueError, match="篡改"):
        session.type_text(text="完全不同的问题")
    # 2) Rejects dispatch_send before exact readback matches!
    with pytest.raises(ValueError, match="回读不匹配"):
        session.dispatch_send(point=(488, 1122))
    assert phone.taps == []

    # 3) Type exact question + readback verified.
    typed = session.type_text()
    assert typed["readback_matches_question"] is True

    # 4) dispatch_send succeeds ONCE, locks submission="confirmed", advances phase="submitted".
    sent = session.dispatch_send(node=f"resource_id={DOUBAO_PKG}:id/action_send")
    assert sent["dispatched"] is True and sent["confirmed"] is True
    assert sent["send_lock"]["status"] == "confirmed"
    assert sent["send_lock"]["can_send"] is False
    assert len(phone.taps) == 1

    # 5) Calling dispatch_send or type_text a second time is HARD-REFUSED with 0 extra taps!
    with pytest.raises(ValueError, match="发送锁已拒绝"):
        session.dispatch_send(node=f"resource_id={DOUBAO_PKG}:id/action_send")
    with pytest.raises(ValueError, match="发送锁状态不允许输入"):
        session.type_text()
    assert len(phone.taps) == 1


def test_agent_session_capture_scroll_verifies_video_card_mask_and_rejects_tampering(tmp_path):
    """Real end-to-end video-card seam self-healing through capture_scroll + offline verify."""
    class VideoCardPhone(FakeDevice):
        serial = "phone-video"

        def __init__(self):
            super().__init__(references=False)
            from geo_collector.platforms import PACKAGES
            self.package = PACKAGES["xiaohe"]

        def observe(self, ocr=False):
            obs = super().observe(ocr)
            if self.offset < 0:
                return obs
            # Overlay an auto-playing video card on left 48% of the content canvas [20..190, 260..580]
            # in content coordinates -> shifts with scroll while video frame changes across scroll positions!
            im = Image.open(io.BytesIO(obs.png)).convert("RGB")
            vp_top, vp_bottom = 110, 680
            off = int(round(self.offset))
            vis_top = max(vp_top, vp_top + (260 - off))
            vis_bottom = min(vp_bottom, vp_top + (580 - off))
            if vis_bottom > vis_top + 20:
                patch = texture(170, int(vis_bottom - vis_top), seed=500 + off)
                im.paste(patch, (20, int(vis_top)))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return replace(obs, png=buf.getvalue())

    phone = VideoCardPhone()
    capture, _ = fast_capture(phone)
    store = RuleStore(tmp_path / "rules")
    run_dir = tmp_path / "video_run"
    task = {"entry": "xiaohe", "index": 1, "text": phone.question, "phase": "capture", "status": "running"}
    state = {"mode": "current", "entries": ["xiaohe"], "questions": [{"index": 1, "text": phone.question}],
             "tasks": [task], "cursor": 0, "status": "running", "rule_root": str(store.root)}
    bind_tasks(state, phone.serial, new=True)
    activate(state, task)
    save_run(run_dir, state)
    capture.engine = StepEngine(phone, store, run_dir, state)
    debug = run_dir / "调试产物" / "xiaohe" / "001"
    delivery = run_dir / "交付图片" / "xiaohe" / "001"

    # 1) First capture pauses with NeedsRepair(capture.review) diagnosing suspected_dynamic_media!
    with pytest.raises(NeedsRepair):
        capture.run(phone.question, phone.package, delivery, debug)

    state = read_json(run_dir / "调试产物" / "run.json")
    bind_tasks(state, phone.serial)
    session = AgentTakeoverSession(phone, store, run_dir, state)
    obs = session.observe()
    assert obs["step"] == "capture.review"
    assert obs["seam"]["suspected_dynamic_media"] is True
    diff_bbox = obs["seam"]["diff_bbox"]
    assert diff_bbox is not None and diff_bbox[0] <= 24 and diff_bbox[2] >= 186

    # 2) Passing a wrong media box (missing the video card) returns seam_failed & keeps pause!
    bad = session.capture_scroll(kind="answer", media_boxes=[[200, 10, 260, 80]])
    assert bad["status"] == "seam_failed"
    assert state.get("pending_request") is not None

    # 3) Passing diff_bbox verifies mathematically against static-column 3-band + full unmasked pixels!
    good = session.capture_scroll(kind="answer", media_boxes=[diff_bbox])
    assert good["status"] == "verified" and good["pair_verified"] is True
    assert state.get("pending_request") is None
    assert state["capture_media_masks"]["boxes"] == [diff_bbox]

    # 4) Resuming AnswerCapture uses the verified media_mask AND passes strict offline verify_capture_images!
    state = read_json(run_dir / "调试产物" / "run.json")
    bind_tasks(state, phone.serial)
    capture2, _ = fast_capture(phone)
    capture2.engine = StepEngine(phone, store, run_dir, state)
    result = capture2.run(phone.question, phone.package, delivery, debug)
    assert result["end_confirmed"] is True and result["frame_count"] >= 2
    assert any(s.get("media_regions") for s in result["seams"])
    verify_capture_images(result, debug, delivery)


def test_mcp_server_stdio_jsonrpc_protocol(tmp_path):
    store = RuleStore(tmp_path / "rules")
    phone = StatefulDoubaoPhone()
    run_dir = tmp_path / "mcp_run"
    task = {"entry": "doubao", "index": 1, "text": "测试问题", "phase": "open", "status": "running"}
    state = {"mode": "batch", "entries": ["doubao"], "questions": [{"index": 1, "text": "测试问题"}],
             "tasks": [task], "cursor": 0, "status": "running", "rule_root": str(store.root)}
    bind_tasks(state, phone.serial, new=True)
    activate(state, task)
    save_run(run_dir, state)

    engine = StepEngine(phone, store, run_dir, state)
    with pytest.raises(NeedsRepair):
        doubao.open(engine, task)

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "batch_status", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "phone_observe", "arguments": {"include_image": True}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "phone_tap", "arguments": {"point": [97, 88], "intent": "MCP新建对话"}}},
        {"jsonrpc": "2.0", "id": 7, "method": "unknown/method"},
    ]
    stdin = io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n{bad-json\n")
    stdout = io.StringIO()
    server = CollectorMCPServer(phone, store, run_dir)
    server.serve_stdio(stdin=stdin, stdout=stdout)

    responses = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    by_id = {r["id"]: r for r in responses if r.get("id") is not None}
    assert by_id[1]["result"]["serverInfo"]["name"] == "geo-collector-mcp"
    assert by_id[2]["result"] == {}
    tool_names = [t["name"] for t in by_id[3]["result"]["tools"]]
    assert {"phone_observe", "phone_tap", "phone_type", "phone_swipe", "phone_press",
            "phone_dispatch_send", "kernel_capture_scroll", "batch_status", "batch_resume"} == set(tool_names)
    assert by_id[4]["result"]["isError"] is False
    # phone_observe with include_image returns both text JSON and image/png content block!
    obs_blocks = by_id[5]["result"]["content"]
    assert len(obs_blocks) == 2 and obs_blocks[1]["type"] == "image" and obs_blocks[1]["mimeType"] == "image/png"
    tap_payload = json.loads(by_id[6]["result"]["content"][0]["text"])
    assert tap_payload["goal_reached"] is True
    assert by_id[7]["error"]["code"] == -32601
    assert any(r.get("error", {}).get("code") == -32700 for r in responses)


def test_rules_bundle_and_team_sync_includes_playbooks_and_templates(tmp_path):
    src_store = RuleStore(tmp_path / "team_a")
    dst_store = RuleStore(tmp_path / "team_b")
    old_obs = _doubao_chat_obs(existing=True)
    welcome_obs = _doubao_chat_obs(welcome=True)
    from geo_collector.goals import page_guard

    # Save a real template asset referenced by a Playbook!
    src_store.assets.mkdir(parents=True, exist_ok=True)
    tpl_bytes = png(Image.new("RGB", (40, 40), "blue"))
    tpl_name = "deadbeef12345678.png"
    (src_store.assets / tpl_name).write_bytes(tpl_bytes)
    hop = {
        "action": {"type": "tap", "target": {"kind": "template", "file": tpl_name, "screen_size": [W, H],
                                             "point": [20, 20], "region": [0.0, 0.0, 0.4, 0.3]}},
        "before": page_guard(old_obs),
        "after": page_guard(welcome_obs),
        "intent": "模板点击按钮",
    }
    ctx = {"package": DOUBAO_PKG, "version": "15.1.0", "activity": "AliasActivity1", "logical_size": [W, H]}
    PlaybookStore(src_store.root).promote(DOUBAO_PKG, "doubao.new_session", [hop], ctx, entry="doubao")
    src_store.promote(DOUBAO_PKG, "doubao.focus_input",
                      {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "resource_id", "value": f"{DOUBAO_PKG}:id/input_text"}}]},
                      old_obs, "agent", entry="doubao")

    # 1) Export + Import ZIP bundle preserves both rules, playbooks, AND SHA256-verified templates!
    bundle = tmp_path / "shared.zip"
    exp = src_store.export_bundle(bundle)
    assert exp["exported_rules"] == 1 and exp["exported_playbooks"] == 1 and exp["exported_templates"] == 1
    imp = dst_store.import_bundle(bundle)
    assert imp["added"] == 1 and imp["playbooks_added"] == 1 and imp["templates_copied"] == 1
    assert (dst_store.assets / tpl_name).read_bytes() == tpl_bytes
    assert len(PlaybookStore(dst_store.root).health()) == 1

    # 2) One-command `geo-collect rules sync --from <dir>` and `--to <dir>`!
    team_c = tmp_path / "team_c"
    assert cli_main(["rules", "sync", "--rule-dir", str(team_c), "--from", str(src_store.root)]) == 0
    assert len(PlaybookStore(team_c).health()) == 1
    assert (team_c / "templates" / tpl_name).read_bytes() == tpl_bytes

    team_d = tmp_path / "team_d"
    assert cli_main(["rules", "sync", "--rule-dir", str(team_c), "--to", str(team_d)]) == 0
    assert len(PlaybookStore(team_d).health()) == 1


def test_generic_dynamic_media_detection_protects_non_doubao_platforms():
    from geo_collector.platforms.common import detect_dynamic_media_regions

    other_pkg = "com.baidu.newapp"
    obs = Observation(
        png=png(Image.new("RGB", (W, H), "white")),
        xml="<hierarchy/>",
        package=other_pkg,
        activity=".MainActivity",
        logical_size=(W, H),
        physical_size=(W, H),
        version="1.0",
        nodes=[
            {"package": other_pkg, "class_name": "android.view.SurfaceView", "resource_id": f"{other_pkg}:id/live_surface",
             "text": "", "description": "", "bounds": (40, 260, 310, 740), "clickable": False, "enabled": True},
            {"package": other_pkg, "class_name": "android.widget.TextView", "resource_id": "",
             "text": "这是一段很长的医疗科普回答文字，绝不能被误判成动态媒体区域。", "description": "",
             "bounds": (20, 760, 500, 900), "clickable": False, "enabled": True},
        ],
    )
    boxes = detect_dynamic_media_regions(obs, (0, 130, W, 1000), package=other_pkg)
    assert boxes == [[36, 126, 314, 614]]
    assert detect_dynamic_media_regions(obs, (0, 130, W, 1000), package="com.wrong.pkg") == []
