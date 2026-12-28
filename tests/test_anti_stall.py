"""Regression tests for anti-stall systemic fixes (toggle deadlock, cross-task isolation, recapture-body, seam backtrack, foreground grace)."""
from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
import pytest

from geo_collector.capture import AnswerCapture, answer_viewport, citation_state
from geo_collector.device import Observation
from geo_collector.goals import repair_context
from geo_collector.images import CaptureError
from geo_collector.platforms import doubao
from geo_collector.recovery import NeedsRepair, StepEngine, submit_repair
from geo_collector.rules import RuleStore
from geo_collector.storage import read_json, write_json
from geo_collector.tasks import activate, bind_tasks
from geo_collector.workflow import prepare_retry_failed, recover_current
from test_capture import FakeDevice as CaptureDevice, FakeEngine as CaptureEngine, fast_capture
from test_recovery import PACKAGE, FakeDevice as RecoveryDevice, engine as recovery_engine, is_ready, observation as rec_obs, perform, recipe, request_for


def _png(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _fast_recovery_clock(monkeypatch):
    clock = [0.0]
    def mono():
        return clock[0]
    def sleep(dt):
        clock[0] += max(float(dt), 4.0)
    monkeypatch.setattr("geo_collector.recovery.time.monotonic", mono)
    monkeypatch.setattr("geo_collector.recovery.time.sleep", sleep)


def test_toggle_reverted_to_before_unlocks_inflight_and_avoids_deadlock(tmp_path, monkeypatch):
    """If a toggle tap causes a transient ripple/shimmer then reverts to the exact pre-click page,
    resume detects reversion, clears inflight, and lets the next attempt or repair proceed."""
    _fast_recovery_clock(monkeypatch)
    before = rec_obs()
    shimmer = rec_obs(color="black")
    device = RecoveryDevice(before, shimmer)
    machine = recovery_engine(tmp_path, device=device)

    file, request = request_for(machine, defaults=[recipe()], risk="toggle")
    assert request["uncertain_action"] is True
    assert request["allowed_resolutions"] == ["resume", "repair.perception"]
    assert "before_snapshot" in machine.state["inflight"]
    assert Path(machine.state["inflight"]["before_snapshot"]).is_file()

    # Action replay is still strictly rejected while uncertain_action is active.
    with pytest.raises(ValueError, match="结果不确定"):
        submit_repair(file, plan=recipe(), sha256=request["sha256"])

    # Now the transient shimmer/toast disappears and the page reverts to the untouched pre-click screen.
    device.current = before
    device.after = rec_obs(ready=True)
    # On resume, inflight unlocks automatically and retries the default cleanly to completion!
    result = perform(machine, defaults=[recipe()], risk="toggle")
    assert is_ready(result)
    assert "inflight" not in machine.state
    assert read_json(file)["status"] == "reverted_to_before"
    assert any(
        '"toggle_reverted_to_before_confirmed"' in line
        for line in (tmp_path / "run" / "调试产物" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    )


def test_toggle_uncertain_action_allows_readonly_perception_repair_while_send_stays_locked(tmp_path, monkeypatch):
    """When a toggle opens an unrecognized redesigned panel, Agent can bind read-only perception
    without replaying any tap; uncertain_send remains strictly resume-only."""
    _fast_recovery_clock(monkeypatch)
    before = rec_obs()
    redesigned = replace(
        rec_obs(color="navy"),
        nodes=[{
            "package": PACKAGE, "resource_id": "new_sheet_title", "class_name": "android.widget.TextView",
            "text": "参考资料", "description": "", "bounds": (20, 120, 180, 155), "clickable": False,
        }],
    )
    device = RecoveryDevice(before, redesigned)
    machine = recovery_engine(tmp_path, device=device)

    file, request = request_for(machine, defaults=[recipe()], risk="toggle")
    assert request["uncertain_action"] is True
    assert request["allowed_resolutions"] == ["resume", "repair.perception"]

    # Read-only perception plan is accepted on uncertain_action and resolves without any extra click!
    plan = {"perception": {"citations_header": {"kind": "node", "attr": "resource_id", "value": "new_sheet_title"}}}
    submit_repair(file, plan=plan, sha256=request["sha256"])

    def ready_via_role(obs):
        return any(n.get("collector_role") == "citations_header" for n in obs.nodes)

    result = machine.perform("open", "进入目标页面", PACKAGE, ready_via_role, defaults=[recipe()], risk="toggle")
    assert ready_via_role(result)
    assert len(device.actions) == 1  # Never replayed the toggle tap!
    assert "inflight" not in machine.state

    # Contrast: uncertain_send MUST stay strictly resume-only and reject even perception plans.
    send_device = RecoveryDevice(before, None)
    send_machine = recovery_engine(tmp_path / "send", device=send_device)
    sfile, sreq = request_for(send_machine, defaults=[recipe()], risk="send")
    assert sreq["uncertain_send"] is True
    assert sreq["allowed_resolutions"] == ["resume"]
    with pytest.raises(ValueError, match="结果不确定"):
        submit_repair(sfile, plan={"perception": {"input": {"kind": "node", "attr": "text", "value": "打开"}}}, sha256=sreq["sha256"])


def test_inert_builtin_defaults_fall_through_and_preserve_agent_repair_budget(tmp_path, monkeypatch):
    """When builtin default #0 and #1 are inert toggles, perform advances through builtin #2
    automatically, and if all builtins fail it still asks the Agent rather than exhausting."""
    _fast_recovery_clock(monkeypatch)
    base = replace(
        rec_obs(),
        nodes=[
            {"package": PACKAGE, "resource_id": "btn_0", "class_name": "android.view.View", "text": "按钮0", "description": "", "bounds": (10, 100, 55, 140), "clickable": True},
            {"package": PACKAGE, "resource_id": "btn_1", "class_name": "android.view.View", "text": "按钮1", "description": "", "bounds": (65, 100, 110, 140), "clickable": True},
            {"package": PACKAGE, "resource_id": "btn_2", "class_name": "android.view.View", "text": "按钮2", "description": "", "bounds": (120, 100, 165, 140), "clickable": True},
        ],
    )
    ready_obs = rec_obs(ready=True)

    class SelectivePhone(RecoveryDevice):
        def tap(self, point, expected_package):
            self.actions.append(tuple(point))
            if point[0] >= 120:  # Only btn_2 opens the target!
                self.current = ready_obs

    defaults = [
        {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "resource_id", "value": "btn_0"}}]},
        {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "resource_id", "value": "btn_1"}}]},
        {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "resource_id", "value": "btn_2"}}]},
    ]
    phone = SelectivePhone(base)
    machine = recovery_engine(tmp_path / "ok", device=phone)
    assert is_ready(perform(machine, defaults=defaults, risk="toggle"))
    assert len(phone.actions) == 3
    assert machine.state.get("agent_requests", 0) == 0

    # If ALL 3 builtins are inert, perform MUST pause with NeedsRepair (not raise RuntimeError exhausted).
    dead_phone = RecoveryDevice(base)
    dead_machine = recovery_engine(tmp_path / "dead", device=dead_phone)
    with pytest.raises(NeedsRepair):
        perform(dead_machine, defaults=defaults, risk="toggle")
    assert len(dead_phone.actions) == 3
    assert dead_machine.state["agent_requests"] == 1


def test_perform_extend_if_waits_for_slow_modal_citation_sheet(tmp_path, monkeypatch):
    """When a 48-citation bottom sheet opens but loads rows slower than 12s, extend_if extends
    the wait deadline once so the step succeeds cleanly instead of timing out."""
    now = [0.0]

    def fake_mono():
        return now[0]

    def fake_sleep(dt):
        now[0] += 3.0

    monkeypatch.setattr("geo_collector.recovery.time.monotonic", fake_mono)
    monkeypatch.setattr("geo_collector.recovery.time.sleep", fake_sleep)

    before = rec_obs()
    sheet_loading = replace(rec_obs(color="gray"), activity="SheetLoading")
    sheet_ready = rec_obs(ready=True)

    class SlowSheetPhone(RecoveryDevice):
        def tap(self, point, expected_package):
            self.actions.append(tuple(point))
            self.current = sheet_loading

        def observe(self, ocr=False):
            if self.actions and now[0] >= 18.0:
                self.current = sheet_ready
            return self.current

    phone = SlowSheetPhone(before)
    machine = recovery_engine(tmp_path, device=phone)
    result = machine.perform(
        "citation.expand", "展开引用", PACKAGE, is_ready,
        defaults=[recipe()], risk="toggle",
        extend_if=lambda obs: obs.activity == "SheetLoading",
    )
    assert is_ready(result)
    assert len(phone.actions) == 1
    assert any(
        '"step_wait_extended"' in line
        for line in (tmp_path / "run" / "调试产物" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    )


def test_doubao_citation_expand_spec_hardening_and_renamed_id_fallback():
    """Doubao citation detection still works when tv_reference_title ID is absent, and
    citation_expand_spec emits region-scoped node, text, and OCR defaults."""
    W, H = 540, 1200
    nodes = [
        {"resource_id": f"{doubao.PACKAGE}:id/chat_root", "class_name": "android.widget.FrameLayout", "text": "", "description": "", "bounds": (0, 0, W, H), "clickable": False, "scrollable": False, "focused": False, "enabled": True, "package": doubao.PACKAGE},
        {"resource_id": f"{doubao.PACKAGE}:id/message_list", "class_name": "androidx.recyclerview.widget.RecyclerView", "text": "", "description": "", "bounds": (0, 130, W, 1000), "clickable": False, "scrollable": True, "focused": False, "enabled": True, "package": doubao.PACKAGE},
        {"resource_id": f"{doubao.PACKAGE}:id/input_text", "class_name": "android.widget.EditText", "text": "发消息或按住说话...", "description": "", "bounds": (75, 1090, 410, 1155), "clickable": True, "scrollable": False, "focused": False, "enabled": True, "package": doubao.PACKAGE},
        # Renamed / stripped resource_id on the citation label!
        {"resource_id": "", "class_name": "android.widget.TextView", "text": "搜索 14 个关键词，参考 48 篇资料", "description": "", "bounds": (38, 275, 420, 305), "clickable": False, "scrollable": False, "focused": False, "enabled": True, "package": doubao.PACKAGE},
    ]
    obs = Observation(_png(Image.new("RGB", (W, H), "white")), "<hierarchy/>", doubao.PACKAGE, "MainActivity", (W, H), (W, H), "16.2.0", nodes, [])
    vp = answer_viewport(obs)
    state = citation_state(obs, vp)
    assert state["present"] is True and state["expanded"] is False
    assert state["header"]["text"] == "搜索 14 个关键词，参考 48 篇资料"
    assert "region" in state["header"]

    defaults, hints = doubao.citation_expand_spec(state)
    targets = [d["actions"][0]["target"] for d in defaults]
    assert any(t.get("attr") == "resource_id" and t["value"].endswith("ll_reference_title") and "region" in t for t in targets)
    assert any(t.get("attr") == "resource_id" and t["value"].endswith("tv_reference_title") and "region" in t for t in targets)
    assert any(t.get("attr") == "text" and t["value"] == "搜索 14 个关键词，参考 48 篇资料" and "region" in t for t in targets)
    assert any(t.get("kind") == "ocr" and "region" in t for t in targets)
    assert hints


def test_cross_task_legacy_checkpoints_are_retained_only_by_their_verified_owner(tmp_path):
    """Xiaohe #38 and Doubao #53 cannot inherit each other's actions or evidence."""
    run_dir = tmp_path / "run"
    (run_dir / "调试产物").mkdir(parents=True)
    stale_req = run_dir / "调试产物" / "repairs" / "stale" / "request.json"
    write_json(stale_req, {"entry": "xiaohe", "question_index": 38, "step": "capture.review", "status": "pending"})

    state = {
        "entry": "xiaohe",
        "index": 38,
        "phase": "capture",
        "capture_objective": "capture.body",
        "flow_candidates": {"capture.question_top": {"recipe": {"actions": []}, "context": {}}},
        "layout_candidates": {"layout.exclude_band.top": {"recipe": {}, "context": {}}},
        "body_resume": {"entry": "xiaohe", "index": 38, "question": "小荷38题", "attempt": str(run_dir / "调试产物/xiaohe/038/capture-abc")},
        "products_resume": {"entry": "xiaohe", "index": 38, "question": "小荷38题", "phase": "list"},
        "capture_preparation": {"identity": ["小荷38题", "com.xiaohe.android", "xiaohe", 38], "stage": "citations"},
        "pending_request": str(stale_req),
        "tasks": [
            {"entry": "xiaohe", "index": 38, "text": "小荷38题", "status": "failed", "phase": "capture"},
            {"entry": "doubao", "index": 53, "text": "益气健脾口服液", "status": "pending", "phase": "start"},
        ],
    }
    from copy import deepcopy
    with pytest.raises(ValueError, match="断点"):
        bind_tasks(deepcopy(state), "phone")
    state.pop("capture_preparation")
    bind_tasks(state, "phone")
    with pytest.raises(ValueError, match="暂停"):
        activate(state, state["tasks"][1])
    assert Path(state["pending_request"]) == stale_req
    StepEngine(RecoveryDevice(rec_obs()), RuleStore(tmp_path / "rules"), run_dir, state)._close_request(stale_req, "deferred")
    retried = prepare_retry_failed(run_dir, state)
    assert retried == ["xiaohe/038"]
    activate(state, state["tasks"][1])
    for key in ("capture_objective", "flow_candidates", "layout_candidates", "body_resume", "products_resume", "pending_request"):
        assert key not in state
    assert state["tasks"][0]["checkpoint"]["products_resume"]["index"] == 38


def test_recapture_body_allowed_for_doubao_and_sets_conservative_scroll(tmp_path):
    """Doubao (and other direct-chat entries) can use recover --action recapture-body
    without resending, archiving the old body_resume and enabling conservative scroll."""
    W, H = 540, 1200
    doubao_nodes = [
        {"resource_id": f"{doubao.PACKAGE}:id/chat_root", "class_name": "android.widget.FrameLayout", "text": "", "description": "", "bounds": (0, 0, W, H), "clickable": False, "scrollable": False, "focused": False, "enabled": True, "package": doubao.PACKAGE},
        {"resource_id": f"{doubao.PACKAGE}:id/message_list", "class_name": "androidx.recyclerview.widget.RecyclerView", "text": "", "description": "", "bounds": (0, 130, W, 1000), "clickable": False, "scrollable": True, "focused": False, "enabled": True, "package": doubao.PACKAGE},
        {"resource_id": f"{doubao.PACKAGE}:id/input_text", "class_name": "android.widget.EditText", "text": "发消息或按住说话...", "description": "", "bounds": (75, 1090, 410, 1155), "clickable": True, "scrollable": False, "focused": False, "enabled": True, "package": doubao.PACKAGE},
    ]
    obs = Observation(_png(Image.new("RGB", (W, H), "white")), "<hierarchy/>", doubao.PACKAGE, "MainActivity", (W, H), (W, H), "16.2.0", doubao_nodes, [])

    class DoubaoPhone:
        serial = "HMQNW20521005321"
        def observe(self, ocr=False):
            return obs

    run_dir = tmp_path / "run"
    attempt = run_dir / "调试产物" / "doubao" / "053" / "capture-deadbeef1234"
    attempt.mkdir(parents=True)
    req_file = run_dir / "调试产物" / "repairs" / "r1" / "request.json"
    write_json(req_file, {"step": "capture.review", "entry": "doubao", "question_index": 53, "status": "pending"})

    body = {"attempt": str(attempt), "entry": "doubao", "index": 53, "question": "益气健脾口服液", "frame_files": [str(attempt / "frame-001.png")]}
    state = {
        "serial": "HMQNW20521005321",
        "entry": "doubao",
        "index": 53,
        "phase": "capture",
        "capture_objective": "capture.body",
        "body_resume": body,
        "pending_request": str(req_file),
        "tasks": [{"entry": "doubao", "index": 53, "text": "益气健脾口服液", "status": "needs_repair", "phase": "capture"}],
    }
    ctx = repair_context(state, "capture.review", "No matching overlap supported by multiple informative content bands")
    assert "recover.recapture-body" in ctx["allowed_resolutions"]

    recover_current(DoubaoPhone(), RuleStore(tmp_path / "rules"), run_dir, state, "recapture-body", "正文接缝失败，回顶保守重采")
    assert "body_resume" not in state
    assert "pending_request" not in state
    assert "capture_objective" not in state
    assert state["conservative_scroll"] == {"entry": "doubao", "index": 53}
    assert read_json(attempt / "superseded-checkpoint.json") == body
    assert read_json(req_file)["status"] == "superseded_by_recovery"
    assert state["tasks"][0]["phase"] == "capture"  # Never reset to input/send!


def test_body_seam_overshoot_backtracks_recovers_and_uses_conservative_scroll(tmp_path):
    """When a fast down-swipe overshoots past 100% viewport (zero overlap), AnswerCapture
    automatically backtracks upward, verifies strict original-pixel overlap, and switches
    to slow conservative swipes to finish the answer cleanly."""
    engine_ref = [None]

    class OvershootDevice(CaptureDevice):
        def __init__(self):
            super().__init__(references=False)
            self.overshot_once = False

        def swipe(self, start, end, duration=.4, expected_package=None):
            self.swipes.append((start, end, duration))
            delta = start[1] - end[1]
            body_started = bool(engine_ref[0] and engine_ref[0].state.get("body_resume", {}).get("frame_files"))
            # Simulate severe EMUI inertia on the very first fast downward body swipe.
            if body_started and delta > 0 and duration < .40 and not self.overshot_once:
                self.overshot_once = True
                delta = 680  # > viewport height (600) => zero overlap!
            self.offset = max(0, min(self.height - 600, self.offset + delta))

    phone = OvershootDevice()
    capture, engine = fast_capture(phone)
    engine_ref[0] = engine
    result = capture.run(phone.question, phone.package, tmp_path / "delivery", tmp_path / "debug")
    assert result["end_confirmed"] is True
    assert result["frame_count"] >= 3
    assert all(s["verified"] for s in result["seams"])
    assert any(name == "body_seam_backtrack_recovered" for name, _ in engine.events)
    assert "conservative_scroll" not in engine.state
    # After backtrack recovery, subsequent downward swipes used slow conservative duration (>= 0.45s).
    down_durations = [d for s, e, d in phone.swipes if s[1] > e[1]]
    assert any(d >= .45 for d in down_durations)


def test_transient_foreground_flicker_recovers_readonly_while_persistent_switch_stops():
    """A 1-frame OS notification/IME foreground flicker recovers via read-only re-check without
    aborting capture; a genuine persistent switch away from target package still stops cleanly."""
    base_dev = CaptureDevice(references=False)
    good_obs = base_dev.observe()
    flicker_obs = replace(good_obs, package="com.android.systemui")

    class FlickerDevice:
        def __init__(self, seq):
            self.seq = list(seq)
            self.actions = []

        def observe(self, ocr=False):
            return self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]

    # Case 1: Single transient flicker -> recovers cleanly with 0 actions.
    dev1 = FlickerDevice([flicker_obs, good_obs])
    eng1 = CaptureEngine(dev1)
    cap1 = AnswerCapture(dev1, eng1)
    cap1._sleep = lambda _: None
    cap1.package = base_dev.package
    obs = cap1._observe()
    assert obs.package == base_dev.package
    assert not dev1.actions
    assert any(name == "foreground_transient_recovered" for name, _ in eng1.events)

    # Case 2: Persistent switch to another app -> stops with CaptureError and 0 actions.
    other_obs = replace(good_obs, package="com.example.other")
    dev2 = FlickerDevice([other_obs, other_obs, other_obs])
    eng2 = CaptureEngine(dev2)
    cap2 = AnswerCapture(dev2, eng2)
    cap2._sleep = lambda _: None
    cap2.package = base_dev.package
    with pytest.raises(CaptureError, match="前台应用发生变化"):
        cap2._observe()
    assert not dev2.actions


def test_quota_exhausted_trips_entry_circuit_breaker_without_halting_other_entries(tmp_path, monkeypatch):
    """Under continue_on_error, a quota_exhausted failure marks the triggering task and skips
    remaining pending tasks for that same entry, does NOT trip the 3-failure global abort for
    other entries, and lets retry-failed cleanly requeue those skipped tasks later."""
    from geo_collector import workflow
    from geo_collector.platforms import kimi

    run_dir = tmp_path / "quota_batch"
    kimi_req_dir = run_dir / "调试产物" / "repairs" / "kimi-quota"
    kimi_req_dir.mkdir(parents=True)
    png_bytes = _png(Image.new("RGB", (1080, 2400), "white"))
    (kimi_req_dir / "screen.png").write_bytes(png_bytes)
    write_json(kimi_req_dir / "observation.json", {
        "package": kimi.PACKAGE,
        "activity": "com.moonshot.kimichat.MainActivity",
        "logical_size": [1080, 2400],
        "physical_size": [1080, 2400],
        "version": "3.2.1",
        "nodes": [
            {"package": kimi.PACKAGE, "class_name": "android.widget.ImageView", "resource_id": "",
             "text": "", "description": "重新发送", "bounds": [300, 340, 380, 420], "clickable": True},
            {"package": kimi.PACKAGE, "class_name": "android.widget.TextView", "resource_id": "",
             "text": "额度已用尽 去升级", "description": "", "bounds": [100, 480, 600, 540], "clickable": False},
        ],
        "texts": [],
    })
    req_file = kimi_req_dir / "request.json"
    write_json(req_file, {
        "version": 1,
        "request_id": "kimi-quota",
        "status": "pending",
        "step": "capture.review",
        "goal": "确认本题回答已生成完毕",
        "reason": "Kimi提示额度已用尽，未生成有效回答，不能重新发送",
        "entry": "kimi",
        "question_index": 1,
        "package": kimi.PACKAGE,
        "sha256": "0" * 64,
        "screenshot": str(kimi_req_dir / "screen.png"),
        "observation": str(kimi_req_dir / "observation.json"),
        "run_directory": str(run_dir),
        "allowed_resolutions": ["resume", "recover.skip-current"],
        "readonly": True,
        "uncertain_send": False,
        "uncertain_action": False,
    })

    state = {
        "mode": "batch",
        "serial": "fake-phone",
        "continue_on_error": True,
        "entries": ["kimi", "xiaohe"],
        "questions": [
            {"index": 1, "text": "问题一"},
            {"index": 2, "text": "问题二"},
            {"index": 3, "text": "问题三"},
        ],
        "tasks": [
            {"entry": "kimi", "index": 1, "text": "问题一", "status": "pending", "phase": "capture"},
            {"entry": "kimi", "index": 2, "text": "问题二", "status": "pending", "phase": "start"},
            {"entry": "kimi", "index": 3, "text": "问题三", "status": "pending", "phase": "start"},
            {"entry": "xiaohe", "index": 1, "text": "问题一", "status": "pending", "phase": "start"},
            {"entry": "xiaohe", "index": 2, "text": "问题二", "status": "pending", "phase": "start"},
            {"entry": "xiaohe", "index": 3, "text": "问题三", "status": "pending", "phase": "start"},
        ],
        "cursor": 0,
        "status": "pending",
    }
    write_json(run_dir / "调试产物" / "run.json", state)

    calls = []

    class DummyDevice:
        serial = "fake-phone"
        def launch(self, package, restart=False):
            calls.append(("launch", package))
        def observe(self, ocr=False):
            return Observation(png_bytes, "<hierarchy/>", kimi.PACKAGE, "Main", (1080, 2400), (1080, 2400), "3.2.1", [], [])

    def fake_advance(self, key, **kwargs):
        _, task = self._rows[key]
        calls.append(("advance", task["entry"], task["index"]))
        if task["entry"] == "kimi":
            assert task["index"] == 1, "subsequent kimi tasks must be skipped without executing"
            state["pending_request"] = str(req_file)
            state["entry"], state["index"], state["phase"] = "kimi", 1, "capture"
            task["status"] = "running"
            write_json(run_dir / "调试产物" / "run.json", state)
            self._pause_or_defer(task, run_dir / "调试产物" / "kimi" / "001", NeedsRepair(req_file))
            return self.inspect(key)
        task["submission"]["status"] = "confirmed"
        task.update(status="complete", phase="done", outcome="captured")
        return self.inspect(key)

    monkeypatch.setattr(workflow.TaskRunner, "advance", fake_advance)
    monkeypatch.setattr(workflow, "extract_run", lambda *a, **k: {"tasks": 1, "with_product_card": 0, "total_product_cards": 0, "jsonl": "", "csv": ""}, raising=False)

    workflow.run_questions(DummyDevice(), RuleStore(tmp_path / "rules"), run_dir, state, continue_on_error=True)

    assert [c for c in calls if c[0] == "advance"] == [
        ("advance", "kimi", 1),
        ("advance", "xiaohe", 1),
        ("advance", "xiaohe", 2),
        ("advance", "xiaohe", 3),
    ]
    kimi_tasks = [t for t in state["tasks"] if t["entry"] == "kimi"]
    xiaohe_tasks = [t for t in state["tasks"] if t["entry"] == "xiaohe"]
    assert all(t["status"] == "failed" and t.get("quota_exhausted") is True and t.get("entry_circuit_breaker") is True for t in kimi_tasks)
    assert all(t["status"] == "complete" for t in xiaohe_tasks)
    assert state["status"] == "incomplete"

    # When quota is restored later, retry-failed cleanly requeues all 3 kimi tasks and clears stale flags.
    retried = prepare_retry_failed(run_dir, state)
    assert retried == ["kimi/001", "kimi/002", "kimi/003"]
    assert all(t["status"] == "pending" and "quota_exhausted" not in t and "entry_circuit_breaker" not in t for t in kimi_tasks)
    assert kimi_tasks[0].get("retry_identity_required") is True
    assert "retry_identity_required" not in kimi_tasks[1]


def test_settled_reuses_ocr_on_unchanged_scroll_end_frame():
    """Unchanged scroll-end frames reuse previous viewport OCR without re-running RapidOCR."""
    phone = CaptureDevice(references=False)
    ocr_calls = [0]
    orig_observe = phone.observe

    def observe_no_ocr(ocr=False):
        obs = orig_observe(ocr=False)
        return replace(obs, texts=[]) if not ocr else obs

    def counting_recognize(obs):
        ocr_calls[0] += 1
        obs.texts = [{"text": "测试回答内容", "confidence": 0.99, "bounds": (20, 200, 300, 240)}]
        return obs.texts

    phone.observe = observe_no_ocr
    phone.recognize = counting_recognize
    cap, _ = fast_capture(phone)
    cap.package = phone.package
    cap.viewport = (0, 100, 360, 700)
    first = cap._settled(need_ocr=True)
    assert ocr_calls[0] == 1 and first.texts
    second = cap._settled(need_ocr=True, reuse_ocr_from=first, reuse_bounds=cap.viewport)
    assert ocr_calls[0] == 1, "unchanged frame should reuse OCR without another recognize() call"
    assert second.texts == first.texts
