"""End-to-end tests for v0.2.18 self-healing upgrades:
1. Per-task repair budget circuit breaker & recover --action skip-current
2. Zero-dependency OpenCV pure-icon candidate detection (ic1..icN) -> guarded SHA256 template
3. Hot-updatable declarative Platform Profiles (bubble_rgb, shortcut_labels, citation_title_patterns, loading/completion, viewport_trim, CLI & bundle sync)
"""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from geo_collector import cli
from geo_collector.capture_state import capture_viewport, citation_state, question_bubble
from geo_collector.device import Observation
from geo_collector.handoff import build_handoff, handoff_summary
from geo_collector.platforms import xiaohe
from geo_collector.profiles import attach_profile, profile_completion_visible, profile_loading_visible, validate_profile
from geo_collector.recovery import NeedsRepair, StepEngine, save_observation, submit_repair
from geo_collector.rules import RuleStore
from geo_collector.storage import read_json, write_json
from geo_collector.workflow import prepare_retry_failed, recover_current, run_questions


def _png(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_skip_current_isolates_stuck_task_and_blocks_uncertain_send(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "调试产物").mkdir(parents=True)
    req_file = run_dir / "调试产物" / "repairs" / "r1" / "request.json"
    write_json(req_file, {"step": "citation.expand", "entry": "doubao", "question_index": 1, "status": "pending"})

    attempt = run_dir / "调试产物" / "doubao" / "001" / "capture-112233"
    attempt.mkdir(parents=True)
    state = {
        "serial": "dev-1",
        "mode": "batch",
        "entry": "doubao",
        "index": 1,
        "phase": "capture",
        "cursor": 0,
        "pending_request": str(req_file),
        "body_resume": {"entry": "doubao", "index": 1, "question": "问题一", "attempt": str(attempt)},
        "capture_objective": "citation.expand",
        "tasks": [
            {"entry": "doubao", "index": 1, "text": "问题一", "status": "needs_repair", "phase": "capture", "repair_requests": 3},
            {"entry": "doubao", "index": 2, "text": "问题二", "status": "pending", "phase": "start"},
        ],
    }

    class StubPhone:
        serial = "dev-1"

    # Must block skip-current if send is uncertain!
    state["inflight"] = {"step": "doubao.send", "risk": "send"}
    with pytest.raises(ValueError, match="发送结果不确定"):
        recover_current(StubPhone(), RuleStore(tmp_path / "rules"), run_dir, state, "skip-current", "超过修复预算")
    state.pop("inflight")

    # Normal skip-current archives checkpoint, marks task failed+skipped, and advances cursor to task #2.
    recover_current(StubPhone(), RuleStore(tmp_path / "rules"), run_dir, state, "skip-current", "超过2轮修复预算")
    assert state["tasks"][0]["status"] == "failed"
    assert state["tasks"][0]["skipped"] is True
    assert state["cursor"] == 1
    assert state["status"] == "running"
    assert "pending_request" not in state and "body_resume" not in state and "capture_objective" not in state
    assert (attempt / "superseded-checkpoint.json").is_file()
    assert read_json(req_file)["status"] == "skipped_by_recovery"

    # retry-failed resets skipped tasks cleanly for a later retry pass.
    retried = prepare_retry_failed(run_dir, state)
    assert retried == ["doubao/001"]
    assert "skipped" not in state["tasks"][0]
    assert state["tasks"][0]["status"] == "pending"


def test_recovery_uses_paused_identity_even_with_an_earlier_failure(tmp_path):
    pending = tmp_path / "调试产物" / "repairs" / "second" / "request.json"
    write_json(pending, {"step": "doubao.new_session", "entry": "doubao", "question_index": 2, "status": "pending"})

    class Phone:
        serial = "device"

    state = {"serial": Phone.serial, "mode": "batch", "entry": "doubao", "index": 2, "cursor": 1,
             "status": "needs_repair", "pending_request": str(pending), "phase": "open",
             "tasks": [
                 {"entry": "doubao", "index": 1, "text": "甲", "phase": "capture", "status": "failed"},
                 {"entry": "doubao", "index": 2, "text": "乙", "phase": "open", "status": "needs_repair"},
                 {"entry": "doubao", "index": 3, "text": "丙", "phase": "start", "status": "pending"},
             ]}
    with pytest.raises(ValueError, match="暂停"):
        prepare_retry_failed(tmp_path, state)
    recover_current(Phone(), RuleStore(tmp_path / "rules"), tmp_path, state, "skip-current", "当前题无法打开")
    assert [t.get("skipped", False) for t in state["tasks"]] == [False, True, False]
    assert state["recovery_actions"][-1]["index"] == 2
    assert state["cursor"] == 2
    assert read_json(pending)["status"] == "skipped_by_recovery"


def test_max_repairs_per_task_circuit_breaker_and_handoff_hint(tmp_path):
    from test_workflow import Phone

    phone = Phone(entry="xiaohe")
    phone.unlocatable_entry = True
    run_dir = tmp_path / "batch"
    (run_dir / "调试产物").mkdir(parents=True)

    # Break xiaohe.new_session on task #1 only by hiding the new-session button when index==1.
    orig_observe = phone.observe
    active_q = [1]

    def custom_observe(ocr=False):
        obs = orig_observe(ocr=ocr)
        if active_q[0] == 1 and phone.stage == "old":
            stripped = [n for n in obs.nodes if n.get("description") != "开启新会话"]
            return Observation(obs.png, obs.xml, obs.package, obs.activity, obs.logical_size, obs.physical_size, obs.version, stripped, obs.texts)
        return obs

    phone.observe = custom_observe
    store = RuleStore(tmp_path / "rules")
    state = {
        "serial": phone.serial,
        "mode": "batch",
        "status": "running",
        "cursor": 0,
        "max_repairs_per_task": 2,
        "tasks": [
            {"entry": "xiaohe", "index": 1, "text": "顽固卡点题", "status": "pending", "phase": "start"},
            {"entry": "xiaohe", "index": 2, "text": "正常后续题", "status": "pending", "phase": "start"},
        ],
    }
    write_json(run_dir / "调试产物" / "run.json", state)

    # Attempt 1 on task #1 -> pauses with NeedsRepair (repair_requests == 1 < 2).
    with pytest.raises(NeedsRepair):
        run_questions(phone, store, run_dir, state)
    assert state["tasks"][0]["repair_requests"] == 1

    # Bump repair_requests to simulate 3rd pause and verify handoff circuit_breaker_hint appears.
    state["tasks"][0]["repair_requests"] = 3
    write_json(run_dir / "调试产物" / "run.json", state)
    summary = handoff_summary(run_dir)
    assert "recover.skip-current" in summary["allowed_resolutions"]
    assert "circuit_breaker_hint" in summary and "skip-current" in summary["circuit_breaker_hint"]

    # Expire the old scene via the engine, keeping both views of the checkpoint consistent.
    StepEngine(phone, store, run_dir, state)._close_request(Path(state["pending_request"]), "stale")
    state["tasks"][0]["repair_requests"] = 1  # next _request brings it to 2 == max_repairs_per_task!

    # Stop after task #1 is isolated by making task #2 pause once so we don't need full capture mock.
    def observe_both_broken(ocr=False):
        obs = orig_observe(ocr=ocr)
        if phone.stage == "old":
            stripped = [n for n in obs.nodes if n.get("description") != "开启新会话"]
            return Observation(obs.png, obs.xml, obs.package, obs.activity, obs.logical_size, obs.physical_size, obs.version, stripped, obs.texts)
        return obs

    phone.observe = observe_both_broken
    with pytest.raises(NeedsRepair):
        run_questions(phone, store, run_dir, state)
    assert state["tasks"][0]["status"] == "failed"
    assert state["tasks"][0]["circuit_breaker_tripped"] is True
    assert state["tasks"][0]["skipped"] is True
    assert state["cursor"] == 1
    assert state["tasks"][1]["status"] == "needs_repair"


def test_opencv_pure_icon_detection_handoff_preview_and_template_promotion(tmp_path):
    """A pure canvas-drawn '×' close icon with ZERO XML nodes and ZERO OCR text is detected
    as ic1 in handoff, previewed offline without disk writes, and promoted as a SHA256 template rule."""
    W, H = 540, 1200
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)
    # Top-right pure canvas close icon '×' inside a dark circle at (472..512, 74..114) — no XML node, no OCR!
    draw.ellipse((470, 72, 514, 116), outline=(30, 30, 30), width=3)
    draw.line((481, 83, 503, 105), fill=(20, 20, 20), width=4)
    draw.line((503, 83, 481, 105), fill=(20, 20, 20), width=4)
    # Normal body text covered by OCR (must NOT be emitted as icX).
    draw.rectangle((40, 300, 320, 332), fill=(60, 60, 60))

    png_bytes = _png(img)
    obs = Observation(
        png_bytes,
        "<hierarchy/>",
        xiaohe.PACKAGE,
        "MainActivity",
        (W, H),
        (W, H),
        "4.2.0",
        nodes=[
            {"package": xiaohe.PACKAGE, "resource_id": "root", "class_name": "android.widget.FrameLayout",
             "text": "", "description": "", "bounds": (0, 0, W, H), "clickable": False, "scrollable": False, "enabled": True},
        ],
        texts=[
            {"text": "正文普通段落内容", "confidence": 0.96, "bounds": (36, 296, 324, 336)},
        ],
    )

    run_dir = tmp_path / "run"
    store = RuleStore(tmp_path / "rules")
    req_dir = run_dir / "调试产物" / "repairs" / "req_icon"
    save_observation(req_dir, obs)
    digest = hashlib.sha256(png_bytes).hexdigest()
    req_file = req_dir / "request.json"
    request = {
        "version": 1,
        "request_id": "req_icon",
        "status": "pending",
        "step": "overlay.dismiss",
        "goal": "关闭无文字纯图标浮层",
        "reason": "未找到关闭控件",
        "entry": "xiaohe",
        "question_index": 1,
        "package": xiaohe.PACKAGE,
        "hints": [],
        "sha256": digest,
        "screenshot": str(req_dir / "screen.png"),
        "observation": str(req_dir / "observation.json"),
        "run_directory": str(run_dir),
        "rule_assets": str(store.assets),
        "readonly": False,
        "allowed_resolutions": ["resume", "repair.perception", "teach.explore", "repair.explore"],
    }
    write_json(req_file, request)
    state = {
        "status": "needs_repair",
        "entry": "xiaohe",
        "index": 1,
        "phase": "capture",
        "pending_request": str(req_file),
        "rule_root": str(store.root),
        "tasks": [{"entry": "xiaohe", "index": 1, "text": "测试问题", "status": "needs_repair", "phase": "capture"}],
    }
    write_json(run_dir / "调试产物" / "run.json", state)

    ctx = build_handoff(run_dir)
    icon_cands = [c for c in ctx["prompt"]["candidates"] if c.get("icon")]
    assert len(icon_cands) >= 1
    ic1 = icon_cands[0]
    assert ic1["id"] == "ic1"
    # Verify ic1 points directly at the top-right '×' icon (~492, 94)!
    bx1, by1, bx2, by2 = ic1["bounds"]
    assert 455 <= (bx1 + bx2) / 2 <= 525 and 60 <= (by1 + by2) / 2 <= 130

    # Offline --preview does NOT write template PNGs to disk.
    prev = submit_repair(req_file, candidate="ic1", sha256=digest, preview=True)
    assert prev["scene_check"] == "requires_resume"
    assert prev["next"] == "submit_then_resume"
    assert prev["inferred_target"]["kind"] == "template"
    assert not store.assets.exists() or not list(store.assets.glob("*.png"))

    # Actual submission writes SHA256 template asset and dispatches tap on resume!
    submit_repair(req_file, candidate="ic1", sha256=digest, preview=False)
    templates = list(store.assets.glob("*.png"))
    assert len(templates) == 1

    tapped = []
    closed_img = Image.new("RGB", (W, H), "white")
    closed_obs = Observation(_png(closed_img), "<hierarchy/>", xiaohe.PACKAGE, "MainActivity", (W, H), (W, H), "4.2.0", obs.nodes, [])

    class IconPhone:
        def __init__(self):
            self.cur = obs
        def observe(self, ocr=True):
            return self.cur
        def tap(self, pt, expected_package=None):
            tapped.append(pt)
            self.cur = closed_obs

    engine = StepEngine(IconPhone(), store, run_dir, state)
    done = engine.perform("overlay.dismiss", "关闭浮层", xiaohe.PACKAGE, lambda o: o is closed_obs)
    assert done is closed_obs
    assert len(tapped) == 1
    assert 470 <= tapped[0][0] <= 515 and 72 <= tapped[0][1] <= 116


def test_handoff_limit_and_query_never_renumber_frozen_icons(tmp_path, monkeypatch):
    image = Image.new("RGB", (540, 1200), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((470, 72, 514, 116), outline="black", width=3)
    draw.line((481, 83, 503, 105), fill="black", width=4)
    draw.line((503, 83, 481, 105), fill="black", width=4)
    nodes = [{"text": f"控件{i}", "resource_id": f"app:id/button_{i}", "clickable": True,
              "bounds": [10, 200 + i*24, 100, 218 + i*24]} for i in range(35)]
    scene = Observation(_png(image), "<hierarchy/>", xiaohe.PACKAGE, "Main", image.size, image.size, "1", nodes, [])
    engine = StepEngine(None, RuleStore(tmp_path / "rules"), tmp_path, {"entry": "xiaohe", "index": 1})
    with pytest.raises(NeedsRepair) as stopped:
        engine._request("overlay.dismiss", "关闭浮层", scene, (), "改版")
    file = Path(stopped.value.request)
    monkeypatch.setattr("geo_collector.handoff.detect_pure_icons", lambda *_a, **_k: pytest.fail("同一请求只检测一次"))
    tables = [build_handoff(tmp_path, limit=n)["targets"] for n in (16, 24, 48)]
    assert "n17" not in tables[0] and "n17" in tables[1]
    assert all(t["ic1"] == tables[0]["ic1"] for t in tables)
    assert handoff_summary(tmp_path, query="控件31")["query_matches"]["nodes"]
    assert submit_repair(file, candidate="ic1", sha256=read_json(file)["sha256"], preview=True)["next"] == "submit_then_resume"
    (file.parent / "candidates.json").write_text("{}")
    with pytest.raises(ValueError, match="候选表"):
        submit_repair(file, candidate="ic1", sha256=read_json(file)["sha256"])
    assert not (file.parent / "response.json").exists()


def test_declarative_platform_profile_hot_update_cli_and_bundle_sync(tmp_path):
    """Hot-updatable Platform Profile overrides bubble_rgb, citation_title_patterns,
    shortcut_labels, loading_patterns, completion_markers, and viewport_trim, and syncs via rules export/import."""
    # Reject unsafe / invalid profile configs.
    with pytest.raises(ValueError, match="嵌套量词"):
        validate_profile({"loading_patterns": [r"(a+)+b"]})
    with pytest.raises(ValueError, match="范围过宽"):
        validate_profile({"bubble_rgb": {"r": [0, 255], "g": [0, 255], "b": [0, 255]}})

    W, H = 540, 1200
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)
    # Redesigned royal-purple user question bubble RGB (138, 68, 226) — default Xiaohe teal mask won't match!
    draw.rounded_rectangle((220, 180, 510, 250), 20, fill=(138, 68, 226))

    nodes = [
        {"package": xiaohe.PACKAGE, "class_name": "android.widget.ScrollView", "scrollable": True,
         "bounds": (0, 120, W, 1020), "text": "", "description": ""},
        {"package": xiaohe.PACKAGE, "class_name": "android.widget.TextView", "clickable": True,
         "bounds": (30, 950, 160, 995), "text": "春节问健康", "description": ""},
        {"package": xiaohe.PACKAGE, "class_name": "android.widget.TextView", "clickable": False,
         "bounds": (40, 285, 360, 325), "text": "已检索 6 条临床证据", "description": ""},
        {"package": xiaohe.PACKAGE, "class_name": "android.widget.TextView", "clickable": True,
         "bounds": (40, 860, 150, 900), "text": "已完成核验", "description": ""},
        {"package": xiaohe.PACKAGE, "class_name": "android.widget.EditText", "clickable": True,
         "bounds": (30, 1060, 510, 1140), "text": "输入问题", "description": ""},
    ]
    texts = [
        {"text": "发烧喝什么水", "confidence": 0.98, "bounds": (245, 198, 490, 232)},
    ]
    raw_obs = Observation(_png(img), "<hierarchy/>", xiaohe.PACKAGE, "MainActivity", (W, H), (W, H), "5.0.0", nodes, texts)
    base_vp = (0, 120, W, 1020)

    # Without profile override: purple bubble is unrecognized, new citation wording is unrecognized, shortcut isn't trimmed.
    assert question_bubble(raw_obs, "发烧喝什么水", base_vp) is None
    assert citation_state(raw_obs, base_vp)["present"] is False
    cvp_before, _ = capture_viewport(raw_obs, base_vp)
    assert cvp_before[3] == 1020

    # Apply declarative profile override!
    prof = validate_profile({
        "entry": "xiaohe",
        "bubble_rgb": {"r": [120, 155], "g": [50, 90], "b": [205, 245]},
        "citation_title_patterns": [r"^已检索\s*\d+\s*条临床证据$"],
        "shortcut_labels": ["春节问健康"],
        "loading_patterns": [r"^深度汇总中$"],
        "completion_markers": ["已完成核验"],
        "viewport_trim": {"left": 0.02, "right": 0.02},
        "swipe_duration": 0.42,
    })
    decorated = attach_profile(raw_obs, prof)

    qb = question_bubble(decorated, "发烧喝什么水", base_vp)
    assert qb is not None and qb["bounds"][1] >= 175
    cit = citation_state(decorated, base_vp)
    assert cit["present"] is True and cit["method"] == "profile_citation_pattern"
    cvp_after, _ = capture_viewport(decorated, base_vp)
    assert cvp_after[3] < 950  # Trimmed above '春节问健康'!
    assert cvp_after[0] > 0 and cvp_after[2] < W  # Horizontal trim applied!
    assert profile_completion_visible(decorated, base_vp) is True
    assert profile_loading_visible(decorated, [{"text": "深度汇总中"}]) is True

    # CLI profile-set -> profile-show -> export -> import onto a fresh machine!
    dir_a = tmp_path / "rules_a"
    dir_b = tmp_path / "rules_b"
    bundle = tmp_path / "profile-bundle.zip"

    res_set = cli.execute(cli.parser().parse_args([
        "rules", "profile-set", "--rule-dir", str(dir_a), "--entry", "xiaohe",
        "--json", '{"shortcut_labels":["春节问健康"],"swipe_duration":0.42}',
    ]))
    assert res_set["profile"]["shortcut_labels"] == ["春节问健康"]

    shown_a = cli.execute(cli.parser().parse_args(["rules", "profile-show", "--rule-dir", str(dir_a), "--entry", "xiaohe"]))
    assert shown_a["profiles"]["xiaohe"]["swipe_duration"] == 0.42

    cli.execute(cli.parser().parse_args(["rules", "export", str(bundle), "--rule-dir", str(dir_a)]))
    cli.execute(cli.parser().parse_args(["rules", "import", str(bundle), "--rule-dir", str(dir_b)]))
    shown_b = cli.execute(cli.parser().parse_args(["rules", "profile-show", "--rule-dir", str(dir_b), "--entry", "xiaohe"]))
    assert shown_b["profiles"]["xiaohe"]["shortcut_labels"] == ["春节问健康"]
    assert shown_b["profiles"]["xiaohe"]["swipe_duration"] == 0.42


def test_capture_review_accepts_profile_repair_and_promotes_on_commit(tmp_path):
    """Submitting a declarative {'profile': ...} repair during capture.review previews offline,
    decorates observations immediately, and promotes into RuleStore only upon commit_layouts."""
    W, H = 540, 1200
    obs = Observation(
        _png(Image.new("RGB", (W, H), "white")),
        "<hierarchy/>",
        xiaohe.PACKAGE,
        "MainActivity",
        (W, H),
        (W, H),
        "5.1.0",
        nodes=[],
        texts=[],
    )
    run_dir = tmp_path / "run"
    store = RuleStore(tmp_path / "rules")
    req_dir = run_dir / "调试产物" / "repairs" / "req_prof"
    save_observation(req_dir, obs)
    digest = hashlib.sha256(obs.png).hexdigest()
    req_file = req_dir / "request.json"
    write_json(req_file, {
        "version": 1,
        "request_id": "req_prof",
        "status": "pending",
        "step": "capture.review",
        "goal": "交付通过验收的截图",
        "reason": "底部新版活动栏遮挡接缝",
        "entry": "xiaohe",
        "question_index": 1,
        "package": xiaohe.PACKAGE,
        "hints": [],
        "sha256": digest,
        "screenshot": str(req_dir / "screen.png"),
        "observation": str(req_dir / "observation.json"),
        "run_directory": str(run_dir),
        "rule_assets": str(store.assets),
        "readonly": True,
        "allowed_resolutions": ["resume", "repair.perception", "repair.layout", "repair.profile"],
    })
    state = {
        "status": "needs_repair",
        "entry": "xiaohe",
        "index": 1,
        "phase": "capture",
        "pending_request": str(req_file),
        "rule_root": str(store.root),
        "tasks": [{"entry": "xiaohe", "index": 1, "text": "测试", "status": "needs_repair", "phase": "capture"}],
    }
    write_json(run_dir / "调试产物" / "run.json", state)

    plan = {"profile": {"shortcut_labels": ["夏日清凉问诊"], "viewport_trim": {"bottom": 0.03}}}
    prev = submit_repair(req_file, plan=plan, sha256=digest, preview=True)
    assert prev["profile"]["shortcut_labels"] == ["夏日清凉问诊"]
    assert store.get_profile("xiaohe") == {}

    submit_repair(req_file, plan=plan, sha256=digest, preview=False)

    class StubPhone:
        def observe(self, ocr=True):
            return obs

    engine = StepEngine(StubPhone(), store, run_dir, state)
    decorated = engine.review_capture(obs)
    assert "profile.xiaohe" in state["profile_candidates"]
    assert store.get_profile("xiaohe") == {}  # Not promoted until whole question verifies!

    from geo_collector.profiles import get_profile
    assert get_profile(decorated)["shortcut_labels"] == ["夏日清凉问诊"]

    engine.commit_layouts()
    assert "profile_candidates" not in state
    assert store.get_profile("xiaohe")["shortcut_labels"] == ["夏日清凉问诊"]
    assert store.get_profile("xiaohe")["viewport_trim"] == {"bottom": 0.03}


def test_conditional_step_request_superseded_by_progress(tmp_path):
    """When step_A pauses and on resume an outer subgoal guard skips step_A and enters step_B
    for the same (entry, index), StepEngine supersedes step_A's non-uncertain request cleanly."""
    W, H = 540, 1200
    obs = Observation(
        _png(Image.new("RGB", (W, H), "white")),
        "<hierarchy/>",
        xiaohe.PACKAGE,
        "MainActivity",
        (W, H),
        (W, H),
        "5.1.0",
        nodes=[],
        texts=[],
    )
    run_dir = tmp_path / "run"
    (run_dir / "调试产物").mkdir(parents=True)
    store = RuleStore(tmp_path / "rules")
    req_file = run_dir / "调试产物" / "repairs" / "r_step_a" / "request.json"
    write_json(req_file, {
        "version": 1,
        "request_id": "r_step_a",
        "status": "pending",
        "step": "baidu-health.open_tab",
        "entry": "baidu-health",
        "question_index": 1,
        "uncertain_send": False,
        "uncertain_action": False,
    })
    state = {
        "status": "running",
        "entry": "baidu-health",
        "index": 1,
        "pending_request": str(req_file),
        "tasks": [{"entry": "baidu-health", "index": 1, "text": "测试", "status": "running"}],
    }

    class StubPhone:
        def observe(self, ocr=True):
            return obs

    engine = StepEngine(StubPhone(), store, run_dir, state)
    res = engine.perform("baidu-health.open_chat", "进入对话页", xiaohe.PACKAGE, lambda o: True)
    assert res is obs
    assert "pending_request" not in state
    assert read_json(req_file)["status"] == "superseded_by_progress"

    # Uncertain send request (or responded repair for a later step) must NEVER be auto-superseded!
    req_uncertain = run_dir / "调试产物" / "repairs" / "r_send" / "request.json"
    write_json(req_uncertain, {
        "version": 1,
        "request_id": "r_send",
        "status": "pending",
        "step": "baidu-health.send",
        "entry": "baidu-health",
        "question_index": 1,
        "uncertain_send": True,
    })
    state["pending_request"] = str(req_uncertain)
    with pytest.raises(RuntimeError, match="断点的步骤或题目身份不匹配"):
        engine.perform("baidu-health.open_chat", "进入对话页", xiaohe.PACKAGE, lambda o: False)
    assert state["pending_request"] == str(req_uncertain)
    assert read_json(req_uncertain)["status"] == "pending"


def test_real_device_stress_fixes_kmp_miniapp_reading_order_baidu_tabs_and_home_recover(tmp_path):
    """Regression tests for the 4 production edge cases caught during the 20-task real-device stress run."""
    from geo_collector.capture_state import _sort_reading_order
    from geo_collector.platforms import baidu_common, douyin, douyin_direct, toutiao

    # 1) ByteDance KMP MiniApp activity + 39px inner 'close' glyph + new_session offset
    kmp_act = "com.bytedance.kmp.open_platform.kmp_miniapp_business_impl.process.container.MiniAppChildProcessMultiInsActivity0"
    assert douyin.is_miniapp_activity(kmp_act) is True
    kmp_nodes = [
        {"package": douyin.PACKAGE, "class_name": "android.widget.FrameLayout", "bounds": [0, 0, 1080, 2400], "text": "", "description": ""},
        {"package": douyin.PACKAGE, "class_name": "android.view.View", "bounds": [876, 163, 926, 174], "text": "", "description": "more button"},
        {"package": douyin.PACKAGE, "class_name": "android.view.View", "bounds": [986, 149, 1025, 188], "text": "", "description": "close"},
        {"package": douyin.PACKAGE, "class_name": "android.widget.EditText", "bounds": [40, 2120, 1040, 2240], "text": "发送消息", "description": ""},
    ]
    kmp_texts = [
        {"text": "小荷AI医生", "confidence": 0.99, "bounds": [127, 140, 364, 192]},
    ]
    kmp_obs = Observation(
        _png(Image.new("RGB", (1080, 2400), "white")),
        '<hierarchy><node class="android.widget.EditText" bounds="[40,2120][1040,2240]" hint="发送消息" password="false"/></hierarchy>',
        douyin.PACKAGE,
        kmp_act,
        (1080, 2400),
        (1080, 2400),
        "32.9.0",
        nodes=kmp_nodes,
        texts=kmp_texts,
    )
    assert douyin.miniapp_ready(kmp_obs) is True
    assert douyin_direct._shell(kmp_obs) is not None
    ns_defs = douyin_direct._new_session_defaults(kmp_obs)
    assert len(ns_defs) == 1
    assert toutiao.search_results_ready(kmp_obs, "测试") is False

    # 2) 2D reading-order grouping when '(III)' y1 sits 5px lower than surrounding Chinese text on the same line
    split_row = [
        {"text": "口服补液盐散", "confidence": 0.99, "bounds": (183, 502, 471, 566)},
        {"text": "能和蒙脱石散一起吃", "confidence": 0.95, "bounds": (583, 502, 1012, 565)},
        {"text": "(III)", "confidence": 0.89, "bounds": (487, 507, 564, 560)},
        {"text": "吗？", "confidence": 0.85, "bounds": (184, 580, 260, 632)},
    ]
    ordered = _sort_reading_order(split_row)
    assert "".join(x["text"] for x in ordered) == "口服补液盐散(III)能和蒙脱石散一起吃吗？"

    # 3) Baidu center_ai_tab_defaults returns back on VideoTabActivity and dead-center TabWidget first on MainActivity
    video_obs = Observation(
        _png(Image.new("RGB", (1080, 2400), "white")),
        "<hierarchy/>",
        baidu_common.PACKAGE,
        "com.baidu.searchbox.video.feedflow.tab.VideoTabActivity",
        (1080, 2400),
        (1080, 2400),
        "15.87.0",
        nodes=[{"package": baidu_common.PACKAGE, "class_name": "android.widget.TextView", "text": "选集", "description": "", "bounds": [200, 2200, 500, 2320]}],
        texts=[],
    )
    assert baidu_common.center_ai_tab_defaults(video_obs) == [{"actions": [{"type": "back"}]}]

    main_obs = Observation(
        _png(Image.new("RGB", (1080, 2400), "white")),
        "<hierarchy/>",
        baidu_common.PACKAGE,
        "com.baidu.searchbox.MainActivity",
        (1080, 2400),
        (1080, 2400),
        "15.87.0",
        nodes=[
            {"package": baidu_common.PACKAGE, "resource_id": "android:id/tabs", "class_name": "android.widget.TabWidget", "text": "", "description": "", "bounds": [0, 2200, 1080, 2360]},
            {"package": baidu_common.PACKAGE, "class_name": "android.widget.ImageView", "text": "", "description": "", "bounds": [390, 2205, 425, 2235]},
        ],
        texts=[],
    )
    first_tab_def = baidu_common.center_ai_tab_defaults(main_obs)[0]
    assert first_tab_def["actions"][0]["target"]["value"] == "android:id/tabs"
    assert first_tab_def["actions"][0]["target"]["offset"] == [0.5, 0.5]

    # 4) recover_current('retry-current') warm-launches target package when phone fell back to launcher
    run_dir = tmp_path / "home_recover"
    (run_dir / "调试产物").mkdir(parents=True)
    req_file = run_dir / "调试产物" / "repairs" / "r_home" / "request.json"
    write_json(req_file, {"step": "capture.review", "entry": "baidu-wenxin", "question_index": 2, "status": "pending"})
    rec_state = {
        "serial": "dev-1",
        "mode": "batch",
        "entry": "baidu-wenxin",
        "index": 2,
        "phase": "capture",
        "pending_request": str(req_file),
        "tasks": [{"entry": "baidu-wenxin", "index": 2, "text": "肝性脑病", "status": "needs_repair", "phase": "capture"}],
    }
    launched = []

    class LauncherPhone:
        serial = "dev-1"
        pkg = "com.miui.home"

        def launch(self, package, restart=False):
            launched.append((package, restart))
            self.pkg = package

        def observe(self, ocr=True):
            return Observation(_png(Image.new("RGB", (540, 1200), "white")), "<hierarchy/>", self.pkg, "Act", (540, 1200), (540, 1200), "1.0", [], [])

    recover_current(LauncherPhone(), RuleStore(tmp_path / "rules"), run_dir, rec_state, "retry-current", "桌面热唤醒")
    assert launched == [(baidu_common.PACKAGE, False)]
    assert rec_state["status"] == "running"


def test_new_profile_keeps_precedence_when_an_old_rule_records_a_late_success(tmp_path):
    from geo_collector.profiles import get_profile

    store = RuleStore(tmp_path / "rules")
    obs = Observation(_png(Image.new("RGB", (540, 1200), "white")), "<hierarchy/>",
                      "com.aliyun.tongyi", "com.ucpro.MainActivity", (540, 1200), (540, 1200),
                      "7.7.7", nodes=[], texts=[])
    store.set_profile("qianwen", {"viewport_trim": {"left": 0.0}})
    step = "profile.qianwen"
    old_revision = store.get(obs.package, step)["revision"]
    store.promote(obs.package, step, {"profile": {"entry": "qianwen", "viewport_trim": {"top": .0125}}},
                  obs, "agent", entry="qianwen")
    # The older profile participated before repair. Its reuse receipt is written last.
    store.record_success(obs.package, step, old_revision, obs)
    fresh = StepEngine(object(), RuleStore(store.root), tmp_path / "second", {"entry": "qianwen"})
    assert get_profile(fresh.decorate(obs))["viewport_trim"] == {"top": .0125}
    assert store.get_profile("qianwen")["viewport_trim"] == {"top": .0125}


def test_rule_store_profile_candidates_match_across_activities_and_ratios(tmp_path):
    store = RuleStore(tmp_path / "rules")
    # Save a platform profile with activity="" and empty screen_size (as `rules profile-set` does).
    store.set_profile("qianwen", {"viewport_trim": {"left": 0.03}})
    # Must still resolve when queried on a real Activity and a different portrait aspect ratio.
    obs = Observation(
        _png(Image.new("RGB", (720, 1280), "white")),
        "<hierarchy/>",
        "com.aliyun.tongyi",
        "com.ucpro.MainActivity",
        (720, 1280),
        (720, 1280),
        "7.5.7",
        [],
        [],
    )
    cands = store.candidates("com.aliyun.tongyi", "profile.qianwen", obs)
    assert len(cands) == 1
    assert cands[0]["recipe"]["profile"]["viewport_trim"]["left"] == 0.03
    assert store.get_profile("qianwen", obs)["viewport_trim"]["left"] == 0.03


