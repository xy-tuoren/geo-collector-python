"""Offline tests for LessonStore casebook and pre-AI failure triage."""
import hashlib
from io import BytesIO
import json

from PIL import Image
import pytest

from geo_collector import cli, device
from geo_collector.device import Observation
from geo_collector.handoff import handoff_summary
from geo_collector.lessons import FAILURE_LIMIT, LessonStore
from geo_collector.platforms import PACKAGES
from geo_collector.recovery import StepEngine, save_observation
from geo_collector.rules import RuleStore
from geo_collector.storage import read_json, write_json
from geo_collector.triage import classify_failure


DOUYIN = PACKAGES["douyin"]
XIAOHE = PACKAGES["xiaohe"]


def _png_with_icon(size=(360, 800), color="white"):
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _paused_run(tmp_path, *, package=DOUYIN, entry="douyin-direct", activity="SearchResultActivity",
                step="douyin-direct.open_miniapp", nodes=None, texts=None, png=None, reason="找不到目标",
                allowed=None, rule_root=None):
    root = tmp_path / "batch"
    rules = rule_root or (tmp_path / "rules")
    rules.mkdir(parents=True, exist_ok=True)
    scene_dir = root / "调试产物" / "repairs" / "req1"
    obs = Observation(
        png or _png_with_icon(), "<hierarchy/>", package, activity,
        (360, 800), (360, 800), "40.4.0",
        nodes if nodes is not None else [
            {"package": package, "resource_id": f"{package}:id/retry_btn", "text": "重试",
             "description": "", "bounds": [120, 420, 240, 470], "clickable": True, "enabled": True},
        ],
        texts if texts is not None else [],
    )
    save_observation(scene_dir, obs)
    sha = hashlib.sha256(obs.png).hexdigest()
    req_file = scene_dir / "request.json"
    write_json(req_file, {
        "request_id": "req1", "status": "pending", "step": step, "entry": entry, "question_index": 1,
        "package": package, "goal": "进入小荷小程序", "reason": reason, "hints": [],
        "allowed_resolutions": allowed or ["resume", "teach.explore", "repair.perception"],
        "observation": str(scene_dir / "observation.json"), "screenshot": str(scene_dir / "screen.png"),
        "sha256": sha, "rule_assets": str(rules / "templates"), "checkpoint": {"body_frames": 0},
        "missing_evidence": [reason],
    })
    write_json(root / "调试产物" / "run.json", {
        "created_at": 100, "serial": "phone-1", "rule_root": str(rules),
        "mode": "batch", "entries": [entry], "questions": [{"index": 1, "text": "测试问题"}],
        "tasks": [{"entry": entry, "index": 1, "text": "测试问题", "phase": "open", "status": "needs_repair"}],
        "entry": entry, "index": 1, "status": "needs_repair", "pending_request": str(req_file),
    })
    return root, rules, req_file, obs


def test_repeated_publication_never_reactivates_a_disabled_lesson(tmp_path):
    store = LessonStore(tmp_path)
    spec = {"entry": "doubao", "note": "先核对新会话和输入框"}
    entry = store.add(spec, adoption_id="publication-1")
    store.disable(entry["id"])
    store.add(spec, adoption_id="publication-1")
    assert store.list() == []
    assert len(store.list(include_inactive=True)) == 1


def test_lesson_store_lifecycle_strict_recall_and_decay(tmp_path):
    store = LessonStore(tmp_path / "rules")
    saved = store.add({
        "entry": "douyin-direct",
        "step": "douyin-direct.open_miniapp",
        "activity": "SearchResultActivity",
        "match_texts": ["-10009", "网络错误"],
        "strategy": "transient_retry",
        "note": "抖音搜索出现 -10009 时用 --transient 点击重试，不要记入永久路径",
    })
    assert saved["active"] and saved["package"] == DOUYIN

    # Upserting identical lesson refreshes instead of duplicating.
    again = store.add({
        "entry": "douyin-direct",
        "step": "douyin-direct.open_miniapp",
        "activity": "SearchResultActivity",
        "match_texts": ["网络错误", "-10009"],
        "strategy": "transient_retry",
        "note": "抖音搜索出现 -10009 时用 --transient 点击重试，不要记入永久路径",
    })
    assert again["id"] == saved["id"] and len(store.list(include_inactive=True)) == 1

    # Strict match_texts gating: healthy page without -10009 must not recall it.
    assert store.recall(entry="douyin-direct", package=DOUYIN, step="douyin-direct.open_miniapp",
                        activity="SearchResultActivity", texts=["小荷AI医生", "进入"]) == []
    # Error page with -10009 recalls it cleanly.
    recalled = store.recall(entry="douyin-direct", package=DOUYIN, step="douyin-direct.open_miniapp",
                            activity="SearchResultActivity", texts=["网络错误 -10009", "重试"])
    assert len(recalled) == 1 and recalled[0]["id"] == saved["id"] and recalled[0]["strategy"] == "transient_retry"
    assert "-10009" in recalled[0]["matched"]

    # Wrong entry never recalls a douyin-direct scoped lesson.
    assert store.recall(entry="xiaohe", package=XIAOHE, step="douyin-direct.open_miniapp",
                        texts=["-10009"]) == []

    # Three consecutive failures auto-disable; success resets failures.
    for _ in range(FAILURE_LIMIT - 1):
        store.record_outcome(saved["id"], success=False, reason="未生效")
    assert store.list()
    store.record_outcome(saved["id"], success=True)
    assert store.list()[0]["failures"] == 0 and store.list()[0]["successes"] == 1
    for _ in range(FAILURE_LIMIT):
        store.record_outcome(saved["id"], success=False, reason="改版失效")
    assert store.list() == [] and len(store.list(include_inactive=True)) == 1


def test_offline_teach_lesson_staging_promotion_and_cli_commands(tmp_path, monkeypatch):
    monkeypatch.setattr(device, "Device", lambda **kw: pytest.fail("lessons and teach lesson must be offline"))
    root, rules, _, _ = _paused_run(
        tmp_path,
        texts=[{"text": "网络错误 -10009", "confidence": .99, "bounds": [40, 300, 320, 340]}],
    )

    # 1. Stage lesson bound to the paused run (not active in lessons.json yet).
    staged = cli.execute(cli.parser().parse_args([
        "teach", str(root), "lesson",
        "--strategy", "transient_retry",
        "--match", "-10009",
        "--note", "遇到 -10009 直接 --transient 点重试",
    ]))
    assert staged["staged"] is True and staged["promoted"] is False
    assert LessonStore(rules).list() == []

    # 2. Promoting flows after verified question completion promotes the staged lesson.
    state = read_json(root / "调试产物" / "run.json")
    engine = StepEngine(None, RuleStore(rules), root, state)
    engine.commit_flows()
    promoted = LessonStore(rules).list()
    assert len(promoted) == 1 and promoted[0]["step"] == "douyin-direct.open_miniapp"
    assert promoted[0]["activity"] == "SearchResultActivity"

    # 3. Handoff recalls the verified lesson automatically without leaking rule_root.
    summary = handoff_summary(root)
    assert summary["prior_lessons"][0]["id"] == promoted[0]["id"]
    assert str(rules) not in json.dumps(summary, ensure_ascii=False)

    # 4. Offline CLI `lessons` commands work end-to-end.
    listed = cli.execute(cli.parser().parse_args(["lessons", "--rule-dir", str(rules)]))
    assert len(listed["lessons"]) == 1
    cli.execute(cli.parser().parse_args(["lessons", "disable", promoted[0]["id"], "--rule-dir", str(rules), "--reason", "测试停用"]))
    assert cli.execute(cli.parser().parse_args(["lessons", "list", "--rule-dir", str(rules)]))["lessons"] == []
    cli.execute(cli.parser().parse_args(["lessons", "enable", promoted[0]["id"], "--rule-dir", str(rules)]))
    fb = cli.execute(cli.parser().parse_args(["lessons", "feedback", promoted[0]["id"], "--outcome", "success", "--rule-dir", str(rules)]))
    assert fb["lesson"]["successes"] == 1


def test_offline_lesson_obeys_batch_revision_and_dies_with_its_skipped_task(tmp_path):
    from geo_collector.tasks import bind_tasks, save_run
    from geo_collector.workflow import recover_current
    from types import SimpleNamespace

    root, rules, file, _ = _paused_run(tmp_path, allowed=["resume", "recover.skip-current"])
    run_file = root / "调试产物" / "run.json"
    state = read_json(run_file)
    state["questions"].append({"index": 2, "text": "不同问题"})
    state["tasks"].append({"entry": "douyin-direct", "index": 2, "text": "不同问题", "phase": "start", "status": "pending"})
    bind_tasks(state, state["serial"])
    save_run(root, state)
    args = cli.parser().parse_args(["teach", str(root), "--revision", str(state["revision"]), "lesson",
                                    "--note", "当前题的候选经验"])
    cli.execute(args)
    with pytest.raises(ValueError, match="修订"):
        cli.execute(args)
    state = read_json(run_file)
    assert state["tasks"][0]["checkpoint"]["lesson_candidates"]
    assert not state["tasks"][1]["checkpoint"].get("lesson_candidates")
    recover_current(SimpleNamespace(serial=state["serial"]), RuleStore(rules), root, state, "skip-current", "测试隔离")
    assert "lesson_candidates" not in state and not state["tasks"][0]["checkpoint"].get("lesson_candidates")
    assert LessonStore(rules).list() == []


@pytest.mark.parametrize("package,activity", [
    ("com.oppo.launcher", "Launcher"),
    ("com.android.systemui", "NotificationShade"),
    ("example.unrelated", "other.LoginActivity"),
])
def test_off_target_handoff_keeps_foreign_ui_private_and_pauses_for_agent(tmp_path, package, activity):
    from geo_collector.recovery import NeedsRepair
    from geo_collector.workflow import _unskippable_safety_blocker
    root, _, req_file, _ = _paused_run(
        tmp_path, package=package, activity=activity, step="capture.review",
        nodes=[{"package": package, "text": "登录", "clickable": True, "bounds": [70, 90, 150, 120]}],
        texts=[{"text": "无关应用内容", "confidence": .99, "bounds": [20, 70, 250, 140]}])
    req = read_json(req_file)
    req.update(run_directory=str(root), resume_repeats=1)
    write_json(req_file, req)
    handoff = handoff_summary(root, query=".*")
    assert handoff["triage"]["failure_class"] == "foreground_changed"
    assert handoff["triage"]["recommended_action"] == "verify_foreground"
    assert handoff["readonly"] and handoff["allowed_resolutions"] == ["resume"]
    assert not handoff["candidates"] and not handoff["screenshot"]
    assert not any(handoff["query_matches"].values()) and "无关应用内容" not in json.dumps(handoff, ensure_ascii=False)
    assert "询问用户" not in handoff["warning"]
    assert _unskippable_safety_blocker(NeedsRepair(req_file), {"phase": "capture"}, {})
    req.update(uncertain_action=True, allowed_resolutions=["resume"])
    write_json(req_file, req)
    locked = handoff_summary(root)
    assert locked["readonly"] and locked["allowed_resolutions"] == ["resume"]
    assert locked["triage"]["recommended_action"] == "resume_only"


def test_locked_screen_still_requires_personal_help():
    auth = classify_failure({"package": DOUYIN}, {"package": "com.android.systemui", "activity": "KeyguardActivity"})
    assert auth["failure_class"] == "user_action_required" and auth["recommended_action"] == "ask_user"


def test_optional_login_link_or_question_text_does_not_send_the_agent_to_the_user(tmp_path):
    from geo_collector.triage import personal_screen

    root, _, _, scene = _paused_run(tmp_path, nodes=[
        {"package": DOUYIN, "text": "登录", "clickable": True, "bounds": [280, 30, 340, 68]},
        {"package": DOUYIN, "class_name": "android.widget.EditText", "text": "请输入验证码", "bounds": [20, 80, 320, 150]},
    ])
    assert not personal_screen(scene)
    assert handoff_summary(root)["triage"]["recommended_action"] != "ask_user"


@pytest.mark.parametrize("activity,protected", [
    ("profile.AuthorActivity", False), ("author.AuthorProfileActivity", False),
    ("account.AuthActivity", True), ("auth.AuthorizationActivity", True),
    ("account.AuthorisationActivity", True), ("account.AuthenticationActivity", True),
])
def test_author_pages_and_authorization_windows_are_distinct(activity, protected):
    from geo_collector.triage import personal_screen

    frame = {"package": DOUYIN, "activity": f"{DOUYIN}.{activity}", "nodes": [], "texts": []}
    assert personal_screen(frame) is protected
    assert (classify_failure({"package": DOUYIN}, frame)["recommended_action"] == "ask_user") is protected


def test_login_challenge_in_a_shared_activity_has_no_actionable_handoff(tmp_path):
    from geo_collector.triage import personal_screen

    root, _, _, scene = _paused_run(tmp_path, nodes=[
        {"package": DOUYIN, "text": "短信登录", "bounds": [120, 220, 210, 275]},
        {"package": DOUYIN, "text": "获取验证码", "clickable": True, "bounds": [110, 440, 240, 500]},
    ])
    assert personal_screen(scene)
    info = handoff_summary(root, query=".*")
    assert info["triage"]["failure_class"] == "user_action_required"
    assert info["readonly"] and info["allowed_resolutions"] == ["resume"]
    assert not info["candidates"] and not info["screenshot"] and not any(info["query_matches"].values())


def test_foreign_scene_has_the_same_limits_for_inspection_preview_and_execution(tmp_path):
    from types import SimpleNamespace
    from geo_collector.recovery import submit_repair
    from geo_collector.tasks import key_for
    from geo_collector.teach import TeachSession
    from geo_collector.workflow import TaskRunner

    # An older request can list actions for the observed app instead of the task's app.
    root, rules, file, _ = _paused_run(
        tmp_path, package="other.app", allowed=["resume", "repair.explore", "teach.explore", "repair.perception"])
    state = read_json(root / "调试产物/run.json")
    device, store = SimpleNamespace(serial=state["serial"]), RuleStore(rules)
    runner = TaskRunner(device, store, root, state)
    info = handoff_summary(root)
    assert info["allowed_resolutions"] == ["resume"]
    assert runner.inspect(key_for(state, state["tasks"][0])).allowed_resolutions == ("resume",)
    status = TeachSession(device, store, root, state).status(observe=False)
    assert status["request"]["readonly"] and status["request"]["allowed_resolutions"] == ["resume"]
    plan = {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "text", "value": "重试"}}],
            "explore": True}
    before = file.read_bytes()
    preview = submit_repair(file, sha256=info["sha256"], plan=plan, preview=True)
    assert preview["allowed_resolutions"] == ["resume"] and preview["scene_check"] == "rejected"
    with pytest.raises(ValueError):
        submit_repair(file, sha256=info["sha256"], plan=plan)
    assert file.read_bytes() == before and not (file.parent / "response.json").exists()


@pytest.mark.parametrize("foreign_at_pause", [True, False])
def test_live_teach_status_keeps_unrelated_windows_out_of_the_reply(tmp_path, foreign_at_pause):
    from dataclasses import replace
    from types import SimpleNamespace
    from geo_collector.teach import TeachSession

    root, rules, _, scene = _paused_run(tmp_path, package="other.app" if foreign_at_pause else DOUYIN)
    current = replace(scene, package="other.app", nodes=[
        {"package": "other.app", "text": "无关窗口内容", "clickable": True, "bounds": [10, 20, 100, 70]}])
    state = read_json(root / "调试产物/run.json")
    device = SimpleNamespace(serial=state["serial"], observe=lambda **kwargs: current)
    session = TeachSession(device, RuleStore(rules), root, state)
    status = session.status()
    assert status.get("foreground_mismatch") and not status["goal_check"]
    assert not status.get("scene") and not status.get("page")
    assert not status["request"].get("screenshot") and not status["request"].get("observation")
    assert status["request"]["allowed_resolutions"] == ["resume"]
    assert "无关窗口内容" not in json.dumps(status, ensure_ascii=False)
    assert not (root / "调试产物/teach").exists()


def test_triage_separates_auth_transient_detector_and_ignores_medical_prose():
    # Auth / captcha activity skips AI.
    auth = classify_failure(
        {"step": "douyin.open_search", "package": DOUYIN},
        {"package": DOUYIN, "activity": "com.ss.android.ugc.aweme.account.LoginActivity", "nodes": [], "texts": []},
    )
    assert auth["failure_class"] == "user_action_required" and auth["skip_ai"] is True

    # Captcha UI label skips AI.
    captcha = classify_failure(
        {"step": "douyin.open_search", "package": DOUYIN},
        {"package": DOUYIN, "activity": "MainActivity", "nodes": [],
         "texts": [{"text": "请完成安全验证", "confidence": .98, "bounds": [40, 200, 300, 250]}]},
    )
    assert captcha["failure_class"] == "user_action_required" and captcha["skip_ai"] is True

    # Long medical prose containing words like "验证" or "错误" must NOT trigger auth/network false positives.
    prose = classify_failure(
        {"step": "citation.expand", "package": DOUYIN},
        {"package": DOUYIN, "activity": "MiniAppHostActivity0", "nodes": [],
         "texts": [{"text": "临床验证表明，如果长期用药错误可能会导致轻度脱水或电解质失衡，需要及时补充口服补液盐。",
                    "confidence": .99, "bounds": [20, 400, 340, 500]}]},
    )
    assert prose["failure_class"] == "ui_drift" and prose["skip_ai"] is False

    # Network error -10009 + 重试 button classified as transient_env with auto_retry_candidate.
    net = classify_failure(
        {"step": "douyin-direct.open_miniapp", "package": DOUYIN},
        {"package": DOUYIN, "activity": "SearchResultActivity", "nodes": [],
         "texts": [{"text": "网络错误 -10009", "confidence": .99, "bounds": [40, 300, 300, 340]},
                   {"text": "重试", "confidence": .99, "bounds": [120, 420, 240, 470]}]},
        candidates=[{"id": "o1", "label": "网络错误 -10009"}, {"id": "o2", "label": "重试"}],
    )
    assert net["failure_class"] == "transient_env" and net["auto_retry_candidate"] == "o2"

    # Capture seam review and unloaded product images classified as detector_gap.
    gap = classify_failure(
        {"step": "capture.review", "package": DOUYIN, "reason": "最后两帧接缝未通过原图像素检查"},
        {"package": DOUYIN, "activity": "MiniAppHostActivity0", "nodes": [], "texts": []},
    )
    assert gap["failure_class"] == "detector_gap" and gap["skip_ai"] is False
    img_wait = classify_failure(
        {"step": "products.images_wait", "package": DOUYIN, "reason": "药品图片未加载，等待超时"},
        {"package": DOUYIN, "activity": "MiniAppHostActivity0", "nodes": [], "texts": []},
    )
    assert img_wait["failure_class"] == "detector_gap" and img_wait["skip_ai"] is False
