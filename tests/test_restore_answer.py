"""Resume a disconnected Doubao question without collecting a different thread."""
from copy import deepcopy
from pathlib import Path

import pytest

from geo_collector import cli, workflow
from geo_collector.capture import AnswerCapture
from geo_collector.recovery import NeedsRepair, load_observation, submit_repair
from geo_collector.repair_preview import preview_plan
from geo_collector.rules import RuleStore
from geo_collector.storage import read_json
from test_doubao import SyntheticDoubaoPhone, _make_obs, _node


class ReconnectedPhone(SyntheticDoubaoPhone):
    def observe(self, ocr=False):
        if self.stage == "threads":
            # A thread title is not a user bubble, even if it matches exactly.
            return _make_obs([_node("history_item", text=self.question, bounds=(30, 300, 490, 370), clickable=True)])
        page = super().observe(ocr)
        if self.stage == "old_chat":
            page.nodes.append(_node("history", desc="对话列表", bounds=(10, 56, 58, 115), clickable=True))
        return page

    def tap(self, point, expected_package=None):
        if self.stage == "old_chat" and point[0] < 60 and point[1] < 120:
            self.calls.append(("open_history",))
            self.stage = "threads"
        elif self.stage == "threads":
            self.calls.append(("old_thread",))
            self.stage, self.offset = "answer", 0
        else:
            super().tap(point, expected_package)


class NativeHistoryPhone(ReconnectedPhone):
    """The history label is abbreviated by the app. Only the host can choose it."""
    title = "这次的讨论"
    thread_offset = 1050

    def observe(self, ocr=False):
        if self.stage == "threads":
            return _make_obs([
                _node("side_bar_container", bounds=(0, 0, 450, 1200)),
                _node("layout_middle_range", bounds=(20, 150, 430, 1100)),
                _node("container", bounds=(20, 270, 430, 365), clickable=True),
                _node("tv_title", text=self.title, bounds=(60, 295, 410, 340)),
            ])
        page = super().observe(ocr)
        if self.stage == "old_chat":
            page.nodes = [n for n in page.nodes if n.get("description") != "对话列表"
                          and "msg_action_" not in n.get("resource_id", "")]
            page.nodes.extend([
                _node("back_icon", desc="对话列表", bounds=(10, 56, 58, 115), clickable=True),
                _node("topic_text", text="话题", bounds=(150, 450, 390, 500)),
            ])
        return page

    def tap(self, point, expected_package=None):
        assert expected_package == self.package
        previous = self.stage
        super().tap(point, expected_package)
        if previous == "threads":
            self.offset = self.thread_offset


@pytest.fixture
def interrupted(tmp_path, monkeypatch):
    phone = ReconnectedPhone()
    phone.voice_mode = False
    question = "这是要找回的测试原题"
    run = {"mode": "batch", "serial": phone.serial, "entries": ["doubao"], "cursor": 0,
           "questions": [{"index": 1, "text": question}], "status": "pending",
           "tasks": [{"entry": "doubao", "index": 1, "text": question, "phase": "start", "status": "pending"}]}
    root, store = tmp_path / "batch", RuleStore(tmp_path / "rules")
    monkeypatch.setattr("geo_collector.recovery.time.sleep", lambda _: None)
    with monkeypatch.context() as failure:
        def disconnect(*args, **kwargs):
            raise RuntimeError("connection interrupted after confirmed submission")
        failure.setattr(AnswerCapture, "run", disconnect)
        workflow.run_questions(phone, store, root, run)
    assert run["status"] == "incomplete" and run["tasks"][0]["submission"]["status"] == "confirmed"
    phone.stage, phone.offset = "old_chat", 0
    phone.calls.clear()
    return phone, store, root, run


@pytest.mark.parametrize("resume_with", ["resume", "retry-failed", "retry-current", "animating"])
def test_resume_finds_the_history_list_and_reads_back_the_selected_thread_without_resending(interrupted, monkeypatch, resume_with):
    from geo_collector.handoff import handoff_summary

    previous, store, root, run = interrupted
    phone = NativeHistoryPhone()
    phone.__dict__.update(previous.__dict__)
    if resume_with == "animating":
        # A real history selection can leave a still-moving frame after the first scroll.
        observe = phone.observe
        seen = set()
        def animate(ocr=False):
            scrolls = sum(call[0] == "swipe" for call in phone.calls)
            if scrolls == 1 and not seen:
                seen.add(scrolls)
                phone.offset += 80
                moving = observe(ocr)
                phone.offset -= 80
                return moving
            return observe(ocr)
        phone.observe = animate
    saved = deepcopy(run["tasks"][0]["submission"])
    init = AnswerCapture.__init__

    def fast_init(self, *args, **kwargs):
        assert phone.stage == "answer", "capture must not start in the unrelated conversation"
        init(self, *args, **kwargs)
        self._sleep, self.quiet_seconds = lambda _: None, 0

    monkeypatch.setattr(AnswerCapture, "__init__", fast_init)
    state = read_json(root / "调试产物/run.json")
    if resume_with == "retry-failed":
        assert workflow.prepare_retry_failed(root, state)
    if resume_with == "retry-current":
        workflow.recover_current(phone, store, root, state, "retry-current", "恢复原回答")
    with pytest.raises(NeedsRepair):
        workflow.run_questions(phone, store, root, state)
    handoff = handoff_summary(root)
    assert handoff["step"] == "capture.restore_answer"
    assert phone.calls == [("open_history",)]
    expected_host = int(resume_with == "retry-current")
    assert handoff["host_interventions"] == expected_host
    plan = {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "text", "value": phone.title}}],
            "transient": True}
    submit_repair(handoff["request"], sha256=handoff["sha256"], plan=plan)
    state = read_json(root / "调试产物/run.json")
    workflow.run_questions(phone, store, root, state)
    assert cli.verify_run(root)["complete"] and state["tasks"][0]["submission"] == saved
    assert phone.calls[:2] == [("open_history",), ("old_thread",)]
    assert [c[0] for c in phone.calls[2:4]] == ["swipe", "swipe"]
    assert not any(c[0] in {"tap", "input_text", "launch"} for c in phone.calls)
    assert state["agent_requests"] == 1 and state["tasks"][0]["host_interventions"] == expected_host + 1
    assert not state["tasks"][0].get("retry_identity_required")
    assert state["recovery_actions"][-1]["restored"]
    assert state["recovery_actions"][-1]["automatic_steps"] == 3
    assert store.get(phone.package, "capture.restore_answer") is None
    assert phone.title not in str(store.all())


def test_restore_requires_exact_user_bubble_then_revalidates_answer(interrupted, monkeypatch):
    phone, store, root, run = interrupted
    receipt = deepcopy(run["tasks"][0]["submission"])
    workflow.recover_current(phone, store, root, run, "retry-current", "wrong thread", restore_answer=True)
    original_init = AnswerCapture.__init__

    def fast_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._sleep = lambda _: None
        self.quiet_seconds = 0

    monkeypatch.setattr(AnswerCapture, "__init__", fast_init)
    step = "capture.restore_answer"
    for attr, label in [("description", "对话列表"), ("text", phone.question)]:
        with pytest.raises(NeedsRepair) as paused:
            workflow.run_questions(phone, store, root, run)
        file = Path(paused.value.request)
        request = read_json(file)
        assert request["step"] == step and "repair.explore" in request["allowed_resolutions"]
        assert not (root / "交付图片" / "doubao" / "001").exists()
        assert not any(call[0] in {"input_text", "swipe", "launch"} for call in phone.calls)
        plan = {"actions": [{"type": "tap", "target": {"kind": "node", "attr": attr, "value": label}}],
                "transient": True}
        scene = load_observation(file.parent)
        learnable = {"actions": plan["actions"], "explore": True}
        assert preview_plan(request, scene, learnable)["scene_check"] == "rejected"
        assert preview_plan(request, scene, plan)["next"] == "submit_then_resume"
        submit_repair(file, plan=plan, sha256=request["sha256"])
        run = read_json(root / "调试产物" / "run.json")
    workflow.run_questions(phone, store, root, run)
    assert run["status"] == "complete" and cli.verify_run(root)["complete"]
    assert run["tasks"][0]["submission"] == receipt
    assert phone.calls[:2] == [("open_history",), ("old_thread",)]
    assert not any(c[0] in {"input_text", "launch"} for c in phone.calls)
    assert store.get(phone.package, step) is None
    assert run["transient_recovery_steps"] == 2


def test_restore_does_not_leave_an_unsent_draft(interrupted):
    phone, store, root, run = interrupted
    phone.stage, phone.draft = "clean", "用户正在编辑的草稿"
    before = (root / "调试产物/run.json").read_bytes()
    with pytest.raises(ValueError, match="草稿"):
        workflow.recover_current(phone, store, root, run, "retry-current", "restore", restore_answer=True)
    assert not phone.calls and before == (root / "调试产物/run.json").read_bytes()


def test_restore_rechecks_draft_before_a_history_action(interrupted):
    phone, store, root, run = interrupted
    workflow.recover_current(phone, store, root, run, "retry-current", "restore", restore_answer=True)
    with pytest.raises(NeedsRepair) as paused:
        workflow.run_questions(phone, store, root, run)
    file = Path(paused.value.request)
    request = read_json(file)
    scene = load_observation(file.parent)
    next(n for n in scene.nodes if n["resource_id"].endswith("/input_text"))["text"] = "草稿"
    plan = {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "description", "value": "对话列表"}}],
            "transient": True}
    assert preview_plan(request, scene, plan)["scene_check"] == "rejected"
    assert not phone.calls


@pytest.mark.parametrize("unsafe", ["lost_receipt", "stale_attempt", "permanent_rule", "new_session"])
def test_direct_teaching_cannot_bypass_original_thread_proof(interrupted, unsafe):
    from geo_collector.teach import TeachSession

    phone, store, root, run = interrupted
    workflow.recover_current(phone, store, root, run, "retry-current", "restore", restore_answer=True)
    with pytest.raises(NeedsRepair):
        workflow.run_questions(phone, store, root, run)
    session = TeachSession(phone, store, root, run)
    if unsafe == "lost_receipt":
        (root / "调试产物/doubao/001/submission/confirmation/screen.png").write_bytes(b"broken")
    if unsafe == "stale_attempt":
        run["recovery_actions"][-1]["restore_for"] = "other-attempt"
    target = {"kind": "node", "attr": "description", "value": "对话列表"}
    if unsafe == "new_session":
        observe = phone.observe
        def renamed(ocr=False):
            page = observe(ocr)
            page.nodes.append(_node("start_chat", desc="新建对话", bounds=(70, 58, 132, 118), clickable=True))
            return page
        phone.observe = renamed
        target["value"] = "新建对话"
    action = {"type": "tap", "target": target}
    with pytest.raises((RuntimeError, ValueError)):
        if unsafe == "permanent_rule":
            session.interrupt("history_row", target, [action])
        else:
            session.act(action)
    assert not phone.calls and not store.health()


@pytest.mark.parametrize("blocker", ["other_user_message", "foreign", "unchanged", "login", "draft"])
def test_uncertain_send_only_scrolls_while_the_latest_turn_is_missing(interrupted, blocker):
    from geo_collector.platforms import doubao
    from geo_collector.recovery import StepEngine

    phone, store, root, state = interrupted
    task = state["tasks"][0]
    state["phase"] = task["phase"] = "submitting"
    task["submission"]["status"] = "uncertain"
    phone.stage, phone.offset = "answer", 1300
    observe = phone.observe

    def blocked(ocr=False):
        if phone.calls and blocker == "other_user_message":
            phone.question, phone.offset = "另一条问题", 0
        if phone.calls and blocker == "unchanged":
            phone.offset = 1300
        page = observe(ocr)
        if phone.calls and blocker == "foreign":
            page.package = "another.app"
        if phone.calls and blocker == "login":
            page.activity = "com.larus.LoginActivity"
        if phone.calls and blocker == "draft":
            next(n for n in page.nodes if n.get("resource_id", "").endswith("/input_text"))["text"] = "草稿"
        return page

    phone.observe = blocked
    doubao.confirm_submission(StepEngine(phone, store, root, state), task, phone.observe())
    assert [call[0] for call in phone.calls] == ["swipe"]


@pytest.mark.parametrize("blocker", ["draft", "other_bubble", "unchanged", "login", "lost_receipt", "other_app"])
def test_history_probe_stops_before_conflicts_and_never_tries_another_thread(interrupted, monkeypatch, blocker):
    from geo_collector.handoff import handoff_summary

    previous, store, root, run = interrupted

    class Changed(NativeHistoryPhone):
        def observe(self, ocr=False):
            page = super().observe(ocr)
            if self.stage == "answer":
                if blocker == "login":
                    page.activity = "com.larus.LoginActivity"
                if blocker == "other_app":
                    page.package = "other.app"
            return page

        def tap(self, point, expected_package=None):
            super().tap(point, expected_package)
            if self.stage == "answer":
                if blocker == "draft":
                    self.draft = "不能丢弃的草稿"
                if blocker == "other_bubble":
                    self.question, self.offset = "另一条对话", 0

        def swipe(self, start, end, **kwargs):
            offset = self.offset
            super().swipe(start, end, **kwargs)
            if blocker == "unchanged":
                self.offset = offset

    phone = Changed()
    phone.__dict__.update(previous.__dict__)
    monkeypatch.setattr(AnswerCapture, "run", lambda *a: pytest.fail("must first verify the original thread"))
    with pytest.raises(NeedsRepair):
        workflow.run_questions(phone, store, root, run)
    pending = handoff_summary(root)
    submit_repair(pending["request"], sha256=pending["sha256"], plan={
        "actions": [{"type": "tap", "target": {"kind": "node", "attr": "text", "value": phone.title}}],
        "transient": True})
    if blocker == "lost_receipt":
        (root / "调试产物/doubao/001/submission/confirmation/screen.png").write_bytes(b"changed")
        result = workflow.run_questions(phone, store, root, run)
        assert result["status"] == "incomplete" and phone.calls == [("open_history",)]
    else:
        with pytest.raises(NeedsRepair):
            workflow.run_questions(phone, store, root, run)
        info = handoff_summary(root)
        assert info["step"] == "capture.restore_answer"
        assert phone.calls[:2] == [("open_history",), ("old_thread",)]
        assert [c[0] for c in phone.calls[2:]] == (["swipe"] if blocker == "unchanged" else [])
        if blocker == "other_app":
            assert info["uncertain"] and info["allowed_resolutions"] == ["resume"]
    assert run["tasks"][0]["submission"]["status"] == "confirmed"
    assert not (root / "交付图片/doubao/001").exists()
    assert store.get(phone.package, "capture.restore_answer") is None


@pytest.mark.parametrize("bad", ["receipt", "authority", "mode", "seams", "uncertain", "different_action"])
def test_restore_does_not_displace_other_checkpoints(interrupted, bad):
    phone, store, root, run = interrupted
    if bad == "receipt":
        (root / "调试产物/doubao/001/submission/confirmation/screen.png").write_bytes(b"corrupt")
    if bad == "authority":
        run["tasks"][0]["submission"] = {"status": "confirmed", "legacy_phase": "capture"}
    if bad == "mode":
        run["mode"] = "current"
    if bad in {"seams", "uncertain"}:
        from geo_collector.tasks import save_run
        if bad == "seams":
            run["body_resume"] = {"entry": "doubao", "index": 1, "question": phone.question,
                                  "package": phone.package, "frame_files": ["already captured"]}
        else:
            run["inflight"] = {"step": "capture.question_top", "risk": "tap"}
        save_run(root, run)
    action = "restart-app" if bad == "different_action" else "retry-current"
    before = (root / "调试产物" / "run.json").read_bytes()
    with pytest.raises(ValueError):
        workflow.recover_current(phone, store, root, run, action, "restore", restore_answer=True)
    assert not phone.calls and before == (root / "调试产物" / "run.json").read_bytes()
