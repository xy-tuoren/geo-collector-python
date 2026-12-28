"""A hard exit just after a send must never turn a toolbar into a receipt."""
from dataclasses import replace
import hashlib
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from geo_collector import cli, workflow
from geo_collector.capture import AnswerCapture
from geo_collector.capture_state import answer_viewport
from geo_collector.evidence import Conflict, Missing, original_answer, submission_bubble
from geo_collector.platforms import PLATFORMS
from geo_collector.platforms.common import exact_question_visible
from geo_collector.recovery import NeedsRepair, StepEngine, load_observation, save_observation
from geo_collector.rules import RuleStore
from geo_collector.storage import read_json, write_json
from test_kimi import SyntheticKimiPhone
from test_qianwen import SyntheticQianwenPhone, _composer_nodes, _header_nodes, _make_obs, _qnode
from test_workflow import state


def test_visible_original_above_a_newer_question_is_not_the_current_turn():
    task = state("qianwen")["tasks"][0]
    image = Image.new("RGB", (540, 1200), "white")
    nodes = _header_nodes() + _composer_nodes()
    for y, question in ((165, task["text"]), (665, "后来发出的另一题")):
        box = (176, y, 523, y + 70)
        ImageDraw.Draw(image).rounded_rectangle(box, radius=14, fill=(209, 233, 254))
        nodes.append(_qnode(text=question, cls="android.widget.TextView", bounds=box))
        scene = _make_obs(nodes, image)
        assert exact_question_visible(scene, task["text"])
        assert original_answer(scene, task) is (question == task["text"])


def test_clipped_question_can_veto_scrolling_but_cannot_prove_identity():
    task = state("qianwen")["tasks"][0]
    image = Image.new("RGB", (540, 1200), "white")
    nodes = _header_nodes() + _composer_nodes()
    top = answer_viewport(_make_obs(nodes, image))[1]
    ImageDraw.Draw(image).rectangle((176, top - 20, 523, top + 65), fill=(209, 233, 254))
    for fragment, expected in (("另一题", Conflict), (task["text"][-3:], Missing)):
        node = _qnode(text=fragment, cls="android.widget.TextView", bounds=(180, top + 2, 518, top + 60))
        scene = _make_obs(nodes + [node], image)
        assert isinstance(submission_bubble(scene, task), expected)


@pytest.fixture(params=[("kimi", SyntheticKimiPhone), ("qianwen", SyntheticQianwenPhone)],
                ids=["kimi", "qianwen"])
def interrupted(tmp_path, monkeypatch, request):
    entry, factory = request.param
    phone = factory()
    batch = state(entry)
    batch["serial"] = phone.serial
    root = tmp_path / "batch"
    store = RuleStore(tmp_path / "rules")
    dispatch = StepEngine.dispatch_question

    def power_loss(self, task, scene, point):
        dispatch(self, task, scene, point)
        raise SystemExit(9)

    monkeypatch.setattr(StepEngine, "dispatch_question", power_loss)
    with pytest.raises(SystemExit):
        workflow.run_questions(phone, store, root, batch)
    persisted = read_json(root / "调试产物" / "run.json")
    task = persisted["tasks"][0]
    assert task["phase"] == "submitting" and task["submission"]["status"] == "uncertain"
    scene = phone.observe()
    assert PLATFORMS[entry].sent(scene, task)  # Completion toolbar, but the question is off screen.
    assert not exact_question_visible(scene, task["text"])
    monkeypatch.setattr(StepEngine, "dispatch_question", lambda *a: pytest.fail("duplicate send"))
    return phone, store, root, persisted


def test_resume_long_answer_from_disk_searches_for_original_bubble(interrupted, monkeypatch):
    phone, store, root, batch = interrupted
    init = AnswerCapture.__init__

    def fast_capture(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self._sleep = lambda _: None
        self.quiet_seconds = 0

    monkeypatch.setattr(AnswerCapture, "__init__", fast_capture)
    toolbar = phone.observe()
    workflow.run_questions(phone, store, root, batch)
    task = batch["tasks"][0]
    assert batch["status"] == "complete" and not batch.get("agent_requests")
    assert phone.a11y_inputs == [task["text"]]
    confirmation = root / "调试产物" / task["entry"] / "001" / "submission" / "confirmation"
    assert exact_question_visible(load_observation(confirmation), task["text"])
    assert cli.verify_run(root)["complete"]

    # A valid, internally consistent record from the bottom still proves no query identity.
    file = root / "调试产物" / "run.json"
    saved = read_json(file)
    receipt = saved["tasks"][0]["submission"]
    assert receipt["read_only_confirmation"]
    save_observation(confirmation, toolbar)
    receipt["confirmation_record"] = hashlib.sha256((confirmation / "observation.json").read_bytes()).hexdigest()
    receipt["evidence_sha256"] = hashlib.sha256(toolbar.png).hexdigest()
    write_json(file, saved)
    assert any("只读恢复" in issue for issue in cli.verify_run(root)["problems"])


@pytest.mark.parametrize("blocker", ["draft", "wrong_app", "switch_app", "wrong_question", "stuck"])
def test_resume_does_not_scroll_past_conflicting_evidence(interrupted, monkeypatch, blocker):
    phone, store, root, batch = interrupted
    task = batch["tasks"][0]
    observe, swipe = phone.observe, phone.swipe
    scrolls = []
    if blocker == "wrong_question":
        phone.offset, phone.question = 0, "另一道问题"
    if blocker == "draft":
        phone.draft = task["text"]
        if task["entry"] == "qianwen":
            phone.focused = True
        assert any(n.get("text") == task["text"] and n["class_name"].endswith("EditText")
                   for n in observe().nodes)

    def current(*args, **kwargs):
        scene = observe(*args, **kwargs)
        if blocker == "wrong_app" or (blocker == "switch_app" and scrolls):
            return replace(scene, package="com.example.foreign")
        return scene

    def record(*args, **kwargs):
        scrolls.append(1)
        if blocker != "stuck":
            swipe(*args, **kwargs)

    monkeypatch.setattr(phone, "observe", current)
    monkeypatch.setattr(phone, "swipe", record)
    monkeypatch.setattr(phone, "tap", lambda *a, **kw: pytest.fail("unexpected tap"))
    with pytest.raises(NeedsRepair) as paused:
        workflow.run_questions(phone, store, root, batch)
    assert len(scrolls) == int(blocker in {"switch_app", "stuck"})
    assert read_json(Path(paused.value.request))["allowed_resolutions"] == ["resume"]
    assert task["submission"]["status"] == "uncertain"
    assert phone.a11y_inputs == [task["text"]]
