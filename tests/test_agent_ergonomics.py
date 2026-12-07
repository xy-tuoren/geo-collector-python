"""Tests for v0.2.4 zero-loss speedups and Agent ergonomics (continue-on-error, retry-failed, inline plan, blind-resume guard, ETA)."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import pytest

from geo_collector import cli
from geo_collector.capture import AnswerCapture
from geo_collector.device import Observation
from geo_collector.handoff import handoff_summary
from geo_collector.platforms import doubao, xiaohe
from geo_collector.recovery import NeedsRepair, StepEngine
from geo_collector.rules import RuleStore
from geo_collector.setup import package_version
from geo_collector.storage import write_json
from geo_collector.workflow import prepare_retry_failed, run_questions
from test_doubao import SyntheticDoubaoPhone


def _png_bytes(size=(540, 1200)):
    buf = BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    return buf.getvalue()


def test_xiaohe_answer_complete_toolbar_visible():
    pkg = xiaohe.PACKAGE
    size = (1080, 2400)
    vp = (0, 326, 1080, 2025)
    buttons = [
        {"package": pkg, "class_name": "android.widget.Button", "description": "复制", "clickable": True, "enabled": True, "bounds": [13, 1763, 107, 1897]},
        {"package": pkg, "class_name": "android.widget.Button", "description": "语音播报", "clickable": True, "enabled": True, "bounds": [107, 1763, 201, 1897]},
        {"package": pkg, "class_name": "android.widget.Button", "description": "点赞", "clickable": True, "enabled": True, "bounds": [201, 1763, 295, 1897]},
        {"package": pkg, "class_name": "android.widget.Button", "description": "点踩", "clickable": True, "enabled": True, "bounds": [295, 1763, 429, 1897]},
        {"package": pkg, "class_name": "android.widget.Button", "description": "分享", "clickable": True, "enabled": True, "bounds": [933, 1763, 1067, 1897]},
    ]
    obs_ok = Observation(_png_bytes(size), "<h/>", pkg, "MainActivity", size, size, "4.0.0", buttons, [])
    assert xiaohe.answer_complete_toolbar_visible(obs_ok, vp) is True

    # Missing one button -> False
    obs_missing = Observation(_png_bytes(size), "<h/>", pkg, "MainActivity", size, size, "4.0.0", buttons[:-1], [])
    assert xiaohe.answer_complete_toolbar_visible(obs_missing, vp) is False

    # Misaligned row -> False
    misaligned = [*buttons[:-1], {**buttons[-1], "bounds": [933, 1400, 1067, 1534]}]
    obs_mis = Observation(_png_bytes(size), "<h/>", pkg, "MainActivity", size, size, "4.0.0", misaligned, [])
    assert xiaohe.answer_complete_toolbar_visible(obs_mis, vp) is False


def test_doubao_settled_skips_eager_ocr(tmp_path, monkeypatch):
    from geo_collector import capture as cap_mod

    orig_init = cap_mod.AnswerCapture.__init__

    def fast_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._sleep = lambda _: None
        self.quiet_seconds = 0.0

    monkeypatch.setattr(cap_mod.AnswerCapture, "__init__", fast_init)

    ocr_calls = [0]

    class CountingDoubaoPhone(SyntheticDoubaoPhone):
        def recognize(self, observation):
            ocr_calls[0] += 1
            return super().recognize(observation)

    phone = CountingDoubaoPhone()
    run_dir = tmp_path / "doubao-zero-ocr"
    run_state = {
        "mode": "batch",
        "serial": phone.serial,
        "entries": ["doubao"],
        "questions": [{"index": 1, "text": "冠心病吃什么中成药"}],
        "tasks": [{"entry": "doubao", "index": 1, "text": "冠心病吃什么中成药", "status": "pending", "phase": "start"}],
        "cursor": 0,
        "status": "pending",
        "rule_root": str(tmp_path / "rules"),
    }
    run_questions(phone, RuleStore(tmp_path / "rules"), run_dir, run_state)
    assert run_state["status"] == "complete"
    assert ocr_calls[0] == 0
    assert cli.verify_run(run_dir)["complete"] is True


def test_repair_plan_accepts_inline_json_and_file_path(tmp_path):
    inline = '{"actions":[{"type":"tap","target":{"kind":"node","attr":"text","value":"发送"}}]}'
    parsed = cli._parse_plan_arg(inline)
    assert parsed["actions"][0]["type"] == "tap"

    plan_file = tmp_path / "plan.json"
    plan_file.write_text(inline, encoding="utf-8")
    assert cli._parse_plan_arg(str(plan_file)) == parsed

    # CLI parser accepts both --plan '{...}' and --plan-json '{...}'
    p = cli.parser()
    a1 = p.parse_args(["repair", "req.json", "--sha256", "abc", "--plan", inline])
    assert a1.plan == inline and a1.plan_json is None
    a2 = p.parse_args(["repair", "req.json", "--sha256", "abc", "--plan-json", inline])
    assert a2.plan_json == inline and a2.plan is None

    with pytest.raises(ValueError, match="JSON"):
        cli._parse_plan_arg("{bad json")


def test_continue_on_error_and_retry_failed_workflow(tmp_path, monkeypatch):
    from geo_collector import capture as cap_mod

    orig_init = cap_mod.AnswerCapture.__init__

    def fast_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._sleep = lambda _: None
        self.quiet_seconds = 0.0

    monkeypatch.setattr(cap_mod.AnswerCapture, "__init__", fast_init)

    fail_once = {"q2": True}
    orig_capture_run = cap_mod.AnswerCapture.run

    def flaky_capture_run(self, question, *args, **kwargs):
        if fail_once["q2"] and "第二题" in question:
            raise RuntimeError("模拟单题正文采集异常")
        return orig_capture_run(self, question, *args, **kwargs)

    monkeypatch.setattr(cap_mod.AnswerCapture, "run", flaky_capture_run)
    phone = SyntheticDoubaoPhone()
    run_dir = tmp_path / "batch-continue"
    questions = [
        {"index": 1, "text": "第一题测试"},
        {"index": 2, "text": "第二题会失败一次"},
        {"index": 3, "text": "第三题继续跑完"},
    ]
    run_state = {
        "mode": "batch",
        "serial": phone.serial,
        "continue_on_error": True,
        "entries": ["doubao"],
        "questions": questions,
        "tasks": [
            {"entry": "doubao", "index": q["index"], "text": q["text"], "status": "pending", "phase": "start"}
            for q in questions
        ],
        "cursor": 0,
        "status": "pending",
        "rule_root": str(tmp_path / "rules"),
    }
    store = RuleStore(tmp_path / "rules")
    run_questions(phone, store, run_dir, run_state, continue_on_error=True)

    # q1 & q3 completed, q2 marked failed without blocking q3
    assert [t["status"] for t in run_state["tasks"]] == ["complete", "failed", "complete"]
    assert run_state["status"] == "incomplete"
    v1 = cli.verify_run(run_dir)
    assert v1["complete"] is False
    assert v1["captured"] == 2
    assert any("doubao/002" in p for p in v1["problems"])

    # Now fix the transient glitch and retry ONLY failed tasks
    fail_once["q2"] = False
    retried = prepare_retry_failed(run_dir, run_state)
    assert retried == ["doubao/002"]
    assert [t["status"] for t in run_state["tasks"]] == ["complete", "pending", "complete"]
    assert run_state["tasks"][1]["retry_count"] == 1

    run_questions(phone, store, run_dir, run_state, continue_on_error=False)
    assert run_state["status"] == "complete"
    v2 = cli.verify_run(run_dir)
    assert v2["complete"] is True and v2["captured"] == 3 and not v2["problems"]


def test_continue_on_error_stops_after_three_consecutive_failures_and_protects_submitting(tmp_path):
    class AlwaysFailPhone(SyntheticDoubaoPhone):
        def observe(self, ocr=False):
            raise RuntimeError("模拟连续渲染故障")

    phone = AlwaysFailPhone()
    run_dir = tmp_path / "batch-3fail"
    questions = [{"index": i, "text": f"题目{i}"} for i in range(1, 6)]
    run_state = {
        "mode": "batch",
        "serial": phone.serial,
        "continue_on_error": True,
        "entries": ["doubao"],
        "questions": questions,
        "tasks": [
            {"entry": "doubao", "index": q["index"], "text": q["text"], "status": "pending", "phase": "start"}
            for q in questions
        ],
        "cursor": 0,
        "status": "pending",
        "rule_root": str(tmp_path / "rules"),
    }
    run_questions(phone, RuleStore(tmp_path / "rules"), run_dir, run_state, continue_on_error=True)
    # Stopped after 3 consecutive failures; q4 and q5 remain pending
    assert [t["status"] for t in run_state["tasks"]] == ["failed", "failed", "failed", "pending", "pending"]
    assert run_state["status"] == "incomplete"

    # prepare_retry_failed refuses if any task is in uncertain submitting phase
    run_state["tasks"][0]["phase"] = "submitting"
    with pytest.raises(ValueError, match="发送状态不确定"):
        prepare_retry_failed(run_dir, run_state)


def test_handoff_blind_resume_guard_and_on_demand_ocr(tmp_path):
    ocr_ran = [0]
    obs = Observation(
        _png_bytes((720, 1600)),
        "<hierarchy />",
        doubao.PACKAGE,
        "AliasActivity1",
        (720, 1600),
        (720, 1600),
        "15.1.0",
        [{"text": "", "description": "按钮", "resource_id": "com.larus.nova:id/btn",
          "class_name": "android.widget.Button", "bounds": [40, 1200, 200, 1300],
          "clickable": True, "scrollable": False, "focused": False, "enabled": True,
          "package": doubao.PACKAGE}],
        [],  # initially empty (zero-OCR mode)
    )

    class DummyPhone:
        serial = "test-1"
        def observe(self, ocr=False):
            return obs
        def recognize(self, o):
            ocr_ran[0] += 1
            o.texts = [{"text": "识别文字", "confidence": 0.95, "bounds": [50, 500, 220, 540]}]
            return o.texts

    run_dir = tmp_path / "batch-repeat"
    state = {
        "entries": ["doubao"],
        "questions": [{"index": 1, "text": "测试题"}],
        "tasks": [{"entry": "doubao", "index": 1, "text": "测试题", "status": "running", "phase": "open"}],
        "cursor": 0,
        "entry": "doubao",
        "index": 1,
        "phase": "open",
        "serial": "test-1",
        "status": "running",
        "mode": "batch",
        "rule_root": str(tmp_path / "rules"),
    }
    engine = StepEngine(DummyPhone(), RuleStore(tmp_path / "rules"), run_dir, state)

    # First pause: on-demand OCR runs automatically; repeat_count == 1, stop_blind_resume == False
    with pytest.raises(NeedsRepair):
        engine._request("doubao.new_session", "进入新会话", obs, (), "找不到按钮")
    assert ocr_ran[0] == 1
    h1 = handoff_summary(run_dir)
    assert h1["repeat_count"] == 1
    assert h1["stop_blind_resume"] is False
    assert "warning" not in h1

    # Second pause on same unchanged request (blind resume): repeat_count == 2, stop_blind_resume == True
    with pytest.raises(NeedsRepair):
        engine._request("doubao.new_session", "进入新会话", obs, (), "找不到按钮")
    h2 = handoff_summary(run_dir)
    assert h2["repeat_count"] == 2
    assert h2["stop_blind_resume"] is True
    assert "严禁继续盲目空转" in h2["warning"]


def test_entries_includes_version_and_status_computes_eta(tmp_path):
    entries_res = cli.execute(cli.parser().parse_args(["entries"]))
    assert entries_res["version"] == package_version()
    assert any(item["id"] == "doubao" for item in entries_res["entries"])

    run_dir = tmp_path / "batch-eta"
    debug = run_dir / "调试产物"
    debug.mkdir(parents=True)
    state = {
        "status": "running",
        "serial": "dev-1",
        "created_at": 1000.0,
        "continue_on_error": True,
        "tasks": [
            {"entry": "xiaohe", "index": 1, "text": "q1", "status": "complete", "outcome": "captured"},
            {"entry": "xiaohe", "index": 2, "text": "q2", "status": "complete", "outcome": "captured"},
            {"entry": "xiaohe", "index": 3, "text": "q3", "status": "running", "phase": "capture"},
            {"entry": "xiaohe", "index": 4, "text": "q4", "status": "pending", "phase": "start"},
            {"entry": "xiaohe", "index": 5, "text": "q5", "status": "pending", "phase": "start"},
        ],
    }
    write_json(debug / "run.json", state)
    # Task 1 active time = 40s (1000 -> 1040), Task 2 active time = 50s (1040 -> 1090) -> median = 45.0s
    # Remaining = 3 tasks -> ETA = 3 * 45 / 60 = 2.25 -> 2.2 or 2.3 min
    rows = [
        {"time": 1000.0, "event": "step_verified", "entry": "xiaohe", "question_index": 1},
        {"time": 1040.0, "event": "question_complete", "entry": "xiaohe", "question_index": 1},
        {"time": 1065.0, "event": "answer_frame_captured", "entry": "xiaohe", "question_index": 2},
        {"time": 1090.0, "event": "question_complete", "entry": "xiaohe", "question_index": 2},
    ]
    (debug / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    st = cli.status_run(run_dir)
    assert st["version"] == package_version()
    assert st["continue_on_error"] is True
    assert st["median_task_seconds"] == 45.0
    assert st["eta_minutes"] == round(3 * 45.0 / 60.0, 1)
