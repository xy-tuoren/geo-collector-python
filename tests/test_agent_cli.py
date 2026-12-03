import json

import pytest

from geo_collector import cli
from geo_collector.storage import event


def test_removed_nested_supervisor_flags_are_not_accepted():
    parse = cli.parser().parse_args
    assert parse(["run", "--question", "示例问题"]).repair == "pause"
    assert not parse(["run", "--question", "示例问题"]).events
    for argv in (["supervise", "example"], ["run", "--question", "示例问题", "--agent", "codex"]):
        with pytest.raises(SystemExit) as exc:
            parse(argv)
        assert exc.value.code == 2


def test_default_stdout_is_one_final_json_even_when_collector_records_many_events(tmp_path, monkeypatch, capsys):
    def collect(args):
        for index in range(20):
            event(tmp_path / "events.jsonl", "frame_captured", frame=index)
        return {"complete": True, "captured": 1}
    monkeypatch.setattr(cli, "execute", collect)
    assert cli.main(["run", "--question", "示例问题"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {"complete": True, "captured": 1}
    assert not output.err
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 20


def test_needs_repair_returns_twenty_and_one_parseable_summary(monkeypatch, capsys):
    monkeypatch.setattr(cli, "execute", lambda args: {"status": "needs_repair", "complete": False, "reason": "未知页面"})
    assert cli.main(["resume", "example"]) == 20
    assert json.loads(capsys.readouterr().out)["reason"] == "未知页面"


def test_runtime_failure_preserves_the_single_stdout_result_contract(monkeypatch, capsys):
    def fail(args):
        raise RuntimeError("手机连接已断开")
    monkeypatch.setattr(cli, "execute", fail)
    assert cli.main(["resume", "example"]) == 1
    output = capsys.readouterr()
    assert json.loads(output.out) == {"status": "failed", "error": "手机连接已断开"}
    assert not output.err


def test_entries_query_never_initializes_a_device(monkeypatch):
    from geo_collector import device
    monkeypatch.setattr(device, "Device", lambda **kwargs: pytest.fail("entries is offline"))
    result = cli.execute(cli.parser().parse_args(["entries"]))
    assert {item["id"] for item in result["entries"]} == {"xiaohe", "douyin", "toutiao", "douyin-direct"}
    assert sum(item["default_selected"] for item in result["entries"]) == 2


def test_needs_repair_exception_inlines_handoff_and_supports_micro_query(tmp_path, monkeypatch, capsys):
    import io
    from PIL import Image
    from geo_collector.device import Observation
    from geo_collector.recovery import NeedsRepair, StepEngine
    from geo_collector.rules import RuleStore

    buf = io.BytesIO()
    Image.new("RGB", (720, 1600), "white").save(buf, format="PNG")
    obs = Observation(
        buf.getvalue(),
        "<hierarchy />",
        "com.aurora.xiaohe.aidoctor",
        "MainActivity",
        (720, 1600),
        (720, 1600),
        "4.5.0",
        [{"text": "输入问题", "description": "", "resource_id": "", "class_name": "android.widget.EditText",
          "bounds": [40, 1400, 680, 1520], "clickable": True, "scrollable": False, "focused": False, "enabled": True,
          "package": "com.aurora.xiaohe.aidoctor"}],
        [{"text": "吗？", "confidence": 0.74, "bounds": [120, 400, 180, 440]}],
    )

    class DummyPhone:
        serial = "test-serial"
        def observe(self, ocr=False):
            return obs

    run_dir = tmp_path / "batch"
    state = {
        "entries": ["xiaohe"],
        "questions": [{"index": 1, "text": "测试问题？"}],
        "tasks": [{"entry": "xiaohe", "index": 1, "text": "测试问题？", "status": "running", "phase": "input"}],
        "cursor": 0,
        "entry": "xiaohe",
        "index": 1,
        "phase": "input",
        "serial": "test-serial",
        "status": "running",
        "mode": "batch",
        "rule_root": str(tmp_path / "rules"),
    }
    engine = StepEngine(DummyPhone(), RuleStore(tmp_path / "rules"), run_dir, state)
    with pytest.raises(NeedsRepair) as raised:
        engine._request("xiaohe.focus_input", "聚焦输入框", obs, ("输入问题",), "测试接管")

    orig_execute = cli.execute
    monkeypatch.setattr(cli, "execute", lambda _args: (_ for _ in ()).throw(raised.value))
    assert cli.main(["resume", str(run_dir)]) == 20
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == 20 and payload["pending"] is True
    assert payload["step"] == "xiaohe.focus_input"
    assert payload["triage"]["failure_class"] == "ui_drift"
    assert any(c.get("label") == "输入问题" for c in payload["candidates"])
    assert payload["screenshot"].endswith("screen.png")

    monkeypatch.setattr(cli, "execute", orig_execute)
    queried = cli.execute(cli.parser().parse_args(["handoff", str(run_dir), "--query", "吗"]))
    assert queried["query"] == "吗"
    assert queried["query_matches"]["ocr"][0]["text"] == "吗？"
    assert queried["query_matches"]["ocr"][0]["confidence"] == 0.74


def test_log_command_auto_discovers_latest_run_and_condenses_timeline(tmp_path, monkeypatch):
    from geo_collector import device
    from geo_collector.storage import write_json

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(device, "Device", lambda **_: pytest.fail("log must be offline"))

    older = tmp_path / "captures" / "batch_old"
    write_json(older / "调试产物" / "run.json", {"status": "complete", "tasks": []})

    latest = tmp_path / "captures" / "batch_latest"
    write_json(
        latest / "调试产物" / "run.json",
        {
            "status": "complete",
            "serial": "dev-1",
            "agent_requests": 1,
            "tasks": [
                {"entry": "xiaohe", "index": 1, "text": "测试问题一？", "status": "complete", "outcome": "captured"},
                {"entry": "toutiao", "index": 2, "text": "测试问题二？", "status": "complete", "outcome": "entry_not_found"},
            ],
        },
    )
    events_path = latest / "调试产物" / "events.jsonl"
    raw_events = [
        {"time": 1000.0, "event": "step_started", "entry": "xiaohe", "question_index": 1, "step": "xiaohe.new_session", "source": "saved"},
        {"time": 1002.0, "event": "step_verified", "entry": "xiaohe", "question_index": 1, "step": "xiaohe.new_session", "source": "saved"},
        {"time": 1005.0, "event": "repair_requested", "entry": "xiaohe", "question_index": 1, "step": "xiaohe.send", "reason": "动作可能已执行", "request": str(latest / "调试产物/repairs/r1/request.json")},
        # 120s pause while waiting for Agent resume -> must count as paused_seconds, not active_seconds
        {"time": 1125.0, "event": "submission_confirmed_without_replay", "entry": "xiaohe", "question_index": 1},
        {"time": 1127.0, "event": "frame_settled", "entry": "xiaohe", "question_index": 1, "seconds": 2.0},
        {"time": 1131.0, "event": "citations_expanded", "entry": "xiaohe", "question_index": 1},
        {"time": 1135.0, "event": "answer_frame_captured", "entry": "xiaohe", "question_index": 1, "seconds": 4.0},
        {"time": 1139.0, "event": "answer_frame_captured", "entry": "xiaohe", "question_index": 1, "seconds": 4.1},
        {"time": 1140.0, "event": "answer_capture_complete", "entry": "xiaohe", "question_index": 1, "frames": 3, "seams": 2},
        {"time": 1140.5, "event": "question_complete", "entry": "xiaohe", "question_index": 1},
        {"time": 1150.0, "event": "question_complete", "entry": "toutiao", "question_index": 2, "outcome": "entry_not_found"},
    ]
    events_path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in raw_events) + "\n", encoding="utf-8")

    auto_log = cli.execute(cli.parser().parse_args(["log"]))
    assert auto_log["run_directory"] == str(latest.resolve())
    assert auto_log["active_seconds"] == 30.0
    assert auto_log["paused_seconds"] == 120.0
    assert auto_log["summary"]["captured"] == 1 and auto_log["summary"]["entry_not_found"] == 1
    assert auto_log["summary"]["saved_rule_reuses"] == 1
    assert "repair:xiaohe.send" in auto_log["tasks"][0]["notes"]
    assert any(iss["event"] == "repair_requested" and iss["request_id"] == "r1" for iss in auto_log["issues"])

    issues_only = cli.execute(cli.parser().parse_args(["logs", str(latest), "--issues"]))
    assert "tasks" not in issues_only and len(issues_only["issues"]) == 2

    drill = cli.execute(cli.parser().parse_args(["log", str(latest), "--entry", "xiaohe", "--index", "1"]))
    assert len(drill["tasks"]) == 1
    events_seen = [item["event"] for item in drill["tasks"][0]["timeline"]]
    assert "answer_frame_captured x2" in events_seen
    assert "frame_settled" not in events_seen
