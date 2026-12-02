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
