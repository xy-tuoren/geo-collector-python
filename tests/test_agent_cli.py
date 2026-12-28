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
    assert {item["id"] for item in result["entries"]} == {
        "xiaohe", "doubao", "qianwen", "kimi", "yuanbao", "wenxin", "douyin", "toutiao", "douyin-direct", "baidu-wenxin", "baidu-health",
    }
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


def test_log_counts_verified_profile_promotion_once_and_includes_it_in_issues(tmp_path):
    from geo_collector.storage import event, write_json

    debug = tmp_path / "调试产物"
    write_json(debug / "run.json", {"status": "complete", "tasks": [
        {"entry": "qianwen", "index": 1, "status": "complete", "outcome": "captured", "text": "测试问题"},
    ]})
    context = {"entry": "qianwen", "question_index": 1, "step": "profile.qianwen"}
    event(debug / "events.jsonl", "platform_profile_learned", **context, reusable=False)
    event(debug / "events.jsonl", "profile_rule_promoted", **context, capture_complete=True)

    result = cli.execute(cli.parser().parse_args(["log", str(tmp_path), "--issues"]))
    assert result["summary"]["rules_promoted"] == 1
    assert [(row["event"], row["step"]) for row in result["issues"]] == [
        ("profile_rule_promoted", "profile.qianwen")
    ]


def test_log_export_packs_high_signal_debug_bundle_and_excludes_bulky_frames(tmp_path, monkeypatch):
    from pathlib import Path
    import zipfile
    from geo_collector import device
    from geo_collector.storage import write_json

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(device, "Device", lambda **_: pytest.fail("log --export must be offline"))

    rules_dir = tmp_path / ".geo-collector"
    write_json(rules_dir / "rules.json", {"version": 1, "rules": {"pkg:step": []}})
    write_json(rules_dir / "lessons.json", {"version": 1, "lessons": []})

    batch = tmp_path / "captures" / "batch_20261204-110000"
    write_json(
        batch / "调试产物" / "run.json",
        {
            "status": "needs_repair",
            "serial": "dev-1",
            "rule_root": str(rules_dir),
            "agent_requests": 1,
            "tasks": [{"entry": "xiaohe", "index": 1, "text": "测试题？", "status": "needs_repair", "phase": "capture"}],
        },
    )
    (batch / "调试产物" / "events.jsonl").write_text(
        json.dumps({"time": 2000.0, "event": "repair_requested", "entry": "xiaohe", "question_index": 1, "step": "xiaohe.send"}) + "\n",
        encoding="utf-8",
    )
    (batch / "调试产物" / "screen.log").write_text("scrcpy ok\n", encoding="utf-8")
    # High-signal handoff + failure files (must be included)
    write_json(batch / "调试产物" / "repairs" / "abc123" / "request.json", {"step": "xiaohe.send"})
    (batch / "调试产物" / "repairs" / "abc123" / "screen.png").write_bytes(b"\x89PNGfake")
    write_json(batch / "调试产物" / "xiaohe" / "001" / "failure.json", {"error": "boom"})
    (batch / "调试产物" / "xiaohe" / "001" / "failure").mkdir(parents=True)
    (batch / "调试产物" / "xiaohe" / "001" / "failure" / "screen.png").write_bytes(b"\x89PNGfail")
    # Bulky normal scroll frames and delivered PNGs (must be EXCLUDED)
    (batch / "调试产物" / "xiaohe" / "001" / "capture-123" / "frame-001.png").parent.mkdir(parents=True)
    (batch / "调试产物" / "xiaohe" / "001" / "capture-123" / "frame-001.png").write_bytes(b"0" * 50000)
    (batch / "交付图片" / "xiaohe" / "001" / "回答_001.png").parent.mkdir(parents=True)
    (batch / "交付图片" / "xiaohe" / "001" / "回答_001.png").write_bytes(b"1" * 50000)

    exported = cli.execute(cli.parser().parse_args(["log", "--export"]))
    zip_path = Path(exported["bundle"])
    assert exported["status"] == "exported" and zip_path.is_file()
    assert zip_path == (tmp_path / "captures" / "debug-batch_20261204-110000.zip").resolve()

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
    prefix = "batch_20261204-110000-debug"
    assert f"{prefix}/meta.json" in names
    assert f"{prefix}/summary.json" in names
    assert f"{prefix}/调试产物/events.jsonl" in names
    assert f"{prefix}/调试产物/run.json" in names
    assert f"{prefix}/调试产物/screen.log" in names
    assert f"{prefix}/调试产物/repairs/abc123/screen.png" in names
    assert f"{prefix}/调试产物/xiaohe/001/failure/screen.png" in names
    assert f"{prefix}/rule_store/rules.json" in names
    assert not any("capture-123" in n or "交付图片" in n for n in names)

    # Unzipped bundle can be queried directly offline on another machine via `geo-collect log`.
    unzip_dir = tmp_path / "received"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(unzip_dir)
    replayed = cli.execute(cli.parser().parse_args(["log", str(unzip_dir / prefix)]))
    assert replayed["summary"]["agent_requests"] == 1 and len(replayed["issues"]) == 1

    # --no-images drops PNG screenshots for ultra-tiny text-only sharing.
    text_out = tmp_path / "tiny.zip"
    text_exported = cli.execute(cli.parser().parse_args(["log", str(batch), "--export", "-o", str(text_out), "--no-images"]))
    assert text_exported["include_images"] is False
    with zipfile.ZipFile(text_out) as zf:
        assert not any(name.endswith(".png") for name in zf.namelist())
