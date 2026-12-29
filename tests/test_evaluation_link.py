"""Test collector -> evaluation notifications without device actions, real Feishu writes or model calls."""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from test_feishu import (
    FakeMultiTableClient,
    _log_fields,
    _make_batch,
    _qbank_fields,
    _wide_fields,
)

from geo_collector import cli
from geo_collector.evaluation import (
    EvalClient,
    EvaluationConfig,
    EvaluationError,
    Outbox,
    digest,
)
from geo_collector.feishu import FeishuBitableClient, sync_run_to_feishu


def capture(n=1, outcome="captured"):
    return {"entry": "kimi", "index": n, "question": f"测试问题{n}", "category": "博叶-口服补液盐散（Ⅲ）",
            "outcome": outcome, "answer_text": "本机私有回答", "unique_key": "not-the-feishu-key"}


def tables():
    return FakeMultiTableClient({
        "tblLog": {"fields": _log_fields(), "records": []},
        "tblQBank": {"fields": _qbank_fields(), "records": []},
        "tblLegacy": {"fields": _wide_fields(), "records": []},
    })


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in os.environ:
        if name.startswith(("FEISHU_", "GEO_EVAL_", "GEO_FEISHU_")):
            monkeypatch.delenv(name, raising=False)
    table = tables()
    monkeypatch.setattr(FeishuBitableClient, "from_config", lambda cfg: table)
    token = tmp_path / "station-a.token"
    token.write_text(secrets.token_urlsafe(32))
    config = tmp_path / ".geo-collector" / "feishu.json"
    config.parent.mkdir()
    config.write_text(json.dumps({"app_token": table.app_token, "default_table_id": "tblLog",
                                  "log_table_id": "tblLog", "question_table_id": "tblQBank"}))
    return table, token


@pytest.fixture
def env(profile, monkeypatch):
    table, token = profile
    calls = []

    def post(self, path, data=None, event_id=""):
        assert path == "/v1/evaluations"
        saved = table.tables["tblLog"]["records"]
        assert any(r["fields"]["唯一键"] == data["unique_key"] and r["fields"]["测试截图"] for r in saved)
        calls.append((deepcopy(data), event_id))
        return {"job_id": "job_" + event_id[:12], "status": "queued"}
    monkeypatch.setattr(EvalClient, "request", post)
    return table, token, calls


def invoke(*args):
    return cli.execute(cli.parser().parse_args(list(map(str, args))))


def configure(token, *args):
    return invoke("eval", "config", "--url", "https://192.168.100.21:8765", "--token-file", token, *args)


def batch_dir(tmp_path, count=1):
    batch = _make_batch(tmp_path, [capture(n + 1) for n in range(count)])
    (batch / "调试产物").mkdir()
    (batch / "调试产物" / "run.json").write_text("{}")
    return batch


def test_sync_only_after_feishu_success(tmp_path, env):
    table, token, calls = env
    batch = batch_dir(tmp_path)
    assert configure(token)["mode"] == "offline_preview"
    before = invoke("feishu", "sync", batch, "--dry-run")
    assert before["items"][0]["action"] == "dry_run_create"
    assert not table.created and not calls
    assert not (tmp_path / ".geo-collector/eval/notifications.sqlite3").exists()
    response = invoke("feishu", "sync", batch)
    assert response["created"] == 1 and response["evaluation"]["submitted"] == 1
    item, = response["items"]
    record, = table.tables["tblLog"]["records"]
    assert record["fields"]["评测状态"] == "待评测" and record["fields"]["关联问题"]
    assert table.uploaded[0][2] == "回答_001.png"
    data, key = calls[0]
    assert data == {"unique_key": record["fields"]["唯一键"], "mode": "offline_preview"}
    assert data["unique_key"] == item["unique_key"] != capture()["unique_key"]
    assert len(key) == 64 and item["evaluation"]["job_id"] == "job_" + key[:12]
    assert invoke("feishu", "sync", batch, "--dry-run")["skipped_existing"] == 1
    assert invoke("feishu", "sync", batch)["skipped_existing"] == 1
    assert len(calls) == len(table.uploaded) == 1
    local = invoke("eval", "status")
    assert not local["pending"] and local["recent"][0]["job_id"] == item["evaluation"]["job_id"]
    assert invoke("eval", "retry")["submitted"] == 0
    for path in (tmp_path / ".geo-collector/eval").iterdir():
        blob = path.read_bytes()
        assert token.read_bytes() not in blob and "本机私有回答".encode() not in blob
        assert "测试问题1".encode() not in blob and b"ftok_" not in blob


def test_timeout_is_durable_retry_only_no_duplicate_upload(env, tmp_path, monkeypatch):
    table, token, calls = env
    configure(token, "--mode", "apply", "--max-cost-fen", "20")
    batch = batch_dir(tmp_path, 2)
    plan = invoke("feishu", "sync", batch, "--dry-run")
    assert plan["evaluation_plan"] == {"mode": "apply", "max_notifications": 2,
                                       "max_cost_fen_per_row": 20, "max_requested_fen": 40}
    assert "evaluation" not in plan and not calls and not table.created
    assert not (tmp_path / ".geo-collector/eval/notifications.sqlite3").exists()
    original = EvalClient.request
    def lose_reply(self, path, data=None, event_id=""):
        original(self, path, data, event_id)
        raise EvaluationError("connection_error")
    monkeypatch.setattr(EvalClient, "request", lose_reply)
    res = invoke("feishu", "sync", batch)
    assert res["created"] == res["evaluation"]["pending"] == 2
    assert len(calls) == 1 and calls[0][0]["mode"] == "apply" and calls[0][0]["max_cost_fen"] == 20
    assert invoke("eval", "status")["pending"] == 2
    previous = deepcopy((table.tables, table.created, table.updated, table.uploaded))
    monkeypatch.setattr(EvalClient, "request", original)
    monkeypatch.setattr(FeishuBitableClient, "from_config", lambda *_: pytest.fail("no Feishu on retry"))
    one = invoke("eval", "retry", "--unique-key", res["items"][0]["unique_key"])
    assert one["submitted"] == one["pending"] == 1
    assert calls[0] == calls[1]
    assert invoke("eval", "retry")["submitted"] == 1
    assert invoke("eval", "retry")["submitted"] == 0
    assert previous == (table.tables, table.created, table.updated, table.uploaded)


def test_opt_out_and_switched_target(env, tmp_path):
    table, token, calls = env
    batch = batch_dir(tmp_path)
    assert not invoke("eval", "config")["enabled"]
    assert "evaluation" not in invoke("feishu", "sync", batch, "--round", "pre")
    configure(token)
    assert "evaluation" not in invoke("feishu", "sync", batch, "--round", "post1", "--no-eval")
    assert invoke("feishu", "sync", batch, "--table-id", "tblLegacy", "--round", "pre")["schema_mode"] == "wide"
    assert invoke("eval", "config", "--disable")["enabled"] is False
    assert "evaluation" not in invoke("feishu", "sync", batch, "--round", "post2")
    assert not calls
    assert invoke("eval", "config", "--enable")["enabled"]
    with pytest.raises(ValueError):
        invoke("feishu", "sync", batch, "--table-id", "tblOther", "--eval")
    with pytest.raises(ValueError):
        invoke("feishu", "sync", batch, "--limit", "0")
    assert not calls


def test_skips_bad_targets_and_confirmed_overwrite(env, tmp_path):
    table, token, calls = env
    configure(token)
    batch = batch_dir(tmp_path)
    res = invoke("feishu", "sync", batch, "--round", "pre", "--no-images")
    assert res["items"][0]["evaluation"]["reason"] == "no_uploaded_evidence"
    res = invoke("feishu", "sync", batch, "--round", "pre", "--overwrite")
    assert res["updated"] == res["evaluation"]["submitted"] == 1
    row = table.tables["tblLog"]["records"][0]
    row["fields"].update({"评测状态": "已评测", "评测备注": "已交付", "变化标签": ["药品卡新增"]})
    res = invoke("feishu", "sync", batch, "--round", "pre", "--overwrite")
    assert res["items"][0]["evaluation"]["reason"] == "not_pending"
    assert row["fields"]["评测状态"] == "已评测" and row["fields"]["评测备注"] == "已交付"
    assert row["fields"]["变化标签"] == ["药品卡新增"] and len(calls) == 1


def test_feishu_rejection_cannot_trigger_evaluation(env, tmp_path, monkeypatch):
    table, token, calls = env
    configure(token)
    batch = batch_dir(tmp_path)
    original = table.create_record
    def fail(tid, data):
        if tid == "tblLog":
            raise RuntimeError("upload failed")
        return original(tid, data)
    monkeypatch.setattr(table, "create_record", fail)
    with pytest.raises(RuntimeError, match="upload failed"):
        invoke("feishu", "sync", batch)
    assert not calls and not invoke("eval", "status")["pending"]


def test_unconfirmed_and_ineligible_never_notify(env, tmp_path):
    table, token, calls = env
    cfg = EvaluationConfig("http://127.0.0.1:8765", str(token), digest(table.app_token, "tblLog"))
    box = Outbox(cfg, tmp_path / "outbox")
    assert box.confirmed("rec", {}, {})["reason"] == "unconfirmed_record"
    batch = _make_batch(tmp_path, [capture(1, "failed"), capture(2, "entry_not_found")])
    result = sync_run_to_feishu(table, batch, table_id="tblLog", evaluation=box)
    assert result["items"][0]["evaluation"]["reason"] == "incomplete_capture"
    assert len(calls) == 1 and result["items"][1]["evaluation"]["state"] == "submitted"
    assert result["evaluation"]["skipped"] == 1


def test_policy_and_credentials(env, tmp_path, capsys):
    _, token, calls = env
    with pytest.raises(ValueError):
        configure(token, "--mode", "apply")
    with pytest.raises(ValueError):
        configure(token, "--mode", "model_preview", "--max-cost-fen", "0")
    with pytest.raises(ValueError):
        configure(token, "--mode", "offline_preview", "--max-cost-fen", "3")
    for url in ("http://192.168.1.10", "https://user:secret@example.com", "https://x/?token=s", "https://x/path"):
        with pytest.raises(ValueError):
            invoke("eval", "config", "--url", url, "--token-file", token)
    assert cli.main(["eval", "config", "--url", "https://host.invalid", "--token-file", str(token)]) == 0
    assert token.read_text() not in capsys.readouterr().out
    assert not calls


def test_status_requires_valid_response_and_filters_private_fields(env, monkeypatch):
    _, token, _ = env
    configure(token)
    def reply(self, path, *args):
        if path == "/readyz":
            return {"ready": True, "feishu": True, "token": "private"}
        if path.endswith("/results"):
            return {"job_id": "job_demo", "items": [{"direction": "改善", "raw_answer": "private"}]}
        return {"job_id": "job_demo", "status": "succeeded", "screenshot": "private"}
    monkeypatch.setattr(EvalClient, "request", reply)
    assert invoke("eval", "check")["feishu"]
    assert "private" not in str(invoke("eval", "check"))
    assert invoke("eval", "status", "job_demo") == {"job_id": "job_demo", "status": "succeeded"}
    assert invoke("eval", "status", "job_demo", "--results")["items"] == [{"direction": "改善"}]
    with pytest.raises(ValueError):
        invoke("eval", "status", "../danger")
    with pytest.raises(ValueError):
        invoke("eval", "status", "--results")


def test_http_protocol_lost_ack_and_readiness(profile, tmp_path, capsys):
    table, token = profile
    submissions = []
    auth = []

    class Service(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, data):
            auth.append(self.headers.get("Authorization") == "Bearer " + token.read_text())
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def do_GET(self):
            if self.path == "/readyz":
                self.respond(503, {"ready": False, "worker": True, "kb": False, "other": "private"})
            elif self.path == "/v1/jobs/job_first":
                self.respond(200, {"status": "succeeded", "job_id": "job_first", "model_calls": 0})
            elif self.path == "/v1/jobs/job_first/results":
                self.respond(200, {"job_id": "job_first", "items": [{"direction": "改善"}]})
            else:
                self.respond(404, {"message": "private"})

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            submissions.append((self.path, self.headers["Idempotency-Key"], data))
            if len(submissions) == 1:
                self.close_connection = True  # The server accepted the job and lost the reply.
                return
            self.respond(200, {"job_id": "job_first", "status": "succeeded", "extra": "private"})

    with ThreadingHTTPServer(("127.0.0.1", 0), Service) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        thread.start()
        try:
            invoke("eval", "config", "--url", f"http://127.0.0.1:{httpd.server_port}", "--token-file", token)
            assert cli.main(["eval", "check"]) == 1
            health = json.loads(capsys.readouterr().out)
            assert health["worker"] and not health["ready"] and not health["kb"] and "other" not in health
            item, = invoke("feishu", "sync", batch_dir(tmp_path))["items"]
            assert item["evaluation"] == {"state": "pending", "error": "connection_error"}
            def retry(_):
                result = subprocess.run(
                    [sys.executable, "-m", "geo_collector.cli", "eval", "retry"],
                    env=dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1])),
                    cwd=tmp_path, capture_output=True, check=True, timeout=25,
                )
                return json.loads(result.stdout)

            with ThreadPoolExecutor(max_workers=2) as pool:
                retries = list(pool.map(retry, range(2)))
            assert all(r["complete"] and r["pending"] == 0 for r in retries)
            retried, = [r for r in retries if r["submitted"] == 1]
            assert retried["items"][0]["job_id"] == "job_first"
            assert len(table.uploaded) == len(table.tables["tblLog"]["records"]) == 1
            assert len(table.tables["tblQBank"]["records"]) == 1 and not table.updated
            assert len(submissions) == 2 and submissions[0] == submissions[1]
            path, event_id, body = submissions[0]
            assert path == "/v1/evaluations" and len(event_id) == 64
            assert body == {"unique_key": item["unique_key"], "mode": "offline_preview"}
            assert invoke("eval", "status", "job_first")["status"] == "succeeded"
            assert invoke("eval", "status", "job_first", "--results")["items"] == [{"direction": "改善"}]
            with pytest.raises(EvaluationError, match="^http_404$"):
                invoke("eval", "status", "job_missing")
            assert all(auth)
        finally:
            httpd.shutdown()
            thread.join(timeout=3)


def test_profileless_opt_in_retries_can_use_environment(env, tmp_path, monkeypatch):
    _, token, calls = env
    monkeypatch.setenv("GEO_EVAL_SERVICE_URL", "http://127.0.0.1:8765")
    monkeypatch.setenv("GEO_EVAL_TOKEN_FILE", str(token))
    batch = batch_dir(tmp_path)
    assert "evaluation" not in invoke("feishu", "sync", batch, "--round", "pre")
    item, = invoke("feishu", "sync", batch, "--round", "post1", "--eval")["items"]
    assert item["evaluation"]["state"] == "submitted" and len(calls) == 1
    assert invoke("eval", "status")["recent"][0]["job_id"] == item["evaluation"]["job_id"]
    assert invoke("eval", "retry")["submitted"] == 0
    assert not (tmp_path / ".geo-collector/eval/config.json").exists()


@pytest.mark.parametrize("failure,can_retry", [("connection_error", False), ("http_401_unauthorized", True)])
def test_token_rotation_cannot_replay_uncertain_acceptance(env, tmp_path, monkeypatch, failure, can_retry):
    _, token, calls = env
    configure(token)

    def reject(*args):
        raise EvaluationError(failure)

    with monkeypatch.context() as patch:
        patch.setattr(EvalClient, "request", reject)
        assert invoke("feishu", "sync", batch_dir(tmp_path))["evaluation"]["pending"] == 1
    token.write_text(secrets.token_urlsafe(32))
    result = invoke("eval", "retry")
    assert result["submitted"] == len(calls) == int(can_retry)
    if not can_retry:
        assert result["items"][0]["error"] == "token_changed"
        assert result["pending"] == 1


def test_retries_cannot_change_mode_or_binding(env, tmp_path, monkeypatch):
    _, token, calls = env
    configure(token)

    def reject(*args):
        raise EvaluationError("connection_error")

    with monkeypatch.context() as patch:
        patch.setattr(EvalClient, "request", reject)
        assert invoke("feishu", "sync", batch_dir(tmp_path))["evaluation"]["pending"] == 1
    invoke("eval", "config", "--mode", "apply", "--max-cost-fen", "20")
    assert invoke("eval", "retry")["items"][0]["error"] == "policy_changed"
    invoke("eval", "config", "--mode", "offline_preview")
    with monkeypatch.context() as patch:
        patch.setenv("FEISHU_LOG_TABLE_ID", "tblWrong")
        with pytest.raises(ValueError, match="不一致"):
            invoke("eval", "retry")
    invoke("eval", "config", "--disable")
    with pytest.raises(ValueError, match="已关闭"):
        invoke("eval", "retry")
    assert not calls
    invoke("eval", "config", "--enable")
    assert invoke("eval", "retry")["submitted"] == 1 and len(calls) == 1


def test_concurrent_receipts_for_same_capture_submit_only_once(env, tmp_path):
    table, token, calls = env
    invoke("feishu", "sync", batch_dir(tmp_path), "--no-eval")
    saved = table.tables["tblLog"]["records"][0]
    cfg = EvaluationConfig("http://127.0.0.1:8765", str(token), digest(table.app_token, "tblLog"))

    def send(_):
        return Outbox(cfg, tmp_path / "queue").confirmed(saved["record_id"], saved, saved["fields"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(send, range(4)))
    assert len(calls) == 1 and len({r["job_id"] for r in receipts}) == 1
    assert [r["state"] for r in receipts].count("submitted") == 1
    assert [r["state"] for r in receipts].count("already_submitted") == 3


def test_filtered_view_does_not_hide_same_batch_and_mismatch_never_notifies(env, tmp_path, monkeypatch):
    table, token, calls = env
    configure(token)
    original = table.create_record
    read_log = []

    def create(table_id, values):
        saved = original(table_id, values)
        if table_id == "tblLog":
            return {**saved, "fields": {"唯一键": [{"text": "unexpected"}]}}
        return saved

    def listed(table_id, **kwargs):
        if table_id == "tblLog":
            read_log.append(kwargs)
            if kwargs.get("view_id"):
                return []
        return deepcopy(table.tables[table_id]["records"])

    monkeypatch.setattr(table, "list_records", listed)
    monkeypatch.setattr(table, "create_record", create)
    batch = batch_dir(tmp_path)
    res = invoke("feishu", "sync", batch, "--view-id", "vewFiltered")
    assert res["items"][0]["evaluation"]["reason"] == "unconfirmed_fields"
    assert invoke("feishu", "sync", batch, "--view-id", "vewFiltered")["skipped_existing"] == 1
    assert len(read_log) == 2 and all("测试截图" not in item["field_names"] for item in read_log)
    assert not calls and not invoke("eval", "status")["pending"]


def test_notification_storage_error_does_not_undo_feishu(env, tmp_path):
    table, token, calls = env
    configure(token)
    (tmp_path / ".geo-collector/eval/notifications.sqlite3").write_bytes(b"invalid db" * 100)
    result = invoke("feishu", "sync", batch_dir(tmp_path))
    assert result["created"] == len(table.uploaded) == 1
    assert result["evaluation"]["local_error"] == 1
    assert not calls
    assert cli.main(["eval", "status"]) == 1
