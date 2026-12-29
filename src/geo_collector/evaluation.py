"""Notify a shared geo-eval instance about confirmed Feishu writes, using only the stdlib."""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import sqlite3
import ssl
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .storage import file_lock

MODES = ("offline_preview", "model_preview", "apply")
JOB_ID = re.compile(r"job_[A-Za-z0-9_-]{1,156}")
STATES = {"queued", "running", "succeeded", "partial", "failed", "needs_reconciliation"}
KEY = re.compile(r"R[0-9]+-[0-9a-f]{12}")
ERROR_CODES = {
    "unauthorized", "forbidden", "not_found", "invalid_request", "idempotency_conflict",
    "job_not_ready", "write_disabled", "budget_exceeded", "queue_full", "unavailable",
    "source_changed", "duplicate_key", "missing_key_field", "write_unconfirmed",
    "interrupted", "internal_error",
}


def digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class EvaluationConfig:
    url: str
    token_file: str
    table: str  # digest of app + table, never an authorization credential
    ca_file: str = ""
    mode: str = "offline_preview"
    max_cost_fen: int | None = None
    enabled: bool = True

    def __post_init__(self):
        try:
            endpoint = urlsplit(self.url)
            if (not endpoint.hostname or endpoint.username is not None or endpoint.path not in ("", "/")
                    or endpoint.query or endpoint.fragment or endpoint.port == 0
                    or any(ch.isspace() for ch in self.url)):
                raise ValueError
            if endpoint.scheme != "https" and not (
                endpoint.scheme == "http" and endpoint.hostname in ("127.0.0.1", "::1")
            ):
                raise ValueError
        except (ValueError, TypeError, AttributeError):
            raise ValueError("请配置 HTTPS 评测服务根地址，仅本机回环允许 HTTP") from None
        if not isinstance(self.token_file, str) or not self.token_file or not isinstance(self.ca_file, str):
            raise ValueError("请配置本机专属评测令牌文件路径")
        if self.mode not in MODES or type(self.enabled) is not bool or not re.fullmatch("[a-f0-9]{64}", self.table):
            raise ValueError("评测配置无效")
        if self.mode == "offline_preview":
            if self.max_cost_fen is not None:
                raise ValueError("免费预览不接受费用参数")
        elif type(self.max_cost_fen) is not int or not 1 <= self.max_cost_fen <= 1_000_000:
            raise ValueError("付费评测需要显式提供单条预估上限 --max-cost-fen（单位为分）")

    def payload(self, key: str) -> dict:
        if not KEY.fullmatch(key):
            raise ValueError("缺少有效的流水唯一键")
        data = {"unique_key": key, "mode": self.mode}
        if self.max_cost_fen is not None:
            data["max_cost_fen"] = self.max_cost_fen
        return data


class EvaluationError(RuntimeError):
    """Only local error codes, never request credentials, provider URLs or raw response bodies."""


class EvalClient:
    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.endpoint = urlsplit(config.url)
        self.context = None
        self._token = ""

    def credentials(self) -> str:
        if not self._token:
            try:
                token = Path(self.config.token_file).read_text(encoding="utf-8").strip()
                if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
                    raise ValueError
            except (ValueError, OSError):
                raise EvaluationError("invalid_token_file") from None
            self._token = token
        return digest(self._token)

    def request(self, path: str, data: dict | None = None, event_id: str = "") -> dict:
        self.credentials()
        headers = {"Authorization": "Bearer " + self._token, "Accept": "application/json"}
        body = None
        if data is not None:
            body = json.dumps(data, ensure_ascii=False).encode()
            headers.update({"Content-Type": "application/json", "Idempotency-Key": event_id})
        host, port = self.endpoint.hostname, self.endpoint.port
        try:
            if self.endpoint.scheme == "https":
                if self.context is None:
                    self.context = ssl.create_default_context(cafile=self.config.ca_file or None)
                conn = http.client.HTTPSConnection(host, port, timeout=5, context=self.context)
            else:
                conn = http.client.HTTPConnection(host, port, timeout=5)
            with closing(conn):
                conn.request("POST" if data is not None else "GET", path, body=body, headers=headers)
                res = conn.getresponse()
                allowed = (200, 202) if data is not None else (200,)
                if res.status not in allowed and not (path == "/readyz" and res.status == 503):
                    reason = f"http_{res.status}"
                    try:
                        error = json.loads(res.read(4096))
                        code = error.get("code") if isinstance(error, dict) else None
                        if isinstance(code, str) and code in ERROR_CODES:
                            reason += "_" + code
                    except (ValueError, RecursionError):
                        pass
                    raise EvaluationError(reason)
                raw = res.read(1_048_577)
                if len(raw) > 1_048_576:
                    raise EvaluationError("invalid_response")
                payload = json.loads(raw)
                if not isinstance(payload, dict):
                    raise ValueError
                if res.status == 503 and payload.get("ready") is not False:
                    raise EvaluationError("http_503")
                return payload
        except (ssl.SSLError, FileNotFoundError):
            raise EvaluationError("tls_error") from None
        except (OSError, http.client.HTTPException):
            raise EvaluationError("connection_error") from None
        except (ValueError, UnicodeError, RecursionError):
            raise EvaluationError("invalid_response") from None

    def submit(self, key: str, event_id: str) -> dict:
        data = self.request("/v1/evaluations", self.config.payload(key), event_id)
        job = data.get("job_id")
        state = data.get("status")
        if (not isinstance(job, str) or not JOB_ID.fullmatch(job)
                or not isinstance(state, str) or state not in STATES):
            raise EvaluationError("invalid_response")
        return {"job_id": job, "job_status": state}

    def job(self, job_id: str, *, results: bool = False) -> dict:
        if not JOB_ID.fullmatch(job_id):
            raise ValueError("任务号格式无效")
        data = self.request("/v1/jobs/" + job_id + ("/results" if results else ""))
        if data.get("job_id") != job_id:
            raise EvaluationError("invalid_response")
        if results:
            keys = {"record_id", "base_record_id", "current_round", "base_round", "direction",
                    "tags", "note", "outcome", "write_status"}
            items = data.get("items")
            if not isinstance(items, list) or len(items) > 10 or not all(isinstance(i, dict) for i in items):
                raise EvaluationError("invalid_response")
            return {"job_id": job_id, "items": [{k: v for k, v in item.items() if k in keys} for item in items]}
        if not isinstance(data.get("status"), str) or data["status"] not in STATES:
            raise EvaluationError("invalid_response")
        keys = {"job_id", "status", "mode", "created_at", "selected", "completed", "failed",
                "verified_writes", "more_pending", "model_calls", "estimated_cost_fen"}
        info = {k: v for k, v in data.items() if k in keys}
        if isinstance(data.get("error"), dict):
            code = data["error"].get("code")
            if isinstance(code, str) and code in ERROR_CODES:
                info["error_code"] = code
        return info


class Outbox:
    """Durable notification receipts for one collector profile. No Feishu credentials or captures."""
    def __init__(self, config: EvaluationConfig, folder: Path):
        self.config = config
        self.client = EvalClient(config)
        self.route = digest(config.url, config.table)
        self.folder = folder
        self.path = folder / "notifications.sqlite3"
        self.paused = False
        self.initialized = False

    def _init(self):
        if self.initialized:
            return
        folder = self.folder
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path.touch(mode=0o600, exist_ok=True)
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events(
                    event_id TEXT PRIMARY KEY, route TEXT NOT NULL, unique_key TEXT NOT NULL,
                    mode TEXT NOT NULL, amount INTEGER, created REAL NOT NULL,
                    owner TEXT, job_id TEXT, job_status TEXT, error TEXT, superseded INTEGER DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS route_pending ON events(route, superseded, job_id, created);
            """)
        self.initialized = True

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def _send(self, event_id: str) -> dict:
        with self.db() as db:
            row = db.execute("SELECT * FROM events WHERE event_id=? AND route=?", (event_id, self.route)).fetchone()
        if not row or row["superseded"]:
            return {"state": "skipped", "reason": "superseded"}
        if row["job_id"]:
            return {"state": "already_submitted", "job_id": row["job_id"], "job_status": row["job_status"]}
        if self.paused:
            return {"state": "pending", "error": "deferred"}
        if row["mode"] != self.config.mode or row["amount"] != self.config.max_cost_fen:
            return {"state": "pending", "error": "policy_changed"}
        try:
            owner = self.client.credentials()
            if row["owner"] and row["owner"] != owner:
                raise EvaluationError("token_changed")
            with self.db() as db:
                db.execute("UPDATE events SET owner=? WHERE event_id=?", (owner, event_id))
            ticket = self.client.submit(row["unique_key"], event_id)
        except EvaluationError as exc:
            # Lost responses can mean acceptance. Retry only this same event under the same identity.
            reason = str(exc)
            # A first request rejected before acceptance can safely use a corrected token.
            rejected = not row["owner"] and reason.startswith(("http_401", "http_403", "http_422", "http_429"))
            self.paused = reason != "token_changed"
            with self.db() as db:
                db.execute("UPDATE events SET error=?, owner=CASE WHEN ? THEN NULL ELSE owner END WHERE event_id=?",
                           (reason, rejected, event_id))
            return {"state": "pending", "error": reason}
        with self.db() as db:
            db.execute("UPDATE events SET job_id=?, job_status=?, error=NULL WHERE event_id=?",
                       (ticket["job_id"], ticket["job_status"], event_id))
        return {"state": "submitted", **ticket}

    def confirmed(self, record_id: str, saved: dict, fields: dict) -> dict:
        if not self.config.enabled:
            return {"state": "skipped", "reason": "disabled"}
        if not record_id or saved.get("record_id") != record_id:
            return {"state": "skipped", "reason": "unconfirmed_record"}
        if fields.get("评测状态") != "待评测":
            return {"state": "skipped", "reason": "not_pending"}
        if fields.get("采集状态") not in ("captured", "entry_not_found"):
            return {"state": "skipped", "reason": "incomplete_capture"}
        if not fields.get("测试截图"):
            return {"state": "skipped", "reason": "no_uploaded_evidence"}
        if (not all(fields.get(k) for k in ("唯一键", "关联问题", "批次ID", "产品", "平台", "提问", "测试日期"))
                or "轮次" not in fields or not KEY.fullmatch(fields["唯一键"])):
            return {"state": "skipped", "reason": "incomplete_identity"}
        if fields["批次ID"].startswith("legacy_"):
            return {"state": "skipped", "reason": "migration"}
        try:
            self._init()
            return self._enqueue(record_id, fields)
        except (OSError, sqlite3.Error, ValueError):
            # Feishu has already committed. Never signal that this sync must be repeated.
            return {"state": "local_error", "error": "check_notification_storage"}

    def summary(self, rows: list[dict]) -> dict:
        states = [row.get("evaluation", {}).get("state", "skipped") for row in rows]
        return {"mode": self.config.mode, **{name: states.count(name) for name in (
            "submitted", "already_submitted", "skipped", "pending", "local_error"
        )}}

    def plan(self, rows: list[dict]) -> dict:
        # An upper bound. A new question link and the upload receipts only exist after sync.
        candidates = sum(
            1 for row in rows if row.get("outcome") in ("captured", "entry_not_found")
            and {"唯一键", "测试截图", "评测状态"}.issubset(row.get("fields_planned", []))
        )
        amount = self.config.max_cost_fen or 0
        return {"mode": self.config.mode, "max_notifications": candidates,
                "max_cost_fen_per_row": amount, "max_requested_fen": amount * candidates}

    def _enqueue(self, record_id: str, fields: dict) -> dict:
        key = fields["唯一键"]
        # Include the confirmed capture revision. Only its digest enters the local outbox.
        event_id = digest(self.route, record_id, fields, self.config.mode)
        with file_lock(self.folder / "send.lock"):
            with self.db() as db:
                db.execute("UPDATE events SET superseded=1 WHERE route=? AND unique_key=? "
                           "AND job_id IS NULL AND event_id<>?", (self.route, key, event_id))
                db.execute("INSERT OR IGNORE INTO events(event_id,route,unique_key,mode,amount,created) "
                           "VALUES(?,?,?,?,?,?)", (event_id, self.route, key, self.config.mode,
                                                   self.config.max_cost_fen, time.time()))
            return self._send(event_id)

    def status(self, limit: int = 10) -> dict:
        if not self.path.exists():
            return {"pending": 0, "recent": []}
        self._init()
        with self.db() as db:
            pending = db.execute("SELECT count(*) FROM events WHERE route=? AND job_id IS NULL AND superseded=0",
                                 (self.route,)).fetchone()[0]
            rows = db.execute("SELECT unique_key, mode, job_id, job_status, error FROM events "
                              "WHERE route=? AND superseded=0 ORDER BY created DESC LIMIT ?",
                              (self.route, limit)).fetchall()
        return {"pending": pending, "recent": [dict(row) for row in rows]}

    def retry(self, limit: int, key: str | None = None) -> dict:
        if not self.config.enabled:
            raise ValueError("评测联动已关闭，不能补发")
        if not 1 <= limit <= 100:
            raise ValueError("--limit 须在 1 到 100 之间")
        if key is not None and not KEY.fullmatch(key):
            raise ValueError("请提供监测流水的完整唯一键")
        self._init()
        self.paused = False
        items = []
        with file_lock(self.folder / "send.lock"):
            with self.db() as db:
                rows = db.execute("SELECT unique_key,event_id FROM events WHERE route=? AND job_id IS NULL "
                                  "AND superseded=0 AND (? IS NULL OR unique_key=?) ORDER BY created LIMIT ?",
                                  (self.route, key, key, limit)).fetchall()
            for row in rows:
                items.append({"unique_key": row["unique_key"], **self._send(row["event_id"])})
                if self.paused:
                    break
        return {"items": items, "submitted": sum(i["state"] == "submitted" for i in items),
                "pending": self.status()["pending"], "complete": all(i["state"] != "pending" for i in items)}
