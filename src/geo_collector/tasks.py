"""Ownership and durable state of a single question inside a batch."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from contextlib import contextmanager
import hashlib
from pathlib import Path
import time
import uuid

from .storage import file_lock, read_json, write_json


# The top-level keys are a compatibility view used by the existing adapters.
# Only the active task may export them. A switch never inherits this view.
CHECKPOINT_KEYS = (
    "pending_request", "inflight", "body_resume", "products_resume", "capture_preparation",
    "capture_objective", "exploration", "flow_candidates", "layout_candidates", "profile_candidates",
    "entry_scan_resume", "last_pause", "conservative_scroll", "lesson_candidates", "recalled_lessons",
    "rule_uses", "progress", "playbook_candidates", "playbook_uses", "capture_media_masks",
    "media_mask_candidates", "media_mask_uses",
)


@dataclass(frozen=True)
class TaskKey:
    batch: str
    entry: str
    index: int


@dataclass(frozen=True)
class TaskView:
    key: TaskKey
    revision: int
    status: str
    phase: str
    submission: str
    request: str | None
    result: str | None
    error: str | None
    goal: str | None = None
    missing_evidence: tuple[str, ...] = ()
    allowed_resolutions: tuple[str, ...] = ()


def key_for(state, task):
    return TaskKey(state["batch_id"], task["entry"], task["index"])


def task_identity(state, task):
    return {**asdict(key_for(state, task)), "serial": state.get("serial"),
            "mode": state.get("mode", "batch"),
            "question_sha256": hashlib.sha256(task["text"].encode()).hexdigest()}


def _expected_status(state, task):
    if state.get("mode") == "current":
        return "forbidden"
    phase = task.get("phase", "start")
    if phase in ("submitted", "capture", "publishing", "done"):
        return "confirmed"
    return "uncertain" if phase == "submitting" else "unattempted"


def _check_manifest(state):
    if "questions" not in state and "entries" not in state:
        return
    expected = [(entry, q["index"], q["text"]) for entry in state.get("entries", [])
                for q in state.get("questions", [])]
    actual = [(t["entry"], t["index"], t["text"]) for t in state["tasks"]]
    if (not expected or len(expected) != len(actual) or set(expected) != set(actual)
            or len({(entry, index) for entry, index, _ in actual}) != len(actual)):
        raise ValueError("原始批次的入口、题号或题目与任务不匹配")


def _check_checkpoint(state, task):
    from .platforms import PACKAGES

    data = task["checkpoint"]
    if not data:
        return
    if data.get("_owner") != request_owner(state, task) or set(data) - set(CHECKPOINT_KEYS) - {"_owner"}:
        raise ValueError("断点的原题、阶段、尝试或修订不匹配")
    entry, index, text = task["entry"], task["index"], task["text"]
    package = PACKAGES.get(entry)
    for key in ("body_resume", "products_resume", "entry_scan_resume"):
        if key not in data:
            continue
        saved = data[key]
        if (not isinstance(saved, dict) or (saved.get("entry"), saved.get("index"), saved.get("question"))
                != (entry, index, text) or saved.get("package", package) != package
                or task["phase"] not in ({"submitted", "capture"} if key == "entry_scan_resume" else {"capture"})):
            raise ValueError(f"{key} 断点与当前题目、阶段或入口不匹配")
    if prep := data.get("capture_preparation"):
        if prep.get("identity") != [text, package, entry, index] or task["phase"] != "capture":
            raise ValueError("采集准备断点与本题身份不匹配")
    if hint := data.get("conservative_scroll"):
        if (hint.get("entry"), hint.get("index")) != (entry, index):
            raise ValueError("滚动断点与本题身份不匹配")
    if masks := data.get("capture_media_masks"):
        if isinstance(masks, dict) and (masks.get("entry"), masks.get("index")) != (entry, index):
            raise ValueError("动态媒体遮罩断点与本题身份不匹配")
    inflight = data.get("inflight") or {}
    if inflight.get("risk") == "send" and inflight.get("step") != "douyin-direct.name_search":
        if (task["phase"] != "submitting" or inflight.get("step") != entry + ".send"
                or inflight.get("attempt_id", task["attempt_id"]) != task["attempt_id"]):
            raise ValueError("未确认的发送断点与原题或阶段不匹配")


def _restore_active_view(state, legacy):
    owner = state.get("entry"), state.get("index")
    visible = {k: state[k] for k in CHECKPOINT_KEYS if k in state}
    if owner == (None, None) and not visible:
        return
    if owner == (None, None):
        task = active_task(state)
        state.update(entry=task["entry"], index=task["index"])
    else:
        matches = [t for t in state["tasks"] if (t["entry"], t["index"]) == owner]
        if len(matches) != 1:
            raise ValueError("当前断点的题号或入口不匹配")
        task = matches[0]
    if state.get("phase", task["phase"]) != task["phase"]:
        raise ValueError("当前断点与原题阶段冲突")
    if legacy:
        _snapshot(state, task)
    else:
        saved = task["checkpoint"]
        if any(k not in saved or saved[k] != v for k, v in visible.items()):
            raise ValueError("批次兼容字段和本题断点冲突，保留原始记录")
        state.update({k: saved[k] for k in CHECKPOINT_KEYS if k in saved})
    if state.get("pending_request") or state.get("inflight") or state.get("exploration"):
        active_task(state)


def bind_tasks(state, serial, *, new=False):
    """Bind a manifest once. Old retries with a lost phase cannot prove non-dispatch."""
    if state.get("serial") and state["serial"] != serial:
        raise ValueError("不能在另一台手机恢复当前问题。")
    _check_manifest(state)
    state["serial"] = serial
    legacy = "batch_id" not in state
    state.setdefault("batch_id", uuid.uuid4().hex)
    for task in state["tasks"]:
        if "phase" not in task:
            if task.get("status") != "pending":
                raise ValueError("断点缺少原题阶段，无法确定是否发送")
            task["phase"] = "start"
        identity = task_identity(state, task)
        expected = _expected_status(state, task)
        if legacy or new:
            if "identity" in task or "submission" in task:
                raise ValueError("批次与原始发送身份不匹配")
            if not new and expected == "unattempted" and (
                    task.get("retry_count") or task.get("direct_submission")
                    or task.get("answer") or task.get("result")):
                raise ValueError("旧断点无法证明本题从未发送，不能自动补跑")
            submission = {"status": expected}
            if not new and expected in {"uncertain", "confirmed"}:
                submission["legacy_phase"] = task["phase"]
            task.update(identity=identity, attempt_id=uuid.uuid4().hex, revision=0,
                        submission=submission, checkpoint={})
        else:
            saved = task.get("identity", {})
            if saved.get("serial") is None and expected in {"unattempted", "forbidden"} and task.get("phase") == "start":
                saved["serial"] = serial
            if saved != identity or not task.get("attempt_id"):
                raise ValueError("原批次、入口、题号、题目或设备身份已改变")
            if task.get("submission", {}).get("status") != expected:
                raise ValueError("原题发送记录与恢复阶段冲突，不能重放")
    _restore_active_view(state, legacy)
    for task in state["tasks"]:
        _check_checkpoint(state, task)
        saved = task["checkpoint"]
        if (saved.get("pending_request") or saved.get("inflight") or saved.get("exploration", {}).get("dispatched")):
            if (state.get("entry"), state.get("index")) != (task["entry"], task["index"]):
                raise ValueError("另一题仍有未决动作或暂停断点，禁止切换")


def _snapshot(state, task):
    data = {k: state[k] for k in CHECKPOINT_KEYS if k in state}
    if data:
        data["_owner"] = request_owner(state, task)
    task["checkpoint"] = data


def save_run(run_dir, state):
    if "batch_id" in state:
        state["revision"] = state.get("revision", 0) + 1
        owner = state.get("entry"), state.get("index")
        if owner != (None, None):
            task = next(t for t in state["tasks"] if (t["entry"], t["index"]) == owner)
            _snapshot(state, task)
    write_json(Path(run_dir) / "调试产物" / "run.json", state)


def activate(state, task):
    owner = state.get("entry"), state.get("index")
    if owner != (task["entry"], task["index"]):
        if state.get("inflight") or state.get("pending_request") or state.get("exploration", {}).get("dispatched"):
            raise ValueError("有未确认的操作或暂停请求，不能切换题目")
        for key in CHECKPOINT_KEYS:
            state.pop(key, None)
        state.update({k: task["checkpoint"][k] for k in CHECKPOINT_KEYS if k in task["checkpoint"]})
    state.update(entry=task["entry"], index=task["index"], phase=task.get("phase", "start"))


def park(state, task, *, discard_learning=False):
    """Detach the current view. A failed task keeps its own capture and send history."""
    if state.get("inflight") or state.get("exploration", {}).get("dispatched"):
        raise ValueError("存在未确认的动作，不能切换题目")
    state.pop("pending_request", None)
    if discard_learning:
        for key in ("flow_candidates", "profile_candidates", "layout_candidates", "lesson_candidates",
                    "recalled_lessons", "rule_uses", "exploration", "progress", "last_pause",
                    "playbook_candidates", "playbook_uses", "capture_media_masks",
                    "media_mask_candidates", "media_mask_uses"):
            state.pop(key, None)
    if "batch_id" in state:
        _snapshot(state, task)
    for key in (*CHECKPOINT_KEYS, "entry", "index", "phase"):
        state.pop(key, None)


def pending_action(state):
    trace = state.get("exploration") or {}
    return (state.get("inflight") or {}).get("step") or (trace.get("step") if trace.get("dispatched") else None)


def require_submission(state, task):
    if (state.get("mode") == "current" or task is not active_task(state)
            or task["identity"] != task_identity(state, task)
            or pending_action(state)
            or task["phase"] != "input" or task["submission"]["status"] != "unattempted"):
        raise ValueError("当前题目没有原题发送权限")


def begin_submission(state, task, observation):
    """Set intent and pending action together. The caller must persist before tapping."""
    require_submission(state, task)
    now = time.time()
    task["submission"] = {"status": "uncertain", "attempt_id": task["attempt_id"], "intent_at": now,
                          "draft_sha256": hashlib.sha256(observation.png).hexdigest()}
    state["inflight"] = {"step": task["entry"] + ".send", "risk": "send", "purpose": "question",
                         "before": now, "attempt_id": task["attempt_id"]}
    # An input-phase proposal is consumed by the intent. If the tap is
    # interrupted, only a fresh, read-only confirmation request can follow.
    state.pop("pending_request", None)
    state["phase"] = task["phase"] = "submitting"


def require_confirmation(state, task):
    if (task["submission"]["status"] != "uncertain" or task is not active_task(state)
            or task["phase"] != "submitting" or task["identity"] != task_identity(state, task)
            or pending_action(state) not in (None, task["entry"] + ".send")):
        raise ValueError("无匹配的原题发送意图")


def confirm_submission(state, task, observation):
    require_confirmation(state, task)
    task["submission"].update(status="confirmed", confirmed_at=time.time(),
                              evidence_sha256=hashlib.sha256(observation.png).hexdigest())
    state.pop("inflight", None)
    state["phase"] = task["phase"] = "submitted"


def active_task(state, *, require_paused=False):
    """Resolve the named cursor. Never guess from the first unfinished row."""
    tasks = state.get("tasks", [])
    owner = state.get("entry"), state.get("index")
    cursor = state.get("cursor")
    if owner == (None, None):
        if type(cursor) is int and 0 <= cursor < len(tasks):
            task = tasks[cursor]
        elif len(tasks) == 1:
            task = tasks[0]
        else:
            raise ValueError("不能确定当前暂停题目")
    else:
        matches = [t for t in tasks if (t["entry"], t["index"]) == owner]
        if len(matches) != 1:
            raise ValueError("当前断点的任务身份不唯一")
        task = matches[0]
    if task.get("status") == "complete" or task.get("skipped"):
        raise ValueError("当前断点已结束，不能再恢复")
    if cursor is not None and (type(cursor) is not int or not 0 <= cursor < len(tasks) or tasks[cursor] is not task):
        raise ValueError("暂停题号与批次游标不匹配")
    if require_paused and task.get("status") != "needs_repair" and not state.get("pending_request"):
        raise ValueError("跳过仅适用于当前暂停的题目")
    if pending := state.get("pending_request"):
        request = read_json(Path(pending))
        if (request.get("entry"), request.get("question_index")) != (task["entry"], task["index"]):
            raise ValueError("暂停请求与当前题目身份不匹配")
        if request.get("question") is not None and request["question"] != task["text"]:
            raise ValueError("暂停请求原题不匹配")
        if request.get("owner") and request["owner"] != request_owner(state, task):
            raise ValueError("暂停请求与当前任务、尝试或修订不匹配")
    return task


def request_owner(state, task):
    return {"identity": task_identity(state, task), "attempt": task["attempt_id"],
            "revision": task["revision"], "phase": task["phase"]}


def require_unclaimed(state):
    if pending := state.get("pending_request"):
        if (Path(pending).parent / "response.json").exists():
            raise ValueError("当前请求已提交修复方案，请 resume 核验，不能同时教学或恢复")


def intervention(state, *, request_id=None, assisted=False):
    """Count observed host commands, never infer model calls or personal assistance."""
    if "batch_id" not in state:
        return
    task = active_task(state)
    if request_id:
        consumed = task.setdefault("handled_requests", [])
        if request_id in consumed:
            return
        consumed.append(request_id)
    key = "user_assists" if assisted else "host_interventions"
    task[key] = task.get(key, 0) + 1


def intervention_counts(state):
    return {k: sum(t.get(k, 0) for t in state.get("tasks", [])) for k in ("host_interventions", "user_assists")}


@contextmanager
def claim_request(state):
    """Coordinate teach/recover with an offline proposal, including --repair wait."""
    if pending := state.get("pending_request"):
        with file_lock(Path(pending).parent / ".response.lock"):
            require_unclaimed(state)
            yield
    else:
        yield
