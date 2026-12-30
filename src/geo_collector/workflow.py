"""Question submission and resumable entry navigation, separate from capture."""
from __future__ import annotations

import hashlib
from pathlib import Path
import time
import uuid

from .capture import AnswerCapture
from .acceptance import verify_task
from .device import DeviceError
from .evidence import original_answer as _original_answer
from .images import CaptureError
from .goals import CONTRACT
from .platforms import PACKAGES, PLATFORMS
from .platforms.common import edit as _edit, exact_question_visible, nodes as _nodes
from .recovery import NeedsRepair, StepEngine, save_observation
from .recovery_policy import pending_view, restrict_request
from .restore import can_open_history, require_restorable_answer, restore_answer as restore_submitted_answer
from .storage import read_json, write_json
from .tasks import (
    TaskKey, TaskView, activate, active_task, bind_tasks,
    intervention, key_for, park, require_unclaimed, save_run,
)


PHASES = {"start", "open", "input", "submitting", "submitted", "capture", "publishing", "done"}


# Compatibility aliases for callers and tests; implementations live with each platform.
clean_native_session = PLATFORMS["xiaohe"].clean_session
search_results_ready = PLATFORMS["douyin"].search_results_ready
_miniapp_ready = PLATFORMS["douyin"].miniapp_ready
_brand_entry_defaults = PLATFORMS["douyin"].brand_entry_defaults


def _phase(engine, task, phase):
    task["phase"] = phase
    engine.state.update(entry=task["entry"], index=task["index"], phase=phase)
    engine.save()


def _resolve_readonly_request(engine):
    pending = engine.state.get("pending_request")
    if pending:
        request_file = Path(pending)
        request = read_json(request_file)
        if (request.get("entry"), request.get("question_index"), request.get("step")) != (engine.state["entry"], engine.state["index"], engine.state["entry"] + ".send"):
            raise RuntimeError("发送恢复请求与当前题目身份不匹配。")
        request.update(status="satisfied_without_replay", finished_at=time.time())
        write_json(request_file, request)
        engine.state.pop("pending_request", None)
    engine.state["status"] = "running"


def _uncertain(engine, task, observation, reason):
    step = task["entry"] + ".send"
    engine._request(step, "只读确认当前完整问题已提交；不能重新输入、发送或新建会话", observation, (), reason, uncertain_send=True)
    raise RuntimeError("发送状态不确定，已拒绝重放。")


def _open(engine, task):
    PLATFORMS[task["entry"]].open(engine, task)


def _readback_editor(observation, entry, platform):
    editor = _edit(observation, entry, focused=True)
    if editor is not None:
        return editor
    if not getattr(platform, "ALLOW_UNFOCUSED_SEND_READBACK", False):
        return None
    if any(n.get("focused") and n.get("class_name", "").endswith("EditText") for n in _nodes(observation)):
        return None
    return _edit(observation, entry, focused=False)


def _input_and_send(engine, task):
    entry, question = task["entry"], task["text"]
    platform, package = PLATFORMS[entry], PACKAGES[entry]
    if callable(submit := getattr(platform, "submit", None)):
        return submit(engine, task)
    verify_draft = getattr(platform, "validate_draft", None)
    draft_step = entry + ".before_send"
    input_step = entry + ".input_question"
    reveal = getattr(platform, "reveal_session", None)
    native_input = False

    def ready(current):
        # Some Android editors report focused=False with the keyboard visible.
        field = _readback_editor(current, entry, platform)
        top_limit = getattr(platform, "UNFOCUSED_EDITOR_TOP_LIMIT", None)
        return bool(field and (field.get("focused") or top_limit and (
            field["bounds"][1] < current.logical_size[1] * top_limit or field.get("text") == question)))

    def input_ready(current):
        field = _readback_editor(current, entry, platform)
        if current.package != package or field is None or str(field.get("text", "")) != question:
            return False
        return not verify_draft or verify_draft(current, task)

    if verify_draft and (engine.goal_pending(draft_step) or task.get("draft_ready") and not engine.goal_pending(entry + ".send")):
        # Returning to the draft checkpoint must never refocus or rewrite the editor.
        observation = engine.perform(draft_step, "核对原题草稿和新会话，不能重新输入", package,
                                     lambda o: verify_draft(o, task))
    elif engine.goal_pending(input_step):
        observation = engine.perform(
            input_step,
            "清空并输入完整原题，确认唯一输入框完整回读原题（禁止点击发送）",
            package,
            input_ready,
            defaults=(),
            hints=platform.INPUT_HINTS,
        )
    elif engine.goal_pending(entry + ".send"):
        observation = engine.observe()
    else:
        if verify_draft:
            initial = engine.observe()
            if reveal:
                initial = reveal(engine, task, initial)
            if not platform.clean_session(initial, expected_draft=question):
                raise DeviceError("输入前已失去新会话或检测到其他草稿，未修改输入框。")
            can_input = getattr(platform, "can_input_editor", None)
            native_input = (can_input and callable(getattr(engine.device, "input_editor", None))
                            and not engine.goal_pending(entry + ".focus_input") and not engine.state.get("pending_request")
                            and not engine.state.get("inflight") and not engine.state.get("exploration")
                            and task.get("submission") == {"status": "unattempted"} and can_input(initial))
        if native_input:
            observation = initial
        else:
            observation = engine.perform(entry + ".focus_input", "聚焦唯一的问题输入框", package,
                                         ready, defaults=platform.focus_defaults(), hints=platform.INPUT_HINTS)
            if reveal:
                observation = reveal(engine, task, observation)
    editor = _readback_editor(observation, entry, platform)
    if observation.package != package or editor is None:
        raise DeviceError("未确认唯一聚焦输入框，已停止输入。")
    if str(editor.get("text", "")) != question:
        if (engine.goal_pending(entry + ".send") or (not native_input and not ready(observation))
                or verify_draft and not platform.clean_session(observation, expected_draft=question)):
            raise DeviceError("原题或草稿已变化，未修改输入框。")
        if not native_input and callable(clear_input := getattr(platform, "clear_input", None)) and str(editor.get("text", "")).strip():
            observation = clear_input(engine, observation, editor)
            editor = _readback_editor(observation, entry, platform)
            if observation.package != package or editor is None:
                raise DeviceError("清空旧搜索词后未确认唯一聚焦输入框，已停止输入。")
        prefer_a11y = bool(getattr(platform, "PREFER_ACCESSIBILITY_INPUT", False))
        if native_input:
            engine.device.input_editor(question, expected_package=package, editor=editor)
        elif prefer_a11y:
            engine.device.input_text(question, expected_package=package, clear=True, prefer_accessibility=True)
        else:
            engine.device.input_text(question, expected_package=package, clear=True)
        observation = engine.observe()
        if reveal:
            observation = reveal(engine, task, observation)
        editor = _readback_editor(observation, entry, platform)
        if observation.package != package or editor is None or str(editor.get("text", "")) != question:
            if (not native_input and not verify_draft
                    and task.get("submission") == {"status": "unattempted"}
                    and not platform.sent(observation, task)):
                actual_text = str(editor.get("text", "")) if editor is not None else "<未检测到输入框>"
                engine._request(
                    input_step,
                    "清空并输入完整原题，确认唯一输入框完整回读原题（禁止点击发送）",
                    observation,
                    platform.INPUT_HINTS,
                    f"输入后无法完整回读原题（当前内容：{actual_text!r}），未执行发送；可先点击清除/清空按钮再用 agent type-text 重新输入原题。",
                )
            raise DeviceError("输入后无法完整回读原题，未执行发送。")
    engine.log("question_input_verified", characters=len(question), entry_id=entry)
    if verify_draft:
        task["draft_ready"] = True
    if verify_draft and not verify_draft(observation, task):
        engine.perform(entry + ".before_send", "核对原题草稿和新会话，不能重新发送", package,
                       lambda o: verify_draft(o, task))

    def before_send():
        current = engine.observe()
        field = _readback_editor(current, entry, platform)
        if current.package != package or field is None or str(field.get("text", "")) != question:
            raise DeviceError("发送前原题或唯一聚焦输入框已变化，未执行发送。")
        if verify_draft:
            from .evidence import Proven, assess
            verdict = assess(draft_step, current, task)
            if not isinstance(verdict, Proven):
                raise DeviceError("发送前新会话证据已变化，未执行发送。")
            task["draft_evidence"] = verdict.evidence
        if field.get("collector_role") == "input":
            task["input_role_used"] = True
        return current

    engine.send_question(task, before_send)


def _enter_answer(engine, task, debug=None):
    return PLATFORMS[task["entry"]].enter_answer(engine, task, debug)


def _finish_entry_outcome(engine, task, debug, result):
    _accept_result(engine, task, debug, result)


def _accept_result(engine, task, debug, result, *, capture=None):
    result.update(entry=task["entry"], index=task["index"], question=task["text"], status="complete",
                  goal_contract_version=CONTRACT["version"])
    missing = result["outcome"] == "entry_not_found"
    file = debug / ("entry-not-found.json" if missing else "answer.json")
    updates = {"outcome": result["outcome"], "result" if missing else "answer": str(file)}
    proposed = {**task, **updates, "status": "complete"}
    problems = verify_task(engine.run_dir, proposed, state=engine.state, result=result)
    if problems:
        error = CaptureError("本题未通过独立验收：" + "；".join(problems))
        if capture is not None and hasattr(capture, "review_failure"):
            capture.review_failure(error)
        raise error
    if capture is not None and hasattr(capture, "record_verified"):
        capture.record_verified(result)
    write_json(file, result)
    task.update(status="accepted", **updates, acceptance_sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    for key in ("entry_scan_resume", "products_resume", "body_resume", "capture_objective", "conservative_scroll", "last_pause", "capture_media_masks"):
        engine.state.pop(key, None)
    _phase(engine, task, "publishing")


def _publish(engine, task, *, recheck, started_at=None):
    """On restart, finish publication using only the accepted result and local evidence."""
    file = Path(task["result"] if task["outcome"] == "entry_not_found" else task["answer"])
    if hashlib.sha256(file.read_bytes()).hexdigest() != task["acceptance_sha256"]:
        raise CaptureError("已验收的本题证据发生变化，不能发布")
    result = read_json(file)
    if recheck:
        problems = verify_task(engine.run_dir, {**task, "status": "complete"}, state=engine.state)
        if problems:
            raise CaptureError("本题复验失败：" + "；".join(problems))
    pending = {k: v for k, v in task["checkpoint"].items() if k != "_owner"}
    try:
        engine.commit_layouts()
        engine.commit_flows(result)
    except BaseException:
        engine.state.update(pending)
        raise
    task.update(status="complete")
    _phase(engine, task, "done")
    timing = {}
    if started_at is not None and result["outcome"] == "captured":
        timing["uninterrupted_seconds"] = round(time.monotonic() - started_at, 3)
    engine.log("question_complete", outcome=result["outcome"], result=str(file), **timing)


def _save_failure(engine, task, directory, error):
    details = {"status": "needs_repair" if isinstance(error, NeedsRepair) else "incomplete", "entry": task["entry"],
               "index": task["index"], "question": task["text"], "phase": task["phase"], "error": str(error), "type": type(error).__name__}
    try:
        save_observation(directory / "failure", engine.observe())
    except Exception as diagnostic_error:
        details["observation_error"] = str(diagnostic_error)
        try:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "failure.png").write_bytes(engine.device.screenshot())
        except Exception as screenshot_error:
            details["screenshot_error"] = str(screenshot_error)
    write_json(directory / "failure.json", details)


def recover_current(device, store, run_dir, state, action, reason, *, restore_answer=False):
    """Recorded recovery of the existing question; never reset to an input phase."""
    task = active_task(state, require_paused=action == "skip-current")
    if action not in {"retry-current", "reenter-answer", "restart-app", "recapture-body", "skip-current"}:
        raise ValueError("未知恢复动作")
    if task["phase"] == "submitting" or (state.get("inflight") or {}).get("risk") == "send":
        raise ValueError("发送结果不确定时不能恢复或跳过当前题，必须先只读 resume 确认发送状态")
    if state.get("inflight") or state.get("exploration", {}).get("dispatched"):
        raise ValueError("上次动作不确定，只能先 resume")
    bind_tasks(state, device.serial)
    require_unclaimed(state)
    task = active_task(state, require_paused=action == "skip-current")
    if pending := state.get("pending_request"):
        request = restrict_request(read_json(Path(pending)), state)
        if request.get("uncertain_send") or request.get("uncertain_action"):
            raise ValueError("当前断点存在未确认操作，必须先 resume 验证")
        if ("allowed_resolutions" in request and "recover." + action not in request["allowed_resolutions"]
                or action != "skip-current" and not request["step"].startswith(
                    ("capture.", "citation.", "layout.", "network.", "products.images_wait"))):
            raise ValueError("当前暂停目标不允许此恢复动作")
    if restore_answer:
        if action != "retry-current" or state.get("exploration") or (pending and request["step"] != "capture.review"):
            raise ValueError("仅允许在采集前通过 retry-current 找回原对话")
        require_restorable_answer(run_dir, state, task)
    if action == "skip-current":
        if not reason.strip() or task is None:
            raise ValueError("跳过当前题需要原因和未完成题目")
        if state.get("mode") == "current":
            raise ValueError("单题当前回答模式不支持 skip-current")
        if pending:
            request.update(status="skipped_by_recovery", finished_at=time.time())
            write_json(Path(pending), request)
        engine = StepEngine(device, store, run_dir, state)
        if state.get("body_resume") and not state.get("products_resume"):
            prior = state["body_resume"]
            if isinstance(prior, dict) and prior.get("attempt") and Path(prior["attempt"]).is_dir():
                write_json(Path(prior["attempt"]) / "superseded-checkpoint.json", prior)
        debug = Path(run_dir).resolve() / "调试产物" / task["entry"] / f"{task['index']:03d}"
        debug.mkdir(parents=True, exist_ok=True)
        failure_file = debug / "failure.json"
        write_json(failure_file, {
            "status": "failed",
            "skipped": True,
            "entry": task["entry"],
            "index": task["index"],
            "question": task["text"],
            "phase": task.get("phase"),
            "error": f"已隔离跳过：{reason}",
            "type": "SkippedByRecovery",
        })
        record = {"action": action, "reason": reason, "entry": task["entry"], "index": task["index"], "at": time.time(), "status": "dispatched"}
        state.setdefault("recovery_actions", []).append(record)
        intervention(state)
        task.update(status="failed", skipped=True, failure=str(failure_file), error=f"已隔离跳过：{reason}")
        next_idx = next((i for i, item in enumerate(state["tasks"])
                         if item.get("status") not in {"complete", "failed"} and not item.get("skipped")), len(state["tasks"]))
        state["cursor"] = next_idx
        state["status"] = "running" if next_idx < len(state["tasks"]) else "incomplete"
        engine.log("task_skipped_isolated", reason=reason, next_cursor=next_idx)
        park(state, task, discard_learning=True)
        engine.save()
        return
    if not reason.strip() or task is None or task.get("phase") not in {"submitted", "capture"}:
        raise ValueError("恢复需要原因和已确认发送的未完成题目；发送不确定时只允许 resume 只读确认")
    if state.get("products_resume") and action != "retry-current":
        raise ValueError("药品终止阶段只允许原位置继续，不能关闭、重启或重新扫描正文")
    if state.get("mode") == "current" and action == "restart-app":
        raise ValueError("当前回答模式不允许重启应用")
    platform = PLATFORMS[task["entry"]]
    if action == "reenter-answer" and not platform.REENTER_SUPPORTED:
        raise ValueError("重新进入仅支持保留原题的平台搜索结果")
    package = PACKAGES[task["entry"]]
    engine = StepEngine(device, store, run_dir, state)
    observation = engine.observe()
    if observation.package != package:
        if action == "retry-current" and state.get("mode") != "current" and not state.get("products_resume"):
            device.launch(package, restart=False)
            observation = engine.observe()
        if action != "restart-app" and observation.package != package:
            raise DeviceError("恢复前前台应用不匹配")
    if restore_answer and platform.has_chat_draft(observation):
        raise ValueError("当前对话有未发送的草稿，未切换会话")
    if (not restore_answer and action == "retry-current" and (not pending or request["step"] == "capture.review")
            and can_open_history(state, task, observation)):
        require_restorable_answer(run_dir, state, task)
        restore_answer = True
    if action == "recapture-body":
        body = state.get("body_resume") or {}
        is_direct = task["entry"] == "douyin-direct"
        if (task["phase"] != "capture" or state.get("inflight")
                or state.get("exploration", {}).get("dispatched") or not platform.answer_ready(observation)
                or (body.get("entry"), body.get("index"), body.get("question")) != (task["entry"], task["index"], task["text"])
                or (is_direct and not platform.submission_evidence(task, run_dir))):
            raise ValueError("重新采集正文需要当前已确认回答页、匹配的正文断点" + ("及原始单次发送证据" if is_direct else ""))
        debug = Path(run_dir).resolve() / "调试产物" / task["entry"] / f"{task['index']:03d}"
        attempt = Path(body.get("attempt", "")).resolve()
        if attempt.parent != debug or not attempt.name.startswith("capture-") or not attempt.is_dir():
            raise ValueError("原始正文断点目录不属于本题")
    state.update(entry=task["entry"], index=task["index"])
    if pending:
        request.update(status="superseded_by_recovery", finished_at=time.time())
        write_json(Path(pending), request)
        state.pop("pending_request", None)
    record = {"action": action, "reason": reason, "entry": task["entry"], "index": task["index"], "at": time.time(), "status": "started"}
    if restore_answer:
        record["restore_for"] = task["attempt_id"]
    state.setdefault("recovery_actions", []).append(record)
    engine.log("recovery_started", action=action, reason=reason, submission_replayed=False)
    intervention(state)
    if action != "retry-current" and state.get("body_resume"):
        prior = state.pop("body_resume")
        write_json(Path(prior["attempt"]) / "superseded-checkpoint.json", prior)
        engine.log("body_checkpoint_archived", action=action, reason="重新进入后重新确认原题，保留旧帧但不跨会话拼接")
    if action == "recapture-body":
        state["conservative_scroll"] = {"entry": task["entry"], "index": task["index"]}
    if action != "retry-current":
        # A superseded attempt must not publish even a previously plausible rule.
        record["superseded_attempt"] = task["attempt_id"]
        task["attempt_id"] = uuid.uuid4().hex
        for key in ("layout_candidates", "profile_candidates", "flow_candidates", "lesson_candidates",
                    "rule_uses", "last_pause", "progress", "entry_scan_resume",
                    "playbook_candidates", "playbook_uses", "capture_media_masks",
                    "media_mask_candidates", "media_mask_uses"):
            state.pop(key, None)
        state.pop("capture_preparation", None)
        state.pop("capture_objective", None)
        trace = state.pop("exploration", None)
        if trace:
            record["superseded_exploration"] = trace
    engine.save()
    if action == "reenter-answer":
        _phase(engine, task, "submitted")
        platform.reenter_answer(engine, task, observation)
    elif action == "restart-app":
        device.launch(package, restart=True)
    record["status"] = "dispatched"
    task["status"], state["status"] = "pending", "running"
    engine.log("recovery_dispatched", action=action, submission_replayed=False)
    engine.save()


def prepare_retry_failed(run_dir, state):
    """Requeue failed tasks without granting another submission."""
    tasks = state.get("tasks", [])
    uncertain = [t for t in tasks if t.get("status") != "complete" and t.get("phase") == "submitting"]
    if uncertain or state.get("inflight") or state.get("exploration", {}).get("dispatched") or any(
            t.get("submission", {}).get("status") == "uncertain"
            or t.get("checkpoint", {}).get("inflight") for t in tasks):
        raise ValueError("存在发送状态不确定的题目，请先 resume 只读确认，不能通过 retry-failed 重跑")
    if state.get("pending_request") or any(t.get("status") == "needs_repair" for t in tasks):
        raise ValueError("请先处理当前暂停的题目，不能通过 retry-failed 切换断点")
    bind_tasks(state, state.get("serial"))
    if state.get("entry"):
        owner = next(t for t in tasks if (t["entry"], t["index"]) == (state["entry"], state["index"]))
        park(state, owner)
    retried = []
    for task in tasks:
        if task.get("status") == "failed":
            task["status"] = "pending"
            if task["phase"] in {"submitted", "capture"}:
                task["retry_identity_required"] = True
            task["retry_count"] = int(task.get("retry_count", 0)) + 1
            for stale in ("failure", "failure_request", "error", "skipped", "circuit_breaker_tripped",
                          "quota_exhausted", "entry_circuit_breaker", "repair_requests"):
                task.pop(stale, None)
            retried.append(f"{task['entry']}/{task['index']:03d}")
    if retried:
        state["cursor"] = 0
        state["status"] = "running"
        state.pop("finished_at", None)
        save_run(Path(run_dir).resolve(), state)
    return retried


def _request_failure_class(error, state) -> str | None:
    if not isinstance(error, NeedsRepair) or not Path(error.request).is_file():
        return None
    try:
        req = read_json(Path(error.request))
        obs_path = Path(str(req.get("observation") or ""))
        obs = read_json(obs_path) if obs_path.is_file() else {}
        from .triage import classify_failure
        result = classify_failure(req, obs)
        return str(result.get("failure_class") or "") or None
    except Exception:
        return None


def _unskippable_safety_blocker(error, task, state):
    """Hard safety blockers that must NEVER be silently skipped even when circuit breaker trips."""
    if task.get("phase") == "submitting":
        return True
    inflight = state.get("inflight")
    if inflight or state.get("exploration", {}).get("dispatched"):
        return True
    message = str(error)
    if any(token in message for token in ("手机仍被锁定", "已断开", "未连接", "ADB命令失败", "分屏或浮窗", "未授权")):
        return True
    if isinstance(error, NeedsRepair):
        req_path = Path(error.request)
        if not req_path.is_file():
            return True
        req = read_json(req_path)
        if req.get("uncertain_send") or req.get("uncertain_action"):
            return True
        try:
            from .handoff import build_handoff
            ctx = build_handoff(req["run_directory"], limit=12)
            if ctx["prompt"].get("triage", {}).get("failure_class") in {"user_action_required", "foreground_changed"}:
                return True
        except Exception:
            pass
    return False


def _fatal_batch_blocker(error, task, state):
    if _unskippable_safety_blocker(error, task, state):
        return True
    if isinstance(error, NeedsRepair):
        req = read_json(Path(error.request))
        step = str(req.get("step") or "")
        # Learnable navigation/perception/layout steps must pause once so the Agent
        # can teach and promote a reusable rule instead of silently failing 200+ items.
        skippable_steps = {"capture.review", "capture.question_top", "products.images_wait"}
        if step not in skippable_steps and not step.endswith(".results_ready"):
            return True
    return False


class TaskRunner:
    """Advance a single original question under the caller's phone and batch locks."""

    def __init__(self, device, store, run_dir, state, *, wait=0, teach=()):
        self.state = state
        self.run_dir = Path(run_dir).resolve()
        bind_tasks(state, device.serial)
        self._rows = {key_for(state, t): (i, t) for i, t in enumerate(state["tasks"])}
        if len(self._rows) != len(state["tasks"]):
            raise ValueError("任务身份重复")
        self.engine = StepEngine(device, store, self.run_dir, state, wait=wait, teach=teach)

    def inspect(self, key: TaskKey) -> TaskView:
        if key not in self._rows:
            raise ValueError("任务不属于原批次")
        _, task = self._rows[key]
        pending = task["checkpoint"].get("pending_request")
        request = pending_view(read_json(Path(pending)), pending, self.state) if pending else {}
        return TaskView(key, self.state.get("revision", 0), task["status"], task.get("phase", "start"),
                        task["submission"]["status"], pending, task.get("answer") or task.get("result"),
                        task.get("error"), request.get("goal"), tuple(request.get("missing_evidence", [])),
                        tuple(request.get("allowed_resolutions", [])))

    def advance(self, key: TaskKey, *, intent="resume", reason="", revision=None) -> TaskView:
        view = self.inspect(key)
        if revision is not None and revision != view.revision:
            raise ValueError("断点修订已变化")
        cursor, task = self._rows[key]
        state, run_dir = self.state, self.run_dir
        if view.status == "complete" or task.get("skipped"):
            return view
        if (any(state.get(k) for k in ("pending_request", "inflight", "exploration"))
                or state.get("phase") in {"submitting", "publishing"} or intent != "resume"):
            if task is not active_task(state):
                raise ValueError("上一题暂停中，不能切换题目")
        # Keep this timestamp local. Resuming an interrupted task must never
        # make a partial run look like a fast end-to-end capture.
        fresh = (intent == "resume" and task["status"] == "pending" and task.get("phase", "start") == "start"
                 and not task.get("retry_count") and not task.get("retry_identity_required"))
        started_at = time.monotonic() if fresh else None
        prior = self.engine
        device = prior.device
        if intent != "resume":
            recover_current(device, prior.store, run_dir, state, intent, reason)
            if task.get("skipped"):
                return self.inspect(key)
        engine = self.engine = StepEngine(device, prior.store, run_dir, state, wait=prior.wait, teach=prior.teach)
        activate(state, task)
        state.update(cursor=cursor, status="running")
        if task.get("phase") == "publishing":
            _publish(engine, task, recheck=True)
            return self.inspect(key)
        interrupted = task["status"] in {"failed", "running"} or bool(task.get("retry_identity_required"))
        task["status"] = "running"
        _phase(engine, task, task.get("phase", "start"))
        package = PACKAGES[task["entry"]]
        platform = PLATFORMS[task["entry"]]
        debug = run_dir / "调试产物" / task["entry"] / f"{task['index']:03d}"
        delivery = run_dir / "交付图片" / task["entry"] / f"{task['index']:03d}"
        try:
            if task["phase"] == "capture":
                restore_submitted_answer(engine, task, interrupted=interrupted)
            if task.get("retry_identity_required"):
                # Original frames and the terminal list have their own continuity checks.
                if not (state.get("body_resume") or state.get("products_resume") or state.get("entry_scan_resume")):
                    current = engine.observe()
                    if not _original_answer(current, task):
                        raise DeviceError("补采前无法确认原题和原回答，请返回该回答；不会重新发送。")
                task.pop("retry_identity_required")
                engine.save()
            if state.get("mode") == "current" and not (task["phase"] == "capture" and any(
                    engine.goal_pending(step) for step in ("capture.question_top", "capture.review"))):
                current = engine.observe()
                entry_result = None
                if platform.can_enter_current(current, task) or (
                        platform.ENTRY_STEP and engine.state.get("exploration", {}).get("step") == platform.ENTRY_STEP):
                    entry_result = _enter_answer(engine, task, debug)
                    if entry_result is None:
                        current = engine.observe()
                if entry_result is not None:
                    _finish_entry_outcome(engine, task, debug, entry_result)
                elif current.package == package and not platform.answer_ready(current) and engine.teach & {"page.perception", "page.perception." + task["entry"]}:
                    current = engine.perception(current, "当前回答页Activity变化：绑定answer_page品牌锚点，仍需核对小荷品牌与完整原题；不可将视频首页当作回答")
                if entry_result is None and (current.package != package or not platform.answer_ready(current)):
                    raise DeviceError("当前回答模式需位于对应回答页；搜索平台必须已打开小荷小程序。未执行UI操作。")
                if entry_result is None:
                    _phase(engine, task, "capture")
            if task["phase"] == "submitting":
                observation = engine.observe()
                if callable(confirm := getattr(platform, "confirm_submission", None)):
                    observation = confirm(engine, task, observation)
                if not _original_answer(observation, task):
                    _uncertain(engine, task, observation, "断点停在发送中，当前现场不能证明完整原题已发送")
                _resolve_readonly_request(engine)
                engine.confirm_question(task, observation, resumed=True)
                engine.save()
                engine.log("submission_confirmed_without_replay")
            if task["phase"] == "start":
                if not (callable(reuse := getattr(platform, "reuse_foreground", None)) and reuse(engine)):
                    device.launch(package, restart=False)
                _phase(engine, task, "open")
            if task["phase"] == "open":
                _open(engine, task)
                _phase(engine, task, "input")
            if task["phase"] == "input":
                _input_and_send(engine, task)
            if task["phase"] == "submitted":
                entry_result = _enter_answer(engine, task, debug)
                if entry_result is None:
                    _phase(engine, task, "capture")
                else:
                    _finish_entry_outcome(engine, task, debug, entry_result)
            if task["phase"] == "capture":
                capture = AnswerCapture(device, engine, answer_page_check=platform.answer_ready,
                                        answer_page_error=platform.ANSWER_PAGE_ERROR)
                result = capture.run(task["text"], package, delivery, debug)
                result["outcome"] = "captured"
                _accept_result(engine, task, debug, result, capture=capture)
        except NeedsRepair as error:
            self._pause_or_defer(task, debug, error)
        except Exception as error:
            if task["phase"] == "submitting":
                try:
                    _uncertain(engine, task, engine.observe(), "发送过程异常，仅允许只读确认，不重放")
                except NeedsRepair as paused:
                    self._pause_or_defer(task, debug, paused)
                    return self.inspect(key)
                except Exception:
                    state["status"] = "incomplete"
                    engine.save()
                    raise
            _save_failure(engine, task, debug, error)
            task.update(status="failed", failure=str(debug / "failure.json"), error=str(error))
            if self._can_defer(error, task):
                engine.log("question_failed_continued", error=str(error), phase=task["phase"], failure=task["failure"])
                park(state, task)
            else:
                state["status"] = "incomplete"
                engine.log("question_incomplete", error=str(error), failure=task["failure"])
            engine.save()
        if task["phase"] == "publishing":
            _publish(engine, task, recheck=False, started_at=started_at)
        return self.inspect(key)

    def _can_defer(self, error, task):
        return (self.state.get("continue_on_error") and self.state.get("mode") != "current"
                and not _fatal_batch_blocker(error, task, self.state))

    def _pause_or_defer(self, task, debug, error):
        state, engine = self.state, self.engine
        limit = state.get("max_repairs_per_task")
        tripped = (isinstance(limit, int) and limit >= 1 and state.get("mode") != "current"
                   and task.get("repair_requests", 0) >= limit
                   and not _unskippable_safety_blocker(error, task, state))
        _save_failure(engine, task, debug, error)
        if not tripped and not self._can_defer(error, task):
            task["status"] = state["status"] = "needs_repair"
            engine.save()
            return
        failure_class = _request_failure_class(error, state)
        quota_tripped = failure_class == "quota_exhausted" and state.get("mode") != "current"
        task.update(status="failed", failure=str(debug / "failure.json"), failure_request=str(error.request),
                    error=(f"账号额度耗尽（quota_exhausted），保留现场并熔断本入口剩余题目：{error}" if quota_tripped
                           else f"单题自愈熔断跳过（累计暂停 {task.get('repair_requests')} 次）：{error}" if tripped else str(error)))
        if tripped:
            task.update(skipped=True, circuit_breaker_tripped=True)
        if quota_tripped:
            task.update(skipped=True, quota_exhausted=True, entry_circuit_breaker=True)
        if Path(error.request).is_file():
            request = read_json(Path(error.request))
            request.update(
                status=("deferred_quota_exhausted" if quota_tripped
                        else "skipped_by_circuit_breaker" if tripped else "deferred"),
                finished_at=time.time(),
            )
            write_json(Path(error.request), request)
        engine.log("task_circuit_breaker_skipped" if tripped else "question_failed_continued",
                   error=str(error), phase=task["phase"], repair_requests=task.get("repair_requests", 0),
                   failure=task["failure"], failure_request=task["failure_request"],
                   failure_class=failure_class)
        park(state, task, discard_learning=tripped or quota_tripped)
        if quota_tripped:
            skipped_rest = []
            for other in state.get("tasks", []):
                if other is task or other.get("entry") != task["entry"] or other.get("status") != "pending":
                    continue
                other.update(
                    status="failed",
                    skipped=True,
                    quota_exhausted=True,
                    entry_circuit_breaker=True,
                    error="同入口前置题目已触发账号额度耗尽（quota_exhausted），自动跳过本入口剩余题目；恢复账号额度后可用 retry-failed 补跑",
                )
                skipped_rest.append(other["index"])
            if skipped_rest:
                engine.log("entry_quota_exhausted_skipped", skipped_entry=task["entry"], skipped_indices=skipped_rest,
                           skipped_count=len(skipped_rest))
        state["status"] = "running"
        engine.save()


def run_questions(device, store, run_dir, state, wait=0, teach=(), *, continue_on_error=None, max_repairs_per_task=None):
    run_dir = Path(run_dir).resolve()
    tasks = state.get("tasks", [])
    if continue_on_error is None:
        continue_on_error = bool(state.get("continue_on_error", False))
    else:
        continue_on_error = bool(continue_on_error)
        state["continue_on_error"] = continue_on_error
    if max_repairs_per_task is None:
        max_repairs_per_task = state.get("max_repairs_per_task")
    else:
        if int(max_repairs_per_task) < 1:
            raise ValueError("max_repairs_per_task 必须大于等于 1")
        max_repairs_per_task = int(max_repairs_per_task)
        state["max_repairs_per_task"] = max_repairs_per_task
    if not tasks or any(task.get("entry") not in PACKAGES or isinstance(task.get("index"), bool) or not isinstance(task.get("index"), int) or task["index"] < 1
                        or not isinstance(task.get("text"), str) or not task["text"].strip() or task.get("phase", "start") not in PHASES for task in tasks):
        raise ValueError("任务必须包含支持的入口、明确题号、完整题目和有效断点。")
    if state.get("mode") == "current" and len(tasks) != 1:
        raise ValueError("当前回答采集必须明确指定一道题和一个入口。")
    if len({(task["entry"], task["index"]) for task in tasks}) != len(tasks):
        raise ValueError("入口和题号不能重复，否则会覆盖既有产物。")
    if isinstance(state.get("cursor", 0), bool) or not isinstance(state.get("cursor", 0), int) or not 0 <= state.get("cursor", 0) <= len(tasks):
        raise ValueError("任务游标不合法。")
    if state.get("serial") and state["serial"] != device.serial:
        raise ValueError("不能在另一台手机恢复当前问题。")
    runner = TaskRunner(device, store, run_dir, state, wait=wait, teach=teach)
    # A deferred failure has been parked. A hard blocker still owns the phone,
    # even if it failed before it could create a repair request.
    stopped = next((t for t in tasks if (t["entry"], t["index"]) == (state.get("entry"), state.get("index"))
                    and t["status"] == "failed" and not t.get("skipped")), None)

    def finished(task):
        return (task["status"] == "complete" or task.get("skipped")
                or continue_on_error and task["status"] == "failed" and task is not stopped)

    if stopped or state.get("pending_request") or state.get("inflight") or state.get("exploration"):
        active_task(state)
        start = state["cursor"]
    else:
        start = next((i for i, t in enumerate(tasks) if not finished(t)), len(tasks))
    consecutive_failures = 0
    for cursor in range(start, len(tasks)):
        task = tasks[cursor]
        if finished(task):
            continue
        result = runner.advance(key_for(state, task))
        if result.status == "needs_repair":
            raise NeedsRepair(result.request)
        if result.status == "failed":
            if state["status"] == "incomplete":
                return state
            if not task.get("entry_circuit_breaker"):
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    state["status"] = "incomplete"
                    runner.engine.log("batch_stopped_consecutive_failures", consecutive_failures=consecutive_failures)
                    runner.engine.save()
                    return state
        else:
            consecutive_failures = 0
        state["cursor"] = cursor + 1
        runner.engine.save()
    engine = runner.engine
    state["cursor"] = len(tasks)
    state["status"] = "complete" if all(task.get("status") == "complete" for task in tasks) else "incomplete"
    state["finished_at"] = time.time()
    engine.save()
    if any(task.get("status") == "complete" for task in tasks):
        try:
            from .extract import extract_run
            summary = extract_run(run_dir)
            engine.log(
                "structured_extracted",
                tasks=summary["tasks"],
                with_product_card=summary["with_product_card"],
                total_product_cards=summary["total_product_cards"],
                jsonl=summary["jsonl"],
                csv=summary["csv"],
            )
        except Exception as exc:
            engine.log("structured_extract_skipped", error=str(exc))
    return state
