"""Question submission and resumable entry navigation, separate from capture."""
from __future__ import annotations

from pathlib import Path
import time

from .capture import AnswerCapture
from .device import DeviceError
from .images import CaptureError
from .goals import CONTRACT
from .platforms import PACKAGES, PLATFORMS
from .platforms.common import edit as _edit, exact_question_visible, nodes as _nodes
from .recovery import NeedsRepair, StepEngine, save_observation
from .storage import read_json, write_json


PHASES = {"start", "open", "input", "submitting", "submitted", "capture", "done"}

_TASK_EPHEMERAL_KEYS = (
    "pending_request",
    "inflight",
    "body_resume",
    "products_resume",
    "capture_preparation",
    "capture_objective",
    "exploration",
    "flow_candidates",
    "layout_candidates",
    "profile_candidates",
    "entry_scan_resume",
    "last_pause",
    "conservative_scroll",
)


def _clear_task_state(state):
    inflight = state.get("inflight")
    if isinstance(inflight, dict) and inflight.get("before_snapshot"):
        try:
            Path(inflight["before_snapshot"]).unlink(missing_ok=True)
        except OSError:
            pass
    for key in _TASK_EPHEMERAL_KEYS:
        state.pop(key, None)


def _purge_mismatched_task_state(engine, task):
    """Drop stale checkpoints/candidates belonging to another task before running this task."""
    state = engine.state
    cur_entry, cur_index, cur_text = task["entry"], task["index"], task["text"]
    cur_package = PACKAGES[cur_entry]
    purged = []
    if task.get("phase", "start") == "start":
        inflight = state.get("inflight")
        if isinstance(inflight, dict) and inflight.get("risk") == "send":
            raise RuntimeError("存在未确认的发送断点，不能切换到其他题目")
        for key in _TASK_EPHEMERAL_KEYS:
            if key in state:
                purged.append(key)
        if purged:
            _clear_task_state(state)
            engine.save()
            engine.log("stale_task_state_purged", keys=purged, reason="new_task_start")
        return
    for key in ("body_resume", "products_resume"):
        ckpt = state.get(key)
        if isinstance(ckpt, dict):
            if (ckpt.get("entry"), ckpt.get("index"), ckpt.get("question")) != (cur_entry, cur_index, cur_text):
                state.pop(key, None)
                purged.append(key)
    prep = state.get("capture_preparation")
    if isinstance(prep, dict) and prep.get("identity") != [cur_text, cur_package, cur_entry, cur_index]:
        state.pop("capture_preparation", None)
        purged.append("capture_preparation")
    pending = state.get("pending_request")
    if pending:
        try:
            req = read_json(Path(pending))
            if (req.get("entry"), req.get("question_index")) != (cur_entry, cur_index):
                state.pop("pending_request", None)
                purged.append("pending_request")
        except (OSError, ValueError):
            state.pop("pending_request", None)
            purged.append("pending_request")
    if (state.get("entry"), state.get("index")) not in {(None, None), (cur_entry, cur_index)}:
        for key in ("capture_objective", "flow_candidates", "layout_candidates", "exploration"):
            if key in state:
                state.pop(key, None)
                purged.append(key)
    if purged:
        engine.save()
        engine.log("stale_task_state_purged", keys=purged, reason="identity_mismatch")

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
    engine.state.pop("inflight", None)
    engine.state["status"] = "running"
    engine.save()


def _sent(observation, task):
    return PLATFORMS[task["entry"]].sent(observation, task)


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
    observation = engine.perform(entry + ".focus_input", "聚焦唯一的问题输入框", package,
                                 lambda current: _edit(current, entry, focused=True) is not None,
                                 defaults=platform.focus_defaults(), hints=platform.INPUT_HINTS)
    editor = _edit(observation, entry, focused=True)
    if editor is None:
        raise DeviceError("未确认唯一聚焦输入框，已停止输入。")
    if str(editor.get("text", "")) != question:
        prefer_a11y = bool(getattr(platform, "PREFER_ACCESSIBILITY_INPUT", False))
        if prefer_a11y:
            engine.device.input_text(question, expected_package=package, clear=True, prefer_accessibility=True)
        else:
            engine.device.input_text(question, expected_package=package, clear=True)
        observation = engine.observe()
        editor = _readback_editor(observation, entry, platform)
        if editor is None or str(editor.get("text", "")) != question:
            raise DeviceError("输入后无法完整回读原题，未执行发送。")
    engine.log("question_input_verified", characters=len(question), entry_id=entry)
    def before_send():
        current = engine.observe()
        field = _readback_editor(current, entry, platform)
        if current.package != package or field is None or str(field.get("text", "")) != question:
            raise DeviceError("发送前原题或唯一聚焦输入框已变化，未执行发送。")
        _phase(engine, task, "submitting")

    confirm_started_at = [0.0]
    confirm_tried = [False]

    def post_send_check(current):
        if _sent(current, task):
            return True
        if (not confirm_tried[0]
                and task.get("phase") == "submitting"
                and callable(confirm := getattr(platform, "confirm_submission", None))
                and getattr(platform, "auto_scrolled_after_send", lambda o, t: False)(current, task)):
            if confirm_started_at[0] == 0.0:
                confirm_started_at[0] = time.monotonic()
            if time.monotonic() - confirm_started_at[0] >= 1.2:
                confirm_tried[0] = True
                confirmed = confirm(engine, task, current)
                return _sent(confirmed, task)
        return False

    engine.perform(entry + ".send", "提交已经完整回读的问题，并确认该完整问题已出现", package,
                   post_send_check, defaults=platform.send_defaults(), hints=platform.SEND_HINTS,
                   risk="send", force=True, before_action=before_send)
    _phase(engine, task, "submitted")


def _enter_answer(engine, task, debug=None):
    return PLATFORMS[task["entry"]].enter_answer(engine, task, debug)


def _finish_entry_outcome(engine, task, debug, result):
    result.update(entry=task["entry"], index=task["index"], question=task["text"],
                  status="complete", goal_contract_version=CONTRACT["version"])
    file = debug / "entry-not-found.json"
    write_json(file, result)
    engine.commit_flows(result)
    task.update(status="complete", outcome=result["outcome"], result=str(file))
    engine.state.pop("entry_scan_resume", None)
    _phase(engine, task, "done")
    engine.log("question_complete", outcome=result["outcome"], result=str(file))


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


def recover_current(device, store, run_dir, state, action, reason):
    """Recorded recovery of the existing question; never reset to an input phase."""
    task = next((item for item in state["tasks"] if item.get("status") != "complete" and not item.get("skipped")), None)
    if action not in {"retry-current", "reenter-answer", "restart-app", "recapture-body", "skip-current"}:
        raise ValueError("未知恢复动作")
    if action == "skip-current":
        if not reason.strip() or task is None:
            raise ValueError("跳过当前题需要原因和未完成题目")
        if state.get("mode") == "current":
            raise ValueError("单题当前回答模式不支持 skip-current")
        if state.get("serial") and state.get("serial") != device.serial:
            raise ValueError("恢复设备与批次不一致")
        inflight = state.get("inflight")
        if task.get("phase") == "submitting" or (isinstance(inflight, dict) and inflight.get("risk") == "send"):
            raise ValueError("发送结果不确定时不能跳过当前题，必须先只读 resume 确认发送状态")
        pending = state.get("pending_request")
        if pending and Path(pending).is_file():
            req = read_json(Path(pending))
            if req.get("uncertain_send"):
                raise ValueError("发送结果不确定时不能跳过当前题，必须先只读 resume 确认发送状态")
            req.update(status="skipped_by_recovery", finished_at=time.time())
            write_json(Path(pending), req)
        engine = StepEngine(device, store, run_dir, state)
        if state.get("body_resume"):
            prior = state.pop("body_resume")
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
        _clear_task_state(state)
        record = {"action": action, "reason": reason, "entry": task["entry"], "index": task["index"], "at": time.time(), "status": "dispatched"}
        state.setdefault("recovery_actions", []).append(record)
        task.update(status="failed", skipped=True, failure=str(failure_file), error=f"已隔离跳过：{reason}")
        next_idx = next((i for i, item in enumerate(state["tasks"]) if item.get("status") != "complete" and not item.get("skipped")), len(state["tasks"]))
        state["cursor"] = next_idx
        state["status"] = "running" if next_idx < len(state["tasks"]) else "incomplete"
        engine.log("task_skipped_isolated", reason=reason, next_cursor=next_idx)
        engine.save()
        return
    if not reason.strip() or task is None or task.get("phase") not in {"submitted", "capture"}:
        raise ValueError("恢复需要原因和已确认发送的未完成题目；发送不确定时只允许 resume 只读确认")
    if state.get("serial") != device.serial:
        raise ValueError("恢复设备与批次不一致")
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
        if action in {"retry-current", "restart-app"}:
            device.launch(package, restart=False)
            observation = engine.observe()
        if action != "restart-app" and observation.package != package:
            raise DeviceError("恢复前前台应用不匹配")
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
    pending = state.get("pending_request")
    if pending:
        value = read_json(Path(pending))
        if (value.get("uncertain_send") or value.get("uncertain_action") or state.get("exploration", {}).get("dispatched")
                or not value["step"].startswith(("capture.", "citation.", "layout.", "network.", "products.images_wait"))):
            raise ValueError("当前断点存在未确认操作，必须先 resume 验证，不能丢弃")
        value.update(status="superseded_by_recovery", finished_at=time.time())
        write_json(Path(pending), value)
        state.pop("pending_request", None)
    record = {"action": action, "reason": reason, "entry": task["entry"], "index": task["index"], "at": time.time(), "status": "started"}
    state.setdefault("recovery_actions", []).append(record)
    engine.log("recovery_started", action=action, reason=reason, submission_replayed=False)
    if action != "retry-current" and state.get("body_resume"):
        prior = state.pop("body_resume")
        write_json(Path(prior["attempt"]) / "superseded-checkpoint.json", prior)
        engine.log("body_checkpoint_archived", action=action, reason="重新进入后重新确认原题，保留旧帧但不跨会话拼接")
    if action == "recapture-body":
        state["conservative_scroll"] = {"entry": task["entry"], "index": task["index"]}
    if action != "retry-current":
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
    """Reset non-uncertain failed tasks back to pending/start so a batch can retry only failures."""
    tasks = state.get("tasks", [])
    uncertain = [t for t in tasks if t.get("status") != "complete" and t.get("phase") == "submitting"]
    if uncertain or state.get("inflight"):
        raise ValueError("存在发送状态不确定的题目，请先 resume 只读确认，不能通过 retry-failed 重跑")
    retried = []
    for task in tasks:
        if task.get("status") == "failed":
            task["status"] = "pending"
            task["phase"] = "start"
            task["retry_count"] = int(task.get("retry_count", 0)) + 1
            for stale in ("failure", "failure_request", "error", "direct_open", "skipped", "circuit_breaker_tripped", "repair_requests"):
                task.pop(stale, None)
            retried.append(f"{task['entry']}/{task['index']:03d}")
    if retried:
        _clear_task_state(state)
        state["cursor"] = 0
        state["status"] = "running"
        state.pop("finished_at", None)
        write_json(Path(run_dir).resolve() / "调试产物" / "run.json", state)
    return retried


def _unskippable_safety_blocker(error, task, state):
    """Hard safety blockers that must NEVER be silently skipped even when circuit breaker trips."""
    if task.get("phase") == "submitting":
        return True
    inflight = state.get("inflight")
    if isinstance(inflight, dict) and inflight.get("risk") == "send":
        return True
    message = str(error)
    if any(token in message for token in ("手机仍被锁定", "已断开", "未连接", "ADB命令失败", "分屏或浮窗", "未授权")):
        return True
    if isinstance(error, NeedsRepair):
        req_path = Path(error.request)
        if not req_path.is_file():
            return True
        req = read_json(req_path)
        if req.get("uncertain_send"):
            return True
        try:
            from .handoff import build_handoff
            ctx = build_handoff(req["run_directory"], limit=12)
            if ctx["prompt"].get("triage", {}).get("failure_class") == "user_action_required":
                return True
        except Exception:
            pass
    return False


def _fatal_batch_blocker(error, task, state):
    if task.get("phase") == "submitting" or state.get("inflight"):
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
        step = str(req.get("step") or "")
        # Learnable navigation/perception/layout steps must pause once so the Agent
        # can teach and promote a reusable rule instead of silently failing 200+ items.
        skippable_steps = {"capture.review", "capture.question_top", "products.images_wait"}
        if step not in skippable_steps and not step.endswith(".results_ready"):
            return True
        try:
            from .handoff import build_handoff
            ctx = build_handoff(req["run_directory"], limit=12)
            if ctx["prompt"].get("triage", {}).get("failure_class") == "user_action_required":
                return True
        except Exception:
            pass
    return False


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
    # Older incomplete checkpoints may have advanced past a failed task. Resume
    # that task's existing phase; capture still has to prove its exact question.
    if continue_on_error:
        unfinished = next((index for index, task in enumerate(tasks) if task.get("status") not in {"complete", "failed"} and not task.get("skipped")), len(tasks))
    else:
        unfinished = next((index for index, task in enumerate(tasks) if task.get("status") != "complete" and not task.get("skipped")), len(tasks))
    state["cursor"] = min(state.get("cursor", 0), unfinished)
    engine = StepEngine(device, store, run_dir, state, wait=wait, teach=teach)
    consecutive_failures = 0
    for cursor in range(state.get("cursor", 0), len(tasks)):
        task = tasks[cursor]
        if task.get("status") == "complete" or task.get("skipped") or (continue_on_error and task.get("status") == "failed"):
            continue
        state.update(cursor=cursor, status="running")
        task["status"] = "running"
        _purge_mismatched_task_state(engine, task)
        _phase(engine, task, task.get("phase", "start"))
        package = PACKAGES[task["entry"]]
        platform = PLATFORMS[task["entry"]]
        debug = run_dir / "调试产物" / task["entry"] / f"{task['index']:03d}"
        delivery = run_dir / "交付图片" / task["entry"] / f"{task['index']:03d}"
        try:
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
                if not _sent(observation, task):
                    _uncertain(engine, task, observation, "断点停在发送中，当前现场不能证明完整原题已发送")
                _resolve_readonly_request(engine)
                engine.log("submission_confirmed_without_replay")
                _phase(engine, task, "submitted")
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
                result = AnswerCapture(device, engine, answer_page_check=platform.answer_ready,
                                       answer_page_error=platform.ANSWER_PAGE_ERROR).run(task["text"], package, delivery, debug)
                if any(result.get(key) is not True for key in ("question_confirmed", "citations_checked", "completion_confirmed", "end_confirmed", "occlusion_checked")):
                    raise CaptureError("采集返回缺少正文完整性证据，不能标记完成。")
                if result.get("citations_found") and result.get("citations_expanded") is not True:
                    raise CaptureError("引用资料尚未展开，不能标记完成。")
                citation_details = result.get("citation_details")
                if citation_details is not None and citation_details.get("complete") is not True:
                    raise CaptureError("参考文献详情截图尚未完整采集。")
                citation_sheet = result.get("citation_sheet")
                if citation_sheet is not None and (citation_sheet.get("complete") is not True or citation_sheet.get("end_confirmed") is not True):
                    raise CaptureError("参考资料底栏截图尚未完整采集。")
                if task["entry"] == "douyin-direct" and result.get("citations_found"):
                    if not isinstance(citation_details, dict) or citation_details.get("complete") is not True:
                        raise CaptureError("抖音小程序入口缺少参考文献详情截图验证结果。")
                frame_count = result.get("frame_count")
                seams = result.get("seams", [])
                if type(frame_count) is not int or frame_count < 1 or len(seams) != frame_count - 1 or any(seam.get("verified") is not True for seam in seams):
                    raise CaptureError("正文接缝证据缺失或不连续。")
                products = result.get("products", {})
                if products.get("complete") is not True or (products.get("present") and any(products.get(key) is not True for key in ("first_item_confirmed", "end_confirmed", "images_ready", "seams_verified"))):
                    raise CaptureError("参考药品尚未完整采集。")
                if products.get("horizontal", {}).get("complete") is False:
                    raise CaptureError("参考药品横向规格尚未完整采集。")
                images = result.get("image_paths", [])
                if not images or any(Path(file).suffix != ".png" or not Path(file).resolve().is_relative_to(delivery) or not Path(file).is_file() for file in images):
                    raise CaptureError("正式PNG图片缺失或不在本题交付目录内。")
                result.update(entry=task["entry"], index=task["index"], question=task["text"], status="complete",
                              outcome="captured", goal_contract_version=CONTRACT["version"])
                write_json(debug / "answer.json", result)
                engine.commit_flows(result)
                task.update(status="complete", outcome="captured", answer=str(debug / "answer.json"))
                _phase(engine, task, "done")
                state.pop("last_pause", None)
                engine.log("question_complete", answer=task["answer"])
            consecutive_failures = 0
        except NeedsRepair as error:
            breaker_tripped = (
                isinstance(max_repairs_per_task, int)
                and max_repairs_per_task >= 1
                and state.get("mode") != "current"
                and int(task.get("repair_requests", 0)) >= max_repairs_per_task
                and not _unskippable_safety_blocker(error, task, state)
            )
            can_skip_continue = (
                continue_on_error
                and state.get("mode") != "current"
                and not _fatal_batch_blocker(error, task, state)
            )
            if breaker_tripped or can_skip_continue:
                _save_failure(engine, task, debug, error)
                task.update(
                    status="failed",
                    **({"skipped": True, "circuit_breaker_tripped": True} if breaker_tripped else {}),
                    failure=str(debug / "failure.json"),
                    failure_request=str(error.request),
                    error=(f"单题自愈熔断跳过（累计暂停 {task.get('repair_requests')} 次）：{error}" if breaker_tripped else str(error)),
                )
                if breaker_tripped and Path(error.request).is_file():
                    req_doc = read_json(Path(error.request))
                    req_doc.update(status="skipped_by_circuit_breaker", finished_at=time.time())
                    write_json(Path(error.request), req_doc)
                _clear_task_state(state)
                consecutive_failures += 1
                engine.log("task_circuit_breaker_skipped" if breaker_tripped else "question_failed_continued",
                           error=str(error), phase=task["phase"],
                           repair_requests=task.get("repair_requests", 0),
                           failure=task["failure"], failure_request=task["failure_request"],
                           consecutive_failures=consecutive_failures)
                if consecutive_failures >= 3:
                    state["status"] = "incomplete"
                    engine.log("batch_stopped_consecutive_failures", consecutive_failures=consecutive_failures)
                    engine.save()
                    return state
                state["cursor"] = cursor + 1
                state["status"] = "running"
                engine.save()
                continue
            task["status"] = "needs_repair"
            state["status"] = "needs_repair"
            _save_failure(engine, task, debug, error)
            engine.save()
            raise
        except Exception as error:
            _save_failure(engine, task, debug, error)
            if task["phase"] == "submitting":
                try:
                    _uncertain(engine, task, engine.observe(), "发送过程异常，仅允许只读确认，不重放")
                except NeedsRepair:
                    task["status"] = "needs_repair"
                    state["status"] = "needs_repair"
                    engine.save()
                    raise
                # Even if diagnostics are unavailable, never advance to another send.
                state["status"] = "incomplete"
                engine.save()
                raise
            task.update(status="failed", failure=str(debug / "failure.json"), error=str(error))
            _clear_task_state(state)
            if continue_on_error and state.get("mode") != "current" and not _fatal_batch_blocker(error, task, state):
                consecutive_failures += 1
                engine.log("question_failed_continued", error=str(error), phase=task["phase"],
                           failure=task["failure"], consecutive_failures=consecutive_failures)
                if consecutive_failures >= 3:
                    state["status"] = "incomplete"
                    engine.log("batch_stopped_consecutive_failures", consecutive_failures=consecutive_failures)
                    engine.save()
                    return state
                state["cursor"] = cursor + 1
                state["status"] = "running"
                engine.save()
                continue
            state["status"] = "incomplete"
            engine.log("question_incomplete", error=str(error), failure=task["failure"])
            engine.save()
            return state
        state["cursor"] = cursor + 1
        engine.save()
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
