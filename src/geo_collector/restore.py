"""Recover an already submitted thread. Never grant another submission or learn a history row."""
from __future__ import annotations

from pathlib import Path
import time

from . import progress
from .acceptance import verify_dispatch
from .device import map_bounds, validate_geometry
from .evidence import original_answer
from .goals import RESTORE_ANSWER
from .images import stable
from .platforms import PLATFORMS
from .rules import LocateError, locate, validate_recipe
from .tasks import active_task
from .triage import personal_screen


def eligible(state, task):
    return (state.get("mode") == "batch" and task["phase"] == "capture"
            and callable(getattr(PLATFORMS[task["entry"]], "restore_navigation", None))
            and task["submission"].get("status") == "confirmed" and "legacy_phase" not in task["submission"]
            and not any(state.get(k) for k in ("body_resume", "products_resume", "entry_scan_resume", "capture_preparation")))


def require_restorable_answer(run_dir, state, task):
    if not task or not eligible(state, task) or active_task(state) is not task:
        raise ValueError("找回原对话仅适用于已有发送凭据、尚未开始保存正文的豆包题目")
    verify_dispatch(Path(run_dir).resolve() / "调试产物" / task["entry"] / f'{task["index"]:03d}', task)


def require_restore_record(run_dir, state, task):
    """Both live teaching and resume must still be bound to this original receipt."""
    require_restorable_answer(run_dir, state, task)
    record = (state.get("recovery_actions") or [{}])[-1]
    if (record.get("restored") or record.get("restore_for") != task["attempt_id"]
            or (record.get("entry"), record.get("index"), record.get("action"), record.get("status")) != (
                task["entry"], task["index"], "retry-current", "dispatched")):
        raise ValueError("原对话恢复记录与本题或恢复阶段不符")


def can_open_history(state, task, scene):
    return (eligible(state, task) and not state.get("exploration") and not state.get("inflight")
            and not personal_screen(scene)
            and bool(PLATFORMS[task["entry"]].restore_navigation(scene, task, locating=False)))


def restored_answer(scene, task):
    platform = PLATFORMS[task["entry"]]
    return (not personal_screen(scene) and platform.answer_ready(scene) and not platform.has_chat_draft(scene)
            and original_answer(scene, task))


def _preflight(engine, task, action, scene):
    """Wait for an inertial scroll, never a new target. A changed window ends this probe."""
    platform = PLATFORMS[task["entry"]]
    locating = action["type"] == "swipe"
    viewport = None
    if locating:
        viewport = map_bounds(platform.message_list_node(scene)["bounds"], scene.logical_size, scene.physical_size)
    for attempt in range(3):
        if attempt:
            time.sleep(.20)
        fresh = engine.observe()
        if (fresh.package != platform.PACKAGE or fresh.activity != scene.activity or fresh.version != scene.version
                or fresh.logical_size != scene.logical_size or fresh.physical_size != scene.physical_size
                or platform.restore_navigation(fresh, task, locating=locating) != action):
            return fresh, False, None
        try:
            if locate(action["target"], scene, engine.store.assets) != locate(action["target"], fresh, engine.store.assets):
                return fresh, False, None
        except LocateError:
            return fresh, False, None
        if not locating or stable(scene.png, fresh.png, bounds=viewport):
            return fresh, True, viewport
        scene = fresh
    return scene, False, None


def _probe(engine, task, record, scene, *, locating):
    """One recognized history opener or up to three read-only, viewport-bound scrolls."""
    platform = PLATFORMS[task["entry"]]
    state = engine.state
    for _ in range(3 if locating else 1):
        if (state.get("pending_request") or state.get("inflight") or state.get("exploration") or personal_screen(scene)
                or progress.report(state, RESTORE_ANSWER)["blocked"]):
            break
        validate_geometry(scene.logical_size, scene.physical_size)
        action = platform.restore_navigation(scene, task, locating=locating)
        if not action or action["type"] != ("swipe" if locating else "tap"):
            break
        validate_recipe({"actions": [action], "transient": True})
        fresh, ready, viewport = _preflight(engine, task, action, scene)
        if not ready:
            return fresh
        scene, _ = engine.navigate_hop(RESTORE_ANSWER, platform.PACKAGE, action, fresh, None,
                                       transient=True, taught=False)
        record["automatic_steps"] = record.get("automatic_steps", 0) + 1
        engine.save()
        engine.log("restore_navigation", action=action["type"], submission_replayed=False)
        if (not locating or scene.version != fresh.version or scene.physical_size != fresh.physical_size or scene.logical_size != fresh.logical_size
                or scene.activity != fresh.activity or stable(fresh.png, scene.png, bounds=viewport)):
            break
    return scene


def restore_answer(engine, task, *, interrupted=False):
    state = engine.state
    records = state.get("recovery_actions") or []
    record = records[-1] if records else {}
    platform = PLATFORMS[task["entry"]]
    if record.get("restore_for") != task["attempt_id"] or record.get("restored"):
        if engine.goal_pending(RESTORE_ANSWER):
            raise ValueError("原对话恢复缺少与当前题目一致的恢复记录")
        if (not interrupted or not eligible(state, task) or state.get("pending_request")
                or state.get("inflight") or state.get("exploration")):
            return
        current = engine.observe()
        if not can_open_history(state, task, current):
            return
        require_restorable_answer(engine.run_dir, state, task)
        record = {"restore_for": task["attempt_id"], "entry": task["entry"], "index": task["index"],
                  "action": "retry-current", "status": "dispatched", "at": time.time(),
                  "automatic": True, "reason": "已提交题目中断后返回原应用话题页"}
        state.setdefault("recovery_actions", []).append(record)
        engine.save()
    else:
        require_restore_record(engine.run_dir, state, task)
    engine.teach.add(RESTORE_ANSWER)
    if not engine.goal_pending(RESTORE_ANSWER):
        used = progress.report(state, RESTORE_ANSWER)["actions"]
        _probe(engine, task, record, engine.observe(), locating=bool(used))
    engine.perform(RESTORE_ANSWER, "从对话列表找回已提交的原题，核对最新用户气泡；禁止发送或新建会话",
                   platform.PACKAGE, lambda o: restored_answer(o, task),
                   after_hop=lambda scene: _probe(engine, task, record, scene, locating=True))
    record["restored"] = True
    engine.save()
    engine.log("original_answer_relocated", submission_replayed=False)
