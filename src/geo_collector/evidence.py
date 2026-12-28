"""Pure evidence results for goals with a platform-specific verifier."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Proven:
    evidence: str
    used_roles: tuple[str, ...] = ()


@dataclass(frozen=True)
class Missing:
    required: str
    roles: tuple[str, ...] = ()


@dataclass(frozen=True)
class Conflict:
    reason: str


def _different_fragment(scene, bubble, question):
    """Clipped text can veto a scroll. It can never confirm the submission."""
    from .device import map_bounds
    from .platforms.common import exact, nodes

    expected = exact(question)
    if exact(bubble["text"]) not in expected:
        return True
    left, top, right, bottom = map_bounds(bubble["bounds"], scene.physical_size, scene.logical_size)
    for node in nodes(scene):
        text = exact(node.get("text") or "")
        if not text or node.get("class_name", "").endswith("EditText"):
            continue
        x1, y1, x2, y2 = node["bounds"]
        if (left <= (x1 + x2) / 2 <= right and top <= (y1 + y2) / 2 <= bottom
                and text not in expected):
            return True
    return False


def submission_bubble(scene, task):
    """Only a missing bubble permits looking further up. Never pass a different turn."""
    from .capture_state import answer_viewport, latest_user_bubble, question_bubble
    from .images import CaptureError

    try:
        viewport = answer_viewport(scene)
        match = question_bubble(scene, task["text"], viewport)
        latest = latest_user_bubble(scene, viewport)
    except CaptureError:
        return Conflict("无法确定当前回答的有效可视区域")
    if match:
        if latest:
            x1, y1, x2, y2 = match["bounds"]
            a, b, c, d = latest["bounds"]
            if max(x1, a) >= min(x2, c) or max(y1, b) >= min(y2, d):
                return Conflict("原题下方还有另一条用户消息")
        return Proven("当前用户消息与完整原题一致")
    if latest and (not latest["clipped_top"] or _different_fragment(scene, latest, task["text"])):
        return Conflict("当前用户消息无法核对为本题")
    return Missing("需要向上查看完整原题气泡")


def original_answer(scene, task):
    """A spinner or completion toolbar alone cannot identify a resumed question."""
    from .platforms import PLATFORMS
    from .triage import personal_screen
    platform = PLATFORMS[task["entry"]]
    if scene.package != platform.PACKAGE or personal_screen(scene) or not platform.sent(scene, task):
        return False
    # Search, the direct mini-app and Doubao check query / conversation identity inside sent().
    return (platform.REENTER_SUPPORTED or task["entry"] in {"douyin-direct", "doubao"}
            or isinstance(submission_bubble(scene, task), Proven))


def assess(step, scene, task, *, run_directory=None):
    """An adapter explains the original postcondition. None means no single-frame test."""
    from .platforms import PLATFORMS
    platform = PLATFORMS.get(task.get("entry"))
    if not platform or step not in getattr(platform, "SESSION_ROLES", {}):
        return None
    baseline = None
    if run_directory and type(task.get("index")) is int:
        baseline = Path(run_directory) / "调试产物" / task["entry"] / f'{task["index"]:03d}' / "new-session"
    return platform.assess_session(scene, task.get("text"), step=step, baseline=baseline)


def check_session_roles(entry, step, roles):
    from .platforms import PLATFORMS
    allowed = getattr(PLATFORMS.get(entry), "SESSION_ROLES", {}).get(step, ())
    for role in roles:
        if role in {"session_welcome", "session_divider"} and role not in allowed:
            raise ValueError(f"当前入口或目标不支持会话角色 {role}")


def bind_verified(plan, scene, task, step, run_directory):
    """A role locates evidence. It cannot override a failing session postcondition."""
    from .goals import bind_roles

    roles = plan["perception"]
    check_session_roles(task.get("entry"), step, roles)
    bound = bind_roles(plan, scene, require=True)
    if set(roles) & {"session_welcome", "session_divider"}:
        verdict = assess(step, bound, task, run_directory=run_directory)
        if not isinstance(verdict, Proven):
            reason = verdict.reason if isinstance(verdict, Conflict) else verdict.required
            raise ValueError(f"该会话角色不满足原步骤的现场证据要求，{reason}")
    return bound


def frame_role_applied(role, result):
    """Credit a matching role only when a verified frame actually used its evidence."""
    from .capture_state import answer_viewport, learned_dynamic_regions
    from .goals import role_labels, role_nodes
    from .images import CaptureError
    from .platforms import PLATFORMS
    from .recovery import load_observation

    frames = result.get("frame_observations", [])
    views = result.get("frame_viewports", [])
    if role in {"input", "answer_page", "shortcut_strip"}:
        if not frames:
            return False
        scene = load_observation(frames[0])
        if not role_nodes(scene, role):
            return False
        # Remove only the annotation, never the underlying Android node.
        raw = replace(scene, nodes=[
            {k: v for k, v in n.items() if k != "collector_role"} if n.get("collector_role") == role else n
            for n in scene.nodes if not (n.get("collector_role") == role and n.get("collector_evidence") == "ocr")
        ])
        if role == "shortcut_strip":
            try:
                return answer_viewport(scene) != answer_viewport(raw)
            except CaptureError:
                return False
        adapter = PLATFORMS[result["entry"]]
        return adapter.answer_ready(scene) and not adapter.answer_ready(raw)
    if role == "floating_control":
        for path, info in zip(frames, views):
            excluded = info.get("excluded_controls", [])
            if excluded and any(list(box["bounds"]) in excluded for box in role_labels(load_observation(path), role)):
                return True
    if role == "dynamic_region":
        for path, info, seam in zip(frames[1:], views[1:], result.get("seams", [])):
            if masks := seam.get("dynamic_regions"):
                boxes = learned_dynamic_regions(load_observation(path), info["viewport_physical"])
                if any(list(box) in masks for box in boxes):
                    return True
    return False
