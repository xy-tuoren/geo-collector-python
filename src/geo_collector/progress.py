"""Bound navigation by observed progress, independently of CLI request counts."""
from __future__ import annotations

import hashlib
import json
import re
import time


MAX_ACTIONS = 32
MAX_ACTIVE_SECONDS = 180
MAX_REPEATS = 3


def _signature(state, scene):
    from .handoff import _failure_anchors
    from .rules import UI_LABELS

    inventory = {key: getattr(scene, key) for key in ("package", "logical_size", "physical_size", "nodes", "texts")}
    # Exclude arbitrary text, moving bounds and raw PNGs. Include UI vocabulary
    # and resource IDs of controls even when the app keeps one Activity.
    ids = {node.get("resource_id") for node in scene.nodes if node.get("resource_id")}
    controls = {item.get("anchor") or item.get("ocr") for item in _failure_anchors(inventory)}
    controls &= ids | set(UI_LABELS)
    for node in scene.nodes:
        if (node.get("package") not in ("", None, scene.package) or not node.get("enabled", True)
                or not node.get("clickable") or not node.get("class_name", "").endswith("Button")):
            continue
        # An unfamiliar button can be the only distinction between Compose screens.
        label = node.get("text") or node.get("description") or ""
        if 1 <= len(label) <= 16 and not re.search(r"\d|广告|倒计时|跳过", label):
            controls.add(label)
    body = state.get("body_resume") or {}
    products = state.get("products_resume") or {}
    facts = [scene.package, scene.activity, sorted(controls), state.get("capture_objective"),
             (state.get("capture_preparation") or {}).get("stage"), len(body.get("frame_files", [])),
             products.get("phase"), len(products.get("frame_files", []))]
    return hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()[:24]


def report(state, step):
    value = state.get("progress", {}).get(step, {})
    reason = None
    if value.get("actions", 0) >= MAX_ACTIONS:
        reason = "action_limit"
    elif value.get("active_seconds", 0) >= MAX_ACTIVE_SECONDS:
        reason = "time_limit"
    elif value.get("unchanged", 0) >= MAX_REPEATS:
        reason = "unchanged"
    elif value.get("returns", 0) >= MAX_REPEATS:
        reason = "loop"
    return {**{key: value.get(key, 0) for key in ("actions", "active_seconds", "unchanged", "returns", "rejections")},
            "blocked": bool(reason), "reason": reason}


def _record(state, step):
    return state.setdefault("progress", {}).setdefault(step, {})


def reject(state, step):
    value = _record(state, step)
    value["rejections"] = value.get("rejections", 0) + 1


def refresh(state, step, scene):
    """An independently changed screen can break a loop, never a hard limit."""
    if report(state, step)["reason"] in {"time_limit", "action_limit"}:
        return False
    value = state.get("progress", {}).get(step, {})
    recent = value.get("recent", [])
    if recent and (observed := _signature(state, scene)) not in recent:
        value.update(unchanged=0, returns=0, recent=[observed])
        return True
    return False


def begin(state, step, scene):
    refresh(state, step, scene)
    if report(state, step)["blocked"]:
        raise ValueError("探索无进展、页面循环或已达预算，请先只读检查目标和证据")
    value = _record(state, step)
    before = _signature(state, scene)
    if not value.get("recent"):
        value["recent"] = [before]
    value["actions"] = value.get("actions", 0) + 1
    return before, time.monotonic()


def finish(state, step, ticket, after):
    before, start = ticket
    value = _record(state, step)
    recent = value["recent"]
    current = _signature(state, after)
    value.update(unchanged=value.get("unchanged", 0) + 1 if current == before else 0,
                 returns=value.get("returns", 0) + 1 if current in recent else 0,
                 active_seconds=round(value.get("active_seconds", 0) + max(0, time.monotonic() - start), 3),
                 recent=[*recent[-7:], current])
    return report(state, step)


def completed(state, step):
    # A later instance of an already satisfied goal may begin on the same screen.
    if value := state.get("progress", {}).get(step):
        value.update(unchanged=0, returns=0, recent=[])
