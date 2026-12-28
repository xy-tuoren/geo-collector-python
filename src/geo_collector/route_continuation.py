"""Resume only the next verified menu of a route interrupted by a changed UI."""
from __future__ import annotations

import hashlib
import json

from .actions import controlled
from .goals import page_guard
from .rules import center, is_obfuscated_id, rule_eligible, validate_recipe
from .triage import navigation_loading, personal_screen


def _digest(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def remember_tail(trace, state, rule, scene):
    """A cursor into the original rule, never a second runnable copy of that rule."""
    cursor = len(trace["route"])
    if (not rule or trace.get("incomplete_guard") or state.get("phase") != "open" or state.get("mode") == "current"
            or controlled(trace["step"]) or not 0 < cursor < len(rule["recipe"]["route"])
            or not scene.version or scene.version != trace["context"]["version"]):
        return
    trace["continuation"] = {
        "revision": rule["revision"], "digest": _digest(rule["recipe"]), "cursor": cursor,
        "entry": state["entry"], "index": state["index"], "physical_size": list(scene.physical_size),
    }


def verified_tail(store, state, step, scene):
    trace = state.get("exploration") or {}
    ref = trace.get("continuation")
    if (not ref or trace.get("incomplete_guard") or trace["step"] != step or state.get("phase") != "open" or state.get("mode") == "current"
            or state.get("pending_request") or state.get("inflight") or trace.get("dispatched")
            or (state.get("entry"), state.get("index")) != (ref["entry"], ref["index"])
            or len(trace["route"]) <= ref["cursor"] or trace["route"][-1]["after"] != page_guard(scene)):
        return ()
    # Rule selection ordinarily uses the *starting* Activity. We are already inside the route.
    rule = store.get(scene.package, step, entry=ref["entry"])
    if (not rule or rule["revision"] != ref["revision"] or not rule_eligible(rule, scene.version)
            or _digest(rule["recipe"]) != ref["digest"]):
        return ()
    route = validate_recipe(rule["recipe"])["route"]
    cursor = ref["cursor"]
    if (route[cursor - 1]["after"] != route[cursor]["before"]
            or sum(hop["before"] == route[cursor]["before"] for hop in route) != 1):
        return ()
    return route[cursor:]


def stable_button(hop, scene, context, ref):
    """Require an unambiguous app-owned button and a second structural anchor."""
    action = hop["action"]
    target = action.get("target", {})
    if (scene.package != context["package"] or scene.version != context["version"]
            or list(scene.logical_size) != context["logical_size"] or list(scene.physical_size) != ref["physical_size"]
            or personal_screen(scene) or navigation_loading(scene) or page_guard(scene) != hop["before"]
            or action["type"] != "tap" or target.get("kind") != "node" or target.get("attr") != "resource_id"
            or target.get("offset", [.5, .5]) != [.5, .5]):
        return None
    anchors = {a["value"] for a in hop["before"]["anchors"] if a["attr"] == "resource_id"
               and a["value"].startswith(scene.package + ":id/") and not is_obfuscated_id(a["value"])}
    if len(anchors) < 2 or target["value"] not in anchors:
        return None
    matches = [n for n in scene.nodes if n.get("resource_id") == target["value"]]
    if len(matches) != 1:
        return None
    node = matches[0]
    if (node.get("package") != scene.package or not node.get("clickable") or not node.get("enabled")
            or node.get("class_name", "").endswith("EditText")):
        return None
    x, y = center(node["bounds"])
    for other in scene.nodes:
        left, top, right, bottom = other["bounds"]
        if left <= x < right and top <= y < bottom:
            if other is not node and other.get("clickable"):
                return None
            if any(other.get(key) in {"搜索", "搜一搜", "立即搜索", "Search", "确定", "确认", "确认开启"}
                   for key in ("text", "description")):
                return None
    return node
