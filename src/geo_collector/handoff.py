"""Small, bounded descriptions of a paused collector; never a full run transcript."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from .storage import read_json


def _text(value, limit=240):
    return str(value or "")[:limit]


def _inside(path, root):
    path = Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("接管现场文件不在原批次目录内")
    return path


def _target(node, size, observation=None):
    from .rules import generalize_region, is_obfuscated_id
    rid = node.get("resource_id")
    if rid and not is_obfuscated_id(rid):
        attr = "resource_id"
    elif node.get("description"):
        attr = "description"
    elif node.get("text"):
        attr = "text"
    elif rid:
        attr = "resource_id"
    elif str(node.get("class_name") or "").endswith("EditText"):
        attr = "class_name"
    else:
        return None
    bounds = node.get("bounds", [])
    if len(bounds) != 4 or len(size) != 2 or not all(size):
        return None
    # Start with the exact disambiguating box, then widen to a resilient band when still unique.
    target = {"kind": "node", "attr": attr, "value": str(node[attr]),
              "region": [max(0, bounds[0] / size[0] - .005), max(0, bounds[1] / size[1] - .005),
                         min(1, bounds[2] / size[0] + .005), min(1, bounds[3] / size[1] + .005)]}
    return generalize_region(target, observation, tuple(bounds)) if observation is not None else target


def _failure_anchors(observation):
    """Only semantic controls count as a changed failure, not a moving clock.

    Raw pixels, generated paragraphs, video captions, timestamps and invocation
    IDs are deliberately absent. A changed checkpoint or navigation control is
    evidence to ask again; a different animation frame by itself is not.
    """
    from .rules import UI_LABELS

    size = observation.get("logical_size", [0, 0])
    if len(size) != 2 or not all(size):
        return []
    anchors = []
    for node in observation.get("nodes", []):
        bounds = node.get("bounds", [])
        if (node.get("package", "") not in ("", observation.get("package")) or not node.get("enabled", True)
                or len(bounds) != 4 or bounds[3] <= size[1] * .045 or bounds[1] >= size[1] * .97):
            continue
        label = node.get("text") or node.get("description") or ""
        ui_label = label if label in UI_LABELS else None
        interactive = node.get("clickable") or node.get("scrollable") or node.get("class_name", "").endswith("EditText")
        if not interactive and not ui_label:
            continue
        # Keep unknown short button names only when they lack a stable ID.
        anchor = node.get("resource_id") or ui_label or (label if len(label) <= 32 else None)
        if not anchor:
            continue
        position = [round(bounds[i] / size[i % 2], 2) for i in range(4)]
        item = {"anchor": anchor, "label": ui_label, "bounds": position,
                "clickable": bool(node.get("clickable")), "scrollable": bool(node.get("scrollable"))}
        if item not in anchors:
            anchors.append(item)
    physical = observation.get("physical_size", [0, 0])
    if len(physical) == 2 and all(physical):
        for line in observation.get("texts", []):
            bounds = line.get("bounds", [])
            if (line.get("confidence", 0) < .78 or line.get("text") not in UI_LABELS or len(bounds) != 4
                    or bounds[3] <= physical[1] * .045 or bounds[1] >= physical[1] * .97):
                continue
            item = {"ocr": line["text"], "bounds": [round(bounds[i] / physical[i % 2], 2) for i in range(4)]}
            if item not in anchors:
                anchors.append(item)
    return sorted(anchors, key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True))


def _relevance(label, request):
    raw_label = str(label or "")
    label = re.sub(r"\s+", "", raw_label)
    if not label:
        return 0
    raw_hints = [str(hint) for hint in request.get("hints", []) if hint]
    tokens = [
        part
        for hint in raw_hints
        for part in re.sub(r"\s+", "", hint).split("|")
        if part and not re.search(r"[\^\$\[\]\(\)\*\+\?]", part)
    ]
    if label in tokens:
        return 1000
    for hint in raw_hints:
        try:
            if re.fullmatch(hint, raw_label) or re.fullmatch(hint, label):
                return 1000
            if re.search(hint, raw_label) or re.search(hint, label):
                return 700
        except re.error:
            pass
    if any(tok in label or label in tok for tok in tokens):
        return 700
    objective = request.get("objective") or {}
    goal = str(request.get("goal", "")) + str(objective.get("description", ""))
    return 400 if 2 <= len(label) <= 24 and label in goal else 0


def _node_rank(node, size, request):
    from .rules import UI_LABELS, is_obfuscated_id
    label = node.get("text") or node.get("description") or ""
    rid = node.get("resource_id") or ""
    obfuscated = is_obfuscated_id(rid)
    is_edit = str(node.get("class_name") or "").endswith("EditText")
    step = str(request.get("step") or "")
    bounds = node["bounds"]
    area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) / (size[0] * size[1])
    semantic = _relevance(label, request)
    if is_edit and ("input" in step or "search" in step):
        semantic = max(semantic, 850)
    score = semantic + (80 if node.get("class_name", "").endswith("Button") else 0)
    score += 60 if label in UI_LABELS else 0
    score += 30 if rid and not obfuscated and label else 0
    score += 25 if node.get("description") and len(label) <= 24 else 0
    score += 20 if node.get("clickable") else 0
    score += 10 if (label or is_edit) else (-280 if obfuscated else -200)
    score += 8 if bounds[1] / size[1] < .2 or bounds[3] / size[1] > .85 else 0
    score -= 250 if area > .3 else 0
    return (-score, area)


def _rank_nodes(nodes, size, request):
    ranked, identities = [], set()
    for node in sorted(nodes, key=lambda item: _node_rank(item, size, request)):
        label = (node.get("text") or node.get("description") or "").strip()
        identity = (tuple(node["bounds"]), label)
        if identity in identities:
            continue
        identities.add(identity)
        # Named nested parent/child controls refer to the same visible action.
        # Prefer the higher-ranked stable anchor instead of consuming two slots.
        duplicate = False
        for other in ranked:
            if not label or label != (other.get("text") or other.get("description") or "").strip():
                continue
            a, b = node["bounds"], other["bounds"]
            intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if intersection >= smaller * .9:
                duplicate = True
                break
        if not duplicate:
            ranked.append(node)
    return ranked


def scene_candidates(request, observation, limit=24):
    """Stable IDs within one saved scene, shared by the host CLI and observer."""
    from .goals import BEFORE_SEND, CAPTURE_OBJECTIVES, SESSION_HINTS, SESSION_STEP
    from .rules import generalize_region
    if request.get("step") in {SESSION_STEP, BEFORE_SEND}:
        request = {**request, "hints": [*request.get("hints", []), *SESSION_HINTS],
                   "objective": {"description": CAPTURE_OBJECTIVES[request["step"]][0]}}
    size = observation.get("logical_size", [0, 0])
    nodes = [node for node in observation.get("nodes", [])
             if node.get("package", "") in ("", observation.get("package"))
             and node.get("enabled", True) and _target(node, size)]
    # Rank the current goal's anchors before social feed buttons and containers.
    # Never truncate a raw hierarchy before this pass.
    nodes = _rank_nodes(nodes, size, request)
    targets, candidates = {}, []
    for index, node in enumerate(nodes[:limit]):
        key = f"n{index + 1}"
        targets[key] = _target(node, size, observation)
        candidate = {"id": key, "at": [round((node["bounds"][0] + node["bounds"][2]) / size[0] * 50),
                                          round((node["bounds"][1] + node["bounds"][3]) / size[1] * 50)]}
        label = node.get("text") or node.get("description")
        if label:
            candidate["label"] = _text(label, 80)
        if node.get("resource_id"):
            candidate["anchor"] = _text(node["resource_id"].rsplit("/", 1)[-1], 60)
        for flag in ("clickable", "scrollable"):
            if node.get(flag):
                candidate[flag] = True
        if node.get("class_name", "").endswith("EditText"):
            candidate["input"] = True
        candidates.append(candidate)
    ocr = [line for line in observation.get("texts", []) if line.get("confidence", 0) >= .78]
    physical = observation.get("physical_size", [0, 0])
    ocr.sort(key=lambda line: -_relevance(line.get("text", ""), request))
    for index, line in enumerate(ocr[:12]):
        key = f"o{index + 1}"
        bounds = line.get("bounds", [])
        if len(bounds) != 4 or len(physical) != 2 or not all(physical):
            continue
        raw_ocr = {"kind": "ocr", "pattern": "^" + re.escape(line["text"]) + "$",
                   "region": [max(0, bounds[0] / physical[0] - .005), max(0, bounds[1] / physical[1] - .005),
                              min(1, bounds[2] / physical[0] + .005), min(1, bounds[3] / physical[1] + .005)]}
        targets[key] = generalize_region(raw_ocr, observation, tuple(bounds))
        candidates.append({"id": key, "label": _text(line["text"], 100),
                           "at": [round((bounds[0] + bounds[2]) / physical[0] * 50),
                                  round((bounds[1] + bounds[3]) / physical[1] * 50)], "ocr": True})
    return targets, candidates, len(nodes) > limit or len(ocr) > 12


def build_handoff(run_directory, status=None, *, limit=24):
    """Read saved evidence only. ``status`` may supply a fresh teach-status scene.

    ``prompt`` is the only part sent to a model. Targets and paths remain local.
    The original PNG is attached only on a model's explicit need_image response.
    """
    if not 1 <= limit <= 48:
        raise ValueError("候选控件上限应为 1～48")
    root = Path(run_directory).resolve()
    state = read_json(root / "调试产物" / "run.json")
    pending = state.get("pending_request")
    request = read_json(_inside(pending, root)) if pending else {}
    status = status or {}
    task = status.get("task") or next((item for item in state.get("tasks", [])
                                     if (item.get("entry"), item.get("index")) ==
                                     (state.get("entry"), state.get("index"))), None)
    task = task or next((item for item in state.get("tasks", []) if item.get("status") != "complete"), {})
    from .goals import BEFORE_SEND, SESSION_STEP, repair_context
    if request.get("step") in {SESSION_STEP, BEFORE_SEND}:
        # Enrich outstanding requests created by an older CLI without rewriting the checkpoint.
        details = repair_context(state, request["step"], request.get("reason", ""))
        request = {**request, **{key: details[key] for key in ("objective", "missing_evidence", "checkpoint")}}
    scene = status.get("scene") or request.get("observation")
    if scene is None and pending:
        scene = str(Path(pending).parent)
    if scene:
        scene = _inside(scene, root)
        observation_file = _inside(scene if scene.name == "observation.json" else scene / "observation.json", root)
        observation = read_json(observation_file)
        screenshot = _inside(observation_file.parent / "screen.png", root)
        digest = hashlib.sha256(screenshot.read_bytes()).hexdigest()
    else:
        observation, screenshot, digest = {}, None, None
    targets, candidates, truncated = scene_candidates(request, observation, limit)
    objective = request.get("objective") or {}
    step = request.get("step") or state.get("exploration", {}).get("step")
    uncertain = bool(state.get("inflight") or state.get("exploration", {}).get("dispatched")
                     or request.get("uncertain_send") or request.get("uncertain_action"))
    from .lessons import LessonStore
    from .triage import classify_failure
    triage = classify_failure(request, observation, candidates, uncertain=uncertain)
    prior_lessons = []
    rule_root = state.get("rule_root")
    if isinstance(rule_root, str) and rule_root:
        rule_path = Path(rule_root)
        if rule_path.is_dir():
            scene_texts = [str(item.get("label") or "") for item in candidates] + [
                str(line.get("text") or "") for line in observation.get("texts", []) if line.get("confidence", 0) >= .78
            ]
            reason_text = " ".join(str(x) for x in request.get("missing_evidence", [request.get("reason")]) if x)
            prior_lessons = LessonStore(rule_path).recall(
                entry=str(task.get("entry") or ""),
                package=str(observation.get("package") or request.get("package") or ""),
                step=str(step or ""),
                activity=str(observation.get("activity") or ""),
                texts=scene_texts,
                reason=reason_text,
                limit=3,
            )
    prompt = {"task": {**{key: task.get(key) for key in ("entry", "index", "phase")},
                       "text": _text(task.get("text"), 500), "text_truncated": len(task.get("text", "")) > 500},
              "step": step,
              "objective": {"description": _text(objective.get("description") or request.get("goal")),
                            "required_evidence": [_text(item, 120) for item in objective.get("required_evidence", [])[:8]]},
              "missing_evidence": [_text(item) for item in request.get("missing_evidence", [request.get("reason")])[:4]],
              "allowed_resolutions": request.get("allowed_resolutions", ["resume"]),
              "checkpoint": {key: request.get("checkpoint", {}).get(key)
                             for key in ("preparation", "body_frames", "products_phase", "session_stage",
                                         "confirmation_dispatched", "question_dispatch_pending")
                             if key in request.get("checkpoint", {}) or key in ("preparation", "body_frames", "products_phase")},
              "page": {key: observation.get(key) for key in ("package", "activity", "logical_size", "physical_size")},
              "triage": triage,
              "prior_lessons": prior_lessons,
              "candidates": candidates, "candidates_truncated": truncated,
              "goal_check": status.get("goal_check"),
              "readonly": bool(request.get("readonly")),
              "uncertain": uncertain}
    # Do not send history, filesystem paths, device identity, raw XML, or question lists.
    fingerprint_data = {key: prompt[key] for key in ("task", "step", "objective", "checkpoint", "page")}
    fingerprint_data["anchors"] = _failure_anchors(observation)
    fingerprint = hashlib.sha256(json.dumps(fingerprint_data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return {"prompt": prompt, "targets": targets, "fingerprint": fingerprint,
            "request": str(Path(pending).resolve()) if pending else None,
            "request_sha256": request.get("sha256"), "resume_repeats": int(request.get("resume_repeats", 0)),
            "scene": str(scene) if scene else None,
            "screenshot": str(screenshot) if screenshot else None, "sha256": digest,
            "task_key": f"{task.get('entry')}:{task.get('index')}", "run_directory": str(root)}


def _query_scene(observation, query, limit=24):
    try:
        pattern = re.compile(query, re.I)
    except re.error:
        pattern = re.compile(re.escape(query), re.I)
    lw, lh = observation.get("logical_size", [0, 0]) or [0, 0]
    pw, ph = observation.get("physical_size", [0, 0]) or [0, 0]
    matched_nodes = []
    for node in observation.get("nodes", []):
        fields = (
            str(node.get("text") or ""),
            str(node.get("description") or ""),
            str(node.get("resource_id") or ""),
            str(node.get("class_name") or ""),
        )
        if not any(pattern.search(f) for f in fields if f):
            continue
        b = node.get("bounds", [])
        item = {
            k: node[k]
            for k in ("text", "description", "resource_id", "class_name", "clickable", "scrollable", "focused")
            if node.get(k)
        }
        item["bounds"] = b
        if len(b) == 4 and lw and lh:
            item["region"] = [round(b[0] / lw, 4), round(b[1] / lh, 4), round(b[2] / lw, 4), round(b[3] / lh, 4)]
        matched_nodes.append(item)
        if len(matched_nodes) >= limit:
            break
    matched_ocr = []
    for line in observation.get("texts", []):
        txt = str(line.get("text") or "")
        if not txt or not pattern.search(txt):
            continue
        b = line.get("bounds", [])
        entry = {"text": _text(txt, 120), "confidence": round(float(line.get("confidence", 0)), 4), "bounds": b}
        if len(b) == 4 and pw and ph:
            entry["region"] = [round(b[0] / pw, 4), round(b[1] / ph, 4), round(b[2] / pw, 4), round(b[3] / ph, 4)]
        matched_ocr.append(entry)
        if len(matched_ocr) >= limit:
            break
    return {"nodes": matched_nodes, "ocr": matched_ocr}


def handoff_summary(run_directory, *, limit=24, query=None):
    """CLI-friendly offline summary with local artifact links, no device access."""
    root = Path(run_directory).resolve()
    state = read_json(root / "调试产物" / "run.json")
    if not state.get("pending_request") and not state.get("exploration"):
        return {"status": state.get("status", "unknown"), "pending": False, "run_directory": str(root),
                "request": None, "screenshot": None, "scene": None}
    context = build_handoff(run_directory, limit=limit)
    repeat_count = int(context.get("resume_repeats", 0)) + 1
    result = {"status": state.get("status", "needs_repair"), "pending": True, **context["prompt"],
              "fingerprint": context["fingerprint"], "request": context["request"], "sha256": context["sha256"],
              "repeat_count": repeat_count, "stop_blind_resume": repeat_count >= 2,
              "preview": "repair <request> --sha256 <sha256> --preview [--candidate <id> --role <role> | --plan <file|json>]",
              "screenshot": context["screenshot"], "scene": context["scene"]}
    if repeat_count >= 2:
        result["warning"] = (
            f"同一未变化现场已连续暂停 {repeat_count} 次，严禁继续盲目空转 resume；"
            "请查看 screenshot 并按 allowed_resolutions 执行修复、恢复或询问用户"
        )
    if query:
        scene_path = _inside(context["scene"], root) if context.get("scene") else None
        obs_file = _inside(scene_path if scene_path.name == "observation.json" else scene_path / "observation.json", root) if scene_path else None
        observation = read_json(obs_file) if obs_file and obs_file.is_file() else {}
        result["query"] = query
        result["query_matches"] = _query_scene(observation, query, limit=limit)
    return result
