"""Small, bounded descriptions of a paused collector; never a full run transcript."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .storage import read_json, write_json


CANDIDATE_VERSION = 1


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


def detect_pure_icons(png_bytes: bytes | None, logical_size, physical_size, covered_boxes: list[tuple[float, float, float, float]], *, max_icons: int = 6) -> list[dict]:
    """Detect unlabeled pure graphical icons (e.g. canvas '×', '+', menu, arrow) via OpenCV contours."""
    if not png_bytes or len(physical_size) != 2 or not all(physical_size):
        return []
    pw, ph = int(physical_size[0]), int(physical_size[1])
    if pw < 120 or ph < 160:
        return []
    try:
        import cv2
        rgb = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.uint8)
    except Exception:
        return []
    if rgb.shape[0] != ph or rgb.shape[1] != pw:
        return []
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    ksize = max(3, min(15, round(pw * 0.012)))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((ksize, ksize), dtype=np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    min_side = max(10, round(pw * 0.020))
    max_side = max(26, round(pw * 0.135))
    raw_boxes: list[tuple[int, int, int, int]] = []
    for idx in range(1, num):
        x, y, w, h, area = (int(stats[idx, j]) for j in range(5))
        if not (min_side <= w <= max_side and min_side <= h <= max_side):
            continue
        if area < max(16, round(w * h * 0.06)):
            continue
        ratio = w / max(h, 1)
        if not (0.50 <= ratio <= 1.95):
            continue
        if y < ph * 0.042 or (y + h) > ph * 0.965:
            continue
        raw_boxes.append((x, y, x + w, y + h))

    # Merge nearby multi-stroke fragments of the same icon.
    pad = max(4, round(pw * 0.008))
    merged: list[tuple[int, int, int, int]] = []
    for box in sorted(raw_boxes, key=lambda b: (b[1], b[0])):
        placed = False
        for i, cur in enumerate(merged):
            if (box[0] <= cur[2] + pad and box[2] >= cur[0] - pad
                    and box[1] <= cur[3] + pad and box[3] >= cur[1] - pad):
                cand = (min(cur[0], box[0]), min(cur[1], box[1]), max(cur[2], box[2]), max(cur[3], box[3]))
                cw, ch = cand[2] - cand[0], cand[3] - cand[1]
                if cw <= max_side and ch <= max_side and 0.45 <= cw / max(ch, 1) <= 2.1:
                    merged[i] = cand
                    placed = True
                    break
        if not placed:
            merged.append(box)

    half_w, half_h = pw * 0.04, ph * 0.022
    icons: list[tuple[tuple[int, float], dict]] = []
    for x1, y1, x2, y2 in merged:
        box_area = max(1.0, float((x2 - x1) * (y2 - y1)))
        skip = False
        for cx1, cy1, cx2, cy2, thresh in covered_boxes:
            inter_w = max(0.0, min(float(x2), cx2) - max(float(x1), cx1))
            inter_h = max(0.0, min(float(y2), cy2) - max(float(y1), cy1))
            if (inter_w * inter_h) / box_area >= thresh:
                skip = True
                break
        if skip:
            continue
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        px1, py1 = max(0, int(cx - half_w)), max(0, int(cy - half_h))
        px2, py2 = min(pw, int(cx + half_w)), min(ph, int(cy + half_h))
        patch = rgb[py1:py2, px1:px2]
        if patch.size == 0 or float(patch.std()) < 12.5:
            continue
        in_chrome = (y2 <= ph * 0.18) or (y1 >= ph * 0.78) or (cx >= pw * 0.78)
        zone_rank = 0 if in_chrome else 1
        icons.append(((zone_rank, y1 / max(ph, 1)), {
            "bounds": [int(x1), int(y1), int(x2), int(y2)],
            "point": [round(cx, 1), round(cy, 1)],
            "at": [round(cx / pw * 50), round(cy / ph * 50)],
        }))
    icons.sort(key=lambda item: item[0])
    return [item[1] for item in icons[:max_icons]]


def _rank_scene(request, observation, *, png_bytes=None):
    limit = 48
    from .goals import BEFORE_SEND, CAPTURE_OBJECTIVES, SESSION_HINTS, SESSION_STEP
    from .rules import generalize_region
    if request.get("step") in {SESSION_STEP, BEFORE_SEND, "douyin-direct.send"}:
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
    physical = observation.get("physical_size", [0, 0])
    covered_physical: list[tuple[float, float, float, float, float]] = []
    sx = (physical[0] / size[0]) if (len(size) == 2 and all(size) and len(physical) == 2 and all(physical)) else 1.0
    sy = (physical[1] / size[1]) if (len(size) == 2 and all(size) and len(physical) == 2 and all(physical)) else 1.0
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
        nb = node["bounds"]
        if len(nb) == 4 and len(physical) == 2 and all(physical):
            pb = (nb[0] * sx, nb[1] * sy, nb[2] * sx, nb[3] * sy)
            if (pb[2] - pb[0]) <= physical[0] * 0.22 and (pb[3] - pb[1]) <= physical[1] * 0.12:
                covered_physical.append((*pb, 0.45))
    all_texts = observation.get("texts", [])
    for line in all_texts:
        tb = line.get("bounds", [])
        if line.get("confidence", 0) >= 0.45 and len(tb) == 4:
            covered_physical.append((float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3]), 0.18))
    ocr = [line for line in all_texts if line.get("confidence", 0) >= .78]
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
    raw_png = png_bytes if png_bytes is not None else (observation.get("png") if isinstance(observation.get("png"), (bytes, bytearray)) else None)
    icons = detect_pure_icons(raw_png, size, physical, covered_physical, max_icons=6)
    for index, icon in enumerate(icons, 1):
        key = f"ic{index}"
        targets[key] = {"kind": "icon_point", "point": icon["point"], "bounds": icon["bounds"]}
        candidates.append({"id": key, "icon": True, "at": icon["at"], "bounds": icon["bounds"]})
    return targets, candidates, len(nodes) > limit or len(ocr) > 12


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_scene(directory, request):
    """Freeze the complete inventory only for a handoff. Display limits never feed detection."""
    directory = Path(directory)
    inventory = read_json(directory / "observation.json")
    targets, rows, truncated = _rank_scene(request, inventory, png_bytes=(directory / "screen.png").read_bytes())
    file = directory / "candidates.json"
    table = {"algorithm": CANDIDATE_VERSION, "request_id": request["request_id"],
             "step": request["step"], "owner": request.get("owner"), "sha256": request["sha256"],
             "observation_sha256": _digest(directory / "observation.json"),
             "hierarchy_sha256": _digest(directory / "screen.xml"),
             "targets": targets, "candidates": rows, "truncated": truncated}
    write_json(file, table)
    request["candidates_sha256"] = _digest(file)
    request["candidate_version"] = CANDIDATE_VERSION


def frozen_table(request, directory):
    file = Path(directory) / "candidates.json"
    if request.get("candidates_sha256") != _digest(file):
        raise ValueError("现场候选表摘要不一致")
    table = read_json(file)
    if (table["algorithm"] != request.get("candidate_version") or table["algorithm"] != CANDIDATE_VERSION
            or any(table.get(key) != request.get(key) for key in ("request_id", "owner", "step", "sha256"))
            or table["observation_sha256"] != _digest(file.parent / "observation.json")
            or table["hierarchy_sha256"] != _digest(file.parent / "screen.xml")
            or table["sha256"] != _digest(file.parent / "screen.png")):
        raise ValueError("修复现场的身份、截图或层级发生变化")
    return table


def scene_candidates(request, observation, limit=24, *, png_bytes: bytes | None = None):
    """A candidate ID is local to its original request, independent of display length."""
    if request.get("candidates_sha256"):
        table = frozen_table(request, Path(request["observation"]).parent)
        targets, rows, truncated = table["targets"], table["candidates"], table["truncated"]
    else:
        targets, rows, truncated = _rank_scene(request, observation, png_bytes=png_bytes)
        # An old icN cannot be attributed to a display limit if the set of
        # covering node boxes could have varied. Keep the semantic candidates.
        if request.get("request_id") and "n17" in targets:
            rows = [row for row in rows if not row.get("icon")]
    visible = [row for row in rows if not row["id"].startswith("n") or int(row["id"][1:]) <= limit]
    return {r["id"]: targets[r["id"]] for r in visible}, visible, truncated or len(visible) < len(rows)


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
        png_bytes = screenshot.read_bytes()
        digest = hashlib.sha256(png_bytes).hexdigest()
    else:
        observation, screenshot, png_bytes, digest = {}, None, None, None
    inventory_request = request
    if status.get("scene"):
        inventory_request = {k: v for k, v in request.items() if k not in {"candidates_sha256", "request_id"}}
    # The request records the observed package, which can be a notification
    # destination. Derive the intended package from the original task.
    from .platforms import PACKAGES
    from .recovery_policy import pending_view
    from .triage import classify_failure, personal_screen
    expected = (PACKAGES.get(task.get("entry")) or state.get("exploration", {}).get("context", {}).get("package")
                or request.get("package"))
    off_target = bool(expected and observation.get("package") and observation["package"] != expected)
    if not off_target and personal_screen(observation):
        request = {**request, "personal_screen": True}
    request = pending_view(request, pending, state, package=observation.get("package"))
    private = off_target or request.get("personal_screen")
    if private:
        targets, candidates, truncated = {}, [], False
        screenshot = scene = None
    else:
        targets, candidates, truncated = scene_candidates(inventory_request, observation, limit, png_bytes=png_bytes)
    objective = request.get("objective") or {}
    step = request.get("step") or state.get("exploration", {}).get("step") or state.get("inflight", {}).get("step")
    uncertain = bool(state.get("inflight") or state.get("exploration", {}).get("dispatched")
                     or request.get("uncertain_send") or request.get("uncertain_action"))
    from .lessons import LessonStore
    triage = classify_failure({**request, "package": expected}, observation, candidates, uncertain=uncertain)
    prior_lessons = []
    rule_root = state.get("rule_root")
    if not private and isinstance(rule_root, str) and rule_root:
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
                       "repair_attempts": int(task.get("repair_requests", 0)),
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
              "response_pending": bool(request.get("response_pending")),
              "uncertain": uncertain}
    if step in state.get("progress", {}):
        from .progress import report
        prompt["progress"] = report(state, step)
    if triage["failure_class"] == "seam_review":
        from .seams import review_pair
        prompt["seam"] = review_pair(request)
    # Do not send history, filesystem paths, device identity, raw XML, or question lists.
    fingerprint_data = {key: prompt[key] for key in ("task", "step", "objective", "checkpoint", "page")}
    fingerprint_data["task"] = {key: value for key, value in prompt["task"].items() if key != "repair_attempts"}
    fingerprint_data["anchors"] = [] if private else _failure_anchors(observation)
    fingerprint = hashlib.sha256(json.dumps(fingerprint_data, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    som_path = None
    if not private and screenshot is not None and candidates:
        from .som import render_handoff_som
        som_path = render_handoff_som(screenshot.parent, candidates, observation, png_bytes)
    return {"prompt": prompt, "targets": targets, "fingerprint": fingerprint,
            "request": str(Path(pending).resolve()) if pending else None,
            "request_sha256": request.get("sha256"), "resume_repeats": int(request.get("resume_repeats", 0)),
            "scene": str(scene) if scene else None,
            "screenshot": str(screenshot) if screenshot else None,
            **({"annotated_screenshot": som_path} if som_path else {}),
            "sha256": digest,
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
    if not state.get("pending_request") and not state.get("exploration") and not state.get("inflight"):
        return {"status": state.get("status", "unknown"), "pending": False, "run_directory": str(root),
                "request": None, "screenshot": None, "scene": None}
    context = build_handoff(run_directory, limit=limit)
    from .tasks import intervention_counts
    repeat_count = int(context.get("resume_repeats", 0)) + 1
    result = {"status": state.get("status", "needs_repair"), "pending": True, **context["prompt"],
              **intervention_counts(state), "agent_requests": state.get("agent_requests", 0),
              "fingerprint": context["fingerprint"], "request": context["request"], "sha256": context["sha256"],
              "repeat_count": repeat_count, "stop_blind_resume": repeat_count >= 2,
              "revision": state.get("revision", 0),
              "preview": "repair <request> --sha256 <sha256> --preview --strict [--candidate <id> --role <role> | --plan <file|json>]",
              "screenshot": context["screenshot"],
              **({"annotated_screenshot": context["annotated_screenshot"]} if context.get("annotated_screenshot") else {}),
              "scene": context["scene"]}
    if repeat_count >= 2:
        result["warning"] = (
            f"同一现场已连续暂停 {repeat_count} 次，严禁继续盲目空转 resume。"
            "由 Agent 核对前台和缺失证据，按 allowed_resolutions 处理。禁止代点或重放未确认动作。"
        )
    task_repairs = int((context["prompt"].get("task") or {}).get("repair_attempts", 0))
    if ((result.get("progress", {}).get("blocked") or
         state.get("max_repairs_per_task") and task_repairs >= state["max_repairs_per_task"])
            and "recover.skip-current" in (context["prompt"].get("allowed_resolutions") or [])):
        result["circuit_breaker_hint"] = (
            f"本题已累计暂停 {task_repairs} 次。先检查进展与缺失证据，只有批次允许隔离且没有人工或未确认操作时才可执行 "
            f"`geo-collect recover {root} --revision {result['revision']} --action skip-current --reason '<原因>'`"
        )
    if query:
        scene_path = _inside(context["scene"], root) if context.get("scene") else None
        obs_file = _inside(scene_path if scene_path.name == "observation.json" else scene_path / "observation.json", root) if scene_path else None
        observation = read_json(obs_file) if obs_file and obs_file.is_file() else {}
        result["query"] = query
        result["query_matches"] = _query_scene(observation, query, limit=limit)
    return result
