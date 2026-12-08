"""Native Xiaohe navigation and submission rules."""
from __future__ import annotations

import re
import time

import numpy as np

from ..capture_state import drawer_state, guide_visible
from ..device import Device, map_bounds
from ..images import CaptureError, _image, stable
from .common import edit, exact, exact_question_visible, label_taps, nodes, tap


ID = "xiaohe"
PACKAGE = "com.aurora.xiaohe.aidoctor"
REENTER_SUPPORTED = False
ENTRY_STEP = None
SESSION_STEP_KIND = "new_session"
LATEST_BUBBLE_FIRST = True
INPUT_HINTS = ("输入问题|搜索",)
SEND_HINTS = ("发送",)
ANSWER_PAGE_ERROR = "小荷当前不是可验证的回答页面，不能继续滚动"


def clean_session(observation):
    """Prove an unused composer and body, including the greeting-free home."""
    if observation.package != PACKAGE:
        return False
    editor = edit(observation, ID)
    if editor is None or str(editor.get("text") or "").strip():
        return False
    lw, lh = observation.logical_size
    visible_nodes = nodes(observation)
    visible_labels = [(exact(label), node["bounds"]) for node in visible_nodes
                      for label in (node.get("text"), node.get("description")) if label]
    visible_labels.extend((exact(line["text"]), map_bounds(line["bounds"], observation.physical_size, observation.logical_size))
                          for line in observation.texts if line.get("confidence", 0) >= .78)
    headers = [box for label, box in visible_labels if label == "小荷AI医生" and 0 <= box[1] < box[3] <= lh * .18]
    if not headers or not lh * .6 <= editor["bounds"][1] < lh:
        return False
    top = max(box[3] for box in headers)
    navigation = {"小荷AI医生", "开启新会话", "新会话", "新对话", "更多", "更多功能", "历史记录", "语音播报", "语音通话"}
    for node in visible_nodes:
        label = exact(node.get("text") or node.get("description") or "")
        desc = str(node.get("description") or "")
        box = node["bounds"]
        picker = (
            desc in {"不选择咨询人，随便聊聊", "本人，新增咨询人档案", "本人，咨询人档案", "新建咨询人", "临时咨询"}
            or bool(re.search(r"咨询人|档案|临时咨询|随便聊聊", label or desc))
            or node.get("class_name", "").endswith("RadioButton")
            or (label in {"不选咨询人", "临时咨询", "本人"} and box[2] < lw * .75)
        )
        if ((label in navigation and box[3] <= lh * .18) or (picker and box[3] <= lh * .25)) and 0 < box[3] - box[1] < lh * .1:
            top = max(top, box[3])
    bottom = editor["bounds"][1]
    for node in visible_nodes:
        label = exact(node.get("text") or node.get("description") or "")
        box = node["bounds"]
        is_shortcut = (
            (label in {"报告解读", "拍患处", "拍药品"} and (node.get("description") or node.get("class_name", "").endswith("Button")))
            or ((node.get("clickable") or node.get("class_name", "").endswith("Button"))
                and editor["bounds"][1] - lh * .12 <= box[1] < box[3] <= editor["bounds"][1]
                and box[2] - box[0] <= lw * .45)
        )
        if is_shortcut and lh * .65 <= box[1] < box[3] <= editor["bounds"][1] and box[3] - box[1] < lh * .15:
            bottom = min(bottom, box[1])
    if bottom - top < lh * .35:
        return False
    greetings = []
    for label, box in visible_labels:
        if box[3] <= top or box[1] >= bottom:
            continue
        if "有任何健康问题" in label and "随时问我" in label and box[3] - box[1] < lh * .15:
            greetings.append(box)
        else:
            return False
    try:
        image = _image(observation.png)
        if image.size != tuple(observation.physical_size):
            return False
        pw, ph = image.size
        _, y1, _, y2 = map_bounds((0, top, lw, bottom), observation.logical_size, observation.physical_size)
        padding = max(2, min(3, round(ph * .001)))
        pixels = np.asarray(image, dtype=np.int16)[round(y1) + padding:round(y2) - padding].copy()
        if pixels.size == 0:
            return False
        for box in greetings:
            left, upper, right, lower = map_bounds(box, observation.logical_size, observation.physical_size)
            pixels[max(0, round(upper) - round(y1) - padding * 2):min(len(pixels), round(lower) - round(y1) + padding),
                   max(0, round(left) - padding):min(pw, round(right) + padding + 1)] = 255
        background = np.median(pixels.reshape(-1, 3), axis=0)
        return bool(background.min() >= 240 and background.max() - background.min() <= 8
                    and np.max(np.abs(pixels - background)) <= 10)
    except (CaptureError, ValueError):
        return False


def _ended_timeline_ready(observation, question):
    """Accept an already-closed historical timeline after tapping new-session when the
    server reports no active session (e.g. Xiaohe 4.0.0 '操作失败，暂无会话') and the
    composer is empty without the upcoming question visible."""
    if observation.package != PACKAGE:
        return False
    editor = edit(observation, ID)
    if editor is None or str(editor.get("text") or "").strip():
        return False
    if exact_question_visible(observation, question):
        return False
    vis = nodes(observation)
    if any(n.get("class_name", "").endswith("ProgressBar") for n in vis):
        return False
    has_header = any(exact(n.get("text") or n.get("description") or "") == "小荷AI医生" for n in vis)
    has_chrome = any((n.get("description") or n.get("text") or "") in {"报告解读", "拍患处", "拍药品", "语音播报"} for n in vis)
    if not (has_header and has_chrome):
        return False
    texts = [str(line.get("text") or "") for line in observation.texts]
    if any(re.search(r"停止生成|正在思考|生成中|正在生成|加载中", t) for t in texts):
        return False
    return True


def open(engine, task):
    if drawer_state(engine.observe()) is not None:
        engine.perform("products.close", "关闭上题已完成的药品列表，准备下一题新会话", PACKAGE,
                       lambda current: drawer_state(current) is None,
                       defaults=[{"actions": [{"type": "back"}]}])
    direct_new = label_taps(["开启新会话", "新会话", "新对话"])
    defaults = list(direct_new)
    defaults.append({"actions": [
        *tap("description", "更多功能")["actions"],
        *tap("text", "新对话")["actions"],
    ]})
    defaults.append({"actions": [
        *tap("description", "更多功能")["actions"],
        {"type": "tap", "target": {"kind": "ocr", "pattern": "^(?:新对话|开启新会话|新会话)$"}},
    ]})
    for more in label_taps(["更多"]):
        for new in label_taps(["开启新会话", "新会话", "新对话"]):
            defaults.append({"actions": [*more["actions"], *new["actions"]]})
    defaults.extend(direct_new)
    dispatched_at = [0.0]
    real_device = hasattr(getattr(engine, "device", None), "_observe_once")

    def mark_dispatched():
        dispatched_at[0] = time.monotonic()

    def session_ready(current):
        if clean_session(current):
            return True
        if not real_device or dispatched_at[0] <= 0:
            return False
        toast_seen = any("暂无会话" in str(line.get("text") or "") for line in current.texts)
        elapsed = time.monotonic() - dispatched_at[0]
        if (toast_seen or elapsed >= 2.5) and _ended_timeline_ready(current, task.get("text", "")):
            return True
        return False

    engine.perform("xiaohe.new_session", "进入没有旧回答的新会话首页", PACKAGE, session_ready,
                   defaults=defaults, hints=["开启新会话|新会话|新对话", "更多|更多功能"],
                   before_action=mark_dispatched)


def focus_defaults():
    return [tap("class_name", "android.widget.EditText"), *label_taps(["输入问题", "输入问题 或 按住说话"])]


def send_defaults():
    return label_taps(["发送"])


def sent(observation, task):
    return observation.package == PACKAGE and exact_question_visible(observation, task["text"])


def auto_scrolled_after_send(observation, task):
    """True when the draft was consumed into an active answer view that scrolled past the bubble."""
    if observation.package != PACKAGE or sent(observation, task):
        return False
    if guide_visible(observation):
        return True
    editor = edit(observation, ID)
    if editor is None or str(editor.get("text") or "").strip():
        return False
    if clean_session(observation):
        return False
    lh = observation.logical_size[1]
    return any(
        n.get("scrollable") and n["bounds"][3] - n["bounds"][1] >= lh * 0.35
        for n in nodes(observation)
    )


def _wait_guide_dismissed(engine, current):
    if current.package != PACKAGE or not guide_visible(current):
        return current
    for probe in range(1, 6):
        time.sleep(1.0)
        after = engine.observe()
        engine.log("xiaohe_send_guide_wait", probe=probe, read_only=True)
        if after.package != PACKAGE or not guide_visible(after):
            return after
        current = after
    return current


def confirm_submission(engine, task, observation=None):
    """Read-only upward scroll when fast streaming pushed the newly sent question off-top."""
    current = observation if observation is not None else engine.observe()
    if task.get("phase") != "submitting" or current.package != PACKAGE:
        return current
    current = _wait_guide_dismissed(engine, current)
    if sent(current, task) or not auto_scrolled_after_send(current, task):
        return current
    unchanged = 0
    for step in range(8):
        if current.package != PACKAGE or not auto_scrolled_after_send(current, task):
            break
        lh = current.logical_size[1]
        scrollables = [
            n["bounds"] for n in nodes(current)
            if n.get("scrollable") and n["bounds"][3] - n["bounds"][1] >= lh * 0.35
        ]
        if not scrollables:
            break
        box = max(scrollables, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        x = box[0] + (box[2] - box[0]) * (0.72 if step % 2 else 0.84)
        height = box[3] - box[1]
        start_y = box[1] + height * 0.20
        end_y = box[1] + height * 0.75
        engine.device.swipe((x, start_y), (x, end_y), duration=0.35, expected_package=PACKAGE)
        time.sleep(0.35)
        after = _wait_guide_dismissed(engine, engine.observe())
        if sent(after, task):
            engine.log("xiaohe_submission_confirmed_by_scroll", scrolls=step + 1, replayed=False)
            return after
        if after.package == PACKAGE and after.physical_size == current.physical_size:
            phys_box = map_bounds(box, after.logical_size, after.physical_size)
            if stable(current.png, after.png, bounds=phys_box):
                unchanged += 1
                if unchanged >= 2:
                    current = after
                    break
            else:
                unchanged = 0
        current = after
    return current


def can_enter_current(observation, task):
    return False


def enter_answer(engine, task, evidence_dir=None):
    return None


def answer_ready(observation):
    return observation.package == PACKAGE


def answer_complete_toolbar_visible(observation, viewport_physical) -> bool:
    """Detect Xiaohe's explicit 5-button answer completion toolbar row inside the viewport."""
    if observation.package != PACKAGE:
        return False
    lw, lh = observation.logical_size
    _, ph = observation.physical_size
    required = ("复制", "语音播报", "点赞", "点踩", "分享")
    by_label: dict[str, list[tuple[int, int, int, int]]] = {label: [] for label in required}
    for node in nodes(observation):
        if not node.get("clickable") or not node.get("enabled", True):
            continue
        label = str(node.get("description") or node.get("text") or "").strip()
        if label not in by_label:
            continue
        nb = node.get("bounds")
        if not nb or not (0 <= nb[0] < nb[2] <= lw and 0 <= nb[1] < nb[3] <= lh):
            continue
        box = map_bounds(nb, observation.logical_size, observation.physical_size)
        if viewport_physical[1] <= box[1] < box[3] <= viewport_physical[3]:
            by_label[label].append(box)
    if any(not boxes for boxes in by_label.values()):
        return False
    tol = max(12, round(ph * .02))
    for anchor in sorted(by_label["复制"], key=lambda b: b[1], reverse=True):
        if all(any(abs(box[1] - anchor[1]) <= tol and abs(box[3] - anchor[3]) <= tol for box in by_label[label])
               for label in required[1:]):
            return True
    return False


def capture_viewport_adjust(observation, base):
    """Exclude Xiaohe's centered floating circular scroll-to-bottom button."""
    if observation.package != PACKAGE:
        return base[1], base[3], []
    lw, lh = observation.logical_size
    blockers = []
    for node in observation.nodes:
        label = str(node.get("text") or node.get("description") or "").strip()
        if (node.get("package") != PACKAGE or not node.get("clickable")
                or label or node.get("resource_id")
                or node.get("class_name") not in ("android.view.View", "android.widget.ImageView")):
            continue
        box = node["bounds"]
        width, height = box[2] - box[0], box[3] - box[1]
        if not (lw * .075 <= width <= lw * .16 and .80 <= width / max(height, 1) <= 1.20
                and lw * .40 <= (box[0] + box[2]) / 2 <= lw * .60 and lh * .65 <= box[1] < box[3] <= lh * .92):
            continue
        physical = map_bounds(box, observation.logical_size, observation.physical_size)
        if base[1] < physical[1] < physical[3] <= base[3] + observation.physical_size[1] * .025 and base[3] - physical[3] <= observation.physical_size[1] * .12:
            blockers.append(physical)
    bottom = min([base[3], *(box[1] - observation.physical_size[1] * .004 for box in blockers)])
    return base[1], bottom, blockers


def completion_check(observation, viewport_physical, base_loading: bool) -> tuple[bool, bool, bool]:
    explicit = (not base_loading) and answer_complete_toolbar_visible(observation, viewport_physical)
    return base_loading, True, explicit


def question_bubble_from_nodes(observation, expected, viewport, content_top, mask, bubble_ocr_fn):
    """Match Xiaohe's right-aligned teal question bubble via exact XML text + verified teal pixels.

    Protects against RapidOCR simplified/traditional confusions (e.g. 减 -> 減)
    and dashed entity underlines while still requiring an unclipped teal bubble.
    """
    pw, ph = observation.physical_size
    left, top, right, bottom = map(int, viewport)
    area = mask[top:bottom, left:right]
    width, height = right - left, bottom - top
    bubbles = []
    if width > 0 and height > 0:
        rows = (area.sum(axis=1) >= width * .12) & area[:, int(width * .88):].any(axis=1)
        edges = np.diff(np.r_[False, rows, False].astype(np.int8))
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if start <= 1 or end >= height - 1 or end - start < ph * .014:
                continue
            _, xx = np.nonzero(area[start:end])
            if not len(xx) or area[start:end, xx.min():xx.max() + 1].mean() < .58:
                continue
            box = (int(xx.min()) + left, int(start + top), int(xx.max()) + left + 1, int(end + top))
            if box[1] > content_top:
                bubbles.append(box)
    if not bubbles:
        return None
    node_candidates = [
        node for node in observation.nodes
        if node.get("package") in ("", PACKAGE)
        and not node.get("focused")
        and not node.get("class_name", "").endswith("EditText")
        and exact(node.get("text") or node.get("description") or "") == expected
    ]
    for node in sorted(node_candidates, key=lambda n: n["bounds"][1], reverse=True):
        box = map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
        clamped = (max(left, int(box[0])), int(box[1]), min(right, int(box[2])), int(box[3]))
        if not (clamped[0] < clamped[2] and content_top < clamped[1] < clamped[3] < bottom):
            continue
        if box[2] < pw * .78 or clamped[3] - clamped[1] < ph * .012 or clamped[3] - clamped[1] > height * .55:
            continue
        patch_teal = mask[clamped[1]:clamped[3], clamped[0]:clamped[2]]
        if not patch_teal.size or float(patch_teal.mean()) < .40:
            continue
        enclosing = next(
            (b for b in reversed(bubbles)
             if b[0] - 8 <= clamped[0] and clamped[2] <= b[2] + 8
             and b[1] - 8 <= clamped[1] and clamped[3] <= b[3] + 8),
            None,
        )
        if enclosing is not None:
            return {
                "bounds": enclosing,
                "text_bounds": clamped,
                "method": "xiaohe_question_node_and_teal_bubble",
            }
    return None
