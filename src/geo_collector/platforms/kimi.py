"""Native Kimi / Kimi智能助手 (com.moonshot.kimichat) navigation, completion and bottom citation sheet checks."""
from __future__ import annotations

import math
import re
import time

import numpy as np

from ..device import DeviceError, map_bounds
from ..images import CaptureError
from .common import edit, exact, label_taps, nodes, tap


ID = "kimi"
PACKAGE = "com.moonshot.kimichat"
REENTER_SUPPORTED = False
ENTRY_STEP = None
SESSION_STEP_KIND = "new_session"
SUPPORTS_GUIDE_OVERLAY = False
SUPPORTS_PRODUCTS = False
NEEDS_BODY_OCR = False
USE_NAVIGATION_SETTLE = True
LATEST_BUBBLE_FIRST = True
HAS_CITATION_SHEET = True
HAS_BOTTOM_CITATION_SHEET = True
CITATION_SHEET_NEEDS_OCR = False
CITATION_SHEET_FIXED_VIEWPORT = True
COMPOSER_PLACEHOLDER_PATTERNS = ("尽管问",)
PREFER_ACCESSIBILITY_INPUT = True
ALLOW_UNFOCUSED_SEND_READBACK = True
INPUT_HINTS = ("尽管问|发送消息|输入问题",)
SEND_HINTS = ("发送讯息", "发送")
ANSWER_PAGE_ERROR = "Kimi当前不是可验证的对话页面，不能继续滚动"

_PLACEHOLDER_RE = re.compile(r"^(?:尽管问[^。！？]*|发送消息|输入问题)[…\.]*$")
_WELCOME_RE = re.compile(r"今天要和\s*Kimi\s*一起做点什么|^嗨\s+.*Kimi")
_SHEET_HEADER_RE = re.compile(r"^引用来源(?:\s*[（(]?\s*(\d+)\s*[)）]?)?$")
_REF_TRIGGER_RE = re.compile(r"^引用(?:\s*(\d+))?$")
_LOADING_STATUS_RE = re.compile(
    r"^(?:停止生成|停止回答|正在思考|思考中|深度思考中|正在搜索|联网搜索中|搜索中|正在生成|生成中|加载中|阅读网页中|正在阅读.*)$"
)
_OVERLOAD_RE = re.compile(
    r"和\s*Kimi\s*聊天的人太多了|订阅会员可进入优先队列|当前(?:排队|访问|使用)人数过多|排队人数过多"
)
_HEADER_DESCS = {"导航按钮", "开启新会话", "开启语音播报", "关闭语音播报", "更多"}
_COMPLETION_DESCS = {"read_aloud", "复制", "评价回答", "分享", "更多", "朗读", "停止朗读", "重新生成"}
_STOP_GEN_DESCS = {"停止生成", "停止回答", "停止", "取消", "中断生成", "Stop"}
_SHORTCUT_LABELS = {"新建项目", "3D Make", "PPT", "集群"}


def _label(node) -> str:
    return str(node.get("text") or node.get("description") or "").strip()


def is_placeholder_text(text: str) -> bool:
    cleaned = str(text or "").strip()
    return not cleaned or bool(_PLACEHOLDER_RE.fullmatch(cleaned))


def header_bottom_logical(observation) -> int:
    """Logical bottom Y of Kimi's floating top navigation pills (excluding frosted blur margin)."""
    lw, lh = observation.logical_size
    bottoms = []
    for node in nodes(observation):
        b = node["bounds"]
        if b[3] > lh * 0.14:
            continue
        desc = str(node.get("description") or "").strip()
        if desc in _HEADER_DESCS:
            bottoms.append(b[3])
    return max(bottoms) if bottoms else int(lh * 0.095)


def _composer_card_top_logical(observation) -> int:
    lw, lh = observation.logical_size
    edit_boxes = []
    for node in nodes(observation):
        b = node["bounds"]
        if b[1] < lh * 0.65:
            continue
        cls = node.get("class_name", "")
        lbl = _label(node)
        desc = str(node.get("description") or "").strip()
        if cls.endswith("EditText") and b[2] - b[0] >= lw * 0.40:
            edit_boxes.append(b)
        elif desc in {"更多输入方式", "切换至语音输入", "发送讯息"} and b[1] >= lh * 0.72:
            edit_boxes.append(b)
        elif _PLACEHOLDER_RE.fullmatch(lbl) and b[1] >= lh * 0.72:
            edit_boxes.append(b)
    if not edit_boxes:
        return int(lh * 0.885)
    min_edit_top = min(b[1] for b in edit_boxes)
    max_edit_bot = max(b[3] for b in edit_boxes)
    # Match the full-width rounded composer container wrapping the EditText.
    card_tops = []
    for node in nodes(observation):
        b = node["bounds"]
        if (b[0] <= lw * 0.06 and b[2] >= lw * 0.94
                and lh * 0.65 <= b[1] <= min_edit_top
                and max_edit_bot <= b[3] <= lh * 0.98
                and b[3] - b[1] <= lh * 0.16):
            card_tops.append(b[1])
    return min(card_tops) if card_tops else max(int(lh * 0.65), min_edit_top - math.ceil(lh * 0.006))


def bottom_bar_top_logical(observation) -> int:
    """Logical top Y of Kimi's bottom composer dock (and home shortcut strip when present)."""
    lw, lh = observation.logical_size
    composer_top = _composer_card_top_logical(observation)
    tops = [composer_top]
    # On the clean welcome screen, a horizontal scrollable shortcut strip (新建项目 / 3D Make / PPT / 集群)
    # sits directly above the composer. Require the full-width scrollable strip + >=2 known labels so
    # answer prose mentioning "PPT" or "集群" can never shrink the viewport.
    shortcut_nodes = [
        node["bounds"] for node in nodes(observation)
        if str(node.get("text") or "").strip() in _SHORTCUT_LABELS
        and lh * 0.76 <= node["bounds"][1] < node["bounds"][3] <= composer_top + lh * 0.01
    ]
    if len(shortcut_nodes) >= 2:
        for node in nodes(observation):
            b = node["bounds"]
            if (node.get("scrollable") and b[0] <= lw * 0.02 and b[2] >= lw * 0.98
                    and lh * 0.76 <= b[1] < b[3] <= composer_top + lh * 0.01
                    and b[3] - b[1] <= lh * 0.09):
                contained = [
                    sb for sb in shortcut_nodes
                    if b[1] - lh * 0.01 <= sb[1] < sb[3] <= b[3] + lh * 0.01
                ]
                if len(contained) >= 2:
                    tops.append(min(b[1], *(sb[1] for sb in contained)) - math.ceil(lh * 0.008))
    return min(tops)


def _has_composer(observation) -> bool:
    lw, lh = observation.logical_size
    for node in nodes(observation):
        b = node["bounds"]
        if b[1] < lh * 0.35:
            continue
        cls = node.get("class_name", "")
        lbl = _label(node)
        desc = str(node.get("description") or "").strip()
        if cls.endswith("EditText") and b[2] - b[0] >= lw * 0.45:
            return True
        if desc in {"更多输入方式", "切换至语音输入", "发送讯息"} and b[1] >= lh * 0.40:
            return True
        if _PLACEHOLDER_RE.fullmatch(lbl) and b[1] >= lh * 0.40:
            return True
    return False


def answer_ready(observation) -> bool:
    """Confirm Kimi portrait chat screen with top chrome and bottom composer."""
    if observation.package != PACKAGE:
        return False
    lw, lh = observation.logical_size
    if lw <= 0 or lh <= lw or not 1.45 <= lh / lw <= 2.8:
        return False
    if reference_sheet_state(observation, require_ocr=False) is not None:
        return False
    has_header = any(
        str(n.get("description") or "").strip() in {"导航按钮", "开启新会话", "开启语音播报", "关闭语音播报"}
        and n["bounds"][3] <= lh * 0.16
        for n in nodes(observation)
    )
    return has_header and _has_composer(observation)


def overload_error_visible(observation) -> bool:
    """Detect Kimi's peak-hour queue / resend error banner (must never count as a completed answer)."""
    if observation.package != PACKAGE:
        return False
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    has_resend = False
    has_queue_text = False
    for node in nodes(observation):
        b = node["bounds"]
        if not (top_y <= b[1] < b[3] <= bot_y + 20):
            continue
        desc = str(node.get("description") or "").strip()
        txt = str(node.get("text") or "").strip()
        if desc == "重新发送":
            has_resend = True
        if txt and _OVERLOAD_RE.search(txt):
            has_queue_text = True
    return has_resend or has_queue_text


def _completion_toolbar_nodes(observation) -> list[dict]:
    if observation.package != PACKAGE:
        return []
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    hits = []
    for node in nodes(observation):
        b = node["bounds"]
        if not (top_y <= b[1] < b[3] <= bot_y + 20):
            continue
        desc = str(node.get("description") or "").strip()
        if desc in _COMPLETION_DESCS:
            hits.append(node)
    return hits


def completion_toolbar_visible(observation) -> bool:
    """Detect Kimi's bottom answer action bar (read_aloud / 复制 / 评价回答 / 分享 / 更多)."""
    if observation.package != PACKAGE or overload_error_visible(observation):
        return False
    hits = _completion_toolbar_nodes(observation)
    if len(hits) < 3:
        return False
    # Group toolbar icons on the same horizontal row so an unrelated icon elsewhere cannot combine.
    lw, lh = observation.logical_size
    for anchor in hits:
        if str(anchor.get("description") or "").strip() != "复制":
            continue
        acy = (anchor["bounds"][1] + anchor["bounds"][3]) / 2
        row_descs = {
            str(n.get("description") or "").strip()
            for n in hits
            if abs(((n["bounds"][1] + n["bounds"][3]) / 2) - acy) <= lh * 0.03
        }
        if "复制" in row_descs and "分享" in row_descs and len(row_descs) >= 3:
            return True
    return False


def _completion_toolbar_row_y(observation) -> float | None:
    if not completion_toolbar_visible(observation):
        return None
    lh = observation.logical_size[1]
    hits = _completion_toolbar_nodes(observation)
    best_cy = None
    for anchor in hits:
        if str(anchor.get("description") or "").strip() != "复制":
            continue
        acy = (anchor["bounds"][1] + anchor["bounds"][3]) / 2
        row_descs = {
            str(n.get("description") or "").strip()
            for n in hits
            if abs(((n["bounds"][1] + n["bounds"][3]) / 2) - acy) <= lh * 0.03
        }
        if "复制" in row_descs and "分享" in row_descs and len(row_descs) >= 3:
            if best_cy is None or acy > best_cy:
                best_cy = acy
    return best_cy


def loading_visible(observation) -> bool:
    if observation.package != PACKAGE:
        return False
    lw, lh = observation.logical_size
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    for node in nodes(observation):
        b = node["bounds"]
        desc = str(node.get("description") or "").strip()
        txt = str(node.get("text") or "").strip()
        if b[1] >= lh * 0.70 and b[0] >= lw * 0.70 and (desc in _STOP_GEN_DESCS or txt in {"停止生成", "停止回答"}):
            return True
        if node.get("class_name", "").endswith("ProgressBar") and top_y <= b[1] < bot_y:
            return True
    if not completion_toolbar_visible(observation) and not overload_error_visible(observation):
        for node in nodes(observation):
            b = node["bounds"]
            txt = str(node.get("text") or "").strip()
            if top_y <= b[1] < b[3] <= bot_y and txt and _LOADING_STATUS_RE.fullmatch(txt):
                return True
    return False


def answer_complete_visible(observation) -> bool:
    return not overload_error_visible(observation) and not loading_visible(observation) and completion_toolbar_visible(observation)


def _has_existing_messages(observation) -> bool:
    if completion_toolbar_visible(observation) or overload_error_visible(observation):
        return True
    if reference_title_node(observation) is not None:
        return True
    lw, lh = observation.logical_size
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    for node in nodes(observation):
        b = node["bounds"]
        if not (top_y <= b[1] < b[3] <= bot_y):
            continue
        if node.get("class_name", "").endswith("EditText"):
            continue
        txt = str(node.get("text") or "").strip()
        if not txt:
            continue
        if _WELCOME_RE.search(txt) or txt in {"升级订阅", "内容由 AI 生成"} | _SHORTCUT_LABELS:
            continue
        # Right-aligned user question bubble (x2 >= 88%) or substantial body prose.
        if node.get("class_name") == "android.widget.TextView" and b[0] >= lw * 0.14 and b[2] >= lw * 0.88:
            return True
        if node.get("class_name") == "android.widget.TextView" and len(exact(txt)) >= 20:
            return True
    return False


def clean_session(observation, expected_draft: str | None = None) -> bool:
    if not answer_ready(observation) or loading_visible(observation) or overload_error_visible(observation):
        return False
    editor = edit(observation, ID)
    if editor is not None:
        draft = str(editor.get("text") or "")
        if not is_placeholder_text(draft) and not (expected_draft is not None and draft == expected_draft):
            return False
    if _has_existing_messages(observation):
        return False
    lh = observation.logical_size[1]
    has_new_chat_btn = any(
        str(n.get("description") or "").strip() == "开启新会话" and n["bounds"][3] <= lh * 0.16
        for n in nodes(observation)
    )
    if has_new_chat_btn:
        return False
    has_welcome = any(_WELCOME_RE.search(str(n.get("text") or "").strip()) for n in nodes(observation))
    has_voice_broadcast = any(
        str(n.get("description") or "").strip() in {"开启语音播报", "关闭语音播报"} and n["bounds"][3] <= lh * 0.16
        for n in nodes(observation)
    )
    return has_welcome or has_voice_broadcast


def floating_scroll_button_physical(observation):
    """Detect Kimi's circular JumpToBottom floating button (expanded to its clickable container)."""
    if observation.package != PACKAGE:
        return None
    lw, lh = observation.logical_size
    bot_top = bottom_bar_top_logical(observation)
    target = None
    for node in nodes(observation):
        desc = str(node.get("description") or "").strip()
        b = node["bounds"]
        if desc in {"JumpToBottom", "回到底部", "滚动到底部"} and lh * 0.55 <= b[1] < b[3] <= bot_top + lh * 0.04:
            target = b
            break
    if target is None:
        return None
    # Expand icon node to its smallest enclosing clickable FAB circle.
    containers = [
        node["bounds"] for node in nodes(observation)
        if node.get("clickable")
        and node["bounds"][0] <= target[0] and node["bounds"][1] <= target[1]
        and node["bounds"][2] >= target[2] and node["bounds"][3] >= target[3]
        and node["bounds"][2] - node["bounds"][0] <= lw * 0.22
        and node["bounds"][3] - node["bounds"][1] <= lh * 0.10
    ]
    chosen = min(containers, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), default=target)
    return map_bounds(chosen, observation.logical_size, observation.physical_size)


def reference_title_node(observation):
    """Return Kimi's bottom-toolbar '引用' trigger node when the completion toolbar is visible."""
    if observation.package != PACKAGE:
        return None
    toolbar_cy = _completion_toolbar_row_y(observation)
    if toolbar_cy is None:
        return None
    lw, lh = observation.logical_size
    for node in nodes(observation):
        if node.get("class_name") != "android.widget.TextView":
            continue
        txt = str(node.get("text") or "").strip()
        b = node["bounds"]
        if not txt or not _REF_TRIGGER_RE.fullmatch(txt):
            continue
        cy = (b[1] + b[3]) / 2
        if b[0] >= lw * 0.45 and abs(cy - toolbar_cy) <= lh * 0.03:
            return node
    return None


def reference_count(text: str | None) -> int:
    cleaned = str(text or "").strip()
    m = _SHEET_HEADER_RE.fullmatch(cleaned) or _REF_TRIGGER_RE.fullmatch(cleaned)
    return int(m.group(1)) if (m and m.group(1)) else 0


def reference_sheet_state(observation, *, require_ocr: bool = False) -> dict | None:
    """Detect Kimi's native '引用来源 N' bottom sheet and parse its XML rows directly."""
    if observation.package != PACKAGE:
        return None
    lw, lh = observation.logical_size
    pw, ph = observation.physical_size
    pkg_nodes = nodes(observation)
    header_node = None
    for node in pkg_nodes:
        txt = str(node.get("text") or "").strip()
        b = node["bounds"]
        if txt and _SHEET_HEADER_RE.fullmatch(txt) and lh * 0.08 <= b[1] <= lh * 0.72:
            header_node = node
            break
    if header_node is None:
        return None
    hb = header_node["bounds"]
    # Scrollable list container sits directly below the '引用来源 N' header.
    list_candidates = [
        node["bounds"] for node in pkg_nodes
        if node.get("scrollable")
        and node["bounds"][2] - node["bounds"][0] >= lw * 0.75
        and node["bounds"][1] >= hb[3] - lh * 0.01
        and node["bounds"][3] >= lh * 0.85
    ]
    if not list_candidates:
        return None
    list_box = min(list_candidates, key=lambda b: b[1])
    # Sheet outer modal container encloses header and list.
    sheet_candidates = [
        node["bounds"] for node in pkg_nodes
        if node["bounds"][0] <= lw * 0.03 and node["bounds"][2] >= lw * 0.97
        and lh * 0.05 <= node["bounds"][1] <= hb[1]
        and node["bounds"][3] >= list_box[3]
        and node["bounds"][3] - node["bounds"][1] >= lh * 0.30
    ]
    sheet_logical = (
        min(sheet_candidates, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        if sheet_candidates
        else (0, max(0, hb[1] - math.ceil(lh * 0.03)), lw, lh)
    )
    sheet_phys = map_bounds(sheet_logical, (lw, lh), (pw, ph))
    header_phys = map_bounds(hb, (lw, lh), (pw, ph))
    list_phys = map_bounds(list_box, (lw, lh), (pw, ph))
    left_trim = max(12, int(pw * 0.030))
    right_trim = pw - max(12, int(pw * 0.015))
    content_top = max(int(list_phys[1]), int(header_phys[3]) + int(ph * 0.012))
    # Trim bottom scroll-fade gradient (~4.7% bottom of screen) during scrolling so intermediate seams stay crisp;
    # expose full_bottom (~98.75% height, just above the gesture indicator) so the verified scroll-end frame
    # extends downward cleanly once Kimi removes the fade at the bottom of the list.
    sheet_bottom = min(int(ph * 0.953), int(sheet_phys[3]))
    full_bottom = min(int(ph * 0.9875), int(sheet_phys[3]))
    if sheet_bottom - content_top < ph * 0.20:
        return None
    viewport = (left_trim, content_top, right_trim, sheet_bottom)

    # Extract native XML rows (clickable row Views containing left title + right source domain TextViews).
    row_views = sorted(
        (
            node["bounds"] for node in pkg_nodes
            if node.get("clickable")
            and node["bounds"][0] >= list_box[0] - 8 and node["bounds"][2] <= list_box[2] + 8
            and node["bounds"][1] >= list_box[1] - 4 and node["bounds"][3] <= list_box[3] + 4
            and node["bounds"][2] - node["bounds"][0] >= lw * 0.70
            and lh * 0.025 <= node["bounds"][3] - node["bounds"][1] <= lh * 0.12
        ),
        key=lambda b: b[1],
    )
    text_nodes = [
        node for node in pkg_nodes
        if node.get("class_name") == "android.widget.TextView"
        and str(node.get("text") or "").strip()
        and node["bounds"][1] >= list_box[1] - 4 and node["bounds"][3] <= list_box[3] + 4
    ]
    rows = []
    for idx, rb in enumerate(row_views, 1):
        children = sorted(
            (
                n for n in text_nodes
                if rb[0] <= n["bounds"][0] and n["bounds"][2] <= rb[2]
                and rb[1] - 4 <= n["bounds"][1] and n["bounds"][3] <= rb[3] + 4
            ),
            key=lambda n: (n["bounds"][0], n["bounds"][1]),
        )
        if not children:
            continue
        title = str(children[0].get("text") or "").strip()
        source = str(children[1].get("text") or "").strip() if len(children) >= 2 else ""
        if title:
            rows.append({
                "index": idx,
                "title": title,
                "source": source,
                "bounds": tuple(map(int, map_bounds(rb, (lw, lh), (pw, ph)))),
            })
    header_text = str(header_node.get("text") or "").strip()
    return {
        "expanded": True,
        "sheet_bounds": tuple(map(int, sheet_phys)),
        "viewport": viewport,
        "full_bottom": full_bottom,
        "header_text": header_text,
        "header_bounds": tuple(map(int, header_phys)),
        "count": reference_count(header_text),
        "rows": rows,
        "row_indices": [r["index"] for r in rows],
        "close_method": "tap",
    }


def open(engine, task):
    current = engine.observe()
    if current.package == PACKAGE and reference_sheet_state(current, require_ocr=False) is not None:
        close_btn = next(
            (n for n in nodes(current) if str(n.get("description") or "").strip() == "关闭" and n.get("clickable")),
            None,
        )
        if close_btn is not None:
            b = close_btn["bounds"]
            engine.device.tap(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), expected_package=PACKAGE)
        else:
            engine.device.press("back", expected_package=PACKAGE)
        current = engine.observe()
    new_chat_defaults = [
        tap("description", "开启新会话"),
        *label_taps(["开启新会话", "新建对话", "新会话"]),
    ]
    engine.perform(
        "kimi.new_session",
        "进入没有旧回答的Kimi新会话首页",
        PACKAGE,
        clean_session,
        defaults=new_chat_defaults,
        hints=["开启新会话", "新会话", "新建对话"],
    )


def focus_defaults():
    return [
        tap("class_name", "android.widget.EditText"),
        tap("text", "尽管问，带图也行"),
        tap("text", "尽管问，或做个任务..."),
    ]


def send_defaults():
    return [
        tap("description", "发送讯息"),
        *label_taps(["发送讯息", "发送消息", "发送"]),
    ]


def _editor_ready(observation, question: str) -> bool:
    """Kimi Compose EditText reports focused=False even while the soft keyboard is raised."""
    if observation.package != PACKAGE:
        return False
    editor = edit(observation, ID, focused=False)
    if editor is None:
        return False
    lh = observation.logical_size[1]
    if editor.get("focused"):
        return True
    if editor["bounds"][1] < lh * 0.75:
        return True
    if exact(editor.get("text", "")) == exact(question):
        return True
    return False


def submit(engine, task):
    from ..workflow import _phase

    question = task["text"]
    observation = engine.perform(
        "kimi.focus_input",
        "聚焦唯一的Kimi问题输入框",
        PACKAGE,
        lambda current: _editor_ready(current, question),
        defaults=focus_defaults(),
        hints=INPUT_HINTS,
    )
    editor = edit(observation, ID, focused=False)
    if editor is None:
        raise DeviceError("未确认唯一的Kimi输入框，已停止输入。")
    if str(editor.get("text", "")) != question:
        engine.device.input_text(question, expected_package=PACKAGE, clear=True, prefer_accessibility=True)
        observation = engine.observe()
        editor = edit(observation, ID, focused=False)
        if editor is None or str(editor.get("text", "")) != question:
            raise DeviceError("输入后无法完整回读原题，未执行发送。")
    engine.log("question_input_verified", characters=len(question), entry_id=ID)

    def before_send():
        current = engine.observe()
        field = edit(current, ID, focused=False)
        if current.package != PACKAGE or field is None or str(field.get("text", "")) != question:
            raise DeviceError("发送前原题或输入框已变化，未执行发送。")
        _phase(engine, task, "submitting")

    confirm_started_at = [0.0]
    confirm_tried = [False]

    def post_send_check(current):
        if sent(current, task):
            return True
        if (not confirm_tried[0]
                and task.get("phase") == "submitting"
                and auto_scrolled_after_send(current, task)):
            if confirm_started_at[0] == 0.0:
                confirm_started_at[0] = time.monotonic()
            if time.monotonic() - confirm_started_at[0] >= 1.2:
                confirm_tried[0] = True
                confirmed = confirm_submission(engine, task, current)
                return sent(confirmed, task)
        return False

    engine.perform(
        "kimi.send",
        "提交已经完整回读的问题，并确认该完整问题已出现",
        PACKAGE,
        post_send_check,
        defaults=send_defaults(),
        hints=SEND_HINTS,
        risk="send",
        force=True,
        before_action=before_send,
    )
    _phase(engine, task, "submitted")


def sent(observation, task) -> bool:
    if not answer_ready(observation):
        return False
    editor = edit(observation, ID)
    if editor is not None and exact(editor.get("text", "")) == exact(task["text"]):
        return False
    if loading_visible(observation):
        return True
    from ..capture_state import answer_viewport as _vp, question_bubble
    try:
        if question_bubble(observation, task["text"], _vp(observation)) is not None:
            return True
    except CaptureError:
        pass
    return completion_toolbar_visible(observation)


def auto_scrolled_after_send(observation, task) -> bool:
    if not answer_ready(observation):
        return False
    editor = edit(observation, ID)
    if editor is not None and not is_placeholder_text(editor.get("text", "")):
        return False
    return floating_scroll_button_physical(observation) is not None or completion_toolbar_visible(observation)


def confirm_submission(engine, task, observation):
    """Read-only upward scroll when a fast/long answer already pushed the question bubble off-screen."""
    current = observation
    lw, lh = current.logical_size
    for step in range(4):
        if sent(current, task):
            return current
        engine.device.swipe((lw * 0.78, lh * 0.25), (lw * 0.78, lh * 0.72), duration=0.35, expected_package=PACKAGE)
        current = engine.observe()
        if sent(current, task):
            engine.log("kimi_submission_confirmed_by_scroll", scrolls=step + 1, replayed=False)
            return current
    return current


def can_enter_current(observation, task) -> bool:
    return False


def enter_answer(engine, task, debug=None):
    return None


def goal_check(step, task):
    if step == "kimi.new_session":
        return clean_session
    return None


def goal_for_step(step: str):
    if step == "kimi.new_session":
        return "进入没有旧回答的Kimi新会话首页", ["Kimi前台应用", "顶部导航与底部输入栏可见且无历史问答残留"]
    return None


def answer_viewport(observation, composer_bounds):
    lw, lh = observation.logical_size
    if not answer_ready(observation):
        raise CaptureError("无法从Kimi对话界面确定回答视口，拒绝猜测裁剪边界")
    # Kimi's floating top chrome casts a translucent frosted blur down to ~header_bottom + 2.5% screen height;
    # trimming below the blur keeps top-of-frame pixels crisp for seam matching while staying above y=295 bubbles.
    top = header_bottom_logical(observation) + math.ceil(lh * 0.025)
    bottom = bottom_bar_top_logical(observation) - math.ceil(lh * 0.008)
    left_rail = max(12, math.ceil(lw * 0.030))
    right_rail = max(8, min(28, math.ceil(lw * 0.018)))
    left, right = left_rail, lw - right_rail
    if not 0 <= left < right <= lw or not 0 <= top < bottom <= lh or bottom - top < lh * 0.30:
        raise CaptureError("Kimi回答视口异常，已在滚动前停止")
    return map_bounds((left, top, right, bottom), observation.logical_size, observation.physical_size)


def question_bubble_mask(r, g, b):
    """Kimi user question bubble is a neutral light-gray (#F5F5F5) right-aligned rounded card."""
    return (
        (r >= 235) & (r <= 250)
        & (g >= 235) & (g <= 250)
        & (b >= 235) & (b <= 250)
        & (np.abs(r - g) <= 5)
        & (np.abs(g - b) <= 5)
    )


def question_bubble_from_nodes(observation, expected, viewport, content_top, mask, bubble_ocr_fn):
    lw, lh = observation.logical_size
    pw, ph = observation.physical_size
    pkg_nodes = [
        node for node in observation.nodes
        if node.get("package") in ("", PACKAGE)
    ]
    node_candidates = [
        node for node in pkg_nodes
        if not node.get("class_name", "").endswith("EditText")
        and exact(node.get("text", "")) == expected
    ]
    for node in sorted(node_candidates, key=lambda n: n["bounds"][1], reverse=True):
        nb = node["bounds"]
        # Expand inner TextView to its enclosing clickable #F5F5F5 bubble container when available.
        wrappers = [
            cand["bounds"] for cand in pkg_nodes
            if cand is not node and cand.get("clickable")
            and cand["bounds"][0] <= nb[0] and cand["bounds"][1] <= nb[1]
            and cand["bounds"][2] >= nb[2] and cand["bounds"][3] >= nb[3]
            and cand["bounds"][2] >= lw * 0.88
            and cand["bounds"][3] - cand["bounds"][1] <= lh * 0.45
        ]
        chosen_logical = min(wrappers, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=nb)
        box = map_bounds(chosen_logical, (lw, lh), (pw, ph))
        clamped = (max(viewport[0], box[0]), box[1], min(viewport[2], box[2]), box[3])
        if not (clamped[0] < clamped[2] and content_top < clamped[1] < clamped[3] < viewport[3]):
            continue
        if box[2] < pw * 0.85 or clamped[3] - clamped[1] < ph * 0.014 or clamped[3] - clamped[1] > (viewport[3] - viewport[1]) * 0.55:
            continue
        patch_gray = mask[clamped[1]:clamped[3], clamped[0]:clamped[2]]
        if patch_gray.size and float(patch_gray.mean()) >= 0.40:
            return {
                "bounds": tuple(map(int, clamped)),
                "text_bounds": tuple(map(int, map_bounds(nb, (lw, lh), (pw, ph)))),
                "method": "kimi_question_node_and_gray_bubble",
            }
        lines = bubble_ocr_fn(observation, clamped)
        if lines and exact("".join(str(line.get("text") or line.get("description") or "").strip() for line in lines)) == expected:
            return {
                "bounds": tuple(map(int, clamped)),
                "text_bounds": tuple(map(int, map_bounds(nb, (lw, lh), (pw, ph)))),
                "method": "kimi_question_node_and_exact_ocr",
            }
    return None


def capture_viewport_adjust(observation, base):
    pw, ph = observation.physical_size
    top, bottom = base[1], base[3]
    blockers = []
    floating = floating_scroll_button_physical(observation)
    if floating and base[1] < floating[1] < floating[3] <= base[3] + ph * 0.05:
        blockers.append(floating)
        # Trim slightly above the circular JumpToBottom FAB to exclude its soft drop shadow.
        bottom = min(bottom, floating[1] - math.ceil(pw * 0.025))
    return top, bottom, blockers


def completion_check(observation, viewport_physical, base_loading: bool) -> tuple[bool, bool, bool]:
    if overload_error_visible(observation):
        raise CaptureError("Kimi提示当前排队人数过多（需会员优先队列或稍后重试），未生成有效回答")
    loading = base_loading or loading_visible(observation)
    complete = answer_complete_visible(observation)
    return loading, complete, complete


def citation_state(observation, viewport, expected=None):
    sheet = reference_sheet_state(observation, require_ocr=False)
    if sheet is not None:
        header_text = sheet["header_text"] or "引用来源"
        canonical = exact(header_text)
        exp_count = reference_count(expected) if expected else 0
        expected_ok = (
            expected is None
            or expected in {"引用", "引用来源"}
            or expected == canonical
            or (exp_count > 0 and sheet["count"] == exp_count)
        )
        expanded = bool(sheet["rows"]) and expected_ok
        return {
            "present": True,
            "expanded": bool(expanded),
            "mode": "sheet",
            "header": {"text": header_text, "bounds": sheet["header_bounds"] or sheet["viewport"], "canonical": canonical},
            "sheet": sheet,
            "method": "kimi_reference_sheet",
        }
    title_node = reference_title_node(observation)
    if title_node is None:
        return {"present": False, "expanded": False, "header": None}
    box = map_bounds(title_node["bounds"], observation.logical_size, observation.physical_size)
    ph = observation.physical_size[1]
    if not (viewport[1] <= box[1] < box[3] <= viewport[3] + ph * 0.03):
        return {"present": False, "expanded": False, "header": None}
    header_text = str(title_node.get("text") or "").strip()
    canonical = exact(header_text)
    return {
        "present": True,
        "expanded": False,
        "mode": "sheet_trigger",
        "header": {"text": header_text, "bounds": tuple(box), "canonical": canonical},
        "method": "kimi_reference_node",
    }


def citation_expand_spec(state):
    if state.get("method") != "kimi_reference_node":
        return None
    defaults = [
        {"actions": [{"type": "tap", "target": {
            "kind": "node",
            "attr": "text",
            "value": state["header"]["text"],
            "region": [0.45, 0.15, 0.98, 0.92],
        }}]},
        {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "text", "value": state["header"]["text"]}}]},
    ]
    return tuple(defaults), (r"^引用(?:\s*\d+)?$",)


def citation_sheet_close_spec():
    return (
        (
            tap("description", "关闭", [0.75, 0.35, 1.0, 0.70]),
            {"actions": [{"type": "back"}]},
        ),
        "关闭Kimi引用来源底栏并恢复当前回答正文页；返回原回答，不新建会话、不切换题目",
        (r"^(?:关闭|返回|close)$",),
        "tap",
    )
