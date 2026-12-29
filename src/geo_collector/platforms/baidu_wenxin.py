"""Native Baidu Wenxin Assistant / 文心助手 (com.baidu.searchbox) platform flow."""
from __future__ import annotations

import math
import re

from ..device import map_bounds
from ..images import CaptureError
from .baidu_common import (
    PACKAGE,
    WENXIN_ID,
    baidu_edit_node,
    center_ai_tab_defaults,
    combined_bubble_mask,
    detect_subentry,
    dismiss_update_installer,
    ensure_main_tabs,
    is_main_tabs_visible,
    match_question_node,
    portrait_geometry_ok,
    reuse_foreground,
    tight_region,
)
from .common import confirm_chat_submission, edit, exact, label_taps, nodes, tap


ID = WENXIN_ID
REENTER_SUPPORTED = False
ENTRY_STEP = None
SESSION_STEP_KIND = "new_session"
SUPPORTS_GUIDE_OVERLAY = False
SUPPORTS_PRODUCTS = False
NEEDS_BODY_OCR = False
DEFAULT_SWIPE_DURATION = 0.18
SWIPE_X_FRACTIONS = (0.74, 0.80)
SCROLL_END_JITTER_PX = 3
USE_NAVIGATION_SETTLE = True
LATEST_BUBBLE_FIRST = True
HAS_CITATION_SHEET = False
COMPOSER_PLACEHOLDER_PATTERNS = ("问我问题或按住说话",)
PREFER_ACCESSIBILITY_INPUT = True
ALLOW_UNFOCUSED_SEND_READBACK = True
INPUT_HINTS = ("问我问题或按住说话",)
SEND_HINTS = ("发送",)
ANSWER_PAGE_ERROR = "百度文心助手当前不是可验证的对话页面，不能继续滚动"

_LOADING_RE = re.compile(r"^(?:停止回答|停止生成|正在思考|思考中|正在生成|生成中|加载中|联网搜索中|搜索中)$")
_COMPLETION_DESCS = frozenset({"语音播报", "复制", "分享", "更多", "重答"})
_SHORTCUT_LABELS = frozenset({"对话", "AI生视频", "拍题答疑", "双12问文心", "深度思考", "AI搜索"})


def header_bottom_logical(observation) -> int:
    lw, lh = observation.logical_size
    bottoms = []
    for node in nodes(observation):
        b = node["bounds"]
        cls = str(node.get("class_name") or "")
        if cls == "android.webkit.WebView" and b[2] - b[0] >= lw * 0.90 and lh * 0.04 <= b[1] <= lh * 0.16:
            bottoms.append(b[1])
        if b[3] > lh * 0.16:
            continue
        if b[0] <= lw * 0.02 and b[2] >= lw * 0.98 and b[1] <= lh * 0.02 and b[3] >= lh * 0.05:
            bottoms.append(b[3])
        txt = str(node.get("text") or "").strip()
        desc = str(node.get("description") or "").strip()
        if txt == "文心助手" or desc in {"chatList", "aiCall", "newChat", "close"}:
            bottoms.append(b[3])
    return max(bottoms) if bottoms else int(lh * 0.085)


def bottom_bar_top_logical(observation) -> int:
    lw, lh = observation.logical_size
    tops = []
    for node in nodes(observation):
        b = node["bounds"]
        cls = str(node.get("class_name") or "")
        if cls == "android.webkit.WebView" and b[2] - b[0] >= lw * 0.90 and lh * 0.45 <= b[3] <= lh * 0.92:
            tops.append(b[3])
        if b[1] < lh * 0.65:
            continue
        txt = str(node.get("text") or "").strip()
        if txt in _SHORTCUT_LABELS:
            tops.append(max(int(lh * 0.65), b[1] - int(lh * 0.015)))
        elif cls.endswith("EditText"):
            tops.append(b[1] - int(lh * 0.02))
    return min(tops) if tops else int(lh * 0.83)


def _send_button_node(observation):
    """Locate Wenxin's blue-purple circular send arrow button (right / below-right of EditText)."""
    if observation.package != PACKAGE:
        return None
    editor = baidu_edit_node(observation)
    if editor is None:
        return None
    lw, lh = observation.logical_size
    eb = editor["bounds"]
    min_size = lw * 0.062
    max_size = lw * 0.15
    candidates = []
    for node in nodes(observation):
        if not node.get("clickable"):
            continue
        cls = str(node.get("class_name") or "")
        if cls != "android.widget.ImageView":
            continue
        b = node["bounds"]
        w, h = b[2] - b[0], b[3] - b[1]
        if not (min_size <= w <= max_size and min_size <= h <= max_size):
            continue
        if b[0] < lw * 0.82:
            continue
        if eb[1] - lh * 0.03 <= b[1] <= eb[3] + lh * 0.09:
            candidates.append(node)
    if not candidates:
        return None
    # Prefer the rightmost, bottommost icon (excludes tiny clear 'x' and mic/camera buttons).
    return max(candidates, key=lambda n: (n["bounds"][0], n["bounds"][1]))


def is_placeholder_text(observation, text: str) -> bool:
    cleaned = str(text or "").strip()
    if not cleaned or cleaned.startswith("问我问题或按住说话"):
        return True
    # Wenxin puts suggested follow-ups in the gray placeholder without showing the Send button.
    return _send_button_node(observation) is None


def answer_ready(observation) -> bool:
    if observation.package != PACKAGE or not portrait_geometry_ok(observation):
        return False
    if detect_subentry(observation) != ID:
        return False
    editor = baidu_edit_node(observation)
    if editor is None:
        return False
    lw, lh = observation.logical_size
    return editor["bounds"][1] >= lh * 0.35 and any(
        n.get("class_name") == "android.webkit.WebView" for n in nodes(observation)
    )


def loading_visible(observation) -> bool:
    if observation.package != PACKAGE:
        return False
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    for node in nodes(observation):
        b = node["bounds"]
        if not (top_y - 10 <= b[1] < b[3] <= bot_y + 20):
            continue
        if node.get("class_name", "").endswith("ProgressBar"):
            return True
        txt = str(node.get("text") or node.get("description") or "").strip()
        if txt and _LOADING_RE.fullmatch(txt):
            return True
    return False


def completion_toolbar_visible(observation) -> bool:
    """Verify Wenxin's native WebView completion toolbar (语音播报 / 复制 / 分享 / 更多 / 重答)."""
    if observation.package != PACKAGE:
        return False
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    seen = set()
    for node in nodes(observation):
        b = node["bounds"]
        if not (top_y <= b[1] < b[3] <= bot_y + 20):
            continue
        desc = str(node.get("description") or "").strip()
        if desc in _COMPLETION_DESCS and node.get("clickable"):
            seen.add(desc)
    return len(seen) >= 3 and ("复制" in seen or "重答" in seen)


def answer_complete_visible(observation) -> bool:
    return not loading_visible(observation) and completion_toolbar_visible(observation)


def _has_existing_messages(observation) -> bool:
    if completion_toolbar_visible(observation) or loading_visible(observation):
        return True
    lw, lh = observation.logical_size
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    has_welcome = False
    for node in nodes(observation):
        b = node["bounds"]
        if not (top_y <= b[1] < b[3] <= bot_y):
            continue
        txt = str(node.get("text") or "").strip()
        if not txt:
            continue
        if txt in {"使用工具", "1条新内容"} or re.match(r"^搜索全网\d+篇资料$", txt):
            return True
        if "想和我聊点什么" in txt or txt in {"问问看", "去测测", "去试试"}:
            has_welcome = True
            continue
        # Right-aligned user question bubble sits below the welcome carousel (y >= 48%)
        # with left edge indented (x1 >= 18%) and right edge near 85%..99% (never flush 100% card overflow).
        if (
            node.get("class_name") == "android.widget.TextView"
            and b[1] >= lh * 0.48
            and b[0] >= lw * 0.18
            and lw * 0.85 <= b[2] <= lw * 0.99
        ):
            return True
    return not has_welcome


def clean_session(observation, expected_draft: str | None = None) -> bool:
    if not answer_ready(observation) or loading_visible(observation):
        return False
    editor = baidu_edit_node(observation)
    if editor is not None:
        draft = str(editor.get("text") or "")
        if not is_placeholder_text(observation, draft) and not (expected_draft is not None and draft == expected_draft):
            return False
    return not _has_existing_messages(observation)


def floating_scroll_button_physical(observation):
    """Detect Wenxin's bottom-right circular scroll-to-bottom arrow button."""
    if observation.package != PACKAGE:
        return None
    lw, lh = observation.logical_size
    bot_top = bottom_bar_top_logical(observation)
    all_nodes = nodes(observation)
    # Pass 1: explicit glyph/text markers (\ue6cf or "1条新内容") always beat generic View boxes
    # (prevents mistaking the scrolled-in '重答' toolbar container for the floating scroll button).
    marker_boxes = []
    for node in all_nodes:
        b = node["bounds"]
        txt = str(node.get("text") or "").strip()
        if txt in {"\ue6cf", "1条新内容"} and b[0] >= lw * 0.80 and bot_top - lh * 0.14 <= b[1] <= bot_top + lh * 0.02:
            marker_boxes.append((
                max(0, b[0] - lw * 0.03),
                max(0, b[1] - lh * 0.02),
                min(lw, b[2] + lw * 0.03),
                min(lh, b[3] + lh * 0.02),
            ))
    if marker_boxes:
        union = [
            min(box[0] for box in marker_boxes),
            min(box[1] for box in marker_boxes),
            max(box[2] for box in marker_boxes),
            max(box[3] for box in marker_boxes),
        ]
        # Also include the circular outer View wrapper enclosing the glyph if present.
        for node in all_nodes:
            if node.get("class_name") != "android.view.View":
                continue
            b = node["bounds"]
            w, h = b[2] - b[0], b[3] - b[1]
            if (
                lw * 0.07 <= w <= lw * 0.14
                and 0.80 <= w / max(h, 1) <= 1.25
                and b[0] >= lw * 0.82
                and min(b[2], union[2]) > max(b[0], union[0])
                and min(b[3], union[3]) > max(b[1], union[1])
            ):
                union = [min(union[0], b[0]), min(union[1], b[1]), max(union[2], b[2]), max(union[3], b[3])]
        return map_bounds(tuple(union), observation.logical_size, observation.physical_size)
    # Pass 2: geometry fallback when glyph text is absent, explicitly excluding toolbar action buttons (e.g. '重答').
    toolbar_boxes = [
        n["bounds"]
        for n in all_nodes
        if str(n.get("description") or "").strip() in _COMPLETION_DESCS
    ]
    candidates = []
    for node in all_nodes:
        if node.get("class_name") != "android.view.View":
            continue
        b = node["bounds"]
        w, h = b[2] - b[0], b[3] - b[1]
        if (
            lw * 0.07 <= w <= lw * 0.14
            and 0.80 <= w / max(h, 1) <= 1.25
            and b[0] >= lw * 0.84
            and bot_top - lh * 0.10 <= b[1] < b[3] <= bot_top + lh * 0.02
        ):
            if any(
                abs(b[0] - tb[0]) <= 8 and abs(b[1] - tb[1]) <= 8
                and abs(b[2] - tb[2]) <= 8 and abs(b[3] - tb[3]) <= 8
                for tb in toolbar_boxes
            ):
                continue
            candidates.append(b)
    if candidates:
        topmost = min(candidates, key=lambda box: box[1])
        return map_bounds(topmost, observation.logical_size, observation.physical_size)
    return None


def open(engine, task):
    current = dismiss_update_installer(engine, engine.observe(), PACKAGE)
    if not answer_ready(current):
        if current.package == PACKAGE and not is_main_tabs_visible(current):
            ensure_main_tabs(engine, PACKAGE)
        engine.perform(
            "baidu-wenxin.open_entry",
            "从百度底部中间入口打开文心助手对话页",
            PACKAGE,
            answer_ready,
            defaults=center_ai_tab_defaults,
            hints=["文心助手", "百度"],
        )
    engine.perform(
        "baidu-wenxin.new_session",
        "进入没有旧回答的百度文心助手新对话页",
        PACKAGE,
        lambda obs: clean_session(obs, expected_draft=task["text"]),
        defaults=[
            tap("description", "newChat", [0.75, 0.0, 0.96, 0.16]),
            *label_taps(["新对话", "新建对话", "开启新对话"]),
        ],
        hints=["newChat|新对话|新建对话"],
    )


def focus_defaults():
    def _defaults(obs):
        ed = baidu_edit_node(obs)
        items = []
        if ed is not None:
            items.append({
                "actions": [{
                    "type": "tap",
                    "target": {
                        "kind": "node",
                        "attr": "class_name",
                        "value": "android.widget.EditText",
                        "region": tight_region(ed["bounds"], obs.logical_size, pad=0.015),
                    },
                }]
            })
        items.append(tap("text", "问我问题或按住说话"))
        items.append(tap("class_name", "android.widget.EditText", [0.0, 0.45, 1.0, 1.0]))
        return items

    return _defaults


def send_defaults():
    def _defaults(obs):
        btn = _send_button_node(obs)
        items = []
        if btn is not None:
            items.append({
                "actions": [{
                    "type": "tap",
                    "target": {
                        "kind": "node",
                        "attr": "class_name",
                        "value": "android.widget.ImageView",
                        "region": tight_region(btn["bounds"], obs.logical_size, pad=0.008),
                    },
                }]
            })
        items.extend(label_taps(["发送"]))
        return items

    return _defaults


def sent(observation, task) -> bool:
    if not answer_ready(observation):
        return False
    editor = baidu_edit_node(observation)
    if editor is not None and exact(editor.get("text", "")) == exact(task["text"]) and _send_button_node(observation) is not None:
        return False
    if loading_visible(observation):
        return True
    from ..capture_state import answer_viewport, question_bubble
    try:
        if question_bubble(observation, task["text"], answer_viewport(observation)) is not None:
            return True
    except CaptureError:
        pass
    return completion_toolbar_visible(observation)


def auto_scrolled_after_send(observation, task) -> bool:
    if not answer_ready(observation):
        return False
    editor = baidu_edit_node(observation)
    if editor is not None and not is_placeholder_text(observation, editor.get("text", "")):
        return False
    return floating_scroll_button_physical(observation) is not None or completion_toolbar_visible(observation) or any(
        str(n.get("text") or "").strip() == "使用工具" for n in nodes(observation)
    )


def confirm_submission(engine, task, observation):
    return confirm_chat_submission(engine, task, observation, ID, x=.72, top=.28, duration=.32)


def can_enter_current(observation, task) -> bool:
    return False


def enter_answer(engine, task, debug=None):
    return None


def goal_check(step, task):
    if step == "baidu-wenxin.open_entry":
        return answer_ready
    if step == "baidu-wenxin.new_session":
        return lambda obs: clean_session(obs, expected_draft=task["text"])
    return None


def goal_for_step(step: str):
    if step == "baidu-wenxin.open_entry":
        return "从百度底部中间入口打开文心助手对话页", ["百度前台应用", "顶部显示文心助手且底部文本输入框可见"]
    if step == "baidu-wenxin.new_session":
        return "进入没有旧回答的百度文心助手新对话页", ["百度前台应用", "顶部显示文心助手且正文视口无历史问答残留"]
    return None


def answer_viewport(observation, composer_bounds):
    lw, lh = observation.logical_size
    if not answer_ready(observation):
        raise CaptureError("无法从百度文心助手对话界面确定回答视口，拒绝猜测裁剪边界")
    top = header_bottom_logical(observation) + math.ceil(lh * 0.004)
    bottom = bottom_bar_top_logical(observation) - math.ceil(lh * 0.004)
    rail = max(4, min(18, math.ceil(lw * 0.010)))
    left, right = 0, lw - rail
    if not 0 <= left < right <= lw or not 0 <= top < bottom <= lh or bottom - top < lh * 0.30:
        raise CaptureError("百度文心助手回答视口异常，已在滚动前停止")
    return map_bounds((left, top, right, bottom), observation.logical_size, observation.physical_size)


def question_bubble_mask(r, g, b):
    # Wenxin right-aligned bubble: soft lavender-blue RGB ~(237, 243, 255)
    return (
        (r >= 225) & (r <= 248)
        & (g >= 232) & (g <= 252)
        & (b >= 245)
        & (b - r >= 10)
        & (g - r >= 2)
    )


def package_question_bubble_mask(r, g, b):
    """Pixel-only mask union covering all com.baidu.searchbox subentries."""
    return combined_bubble_mask(r, g, b)


def question_bubble_from_nodes(observation, expected, viewport, content_top, mask, bubble_ocr_fn):
    return match_question_node(observation, expected, viewport, content_top, mask, bubble_ocr_fn, "baidu_wenxin_question")


def capture_viewport_adjust(observation, base):
    pw, ph = observation.physical_size
    top, bottom = base[1], base[3]
    blockers = []
    floating = floating_scroll_button_physical(observation)
    if floating and base[1] < floating[1] < floating[3] <= base[3] + ph * 0.05:
        blockers.append(floating)
        bottom = min(bottom, int(floating[1]) - math.ceil(ph * 0.016))
    elif not completion_toolbar_visible(observation):
        # Conservative safety margin above the floating down-arrow position on scrolled intermediate frames.
        bottom = min(bottom, int(base[3] - ph * 0.075))
    return top, bottom, blockers


def completion_check(observation, viewport_physical, base_loading: bool) -> tuple[bool, bool, bool]:
    loading = base_loading or loading_visible(observation)
    complete = answer_complete_visible(observation)
    return loading, complete, complete


def citation_state(observation, viewport, expected=None):
    # Wenxin's tool/web references sit inside '使用工具 百度健康' without blocking body capture;
    # keep body capture clean and extract inline tool citations directly from saved XML.
    return {"present": False, "expanded": False, "header": None}
