"""Native Tencent Yuanbao / 腾讯元宝 (com.tencent.hunyuan.app.chat) navigation, completion and bottom citation sheet checks."""
from __future__ import annotations

import math
import re

import numpy as np

from ..device import map_bounds
from ..images import CaptureError
from .common import confirm_chat_submission, edit, exact, label_taps, nodes, tap


ID = "yuanbao"
PACKAGE = "com.tencent.hunyuan.app.chat"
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
CITATION_SHEET_FIXED_VIEWPORT = False
COMPOSER_PLACEHOLDER_PATTERNS = ("发消息或按住说话",)
PREFER_ACCESSIBILITY_INPUT = True
ALLOW_UNFOCUSED_SEND_READBACK = True
UNFOCUSED_EDITOR_TOP_LIMIT = .75
INPUT_HINTS = ("发消息或按住说话|输入问题|发消息",)
SEND_HINTS = ("发送消息", "发送")
ANSWER_PAGE_ERROR = "腾讯元宝当前不是可验证的对话页面，不能继续滚动"

_PLACEHOLDER_RE = re.compile(r"^(?:发消息或按住说话[^。！？]*|发消息|输入问题|有问题，尽管问)[…\.]*$")
_WELCOME_RE = re.compile(r"^(?:Hi|嗨)[，,\s]+|我是(?:腾讯)?元宝")
_SHEET_HEADER_RE = re.compile(r"^引用来源(?:\s*[（(]?\s*(\d+)\s*[)）]?)?$")
_REF_TRIGGER_RE = re.compile(r"^(?:源|来源|引用(?:\s*(\d+))?|\d+\s*篇?(?:参考)?来源)$")
_LOADING_STATUS_RE = re.compile(
    r"^(?:正在搜索资料|正在思考|思考中|深度思考中|正在搜索|联网搜索中|搜索中|正在生成|生成中|加载中|阅读网页中|正在阅读.*|中断模型回复|停止生成|停止回答)$"
)
_OVERLOAD_RE = re.compile(
    r"当前(?:排队|访问|使用)人数过多|服务器繁忙|系统繁忙|请稍后再试|请求失败，请重试"
)
_TIMESTAMP_RE = re.compile(r"^\d{1,2}:\d{2}$")
_HEADER_DESCS = {
    "抽屉页入口",
    "新建对话",
    "语音通话模式入口",
    "模型回答自动朗读开关-开",
    "模型回答自动朗读开关-关",
    "临时对话模式开关-关",
    "临时对话模式开关-开",
}
_COMPLETION_DESCS = {
    "重新生成本次模型回答",
    "复制本次模型回答",
    "点赞本次模型回答",
    "点踩本次模型回答",
    "朗读该模型回答",
    "分享与模型的对话",
    "复制",
    "分享",
    "重新生成",
}
_STOP_GEN_DESCS = {"中断模型回复", "停止生成", "停止回答", "停止", "中断生成", "Stop"}
_SHORTCUT_LABELS = {"快速", "深度思考", "AI创作", "拍题答疑", "AI录音笔", "AI搜索", "混元", "DeepSeek"}
_PROMO_OR_CHROME_TEXTS = {"元宝", "内容由AI生成，注意核实", "使用AI功能，得积分兑好礼"}


def _label(node) -> str:
    return str(node.get("text") or node.get("description") or "").strip()


def _by_id(observation, suffix: str):
    target = f"{PACKAGE}:id/{suffix}"
    for node in nodes(observation):
        rid = str(node.get("resource_id") or "")
        if rid == target or rid == suffix:
            return node
    return None


def is_placeholder_text(text: str) -> bool:
    cleaned = str(text or "").strip()
    return not cleaned or bool(_PLACEHOLDER_RE.fullmatch(cleaned))


def header_bottom_logical(observation) -> int:
    """Logical bottom Y of Yuanbao's top navigation bar (including frosted blur mask)."""
    lw, lh = observation.logical_size
    for rid in ("conversation_title_bar_blur_view", "conversation_title_bar", "hy_top_app_bar_compose_view"):
        bar = _by_id(observation, rid)
        if bar is not None and lh * 0.06 <= bar["bounds"][3] <= lh * 0.18:
            return int(bar["bounds"][3])
    bottoms = []
    for node in nodes(observation):
        b = node["bounds"]
        if b[3] > lh * 0.16:
            continue
        desc = str(node.get("description") or "").strip()
        rid = str(node.get("resource_id") or "").strip()
        if desc in _HEADER_DESCS or rid == "ic_navigation_show":
            bottoms.append(b[3])
    return (max(bottoms) + math.ceil(lh * 0.016)) if bottoms else int(lh * 0.122)


def _composer_card_top_logical(observation) -> int:
    lw, lh = observation.logical_size
    for rid in ("input_panel_top_gradient_view", "cv_chat_input_container"):
        panel = _by_id(observation, rid)
        if panel is not None and lh * 0.45 <= panel["bounds"][1] <= lh * 0.92:
            return int(panel["bounds"][1])
    edit_boxes = []
    for node in nodes(observation):
        b = node["bounds"]
        if b[1] < lh * 0.45:
            continue
        cls = node.get("class_name", "")
        lbl = _label(node)
        desc = str(node.get("description") or "").strip()
        if cls.endswith("EditText") and b[2] - b[0] >= lw * 0.38:
            edit_boxes.append(b)
        elif desc in {"切换成语音输入", "发送消息", "中断模型回复", "拍照"} and b[1] >= lh * 0.45:
            edit_boxes.append(b)
        elif _PLACEHOLDER_RE.fullmatch(lbl) and b[1] >= lh * 0.45:
            edit_boxes.append(b)
    if not edit_boxes:
        return int(lh * 0.80)
    min_edit_top = min(b[1] for b in edit_boxes)
    return max(int(lh * 0.45), min_edit_top - math.ceil(lh * 0.010))


def bottom_bar_top_logical(observation) -> int:
    """Logical top Y of Yuanbao's bottom composer dock (including top fade gradient & shortcut strip)."""
    lw, lh = observation.logical_size
    composer_top = _composer_card_top_logical(observation)
    tops = [composer_top]
    shortcut_nodes = [
        node["bounds"] for node in nodes(observation)
        if (str(node.get("text") or "").strip() in _SHORTCUT_LABELS
            or str(node.get("description") or "").strip() in _SHORTCUT_LABELS)
        and lh * 0.72 <= node["bounds"][1] < node["bounds"][3] <= lh * 0.95
    ]
    if len(shortcut_nodes) >= 2:
        for node in nodes(observation):
            b = node["bounds"]
            if (node.get("scrollable") and b[0] <= lw * 0.02 and b[2] >= lw * 0.98
                    and lh * 0.72 <= b[1] < b[3] <= lh * 0.94
                    and b[3] - b[1] <= lh * 0.09):
                contained = [
                    sb for sb in shortcut_nodes
                    if b[1] - lh * 0.01 <= sb[1] < sb[3] <= b[3] + lh * 0.01
                ]
                if len(contained) >= 2:
                    tops.append(min(b[1], *(sb[1] for sb in contained)) - math.ceil(lh * 0.010))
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
        if cls.endswith("EditText") and b[2] - b[0] >= lw * 0.38:
            return True
        if desc in {"切换成语音输入", "发送消息", "中断模型回复"} and b[1] >= lh * 0.40:
            return True
        if _PLACEHOLDER_RE.fullmatch(lbl) and b[1] >= lh * 0.40:
            return True
    return False


def answer_ready(observation) -> bool:
    """Confirm Tencent Yuanbao portrait chat screen with top bar and bottom composer."""
    if observation.package != PACKAGE:
        return False
    lw, lh = observation.logical_size
    if lw <= 0 or lh <= lw or not 1.45 <= lh / lw <= 2.8:
        return False
    if reference_sheet_state(observation, require_ocr=False) is not None:
        return False
    has_header = any(
        (str(n.get("description") or "").strip() in _HEADER_DESCS
         or str(n.get("resource_id") or "").strip() == "ic_navigation_show")
        and n["bounds"][3] <= lh * 0.16
        for n in nodes(observation)
    )
    return has_header and _has_composer(observation)


def overload_error_visible(observation) -> bool:
    if observation.package != PACKAGE:
        return False
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    for node in nodes(observation):
        b = node["bounds"]
        if not (top_y <= b[1] < b[3] <= bot_y + 20):
            continue
        txt = str(node.get("text") or "").strip()
        if txt and _OVERLOAD_RE.search(txt):
            return True
    return False


def _completion_toolbar_nodes(observation) -> list[dict]:
    if observation.package != PACKAGE:
        return []
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    hits = []
    for node in nodes(observation):
        b = node["bounds"]
        if not (top_y - 10 <= b[1] < b[3] <= bot_y + 20):
            continue
        desc = str(node.get("description") or "").strip()
        if desc in _COMPLETION_DESCS:
            hits.append(node)
    return hits


def completion_toolbar_visible(observation) -> bool:
    """Detect Yuanbao's bottom answer action bar (重新生成 / 复制 / 点赞 / 点踩 / 朗读 / 分享)."""
    if observation.package != PACKAGE or overload_error_visible(observation):
        return False
    hits = _completion_toolbar_nodes(observation)
    if len(hits) < 3:
        return False
    lh = observation.logical_size[1]
    for anchor in hits:
        if str(anchor.get("description") or "").strip() not in {"复制本次模型回答", "复制"}:
            continue
        acy = (anchor["bounds"][1] + anchor["bounds"][3]) / 2
        row_descs = {
            str(n.get("description") or "").strip()
            for n in hits
            if abs(((n["bounds"][1] + n["bounds"][3]) / 2) - acy) <= lh * 0.03
        }
        has_copy = bool(row_descs & {"复制本次模型回答", "复制"})
        has_share = bool(row_descs & {"分享与模型的对话", "分享"})
        if has_copy and has_share and len(row_descs) >= 3:
            return True
    return False


def _completion_toolbar_row_y(observation) -> float | None:
    if not completion_toolbar_visible(observation):
        return None
    lh = observation.logical_size[1]
    hits = _completion_toolbar_nodes(observation)
    best_cy = None
    for anchor in hits:
        if str(anchor.get("description") or "").strip() not in {"复制本次模型回答", "复制"}:
            continue
        acy = (anchor["bounds"][1] + anchor["bounds"][3]) / 2
        row_descs = {
            str(n.get("description") or "").strip()
            for n in hits
            if abs(((n["bounds"][1] + n["bounds"][3]) / 2) - acy) <= lh * 0.03
        }
        if (row_descs & {"复制本次模型回答", "复制"}) and (row_descs & {"分享与模型的对话", "分享"}) and len(row_descs) >= 3:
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
        if b[1] >= lh * 0.45 and b[0] >= lw * 0.70 and (desc in _STOP_GEN_DESCS or txt in {"中断模型回复", "停止生成", "停止回答"}):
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
    if reference_title_node(observation) is not None or floating_scroll_button_physical(observation) is not None:
        return True
    lw, lh = observation.logical_size
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    has_welcome = any(_WELCOME_RE.search(str(n.get("text") or "").strip()) for n in nodes(observation))
    for node in nodes(observation):
        b = node["bounds"]
        if not (top_y <= b[1] < b[3] <= bot_y):
            continue
        if node.get("class_name", "").endswith("EditText"):
            continue
        txt = str(node.get("text") or "").strip()
        if not txt:
            continue
        if _WELCOME_RE.search(txt) or txt in _PROMO_OR_CHROME_TEXTS | _SHORTCUT_LABELS or _TIMESTAMP_RE.fullmatch(txt):
            continue
        # Right-aligned user question bubble (x2 >= 86%) or substantial answer prose.
        if node.get("class_name") == "android.widget.TextView" and b[0] >= lw * 0.14 and b[2] >= lw * 0.86:
            return True
        # Ignore short home suggestion pills below "Hi，用户xxx" on the welcome screen.
        if node.get("class_name") == "android.widget.TextView" and len(exact(txt)) >= (36 if has_welcome else 20):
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
        str(n.get("description") or "").strip() == "新建对话" and n["bounds"][3] <= lh * 0.16
        for n in nodes(observation)
    )
    if has_new_chat_btn:
        return False
    has_welcome = any(_WELCOME_RE.search(str(n.get("text") or "").strip()) for n in nodes(observation))
    has_temp_toggle = any(
        str(n.get("description") or "").strip() in {"临时对话模式开关-关", "临时对话模式开关-开"}
        and n["bounds"][3] <= lh * 0.16
        for n in nodes(observation)
    )
    return has_welcome or has_temp_toggle


def floating_scroll_button_physical(observation):
    """Detect Yuanbao's circular '滚动到底部' floating arrow container."""
    if observation.package != PACKAGE:
        return None
    lw, lh = observation.logical_size
    bot_top = bottom_bar_top_logical(observation)
    container = _by_id(observation, "compose_chat_list_arrow_down_container")
    if container is not None:
        b = container["bounds"]
        if lh * 0.55 <= b[1] < b[3] <= bot_top + lh * 0.08 and b[2] - b[0] <= lw * 0.30:
            return map_bounds(b, observation.logical_size, observation.physical_size)
    for node in nodes(observation):
        desc = str(node.get("description") or "").strip()
        b = node["bounds"]
        if desc in {"滚动到底部", "回到底部"} and lh * 0.55 <= b[1] < b[3] <= bot_top + lh * 0.08:
            return map_bounds(b, observation.logical_size, observation.physical_size)
    return None


def reference_title_node(observation):
    """Return Yuanbao's bottom-toolbar '源' trigger node when the completion toolbar is visible."""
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
        if b[0] >= lw * 0.55 and abs(cy - toolbar_cy) <= lh * 0.035:
            return node
    return None


def reference_count(text: str | None) -> int:
    cleaned = str(text or "").strip()
    m = _SHEET_HEADER_RE.fullmatch(cleaned)
    if m and m.group(1):
        return int(m.group(1))
    m2 = re.search(r"(\d+)", cleaned)
    return int(m2.group(1)) if m2 else 0


def reference_sheet_state(observation, *, require_ocr: bool = False) -> dict | None:
    """Detect Yuanbao's native '引用来源 N' bottom sheet (half or expanded full height) and parse XML cards."""
    if observation.package != PACKAGE:
        return None
    lw, lh = observation.logical_size
    pw, ph = observation.physical_size
    pkg_nodes = nodes(observation)
    header_node = None
    for node in pkg_nodes:
        txt = str(node.get("text") or "").strip()
        b = node["bounds"]
        if txt and _SHEET_HEADER_RE.fullmatch(txt) and lh * 0.04 <= b[1] <= lh * 0.72:
            header_node = node
            break
    if header_node is None:
        return None
    hb = header_node["bounds"]
    list_candidates = [
        node["bounds"] for node in pkg_nodes
        if node.get("scrollable")
        and node["bounds"][2] - node["bounds"][0] >= lw * 0.75
        and node["bounds"][1] >= hb[1]
        and node["bounds"][3] >= lh * 0.85
    ]
    if not list_candidates:
        return None
    list_box = min(list_candidates, key=lambda b: b[1])
    sheet_candidates = [
        node["bounds"] for node in pkg_nodes
        if node["bounds"][0] <= lw * 0.03 and node["bounds"][2] >= lw * 0.97
        and lh * 0.02 <= node["bounds"][1] <= hb[1]
        and node["bounds"][3] >= list_box[3]
        and node["bounds"][3] - node["bounds"][1] >= lh * 0.30
    ]
    sheet_logical = (
        min(sheet_candidates, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        if sheet_candidates
        else (0, max(0, hb[1] - math.ceil(lh * 0.04)), lw, lh)
    )
    sheet_phys = map_bounds(sheet_logical, (lw, lh), (pw, ph))
    header_phys = map_bounds(hb, (lw, lh), (pw, ph))
    list_phys = map_bounds(list_box, (lw, lh), (pw, ph))
    left_trim = max(12, int(pw * 0.025))
    right_trim = pw - max(12, int(pw * 0.020))
    content_top = max(int(list_phys[1]), int(header_phys[3]) + int(ph * 0.004))
    sheet_bottom = min(int(ph * 0.968), int(list_phys[3]))
    if sheet_bottom - content_top < ph * 0.20:
        return None
    viewport = (left_trim, content_top, right_trim, sheet_bottom)

    # Yuanbao renders each citation card as an outer full-width clickable row wrapping an inner padded clickable card
    # (`x1≈55..1025`, height ~216px) containing 2–3 TextViews: [source, title, (snippet)].
    raw_cards = [
        node["bounds"] for node in pkg_nodes
        if node.get("clickable")
        and node["bounds"][0] >= list_box[0] - 8 and node["bounds"][2] <= list_box[2] + 8
        and node["bounds"][1] >= list_box[1] - 4 and node["bounds"][3] <= list_box[3] + 4
        and node["bounds"][2] - node["bounds"][0] >= lw * 0.70
        and lh * 0.035 <= node["bounds"][3] - node["bounds"][1] <= lh * 0.25
    ]
    # Keep innermost non-wrapping card containers so outer/inner clickable wrappers don't double-count rows.
    inner_cards = [
        rb for rb in raw_cards
        if not any(
            other != rb
            and rb[0] <= other[0] and rb[1] <= other[1]
            and rb[2] >= other[2] and rb[3] >= other[3]
            for other in raw_cards
        )
    ]
    inner_cards.sort(key=lambda b: b[1])

    text_nodes = [
        node for node in pkg_nodes
        if node.get("class_name") == "android.widget.TextView"
        and str(node.get("text") or "").strip()
        and node["bounds"][1] >= list_box[1] - 4 and node["bounds"][3] <= list_box[3] + 4
    ]
    top_clipped = False
    rows = []
    for rb in inner_cards:
        children = sorted(
            (
                n for n in text_nodes
                if rb[0] - 4 <= n["bounds"][0] and n["bounds"][2] <= rb[2] + 4
                and rb[1] - 4 <= n["bounds"][1] and n["bounds"][3] <= rb[3] + 4
            ),
            key=lambda n: (n["bounds"][1], n["bounds"][0]),
        )
        if not children:
            continue
        # Detect a top-clipped remnant of row 1 after half->full expansion so capture.py keeps intact frame 1.
        if not rows and rb[1] <= list_box[1] + lh * 0.01 and (len(children) < 2 or rb[3] - rb[1] < lh * 0.075):
            top_clipped = True
            continue
        if len(children) >= 2:
            source = str(children[0].get("text") or "").replace("\ufffd", "·").strip()
            title = str(children[1].get("text") or "").strip()
        else:
            source = ""
            title = str(children[0].get("text") or "").strip()
        if title:
            rows.append({
                "index": len(rows) + (2 if top_clipped else 1),
                "title": title,
                "source": source,
                "bounds": tuple(map(int, map_bounds(rb, (lw, lh), (pw, ph)))),
            })
    if not rows and inner_cards:
        # Fallback if all visible cards had only 1 text node (e.g. clipped view)
        for rb in inner_cards:
            children = sorted(
                (
                    n for n in text_nodes
                    if rb[0] - 4 <= n["bounds"][0] and n["bounds"][2] <= rb[2] + 4
                    and rb[1] - 4 <= n["bounds"][1] and n["bounds"][3] <= rb[3] + 4
                ),
                key=lambda n: (n["bounds"][1], n["bounds"][0]),
            )
            if children:
                rows.append({
                    "index": len(rows) + 2,
                    "title": str(children[0].get("text") or "").strip(),
                    "source": "",
                    "bounds": tuple(map(int, map_bounds(rb, (lw, lh), (pw, ph)))),
                })

    header_text = str(header_node.get("text") or "").strip()
    return {
        "expanded": True,
        "sheet_bounds": tuple(map(int, sheet_phys)),
        "viewport": viewport,
        "header_text": header_text,
        "header_bounds": tuple(map(int, header_phys)),
        "count": reference_count(header_text),
        "rows": rows,
        "row_indices": [r["index"] for r in rows],
        "close_method": "back",
    }


def open(engine, task):
    current = engine.observe()
    for _ in range(2):
        if current.package == PACKAGE and reference_sheet_state(current, require_ocr=False) is not None:
            engine.device.press("back", expected_package=PACKAGE)
            current = engine.observe()
        else:
            break
    new_chat_defaults = [
        tap("description", "新建对话", [0.75, 0.0, 1.0, 0.16]),
        tap("description", "新建对话"),
        *label_taps(["新建对话", "开启新会话", "新对话"]),
    ]
    engine.perform(
        "yuanbao.new_session",
        "进入没有旧回答的腾讯元宝新对话首页",
        PACKAGE,
        clean_session,
        defaults=new_chat_defaults,
        hints=["新建对话", "新对话", "开启新会话"],
    )


def focus_defaults():
    return [
        tap("class_name", "android.widget.EditText", [0.05, 0.45, 0.90, 0.98]),
        tap("description", "发消息或按住说话..."),
        tap("class_name", "android.widget.EditText"),
    ]


def send_defaults():
    return [
        tap("description", "发送消息"),
        *label_taps(["发送消息", "发送讯息", "发送"]),
    ]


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
    return confirm_chat_submission(engine, task, observation, ID)


def can_enter_current(observation, task) -> bool:
    return False


def enter_answer(engine, task, debug=None):
    return None


def goal_check(step, task):
    if step == "yuanbao.new_session":
        return clean_session
    return None


def goal_for_step(step: str):
    if step == "yuanbao.new_session":
        return "进入没有旧回答的腾讯元宝新对话首页", ["腾讯元宝前台应用", "顶部导航与底部输入栏可见且无历史问答残留"]
    return None


def answer_viewport(observation, composer_bounds):
    lw, lh = observation.logical_size
    if not answer_ready(observation):
        raise CaptureError("无法从腾讯元宝对话界面确定回答视口，拒绝猜测裁剪边界")
    # Trim below conversation_title_bar_blur_view (~292px + 2.2% frosted feathering) so top-of-frame pixels stay 100% crisp for seams.
    top = header_bottom_logical(observation) + math.ceil(lh * 0.022)
    bottom = bottom_bar_top_logical(observation) - math.ceil(lh * 0.004)
    left_rail = max(12, math.ceil(lw * 0.025))
    right_rail = max(8, min(28, math.ceil(lw * 0.018)))
    left, right = left_rail, lw - right_rail
    if not 0 <= left < right <= lw or not 0 <= top < bottom <= lh or bottom - top < lh * 0.30:
        raise CaptureError("腾讯元宝回答视口异常，已在滚动前停止")
    return map_bounds((left, top, right, bottom), observation.logical_size, observation.physical_size)


def question_bubble_mask(r, g, b):
    """Yuanbao user question bubble is a neutral light-gray (#F1F1F1) right-aligned rounded card."""
    return (
        (r >= 232) & (r <= 248)
        & (g >= 232) & (g <= 248)
        & (b >= 232) & (b <= 248)
        & (np.abs(r - g) <= 6)
        & (np.abs(g - b) <= 6)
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
        wrappers = [
            cand["bounds"] for cand in pkg_nodes
            if cand is not node and cand.get("clickable")
            and cand["bounds"][0] <= nb[0] and cand["bounds"][1] <= nb[1]
            and cand["bounds"][2] >= nb[2] and cand["bounds"][3] >= nb[3]
            and cand["bounds"][2] >= lw * 0.86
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
        if patch_gray.size and float(patch_gray.mean()) >= 0.35:
            return {
                "bounds": tuple(map(int, clamped)),
                "text_bounds": tuple(map(int, map_bounds(nb, (lw, lh), (pw, ph)))),
                "method": "yuanbao_question_node_and_gray_bubble",
            }
        lines = bubble_ocr_fn(observation, clamped)
        if lines and exact("".join(str(line.get("text") or line.get("description") or "").strip() for line in lines)) == expected:
            return {
                "bounds": tuple(map(int, clamped)),
                "text_bounds": tuple(map(int, map_bounds(nb, (lw, lh), (pw, ph)))),
                "method": "yuanbao_question_node_and_exact_ocr",
            }
    return None


def capture_viewport_adjust(observation, base):
    pw, ph = observation.physical_size
    top, bottom = base[1], base[3]
    blockers = []
    floating = floating_scroll_button_physical(observation)
    if floating and base[1] < floating[1] < floating[3] <= base[3] + ph * 0.08:
        blockers.append(floating)
        bottom = min(bottom, floating[1] - math.ceil(pw * 0.015))
    return top, bottom, blockers


def completion_check(observation, viewport_physical, base_loading: bool) -> tuple[bool, bool, bool]:
    if overload_error_visible(observation):
        raise CaptureError("腾讯元宝提示当前系统繁忙或人数过多，未生成有效回答")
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
            or expected in {"源", "来源", "引用", "引用来源"}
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
            "method": "yuanbao_reference_sheet",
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
        "method": "yuanbao_reference_node",
    }


def citation_expand_spec(state):
    if state.get("method") != "yuanbao_reference_node":
        return None
    defaults = [
        {"actions": [{"type": "tap", "target": {
            "kind": "node",
            "attr": "text",
            "value": state["header"]["text"],
            "region": [0.55, 0.12, 1.0, 0.92],
        }}]},
        {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "text", "value": state["header"]["text"]}}]},
    ]
    return tuple(defaults), (r"^(?:源|来源|引用(?:\s*\d+)?|\d+\s*篇?(?:参考)?来源)$",)


def _close_sheet_defaults(observation):
    """Choose 2 Back presses for a full-expanded sheet and 1 Back press for a half-expanded sheet."""
    sheet = reference_sheet_state(observation, require_ocr=False)
    ph = observation.physical_size[1]
    if sheet is not None and sheet["sheet_bounds"][1] < ph * 0.25:
        return (
            {"actions": [{"type": "back"}, {"type": "back"}]},
            {"actions": [{"type": "back"}]},
        )
    return (
        {"actions": [{"type": "back"}]},
        {"actions": [{"type": "back"}]},
    )


def citation_sheet_close_spec():
    return (
        _close_sheet_defaults,
        "关闭腾讯元宝引用来源底栏并恢复当前回答正文页；返回原回答，不新建会话、不切换题目",
        (r"^(?:关闭|返回|close)$",),
        "tap",
    )
