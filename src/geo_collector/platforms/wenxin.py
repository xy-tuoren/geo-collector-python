"""Native standalone Wenxin / 文心 App (com.baidu.newapp) navigation, completion and citation sheet checks."""
from __future__ import annotations

from io import BytesIO
import math
import re

import numpy as np
from PIL import Image

from ..device import map_bounds
from ..images import CaptureError
from .baidu_common import dismiss_update_installer, portrait_geometry_ok, tight_region
from .common import confirm_chat_submission, edit, exact, label_taps, nodes, tap


ID = "wenxin"
PACKAGE = "com.baidu.newapp"
REENTER_SUPPORTED = False
ENTRY_STEP = None
SESSION_STEP_KIND = "new_session"
SUPPORTS_GUIDE_OVERLAY = False
SUPPORTS_PRODUCTS = False
NEEDS_BODY_OCR = True
DEFAULT_SWIPE_DURATION = 0.24
SWIPE_X_FRACTIONS = (0.74, 0.82)
SCROLL_END_JITTER_PX = 3
USE_NAVIGATION_SETTLE = True
LATEST_BUBBLE_FIRST = True
HAS_CITATION_SHEET = True
HAS_BOTTOM_CITATION_SHEET = True
CITATION_SHEET_NEEDS_OCR = False
CITATION_SHEET_FIXED_VIEWPORT = True
COMPOSER_PLACEHOLDER_PATTERNS = ("发消息或按住说话",)
PREFER_ACCESSIBILITY_INPUT = True
ALLOW_UNFOCUSED_SEND_READBACK = True
UNFOCUSED_EDITOR_TOP_LIMIT = .75
INPUT_HINTS = ("发消息或按住说话|输入问题|发消息",)
SEND_HINTS = ("发送",)
ANSWER_PAGE_ERROR = "文心APP当前不是可验证的对话页面，不能继续滚动"

_PLACEHOLDER_RE = re.compile(r"^(?:发消息或按住说话[^。！？]*|发消息|输入问题|问我问题或按住说话)[…\.]*$")
_WELCOME_RE = re.compile(r"^(?:Hi|嗨)[，,\s]*我是文心")
_SHEET_HEADER_RE = re.compile(r"^(?:搜索网页|参考来源|参考资料|引用来源)\s*(\d+)\s*(?:条|篇)?$")
_LOADING_OCR_RE = re.compile(
    r"^(?:正在生成中|正在思考|思考中|深度思考中|正在搜索|联网搜索中|搜索中|正在生成|生成中|加载中|停止生成|停止回答)[…\.]*$"
)
_OVERLOAD_OCR_RE = re.compile(
    r"当前(?:排队|访问|使用)人数过多|服务器繁忙|系统繁忙|网络异常|请求失败，请重试"
)
_SHORTCUT_LABELS = frozenset({"自动模式", "更多技能", "放心写", "面试辅导", "深度思考", "AI搜索", "拍题答疑"})


def _webview_node(observation):
    lw, lh = observation.logical_size
    cands = [
        n for n in nodes(observation)
        if str(n.get("class_name") or "").endswith("WebView")
        and n["bounds"][2] - n["bounds"][0] >= lw * 0.85
        and n["bounds"][3] - n["bounds"][1] >= lh * 0.22
    ]
    return max(cands, key=lambda n: (n["bounds"][2] - n["bounds"][0]) * (n["bounds"][3] - n["bounds"][1]), default=None)


def _sidebar_open(observation) -> bool:
    if observation.package != PACKAGE:
        return False
    lw, lh = observation.logical_size
    has_new_chat = any(
        str(n.get("text") or "").strip() == "新建对话"
        and n["bounds"][0] < lw * 0.60 and lh * 0.08 <= n["bounds"][1] <= lh * 0.30
        for n in nodes(observation)
    )
    if not has_new_chat:
        return False
    # When sidebar drawer is open, the WebView shifts to the far right edge (x1 >= 0.65 * lw).
    wv = _webview_node(observation)
    return wv is None or wv["bounds"][0] >= lw * 0.50


def header_bottom_logical(observation) -> int:
    lw, lh = observation.logical_size
    wv = _webview_node(observation)
    if wv is not None and lh * 0.04 <= wv["bounds"][1] <= lh * 0.16:
        return int(wv["bounds"][1])
    bottoms = []
    for node in nodes(observation):
        b = node["bounds"]
        if b[3] > lh * 0.16:
            continue
        txt = str(node.get("text") or "").strip()
        if txt in {"对话", "工作", "新对话"}:
            bottoms.append(b[3])
    return (max(bottoms) + math.ceil(lh * 0.012)) if bottoms else int(lh * 0.095)


def bottom_bar_top_logical(observation) -> int:
    lw, lh = observation.logical_size
    tops = []
    wv = _webview_node(observation)
    if wv is not None and lh * 0.35 <= wv["bounds"][3] <= lh * 0.92:
        tops.append(int(wv["bounds"][3]))
    for node in nodes(observation):
        b = node["bounds"]
        if b[1] < lh * 0.65:
            continue
        txt = str(node.get("text") or "").strip()
        if txt in _SHORTCUT_LABELS:
            tops.append(max(int(lh * 0.65), int(b[1]) - math.ceil(lh * 0.012)))
        elif node.get("class_name", "").endswith("EditText"):
            tops.append(int(b[1]) - math.ceil(lh * 0.020))
    return min(tops) if tops else int(lh * 0.82)


def _composer_right_action_nodes(observation) -> tuple[dict | None, dict | None]:
    """Return (left_of_right_btn, rightmost_btn) in the composer action cluster (x >= 70% width)."""
    editor = edit(observation, ID, focused=False)
    if editor is None:
        return None, None
    lw, lh = observation.logical_size
    eb = editor["bounds"]
    min_s, max_s = lw * 0.055, lw * 0.15
    right_btns = []
    mid_btns = []
    for node in nodes(observation):
        if not node.get("clickable"):
            continue
        cls = str(node.get("class_name") or "")
        if cls not in {"android.widget.ImageView", "android.view.View"}:
            continue
        b = node["bounds"]
        w, h = b[2] - b[0], b[3] - b[1]
        if not (min_s <= w <= max_s and min_s <= h <= max_s):
            continue
        if not (eb[1] - lh * 0.035 <= b[1] <= eb[3] + lh * 0.09):
            continue
        if b[0] >= lw * 0.82:
            right_btns.append(node)
        elif lw * 0.68 <= b[0] < lw * 0.82:
            mid_btns.append(node)
    right = max(right_btns, key=lambda n: (n["bounds"][0], 1 if n["class_name"].endswith("ImageView") else 0), default=None)
    mid = max(mid_btns, key=lambda n: (n["bounds"][0], 1 if n["class_name"].endswith("ImageView") else 0), default=None)
    return mid, right


def _send_button_node(observation):
    """Locate Wenxin App's dark circular send arrow (ImageView at bottom-right while EditText has draft)."""
    if observation.package != PACKAGE:
        return None
    editor = edit(observation, ID, focused=False)
    if editor is None:
        return None
    draft = str(editor.get("text") or "").strip()
    if not draft or _PLACEHOLDER_RE.fullmatch(draft):
        return None
    _, right = _composer_right_action_nodes(observation)
    if right is not None and right.get("class_name") == "android.widget.ImageView":
        return right
    return None


def _stop_generation_button_visible(observation) -> bool:
    """Detect Wenxin App's composer stop-generation button (rightmost slot flips View->ImageView while draft is empty)."""
    if observation.package != PACKAGE:
        return False
    editor = edit(observation, ID, focused=False)
    if editor is None:
        return False
    draft = str(editor.get("text") or "").strip()
    if draft and not _PLACEHOLDER_RE.fullmatch(draft):
        return False
    mid, right = _composer_right_action_nodes(observation)
    if right is not None and right.get("class_name") == "android.widget.ImageView":
        # When idle, rightmost is '+' (View) and left-of-it is camera (ImageView);
        # while generating, rightmost becomes stop (ImageView) and left-of-it becomes '+' (View).
        if mid is None or mid.get("class_name") != "android.widget.ImageView":
            return True
    return False


def is_placeholder_text(text: str) -> bool:
    cleaned = str(text or "").strip()
    return not cleaned or bool(_PLACEHOLDER_RE.fullmatch(cleaned))


def answer_ready(observation) -> bool:
    if observation.package != PACKAGE or not portrait_geometry_ok(observation):
        return False
    if _sidebar_open(observation) or reference_sheet_state(observation, require_ocr=False) is not None:
        return False
    editor = edit(observation, ID, focused=False)
    if editor is None:
        return False
    lh = observation.logical_size[1]
    return editor["bounds"][1] >= lh * 0.35 and _webview_node(observation) is not None


def _detect_toolbar_and_citation_visual(observation) -> tuple[tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]:
    """Visually locate Wenxin's bottom 3-pill action bar (Copy/Speak/Share) and right citation favicon pill."""
    if observation.package != PACKAGE or not getattr(observation, "png", None):
        return None, None
    try:
        im = np.asarray(Image.open(BytesIO(observation.png)).convert("RGB"))
    except Exception:
        return None, None
    ph, pw = im.shape[:2]
    if ph < 400 or pw < 200:
        return None, None
    r, g, b = im[:, :, 0].astype(np.int16), im[:, :, 1].astype(np.int16), im[:, :, 2].astype(np.int16)
    gray_pill = (
        (r >= 235) & (r <= 249)
        & (g >= 235) & (g <= 249)
        & (b >= 235) & (b <= 249)
        & (np.abs(r - g) <= 5)
        & (np.abs(g - b) <= 5)
    )
    white = (r >= 252) & (g >= 252) & (b >= 252)
    colorful = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) >= 28

    lw, lh = observation.logical_size
    top_bound = max(int(ph * 0.10), int(header_bottom_logical(observation) * ph / max(lh, 1)) + 4)
    bot_bound = min(int(ph * 0.85), int(bottom_bar_top_logical(observation) * ph / max(lh, 1)) - 4)
    if bot_bound - top_bound < int(ph * 0.08):
        return None, None

    p1 = gray_pill[top_bound:bot_bound, int(pw * 0.055):int(pw * 0.120)].mean(axis=1)
    p2 = gray_pill[top_bound:bot_bound, int(pw * 0.152):int(pw * 0.218)].mean(axis=1)
    p3 = gray_pill[top_bound:bot_bound, int(pw * 0.250):int(pw * 0.315)].mean(axis=1)
    gap_w = white[top_bound:bot_bound, int(pw * 0.37):int(pw * 0.72)].mean(axis=1)
    is_row = (p1 >= 0.45) & (p2 >= 0.45) & (p3 >= 0.45) & (gap_w >= 0.96)

    min_h = max(14, int(ph * 0.018))
    max_h = int(ph * 0.065)
    runs: list[tuple[int, int]] = []
    start = None
    for idx, flag in enumerate(is_row):
        y = top_bound + idx
        if flag and start is None:
            start = y
        elif not flag and start is not None:
            if min_h <= y - start <= max_h:
                runs.append((start, y))
            start = None
    if start is not None and min_h <= bot_bound - start <= max_h:
        runs.append((start, bot_bound))
    if not runs:
        return None, None
    ty1, ty2 = runs[-1]
    toolbar_box = (int(pw * 0.05), ty1, int(pw * 0.33), ty2)

    rx1, rx2 = int(pw * 0.75), int(pw * 0.96)
    sub_gray = gray_pill[ty1:ty2, rx1:rx2]
    sub_col = colorful[ty1:ty2, rx1:rx2]
    col_active = (sub_gray | sub_col).mean(axis=0) >= 0.30
    xs = np.where(col_active)[0]
    cit_box = None
    if xs.size >= int(pw * 0.06) and float(sub_gray.mean()) >= 0.28:
        cit_box = (rx1 + int(xs[0]), ty1, rx1 + int(xs[-1]) + 1, ty2)
    return toolbar_box, cit_box


def completion_toolbar_visible(observation) -> bool:
    if observation.package != PACKAGE or overload_error_visible(observation):
        return False
    if _stop_generation_button_visible(observation):
        return False
    tb, _ = _detect_toolbar_and_citation_visual(observation)
    return tb is not None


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
        if txt and _OVERLOAD_OCR_RE.search(txt):
            return True
    for item in getattr(observation, "texts", None) or []:
        txt = str(item.get("text") or "").strip()
        if txt and _OVERLOAD_OCR_RE.search(txt):
            return True
    return False


def loading_visible(observation) -> bool:
    if observation.package != PACKAGE:
        return False
    if _stop_generation_button_visible(observation):
        return True
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    for node in nodes(observation):
        b = node["bounds"]
        if top_y <= b[1] < bot_y and node.get("class_name", "").endswith("ProgressBar"):
            return True
    for item in getattr(observation, "texts", None) or []:
        txt = str(item.get("text") or "").strip()
        if txt and _LOADING_OCR_RE.fullmatch(txt):
            return True
    return False


def answer_complete_visible(observation) -> bool:
    return not overload_error_visible(observation) and not loading_visible(observation) and completion_toolbar_visible(observation)


def _welcome_visible(observation) -> bool:
    return any(_WELCOME_RE.search(str(n.get("text") or "").strip()) for n in nodes(observation))


def clean_session(observation, expected_draft: str | None = None) -> bool:
    if not answer_ready(observation) or loading_visible(observation) or overload_error_visible(observation):
        return False
    editor = edit(observation, ID, focused=False)
    if editor is not None:
        draft = str(editor.get("text") or "")
        if not is_placeholder_text(draft) and not (expected_draft is not None and draft == expected_draft):
            return False
    return _welcome_visible(observation)


def reference_count(text: str | None) -> int:
    m = _SHEET_HEADER_RE.fullmatch(str(text or "").strip())
    if m and m.group(1):
        return int(m.group(1))
    m2 = re.search(r"(\d+)", str(text or ""))
    return int(m2.group(1)) if m2 else 0


def reference_sheet_state(observation, *, require_ocr: bool = False) -> dict | None:
    """Detect Wenxin App's native '搜索网页N条' fixed bottom sheet with RecyclerView rows."""
    if observation.package != PACKAGE:
        return None
    lw, lh = observation.logical_size
    pw, ph = observation.physical_size
    pkg_nodes = nodes(observation)
    header_node = None
    for node in pkg_nodes:
        txt = str(node.get("text") or "").strip()
        b = node["bounds"]
        if txt and _SHEET_HEADER_RE.fullmatch(txt) and lh * 0.08 <= b[1] <= lh * 0.65:
            header_node = node
            break
    if header_node is None:
        return None
    hb = header_node["bounds"]
    rv_candidates = [
        node["bounds"] for node in pkg_nodes
        if node.get("scrollable")
        and node["bounds"][2] - node["bounds"][0] >= lw * 0.80
        and node["bounds"][1] >= hb[3] - lh * 0.01
        and node["bounds"][3] >= lh * 0.85
    ]
    if not rv_candidates:
        return None
    rv_box = min(rv_candidates, key=lambda b: b[1])
    sheet_candidates = [
        node["bounds"] for node in pkg_nodes
        if node["bounds"][0] <= lw * 0.03 and node["bounds"][2] >= lw * 0.97
        and lh * 0.05 <= node["bounds"][1] <= hb[1]
        and node["bounds"][3] >= rv_box[3]
        and node["bounds"][3] - node["bounds"][1] >= lh * 0.35
    ]
    sheet_logical = (
        min(sheet_candidates, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        if sheet_candidates
        else (0, max(0, hb[1] - math.ceil(lh * 0.025)), lw, lh)
    )
    sheet_phys = map_bounds(sheet_logical, (lw, lh), (pw, ph))
    header_phys = map_bounds(hb, (lw, lh), (pw, ph))
    rv_phys = map_bounds(rv_box, (lw, lh), (pw, ph))

    text_nodes = sorted(
        (
            node for node in pkg_nodes
            if node.get("class_name") == "android.widget.TextView"
            and str(node.get("text") or "").strip()
            and node["bounds"][0] >= rv_box[0] + lw * 0.04
            and node["bounds"][1] >= rv_box[1] - 4
            and node["bounds"][3] <= rv_box[3] + 4
        ),
        key=lambda n: n["bounds"][1],
    )
    left_trim = max(12, int(pw * 0.025))
    if text_nodes:
        min_text_left = min(tn["bounds"][0] for tn in text_nodes)
        # Wenxin's RecyclerView draws remote favicons in a dedicated left ImageView gutter
        # whose subpixel/cached bitmap decoding varies slightly across scroll positions;
        # trim strictly up to that gutter when all title TextViews sit to its right.
        favicon_rights = [
            node["bounds"][2] for node in pkg_nodes
            if node.get("class_name") == "android.widget.ImageView"
            and node["bounds"][1] >= rv_box[1] - 8 and node["bounds"][3] <= rv_box[3] + 8
            and node["bounds"][0] >= rv_box[0] and node["bounds"][2] < min_text_left
            and node["bounds"][2] - node["bounds"][0] <= lw * 0.08
            and node["bounds"][3] - node["bounds"][1] <= lh * 0.04
        ]
        if favicon_rights:
            icon_right_phys = int(round(max(favicon_rights) * pw / max(lw, 1)))
            text_left_phys = int(round(min_text_left * pw / max(lw, 1)))
            if icon_right_phys + 4 < text_left_phys:
                left_trim = max(left_trim, min(text_left_phys - 4, icon_right_phys + 4))
    right_trim = pw - max(12, int(pw * 0.020))
    content_top = max(int(rv_phys[1]), int(header_phys[3]) + int(ph * 0.008))
    sheet_bottom = min(int(ph * 0.968), int(rv_phys[3]))
    if sheet_bottom - content_top < ph * 0.20:
        return None
    viewport = (left_trim, content_top, right_trim, sheet_bottom)
    rows = []
    for idx, tn in enumerate(text_nodes, 1):
        title = str(tn.get("text") or "").strip()
        if title:
            rows.append({
                "index": idx,
                "title": title,
                "source": "",
                "bounds": tuple(map(int, map_bounds(tn["bounds"], (lw, lh), (pw, ph)))),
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


def _new_session_defaults(observation):
    """Build deterministic semantic actions to reach a clean 'Hi，我是文心' chat screen."""
    lw, lh = observation.logical_size
    items = []
    if _sidebar_open(observation):
        items.append(tap("text", "新建对话", [0.0, 0.06, 0.65, 0.35]))
        items.append(tap("text", "新建对话"))
        return items
    # Universal primary path (works identically from both '对话|工作' home chat and '新对话' chat):
    # tap top-left hamburger icon -> tap '新建对话' in sidebar (~2.5s vs top-right icon no-op on some states).
    top_left_icons = [
        n for n in nodes(observation)
        if n.get("clickable") and n.get("class_name") == "android.widget.ImageView"
        and n["bounds"][2] <= lw * 0.22 and n["bounds"][3] <= lh * 0.14
    ]
    if top_left_icons:
        hamburger = min(top_left_icons, key=lambda n: n["bounds"][0])
        items.append({
            "actions": [
                {
                    "type": "tap",
                    "target": {
                        "kind": "node",
                        "attr": "class_name",
                        "value": "android.widget.ImageView",
                        "region": tight_region(hamburger["bounds"], (lw, lh), pad=0.010),
                    },
                },
                {
                    "type": "tap",
                    "target": {"kind": "node", "attr": "text", "value": "新建对话", "region": [0.0, 0.06, 0.65, 0.35]},
                },
            ]
        })
    # Fallback in standalone '新对话' mode: top-right [new_chat_icon, speaker_mute].
    top_right_icons = sorted(
        (
            n for n in nodes(observation)
            if n.get("clickable") and n.get("class_name") == "android.widget.ImageView"
            and n["bounds"][0] >= lw * 0.72 and n["bounds"][3] <= lh * 0.14
        ),
        key=lambda n: n["bounds"][0],
    )
    if len(top_right_icons) >= 2:
        new_icon = top_right_icons[0]
        items.append({
            "actions": [{
                "type": "tap",
                "target": {
                    "kind": "node",
                    "attr": "class_name",
                    "value": "android.widget.ImageView",
                    "region": tight_region(new_icon["bounds"], (lw, lh), pad=0.008),
                },
            }]
        })
    items.extend(label_taps(["新建对话", "新对话"]))
    return items


def open(engine, task):
    current = dismiss_update_installer(engine, engine.observe(), PACKAGE)
    if current.package == PACKAGE and reference_sheet_state(current, require_ocr=False) is not None:
        engine.device.press("back", expected_package=PACKAGE)
        current = engine.observe()
    engine.perform(
        "wenxin.new_session",
        "进入没有旧回答的文心APP新对话首页",
        PACKAGE,
        lambda obs: clean_session(obs, expected_draft=task["text"]),
        defaults=_new_session_defaults,
        hints=["新建对话", "新对话", "对话"],
    )


def focus_defaults():
    def _defaults(obs):
        ed = edit(obs, ID, focused=False)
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
    editor = edit(observation, ID, focused=False)
    if editor is not None and exact(editor.get("text", "")) == exact(task["text"]) and _send_button_node(observation) is not None:
        return False
    if loading_visible(observation):
        return True
    if not _welcome_visible(observation):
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
    editor = edit(observation, ID, focused=False)
    if editor is not None and not is_placeholder_text(editor.get("text", "")):
        return False
    return not _welcome_visible(observation)


def confirm_submission(engine, task, observation):
    return confirm_chat_submission(engine, task, observation, ID)


def can_enter_current(observation, task) -> bool:
    return False


def enter_answer(engine, task, debug=None):
    return None


def goal_check(step, task):
    if step == "wenxin.new_session":
        return lambda obs: clean_session(obs, expected_draft=task["text"])
    return None


def goal_for_step(step: str):
    if step == "wenxin.new_session":
        return "进入没有旧回答的文心APP新对话首页", ["文心APP前台应用", "顶部导航与底部输入栏可见且无历史问答残留"]
    return None


def answer_viewport(observation, composer_bounds):
    lw, lh = observation.logical_size
    if not answer_ready(observation):
        raise CaptureError("无法从文心APP对话界面确定回答视口，拒绝猜测裁剪边界")
    top = header_bottom_logical(observation) + math.ceil(lh * 0.004)
    bottom = bottom_bar_top_logical(observation) - math.ceil(lh * 0.004)
    left_rail = max(8, math.ceil(lw * 0.015))
    right_rail = max(8, min(24, math.ceil(lw * 0.015)))
    left, right = left_rail, lw - right_rail
    if not 0 <= left < right <= lw or not 0 <= top < bottom <= lh or bottom - top < lh * 0.30:
        raise CaptureError("文心APP回答视口异常，已在滚动前停止")
    return map_bounds((left, top, right, bottom), observation.logical_size, observation.physical_size)


def question_bubble_mask(r, g, b):
    """Wenxin App right-aligned user question bubble: sky-blue fill ~(220, 240, 255)
    and per-line sky-blue underline ~(178, 202, 231) so multi-line questions stay contiguous."""
    fill = (
        (r >= 205) & (r <= 238)
        & (g >= 225) & (g <= 250)
        & (b >= 245)
        & (b - r >= 18)
        & (g - r >= 8)
    )
    underline = (
        (r >= 160) & (r <= 210)
        & (g >= 185) & (g <= 230)
        & (b >= 215) & (b <= 250)
        & (b - r >= 30)
        & (g - r >= 15)
    )
    return fill | underline


def capture_viewport_adjust(observation, base):
    pw, ph = observation.physical_size
    top, bottom = base[1], base[3]
    blockers = []
    # Opaque WebView renders a floating circular down-arrow at bottom-center (~7.5% above WebView bottom)
    # whenever scrolled above the answer end; exclude that band on non-terminal frames for spotless seams.
    if not completion_toolbar_visible(observation):
        bottom = min(bottom, int(base[3] - ph * 0.085))
    return top, bottom, blockers


def completion_check(observation, viewport_physical, base_loading: bool) -> tuple[bool, bool, bool]:
    if overload_error_visible(observation):
        raise CaptureError("文心APP提示当前系统繁忙或网络异常，未生成有效回答")
    loading = base_loading or loading_visible(observation)
    complete = answer_complete_visible(observation)
    return loading, complete, complete


def citation_state(observation, viewport, expected=None):
    sheet = reference_sheet_state(observation, require_ocr=False)
    if sheet is not None:
        header_text = sheet["header_text"] or "搜索网页"
        canonical = exact(header_text)
        exp_count = reference_count(expected) if expected else 0
        expected_ok = (
            expected is None
            or expected in {"搜索网页", "参考来源", "引用来源", "wenxin_citation_pill"}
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
            "method": "wenxin_reference_sheet",
        }
    tb, cit_box = _detect_toolbar_and_citation_visual(observation)
    if tb is None or cit_box is None:
        return {"present": False, "expanded": False, "header": None}
    ph = observation.physical_size[1]
    if not (viewport[1] <= cit_box[1] < cit_box[3] <= viewport[3] + ph * 0.03):
        return {"present": False, "expanded": False, "header": None}
    return {
        "present": True,
        "expanded": False,
        "mode": "sheet_trigger",
        "header": {"text": "搜索网页", "bounds": tuple(cit_box), "canonical": "wenxin_citation_pill"},
        "method": "wenxin_citation_pill",
    }


def _citation_expand_defaults(observation):
    """Locate the right-side favicon citation pill relative to the unique WebView container."""
    wv = _webview_node(observation)
    _, cit_box = _detect_toolbar_and_citation_visual(observation)
    if wv is None or cit_box is None:
        return ()
    wb_phys = map_bounds(wv["bounds"], observation.logical_size, observation.physical_size)
    ww = max(1, wb_phys[2] - wb_phys[0])
    wh = max(1, wb_phys[3] - wb_phys[1])
    cx = (cit_box[0] + cit_box[2]) / 2.0
    cy = (cit_box[1] + cit_box[3]) / 2.0
    ox = max(0.05, min(0.98, (cx - wb_phys[0]) / ww))
    oy = max(0.05, min(0.98, (cy - wb_phys[1]) / wh))
    return (
        {
            "actions": [{
                "type": "tap",
                "target": {
                    "kind": "node",
                    "attr": "class_name",
                    "value": str(wv.get("class_name") or "com.baidu.webkit.sdk.WebView"),
                    "offset": [round(ox, 4), round(oy, 4)],
                },
            }]
        },
    )


def citation_expand_spec(state):
    if state.get("method") != "wenxin_citation_pill":
        return None
    return _citation_expand_defaults, (r"^搜索网页\s*\d+\s*条$",)


def citation_sheet_close_spec():
    return (
        (
            {"actions": [{"type": "back"}]},
            tap("class_name", "android.widget.ImageView", [0.85, 0.24, 1.0, 0.34]),
        ),
        "关闭文心APP搜索网页引用底栏并恢复当前回答正文页；返回原回答，不新建会话、不切换题目",
        (r"^(?:关闭|返回|close)$",),
        "tap",
    )
