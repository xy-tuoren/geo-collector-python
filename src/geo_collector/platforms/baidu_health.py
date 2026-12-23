"""Native Baidu Health / 文心健康管家 (com.baidu.searchbox) platform flow."""
from __future__ import annotations

import math
import re

import numpy as np

from ..device import map_bounds
from ..images import CaptureError, _image
from .baidu_common import (
    HEALTH_ID,
    PACKAGE,
    baidu_edit_node,
    detect_subentry,
    dismiss_update_installer,
    ensure_main_tabs,
    is_main_tabs_visible,
    match_question_node,
    portrait_geometry_ok,
    reuse_foreground,
    tight_region,
)
from .common import exact, label_taps, nodes, tap


ID = HEALTH_ID
REENTER_SUPPORTED = False
ENTRY_STEP = None
SESSION_STEP_KIND = "new_session"
SUPPORTS_GUIDE_OVERLAY = False
SUPPORTS_PRODUCTS = False
NEEDS_BODY_OCR = False
DEFAULT_SWIPE_DURATION = 0.14
SCROLL_END_JITTER_PX = 3
# Stay in the pure-white left card gutter (x ~55..61px on 1080px, safely inside MIUI edge-back
# threshold yet strictly left of tables, pills, and floating arrows that trigger WebView popovers).
SWIPE_X_FRACTIONS = (0.020, 0.026)
USE_NAVIGATION_SETTLE = True
LATEST_BUBBLE_FIRST = True
HAS_CITATION_SHEET = True
CITATION_SHEET_NEEDS_OCR = True
CITATION_SHEET_FIXED_VIEWPORT = True
COMPOSER_PLACEHOLDER_PATTERNS = ("发消息或按住说话", "可以问我任何问题")
PREFER_ACCESSIBILITY_INPUT = True
ALLOW_UNFOCUSED_SEND_READBACK = True
INPUT_HINTS = ("发消息或按住说话", "可以问我任何问题")
SEND_HINTS = ("发送",)
ANSWER_PAGE_ERROR = "百度健康（文心健康管家）当前不是可验证的对话页面，不能继续滚动"

_PLACEHOLDER_RE = re.compile(r"^(?:发消息或按住说话|可以问我任何问题|有什么健康问题尽管问我|发消息|发送消息|输入问题)[…\.]*$")
_LOADING_RE = re.compile(r"^(?:停止回答|停止生成|正在思考|思考中|正在生成|生成中|加载中|联网搜索中|搜索中)$")
_REF_TITLE_RE = re.compile(r"^参考\s*(\d+)\s*篇(?:权威)?(?:文献|资料|指南|共识|医学文献|临床指南|药品说明书?)$")
_SHEET_HEADER_RE = re.compile(r"^参考(?:资料|来源|文献)(?:\s*[（(]\s*(\d+)\s*[)）])?$")
_COUNTDOWN_BADGE_RE = re.compile(r"^限时优惠\s*\d{2}:\d{2}:\d{2}$")
_SHORTCUT_LABELS = frozenset({"问真人医生", "拍视频", "答题得现金", "涨知识领福利", "报告解读", "查疾病"})


def is_placeholder_text(text: str) -> bool:
    cleaned = str(text or "").strip()
    return not cleaned or bool(_PLACEHOLDER_RE.fullmatch(cleaned))


def header_bottom_logical(observation) -> int:
    lw, lh = observation.logical_size
    bottoms = []
    for node in nodes(observation):
        b = node["bounds"]
        if b[3] > lh * 0.16:
            continue
        if b[0] <= lw * 0.02 and b[2] >= lw * 0.98 and b[1] <= lh * 0.02 and b[3] >= lh * 0.05:
            bottoms.append(b[3])
        txt = str(node.get("text") or "").strip()
        desc = str(node.get("description") or "").strip()
        if txt in {"文心健康管家", "内容由AI生成"} or desc in {"chatList", "close"}:
            bottoms.append(b[3])
    return max(bottoms) if bottoms else int(lh * 0.085)


def bottom_bar_top_logical(observation) -> int:
    lw, lh = observation.logical_size
    tops = []
    for node in nodes(observation):
        b = node["bounds"]
        if b[1] < lh * 0.65:
            continue
        cls = str(node.get("class_name") or "")
        txt = str(node.get("text") or "").strip()
        if txt in _SHORTCUT_LABELS and node.get("clickable"):
            tops.append(max(int(lh * 0.65), b[1] - int(lh * 0.015)))
        elif cls.endswith("EditText"):
            tops.append(b[1] - int(lh * 0.02))
    return min(tops) if tops else int(lh * 0.84)


_HEALTH_CHAT_ENTRY_RE = re.compile(r"(?:有(?:什么)?健康问题|问管家|问文心健康管家)")


def health_tab_ready(observation) -> bool:
    """True when Baidu MainActivity is on the 百度健康 / 我的健康中心 tab with the '问管家' search entry visible."""
    if observation.package != PACKAGE:
        return False
    lw, lh = observation.logical_size
    for node in nodes(observation):
        txt = str(node.get("text") or "").strip()
        b = node["bounds"]
        if txt and _HEALTH_CHAT_ENTRY_RE.search(txt) and lh * 0.18 <= b[1] <= lh * 0.88:
            return True
    return False


def _open_health_chat_defaults(observation) -> list[dict]:
    lw, lh = observation.logical_size
    defaults = []
    input_like = []
    other_like = []
    for node in nodes(observation):
        txt = str(node.get("text") or "").strip()
        b = node["bounds"]
        if not txt or not (lh * 0.18 <= b[1] <= lh * 0.88):
            continue
        if "健康问题" in txt or txt == "问管家":
            input_like.append((txt, b))
        elif _HEALTH_CHAT_ENTRY_RE.search(txt):
            other_like.append((txt, b))
    for txt, b in [*input_like, *other_like]:
        defaults.append({
            "actions": [{
                "type": "tap",
                "target": {"kind": "node", "attr": "text", "value": txt, "region": tight_region(b, (lw, lh), pad=0.02)},
            }]
        })
    defaults.append({
        "actions": [{
            "type": "tap",
            "target": {"kind": "ocr", "pattern": "问管家|有(?:什么)?健康问题", "region": [0.0, 0.18, 1.0, 0.88]},
        }]
    })
    return defaults


def _new_chat_button_node(observation):
    """Locate 文心健康管家's top-right new-chat icon immediately to the left of 'close'."""
    if observation.package != PACKAGE:
        return None
    lw, lh = observation.logical_size
    close_x1 = lw * 0.90
    for node in nodes(observation):
        if str(node.get("description") or "").strip() == "close" and node["bounds"][3] <= lh * 0.16:
            close_x1 = min(close_x1, node["bounds"][0])
    candidates = []
    for node in nodes(observation):
        if not node.get("clickable") or node.get("class_name") != "android.widget.ImageView":
            continue
        b = node["bounds"]
        if b[3] > lh * 0.14 or b[0] < lw * 0.76 or b[2] >= close_x1:
            continue
        w, h = b[2] - b[0], b[3] - b[1]
        if lw * 0.03 <= w <= lw * 0.10 and lw * 0.03 <= h <= lw * 0.10:
            candidates.append(node)
    if not candidates:
        return None
    # Rightmost icon immediately left of 'close' (left icon is folder/archive, right icon is chat+ new session).
    return max(candidates, key=lambda n: n["bounds"][0])


def _new_chat_defaults(observation) -> list[dict]:
    defaults = []
    btn = _new_chat_button_node(observation)
    if btn is not None:
        defaults.append({
            "actions": [{
                "type": "tap",
                "target": {
                    "kind": "node",
                    "attr": "class_name",
                    "value": "android.widget.ImageView",
                    "region": tight_region(btn["bounds"], observation.logical_size, pad=0.008),
                },
            }]
        })
    defaults.append(tap("description", "newChat", [0.75, 0.0, 0.96, 0.16]))
    defaults.extend(label_taps(["新对话", "新建对话", "开启新会话"]))
    return defaults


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


def _send_text_button_visible(observation) -> bool:
    lw, lh = observation.logical_size
    for node in nodes(observation):
        if node.get("clickable") and str(node.get("text") or "").strip() == "发送" and node["bounds"][0] >= lw * 0.72:
            return True
    return False


def _send_button_node(observation):
    """Locate 文心健康管家's circular send icon button on 2-row composers when draft text is present."""
    if observation.package != PACKAGE:
        return None
    editor = baidu_edit_node(observation)
    if editor is None or is_placeholder_text(editor.get("text", "")):
        return None
    lw, lh = observation.logical_size
    eb = editor["bounds"]
    min_size = lw * 0.055
    max_size = lw * 0.15
    candidates = []
    for node in nodes(observation):
        if not node.get("clickable") or node.get("class_name") != "android.widget.ImageView":
            continue
        b = node["bounds"]
        w, h = b[2] - b[0], b[3] - b[1]
        if not (min_size <= w <= max_size and min_size <= h <= max_size):
            continue
        if b[0] < lw * 0.80:
            continue
        if eb[1] - lh * 0.03 <= b[1] <= eb[3] + lh * 0.10:
            candidates.append(node)
    if not candidates:
        return None
    return max(candidates, key=lambda n: (n["bounds"][0], n["bounds"][1]))


def loading_visible(observation) -> bool:
    """Detect active streaming via the single teal stop button replacing voice+camera, or explicit loading text."""
    if observation.package != PACKAGE:
        return False
    lw, lh = observation.logical_size
    editor = baidu_edit_node(observation)
    if editor is not None and editor["bounds"][1] >= lh * 0.78 and not _send_text_button_visible(observation):
        eb = editor["bounds"]
        same_row_bounds = {
            tuple(n["bounds"])
            for n in nodes(observation)
            if n.get("clickable")
            and n.get("class_name") == "android.widget.ImageView"
            and n["bounds"][0] >= eb[2] - lw * 0.02
            and abs(((n["bounds"][1] + n["bounds"][3]) / 2) - ((eb[1] + eb[3]) / 2)) <= lh * 0.025
        }
        # Legacy 1-row idle dock has 2 icons (voice + camera) with EditText ending around 77% width;
        # active generation replaces them with 1 single teal stop circle and EditText widens to ~86%.
        if len(same_row_bounds) == 1 and eb[2] >= lw * 0.82:
            return True
        # Dec-15 2-row composer places action icons directly below EditText: idle has 2 right icons (voice + camera),
        # active generation replaces them with 1 stop icon while draft is empty/placeholder.
        if is_placeholder_text(editor.get("text", "")):
            below_row_bounds = {
                tuple(n["bounds"])
                for n in nodes(observation)
                if n.get("clickable")
                and n.get("class_name") == "android.widget.ImageView"
                and n["bounds"][0] >= lw * 0.74
                and eb[3] <= n["bounds"][1] <= eb[3] + lh * 0.06
            }
            if len(below_row_bounds) == 1:
                return True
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
    """Detect 文心健康管家's answer-card footer action bar (legacy shareNew or 15.89 tbLeft/more/butlerIcon)."""
    if observation.package != PACKAGE:
        return False
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    seen = set()
    seen_rids = set()
    for node in nodes(observation):
        b = node["bounds"]
        if not (top_y <= b[1] < b[3] <= bot_y):
            continue
        txt = str(node.get("text") or "").strip()
        rid = str(node.get("resource_id") or "").rsplit("/", 1)[-1]
        if txt in {"shareNew", "more", "butlerIcon", "问真人医生"}:
            seen.add(txt)
        if rid.startswith(("tbLeft_", "tbRight_", "tbMoreEntry_")):
            seen_rids.add(rid.split("_", 1)[0])
    if "shareNew" in seen and bool({"more", "butlerIcon", "问真人医生"} & seen):
        return True
    if "more" in seen and bool({"butlerIcon", "问真人医生"} & seen):
        return True
    return {"tbLeft", "tbRight"}.issubset(seen_rids)


def answer_complete_visible(observation) -> bool:
    return not loading_visible(observation) and completion_toolbar_visible(observation)


def reference_title_node(observation):
    if observation.package != PACKAGE:
        return None
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    for node in nodes(observation):
        b = node["bounds"]
        if not (top_y <= b[1] < b[3] <= bot_y):
            continue
        txt = str(node.get("text") or "").strip()
        if txt and _REF_TITLE_RE.fullmatch(txt):
            return node
    return None


def reference_count(text: str | None) -> int:
    cleaned = str(text or "").strip()
    m = _REF_TITLE_RE.fullmatch(cleaned) or _SHEET_HEADER_RE.fullmatch(cleaned)
    return int(m.group(1)) if (m and m.group(1)) else 0


def _detect_sheet_top_physical(observation) -> int | None:
    """Find the dim-to-white top edge of 文心健康管家's modal '参考资料' bottom sheet."""
    if not observation.png or observation.package != PACKAGE:
        return None
    try:
        arr = np.asarray(_image(observation.png), dtype=np.float32)
    except (CaptureError, ValueError):
        return None
    ph, pw = arr.shape[:2]
    if ph < 400 or pw < 200:
        return None
    # Modal sheet dims the entire top chrome (normal header mean ~225; dimmed backdrop ~115..140).
    top_bar_mean = float(arr[int(ph * 0.03):int(ph * 0.08), int(pw * 0.15):int(pw * 0.85)].mean())
    if top_bar_mean >= 175.0:
        return None
    band = arr[:, int(pw * 0.12):int(pw * 0.88)]
    row_means = band.mean(axis=(1, 2))
    row_stds = band.std(axis=(1, 2))
    lo = int(ph * 0.10)
    hi = int(ph * 0.60)
    for y in range(lo, hi):
        # Crisp transition from dimmed backdrop (<175) to full-width pure white sheet top (>=245).
        if row_means[max(0, y - 16):max(1, y - 4)].mean() < 175 and row_means[y + 4:min(ph, y + 20)].mean() >= 245:
            sample_bot = min(ph - int(ph * 0.05), y + int(ph * 0.25))
            if (
                sample_bot > y + 40
                and row_means[y + 20:sample_bot].mean() >= 225
                and row_stds[y + 4:min(ph, y + 18)].mean() <= 20
                and arr[y + 30:sample_bot, :max(6, int(pw * 0.012))].mean() >= 248
            ):
                return y
    return None


def reference_sheet_state(observation, *, require_ocr: bool = True) -> dict | None:
    """Detect 文心健康管家's modal '参考资料' bottom sheet via dim-backdrop boundary + OCR."""
    if observation.package != PACKAGE:
        return None
    sheet_top = _detect_sheet_top_physical(observation)
    if sheet_top is None:
        return None
    pw, ph = observation.physical_size
    sheet_bottom = int(ph * 0.96)
    right_trim = pw - max(10, int(pw * 0.012))
    default_content_top = sheet_top + int(ph * 0.068)
    sheet_bounds = (0, int(sheet_top), int(pw), sheet_bottom)
    if not require_ocr:
        return {
            "expanded": True,
            "sheet_bounds": sheet_bounds,
            "viewport": (0, default_content_top, right_trim, sheet_bottom),
            "header_text": None,
            "header_bounds": None,
            "count": 0,
            "rows": [],
            "row_indices": [],
            "close_method": "tap",
        }
    lines = [line for line in observation.texts if line.get("confidence", 0) >= 0.70]
    header_line = None
    for line in lines:
        b = line["bounds"]
        txt = str(line.get("text") or "").strip()
        if sheet_top <= b[1] <= sheet_top + ph * 0.08 and _SHEET_HEADER_RE.fullmatch(txt):
            header_line = line
            break
    if header_line is None:
        return None
    content_top = max(int(header_line["bounds"][3]) + int(ph * 0.020), default_content_top)
    if sheet_bottom - content_top < ph * 0.20:
        return None
    viewport = (0, content_top, right_trim, sheet_bottom)
    rows = []
    for line in lines:
        b = line["bounds"]
        if not (content_top <= b[1] and b[3] <= sheet_bottom):
            continue
        txt = str(line.get("text") or "").strip()
        m = re.match(r"^(\d+)[.、．]\s*(.*)$", txt)
        if m and b[0] <= pw * 0.22:
            rows.append({"index": int(m.group(1)), "title": txt, "bounds": tuple(map(int, b))})
    header_text = str(header_line.get("text") or "").strip()
    return {
        "expanded": True,
        "sheet_bounds": sheet_bounds,
        "viewport": viewport,
        "header_text": header_text,
        "header_bounds": tuple(map(int, header_line["bounds"])),
        "count": reference_count(header_text),
        "rows": rows,
        "row_indices": sorted({r["index"] for r in rows}),
        "close_method": "tap",
    }


def _has_existing_messages(observation) -> bool:
    if completion_toolbar_visible(observation) or loading_visible(observation):
        return True
    if reference_title_node(observation) is not None:
        return True
    lw, lh = observation.logical_size
    top_y = header_bottom_logical(observation)
    bot_y = bottom_bar_top_logical(observation)
    has_welcome = False
    for node in nodes(observation):
        b = node["bounds"]
        if not (top_y <= b[1] < b[3] <= bot_y):
            continue
        if str(node.get("resource_id") or "").startswith("imWelcomeModule_"):
            has_welcome = True
        txt = str(node.get("text") or "").strip()
        if not txt:
            continue
        if txt == "你可以这样问：" or txt == "vita_groupIcon":
            has_welcome = True
            continue
        # Right-aligned user question bubble sits at x2 >= 80% width, x1 >= 25% width.
        if (
            node.get("class_name") == "android.widget.TextView"
            and b[0] >= lw * 0.25
            and b[2] >= lw * 0.80
            and not txt.startswith("下拉加载")
        ):
            return True
    if has_welcome:
        return False
    # If neither welcome greeting nor messages appear yet (e.g. still rendering), treat as non-clean unless empty greeting.
    body_texts = [
        str(n.get("text") or "").strip()
        for n in nodes(observation)
        if top_y <= n["bounds"][1] < n["bounds"][3] <= bot_y
        and str(n.get("text") or "").strip()
        and str(n.get("text") or "").strip() != "文心健康管家"
    ]
    return len(body_texts) >= 4


def clean_session(observation, expected_draft: str | None = None) -> bool:
    if not answer_ready(observation) or loading_visible(observation):
        return False
    if _detect_sheet_top_physical(observation) is not None:
        return False
    editor = baidu_edit_node(observation)
    if editor is not None:
        draft = str(editor.get("text") or "")
        if not is_placeholder_text(draft) and not (expected_draft is not None and draft == expected_draft):
            return False
    return not _has_existing_messages(observation)


def open(engine, task):
    current = dismiss_update_installer(engine, engine.observe(), PACKAGE)
    # Dismiss stray 参考资料 bottom sheet by tapping its close X / backdrop (never back, which exits chat!).
    if current.package == PACKAGE and _detect_sheet_top_physical(current) is not None:
        sheet_top = _detect_sheet_top_physical(current)
        if sheet_top is not None:
            pw, ph = current.physical_size
            lw, lh = current.logical_size
            engine.device.tap((lw * 0.94, (sheet_top + ph * 0.030) * lh / ph), expected_package=PACKAGE)
            current = engine.observe()
    if not answer_ready(current):
        if current.package == PACKAGE and not is_main_tabs_visible(current):
            ensure_main_tabs(engine, PACKAGE)
            current = engine.observe()
        if not health_tab_ready(current):
            engine.perform(
                "baidu-health.open_tab",
                "切换到百度底部“健康”标签页",
                PACKAGE,
                health_tab_ready,
                defaults=[
                    tap("text", "健康", [0.55, 0.88, 0.90, 1.0]),
                    {"actions": [{"type": "tap", "target": {"kind": "ocr", "pattern": r"^健康$", "region": [0.55, 0.88, 0.90, 1.0]}}]},
                    {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "resource_id", "value": "android:id/tabs", "offset": [0.70, 0.50]}}]},
                ],
                hints=["健康"],
            )
        engine.perform(
            "baidu-health.open_chat",
            "点击百度健康页“问管家”搜索框进入文心健康管家对话页",
            PACKAGE,
            answer_ready,
            defaults=_open_health_chat_defaults,
            hints=["有健康问题|问管家"],
        )
    engine.perform(
        "baidu-health.new_session",
        "进入没有旧回答的文心健康管家新对话页",
        PACKAGE,
        lambda obs: clean_session(obs, expected_draft=task["text"]),
        defaults=_new_chat_defaults,
        hints=["新对话|新建对话"],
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
        items.append(tap("text", "发消息或按住说话..."))
        items.append(tap("text", "可以问我任何问题"))
        items.append(tap("class_name", "android.widget.EditText", [0.0, 0.40, 1.0, 1.0]))
        return items

    return _defaults


def send_defaults():
    def _defaults(obs):
        items = [
            tap("text", "发送", [0.70, 0.35, 1.0, 0.98]),
            *label_taps(["发送"]),
        ]
        btn = _send_button_node(obs)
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
        return items

    return _defaults


def sent(observation, task) -> bool:
    if not answer_ready(observation):
        return False
    editor = baidu_edit_node(observation)
    if editor is not None and exact(editor.get("text", "")) == exact(task["text"]):
        return False
    if loading_visible(observation):
        return True
    from ..capture_state import answer_viewport, question_bubble
    try:
        if question_bubble(observation, task["text"], answer_viewport(observation)) is not None:
            return True
    except CaptureError:
        pass
    return completion_toolbar_visible(observation) or reference_title_node(observation) is not None


def auto_scrolled_after_send(observation, task) -> bool:
    if not answer_ready(observation):
        return False
    editor = baidu_edit_node(observation)
    if editor is not None and not is_placeholder_text(editor.get("text", "")):
        return False
    return completion_toolbar_visible(observation) or reference_title_node(observation) is not None


def confirm_submission(engine, task, observation):
    """Read-only upward scroll when a fast/long answer pushed the question bubble off-screen."""
    current = observation
    lw, lh = current.logical_size
    for step in range(4):
        if sent(current, task):
            return current
        engine.device.swipe((lw * 0.72, lh * 0.28), (lw * 0.72, lh * 0.72), duration=0.32, expected_package=PACKAGE)
        current = engine.observe()
        if sent(current, task):
            engine.log("baidu_health_submission_confirmed_by_scroll", scrolls=step + 1, replayed=False)
            return current
    return current


def can_enter_current(observation, task) -> bool:
    return False


def enter_answer(engine, task, debug=None):
    return None


def goal_check(step, task):
    if step == "baidu-health.open_tab":
        return health_tab_ready
    if step == "baidu-health.open_chat":
        return answer_ready
    if step == "baidu-health.new_session":
        return lambda obs: clean_session(obs, expected_draft=task["text"])
    return None


def goal_for_step(step: str):
    if step == "baidu-health.open_tab":
        return "切换到百度底部“健康”标签页", ["百度前台应用", "百度健康搜索入口卡片可见"]
    if step == "baidu-health.open_chat":
        return "从百度健康页进入文心健康管家对话页", ["百度前台应用", "顶部显示文心健康管家且底部文本输入框可见"]
    if step == "baidu-health.new_session":
        return "进入没有旧回答的文心健康管家新对话页", ["百度前台应用", "顶部显示文心健康管家且正文视口无历史问答残留"]
    return None


def answer_viewport(observation, composer_bounds):
    lw, lh = observation.logical_size
    if not answer_ready(observation):
        raise CaptureError("无法从百度健康（文心健康管家）对话界面确定回答视口，拒绝猜测裁剪边界")
    top = header_bottom_logical(observation) + math.ceil(lh * 0.004)
    # Trim the translucent bottom fade gradient above the shortcut pills (~5.2% height).
    bottom = bottom_bar_top_logical(observation) - math.ceil(lh * 0.052)
    # Inset horizontally (~3.2% per side) to stay inside the scrolling white answer card
    # and exclude the fixed outer cyan-to-lavender background gradient that breaks pixel seams.
    inset = max(12, math.ceil(lw * 0.032))
    left, right = inset, lw - inset
    if not 0 <= left < right <= lw or not 0 <= top < bottom <= lh or bottom - top < lh * 0.30:
        raise CaptureError("百度健康回答视口异常，已在滚动前停止")
    return map_bounds((left, top, right, bottom), observation.logical_size, observation.physical_size)


def question_bubble_mask(r, g, b):
    # 文心健康管家 right-aligned bubble: soft mint-teal RGB ~(178, 238, 238)
    return (
        (r >= 155) & (r <= 205)
        & (g >= 218) & (g <= 250)
        & (b >= 218) & (b <= 250)
        & (g - r >= 35)
        & (b - r >= 35)
        & (np.abs(g - b) <= 22)
    )


def question_bubble_from_nodes(observation, expected, viewport, content_top, mask, bubble_ocr_fn):
    return match_question_node(observation, expected, viewport, content_top, mask, bubble_ocr_fn, "baidu_health_question")


def capture_viewport_adjust(observation, base):
    pw, ph = observation.physical_size
    top, bottom = base[1], base[3]
    blockers = []
    # When not yet at the bottom of the answer card, a circular floating down-arrow sits in the
    # lower-right corner (~74%..81% ph); trim above it to guarantee glitch-free seams.
    if not completion_toolbar_visible(observation):
        bottom = min(bottom, int(base[3] - ph * 0.065))
    return top, bottom, blockers


def dynamic_timer_regions(observation, frame_bounds) -> list[tuple[int, int, int, int]]:
    """Return tight frame-relative boxes for live ticking '限时优惠 HH:MM:SS' promo badges."""
    if observation.package != PACKAGE:
        return []
    vl, vt, vr, vb = map(int, frame_bounds)
    fw, fh = vr - vl, vb - vt
    if fw <= 0 or fh <= 0:
        return []
    regions = []
    for node in nodes(observation):
        txt = str(node.get("text") or "").strip()
        if not txt or not _COUNTDOWN_BADGE_RE.fullmatch(txt):
            continue
        pb = map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
        l = max(0, pb[0] - vl - 2)
        t = max(0, pb[1] - vt - 2)
        r = min(fw, pb[2] - vl + 2)
        b = min(fh, pb[3] - vt + 2)
        if l < r and t < b and (r - l) <= fw * 0.28 and (b - t) <= fh * 0.035:
            regions.append((l, t, r, b))
    return regions[:2]


def completion_check(observation, viewport_physical, base_loading: bool) -> tuple[bool, bool, bool]:
    loading = base_loading or loading_visible(observation)
    complete = answer_complete_visible(observation)
    return loading, complete, complete


def citation_state(observation, viewport, expected=None):
    sheet = reference_sheet_state(observation, require_ocr=True)
    if sheet is not None:
        header_text = sheet["header_text"] or (expected or "参考资料")
        canonical = exact(header_text)
        has_rows = bool(sheet["rows"]) and any(row["index"] == 1 for row in sheet["rows"])
        return {
            "present": True,
            "expanded": bool(has_rows),
            "mode": "sheet",
            "header": {"text": header_text, "bounds": sheet["header_bounds"] or sheet["viewport"], "canonical": canonical},
            "sheet": sheet,
            "method": "baidu_health_reference_sheet",
        }
    title_node = reference_title_node(observation)
    if title_node is None:
        return {"present": False, "expanded": False, "header": None}
    box = map_bounds(title_node["bounds"], observation.logical_size, observation.physical_size)
    if not viewport[1] <= box[1] <= viewport[1] + (viewport[3] - viewport[1]) * 0.65:
        return {"present": False, "expanded": False, "header": None}
    header_text = str(title_node.get("text") or "").strip()
    canonical = exact(header_text)
    return {
        "present": True,
        "expanded": False,
        "mode": "sheet_trigger",
        "header": {"text": header_text, "bounds": tuple(box), "canonical": canonical},
        "method": "baidu_health_reference_node",
    }


def citation_expand_spec(state):
    if state.get("method") != "baidu_health_reference_node":
        return None
    defaults = (
        {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "text", "value": state["header"]["text"]}}]},
    )
    return defaults, (r"参考\s*\d+\s*篇(?:权威)?(?:文献|资料|指南|共识)",)


def _close_sheet_defaults(observation) -> list[dict]:
    """Close 文心健康管家's '参考资料' sheet via X button or dimmed backdrop (NEVER back!)."""
    defaults = []
    sheet_top = _detect_sheet_top_physical(observation)
    ph = observation.physical_size[1] or 2400
    if sheet_top is not None:
        close_y_frac = max(0.05, min(0.95, (sheet_top + ph * 0.030) / ph))
        backdrop_y_frac = max(0.05, min(0.50, (sheet_top * 0.5) / ph))
        # Tap the top-right 'x' icon of the white bottom sheet via the full-screen WebView anchor.
        defaults.append({
            "actions": [{
                "type": "tap",
                "target": {"kind": "node", "attr": "class_name", "value": "android.webkit.WebView", "offset": [0.942, round(close_y_frac, 4)]},
            }]
        })
        # Fallback: tap the dimmed backdrop above the sheet.
        defaults.append({
            "actions": [{
                "type": "tap",
                "target": {"kind": "node", "attr": "class_name", "value": "android.webkit.WebView", "offset": [0.5, round(backdrop_y_frac, 4)]},
            }]
        })
    defaults.append(tap("text", "文心健康管家", [0.0, 0.0, 0.6, 0.16]))
    return defaults


def citation_sheet_close_spec():
    return (
        _close_sheet_defaults,
        "关闭文心健康管家参考资料底栏并恢复当前回答正文页；点击底栏右上角关闭按钮或上方蒙层，不能按返回键退出对话",
        (r"^(?:关闭|×|X|参考资料)$",),
        "tap",
    )
