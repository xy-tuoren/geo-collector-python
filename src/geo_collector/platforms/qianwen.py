"""Native Qwen / 千问 (com.aliyun.tongyi) navigation, mode control, completion and citation sheet checks."""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

import numpy as np

from ..device import map_bounds
from ..images import CaptureError, _image
from .common import edit, exact, label_taps, nodes, tap


ID = "qianwen"
PACKAGE = "com.aliyun.tongyi"
REENTER_SUPPORTED = False
ENTRY_STEP = None
SESSION_STEP_KIND = "new_session"
SUPPORTS_GUIDE_OVERLAY = False
SUPPORTS_PRODUCTS = False
NEEDS_BODY_OCR = False
USE_NAVIGATION_SETTLE = True
LATEST_BUBBLE_FIRST = True
HAS_CITATION_SHEET = True
CITATION_SHEET_NEEDS_OCR = True
CITATION_SHEET_FIXED_VIEWPORT = True
COMPOSER_PLACEHOLDER_PATTERNS = ("给我布置一个任务",)
PREFER_ACCESSIBILITY_INPUT = True
ALLOW_UNFOCUSED_SEND_READBACK = False
INPUT_HINTS = ("发消息或按住说话|发消息|给我布置一个任务|输入问题",)
SEND_HINTS = ("发送消息", "发送")
ANSWER_PAGE_ERROR = "千问当前不是可验证的对话页面，不能继续滚动"

MODES = ("fast", "deep", "go")
_MODE_ALIASES = {
    "fast": "fast",
    "default": "fast",
    "快速": "fast",
    "deep": "deep",
    "thinking": "deep",
    "research": "deep",
    "思考研究": "deep",
    "深度思考": "deep",
    "go": "go",
    "qianwen-go": "go",
    "qianwengo": "go",
    "千问go": "go",
    "千问go!": "go",
    "千问go！": "go",
}

_PLACEHOLDER_RE = re.compile(r"^(?:发消息或按住说话|发消息|发送消息|给我布置一个任务|输入问题)[…\.]*$")
_REF_TITLE_RE = re.compile(r"^(?:参考了\s*(\d+)\s*篇资料(?:[，,].*)?|思考完成[，,]\s*参考资料来自.*)$")
_SHEET_HEADER_RE = re.compile(r"^参考(?:来源)?\s*[（(]\s*(\d+)\s*[)）]$")
_LOADING_STATUS_RE = re.compile(r"^(?:停止生成|停止回答|正在思考|思考中|正在生成|生成中|加载中|联网搜索中|搜索中|查询\s+.+)$")
_WELCOME_MARKERS = (
    "嗨，我是千问",
    "欢迎回来，有什么可以帮你的",
    "我是你的专属助理千问Go",
)
_COMPLETION_ACTIONS = ("播放朗读", "停止朗读", "分享回答", "复制回答", "收藏回答", "重新生成回答")


def normalize_mode(raw: str | None) -> str:
    if raw is None or not str(raw).strip():
        return "fast"
    key = re.sub(r"\s+", "", str(raw)).lower()
    if key in _MODE_ALIASES:
        return _MODE_ALIASES[key]
    raise ValueError(f"不支持的千问模式：{raw!r}；可选 fast（快速）/ deep（思考研究）/ go（千问Go!）")


def _short_id(node) -> str:
    rid = str(node.get("resource_id") or "")
    prefix = PACKAGE + ":id/"
    return rid[len(prefix):] if rid.startswith(prefix) else rid


def _by_id(observation, short_id: str):
    full = f"{PACKAGE}:id/{short_id}"
    for node in nodes(observation):
        if node.get("resource_id") == full:
            return node
    return None


def _label(node) -> str:
    return str(node.get("text") or node.get("description") or "").strip()


def is_placeholder_text(text: str) -> bool:
    cleaned = str(text or "").strip()
    return not cleaned or bool(_PLACEHOLDER_RE.fullmatch(cleaned))


def _selected_from_xml(observation, desc: str) -> bool | None:
    xml_text = getattr(observation, "xml", "") or ""
    if not xml_text or desc not in xml_text:
        return None
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for el in root.iter("node"):
        if el.attrib.get("content-desc") == desc:
            return el.attrib.get("selected") == "true"
    return None


def top_mode(observation) -> str | None:
    """Return 'fast' or 'go' based on the top mode switcher's selected tab."""
    if observation.package != PACKAGE:
        return None
    lw, lh = observation.logical_size
    fast_node = go_node = None
    for node in nodes(observation):
        desc = str(node.get("description") or "").strip()
        if node["bounds"][3] > lh * 0.16:
            continue
        if desc == "快速":
            fast_node = node
        elif desc in {"千问Go!", "千问Go！", "千问GO"}:
            go_node = node
    if go_node is not None:
        sel = go_node.get("selected") if "selected" in go_node else _selected_from_xml(observation, go_node["description"])
        if sel is True:
            return "go"
    if fast_node is not None:
        sel = fast_node.get("selected") if "selected" in fast_node else _selected_from_xml(observation, fast_node["description"])
        if sel is True:
            return "fast"
    # Fallback by welcome/placeholder text when top switcher lacks selected flag
    for node in nodes(observation):
        lbl = _label(node)
        if "我是你的专属助理千问Go" in lbl or lbl == "给我布置一个任务":
            return "go"
        if "嗨，我是千问" in lbl or lbl.startswith("发消息或按住说话"):
            return "fast"
    return None


def _deep_pill_node(observation):
    lw, lh = observation.logical_size
    for node in nodes(observation):
        if (node.get("text") or "").strip() == "思考研究" and node["bounds"][1] >= lh * 0.35:
            return node
    return None


def deep_thinking_active(observation) -> bool | None:
    """Detect whether the '思考研究' pill is toggled ON via its indigo-blue active label."""
    if observation.package != PACKAGE:
        return None
    pill = _deep_pill_node(observation)
    if pill is None:
        return None
    if pill.get("selected") is True:
        return True
    if not observation.png:
        return False
    box = map_bounds(pill["bounds"], observation.logical_size, observation.physical_size)
    rgb = np.asarray(_image(observation.png), dtype=np.int16)
    patch = rgb[box[1]:box[3], box[0]:box[2]]
    if patch.size == 0:
        return False
    blue_ratio = float(((patch[:, :, 2] - patch[:, :, 0]) >= 60).mean())
    return blue_ratio >= 0.08


def mode_matches(observation, desired: str) -> bool:
    desired = normalize_mode(desired)
    current_top = top_mode(observation)
    if desired == "go":
        return current_top == "go"
    if current_top != "fast":
        return False
    deep_on = deep_thinking_active(observation)
    if desired == "deep":
        return deep_on is True
    return deep_on is not True


def header_bottom_logical(observation) -> int:
    """Logical bottom Y of the fixed translucent top header bar."""
    lw, lh = observation.logical_size
    bottoms = []
    for node in nodes(observation):
        desc = str(node.get("description") or "").strip()
        b = node["bounds"]
        if b[3] > lh * 0.16:
            continue
        if desc in {"打开侧边栏", "新建对话", "快速和千问Go!模式切换", "快速", "千问Go!", "开启自动语音朗读", "关闭自动语音朗读"}:
            bottoms.append(b[3])
    return max(bottoms) if bottoms else int(lh * 0.105)


def bottom_bar_top_logical(observation) -> int:
    """Logical top Y of the bottom shortcut strip + composer dock."""
    lw, lh = observation.logical_size
    tops = []
    for node in nodes(observation):
        b = node["bounds"]
        if b[1] < lh * 0.65:
            continue
        cls = node.get("class_name", "")
        lbl = _label(node)
        # Full-bleed bottom shortcut RecyclerView (思考研究 / 工作助理 / AI生视频), excluding inset body carousels
        if (cls.endswith("RecyclerView") and b[0] <= lw * 0.01 and b[2] >= lw * 0.99
                and b[1] >= lh * 0.80 and b[3] - b[1] <= lh * 0.08):
            tops.append(b[1])
        elif lbl in {"思考研究", "工作助理", "AI生视频", "AI生图", "云端", "技能", "极速", "语音输入"}:
            tops.append(max(int(lh * 0.65), b[1] - int(lh * 0.025)))
        elif cls.endswith("EditText") or _PLACEHOLDER_RE.fullmatch(lbl):
            tops.append(b[1] - int(lh * 0.015))
    return min(tops) if tops else int(lh * 0.82)


def _has_composer(observation) -> bool:
    lw, lh = observation.logical_size
    for node in nodes(observation):
        b = node["bounds"]
        if b[1] < lh * 0.35:
            continue
        cls = node.get("class_name", "")
        lbl = _label(node)
        if cls.endswith("EditText") and b[2] - b[0] >= lw * 0.45:
            return True
        if _PLACEHOLDER_RE.fullmatch(lbl) and b[1] >= lh * 0.70:
            return True
        if lbl == "语音输入" and b[1] >= lh * 0.45:
            return True
    return False


def answer_ready(observation) -> bool:
    """Confirm Qwen portrait chat screen with top chrome and bottom composer."""
    if observation.package != PACKAGE:
        return False
    lw, lh = observation.logical_size
    if lw <= 0 or lh <= lw:
        return False
    if not 1.45 <= lh / lw <= 2.8:
        return False
    has_header = any(
        str(n.get("description") or "").strip() in {"新建对话", "打开侧边栏", "快速和千问Go!模式切换"}
        and n["bounds"][3] <= lh * 0.16
        for n in nodes(observation)
    )
    return has_header and _has_composer(observation)


def loading_visible(observation) -> bool:
    if observation.package != PACKAGE:
        return False
    lw, lh = observation.logical_size
    for node in nodes(observation):
        b = node["bounds"]
        desc = str(node.get("description") or "").strip()
        if desc == "取消" and b[0] >= lw * 0.72 and b[1] >= lh * 0.75:
            return True
        if node.get("class_name", "").endswith("ProgressBar") and header_bottom_logical(observation) <= b[1] < bottom_bar_top_logical(observation):
            return True
    if not completion_toolbar_visible(observation):
        top_y = header_bottom_logical(observation)
        bot_y = bottom_bar_top_logical(observation)
        for node in nodes(observation):
            b = node["bounds"]
            txt = str(node.get("text") or "").strip()
            if top_y <= b[1] < b[3] <= bot_y and txt and _LOADING_STATUS_RE.fullmatch(txt):
                return True
    return False


def completion_toolbar_visible(observation) -> bool:
    """Detect Qwen's 5-action answer completion bar (distinct from the 3-action welcome bar)."""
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
        if desc in _COMPLETION_ACTIONS and node.get("clickable"):
            seen.add(desc)
    return len(seen) >= 3 and ("重新生成回答" in seen or "收藏回答" in seen)


def answer_complete_visible(observation) -> bool:
    return not loading_visible(observation) and completion_toolbar_visible(observation)


def _has_existing_messages(observation) -> bool:
    if completion_toolbar_visible(observation):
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
        txt = str(node.get("text") or "").strip()
        if not txt:
            continue
        if any(marker in txt for marker in _WELCOME_MARKERS) or txt in {"千问", "早上好~", "下午好~", "晚上好~"}:
            continue
        # Right-aligned user question bubble sits in x >= 25%..98% with clickable TextView
        if node.get("class_name") == "android.widget.TextView" and node.get("clickable") and b[0] >= lw * 0.25 and b[2] >= lw * 0.88:
            return True
    return False


def clean_session(observation, expected_draft: str | None = None, desired_mode: str = "fast") -> bool:
    if not answer_ready(observation) or loading_visible(observation):
        return False
    if not mode_matches(observation, desired_mode):
        return False
    editor = edit(observation, ID)
    if editor is not None:
        draft = str(editor.get("text") or "")
        if not is_placeholder_text(draft) and not (expected_draft is not None and draft == expected_draft):
            return False
    if _has_existing_messages(observation):
        return False
    return any(any(marker in _label(n) for marker in _WELCOME_MARKERS) for n in nodes(observation))


def floating_scroll_button_physical(observation):
    """Detect Qwen's centered circular floating scroll-to-bottom button above the shortcut bar."""
    if observation.package != PACKAGE:
        return None
    lw, lh = observation.logical_size
    bot_top = bottom_bar_top_logical(observation)
    for node in nodes(observation):
        if (not node.get("clickable") or _label(node) or node.get("resource_id")
                or node.get("class_name") not in ("android.widget.FrameLayout", "android.widget.ImageView", "android.view.View")):
            continue
        b = node["bounds"]
        w, h = b[2] - b[0], b[3] - b[1]
        cx = (b[0] + b[2]) / 2
        if (lw * 0.08 <= w <= lw * 0.20 and 0.80 <= w / max(h, 1) <= 1.25
                and lw * 0.38 <= cx <= lw * 0.62
                and bot_top - lh * 0.14 <= b[1] < b[3] <= bot_top + lh * 0.04):
            return map_bounds(b, observation.logical_size, observation.physical_size)
    return None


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


def reference_sheet_overlay_bounds(observation):
    """Return physical bounds of Qwen's custom-drawn '参考来源/思考' overlay container if present."""
    if observation.package != PACKAGE:
        return None
    lw, lh = observation.logical_size
    boxes = []
    for node in nodes(observation):
        cls = str(node.get("class_name") or "")
        b = node["bounds"]
        if (b[0] <= lw * 0.02 and b[2] >= lw * 0.98
                and lh * 0.12 <= b[1] <= lh * 0.85 and b[3] > b[1]
                and not _label(node) and not node.get("resource_id")
                and (
                    cls == "t"
                    or cls.endswith((".t", ".WebView"))
                    or cls.startswith("com.uc.aosp.android.webkit.")
                )):
            boxes.append(b)
    if not boxes:
        return None
    union = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    if union[1] > lh * 0.55 or union[3] < lh * 0.90:
        return None
    return map_bounds(union, observation.logical_size, observation.physical_size)


def reference_sheet_state(observation, *, require_ocr: bool = True) -> dict | None:
    """Detect Qwen's modal '参考来源 (N)' bottom sheet via overlay node + OCR header/rows."""
    if observation.package != PACKAGE:
        return None
    sheet_phys = reference_sheet_overlay_bounds(observation)
    if sheet_phys is None:
        return None
    pw, ph = observation.physical_size
    lw, lh = observation.logical_size
    sheet_top, sheet_bottom = int(sheet_phys[1]), min(int(ph), int(sheet_phys[3]))
    # Trim system smart-sidebar handle on left (~3.0% width), right-edge scrollbar (~1.5% width),
    # and fixed sheet header divider (~8.6% ph below sheet_top).
    left_trim = max(12, int(pw * 0.030))
    right_trim = pw - max(12, int(pw * 0.015))
    inner_list_top = 0
    for node in nodes(observation):
        b = node["bounds"]
        if (b[0] <= lw * 0.02 and b[2] >= lw * 0.98
                and sheet_top + ph * 0.05 <= b[1] * ph / max(lh, 1) <= sheet_top + ph * 0.12
                and b[3] >= lh * 0.90):
            inner_list_top = max(inner_list_top, int(b[1] * ph / max(lh, 1)) + max(6, int(ph * 0.004)))
    default_content_top = max(sheet_top + int(ph * 0.086), inner_list_top)
    if not require_ocr:
        return {
            "expanded": True,
            "sheet_bounds": tuple(map(int, sheet_phys)),
            "viewport": (left_trim, default_content_top, right_trim, sheet_bottom),
            "header_text": None,
            "header_bounds": None,
            "count": 0,
            "rows": [],
            "row_indices": [],
            "close_method": "back",
        }
    lines = [line for line in observation.texts if line.get("confidence", 0) >= 0.72]
    header_line = None
    for line in lines:
        b = line["bounds"]
        txt = str(line.get("text") or "").strip()
        if sheet_top <= b[1] <= sheet_top + ph * 0.09 and _SHEET_HEADER_RE.fullmatch(txt):
            header_line = line
            break
    if header_line is None:
        return None
    content_top = max(int(header_line["bounds"][3]) + int(ph * 0.042), default_content_top)
    if sheet_bottom - content_top < ph * 0.25:
        return None
    viewport = (left_trim, content_top, right_trim, sheet_bottom)
    rows = []
    for line in lines:
        b = line["bounds"]
        if not (content_top <= b[1] and b[3] <= sheet_bottom):
            continue
        txt = str(line.get("text") or "").strip()
        m = re.match(r"^(\d+)[.、．]", txt)
        if m and b[0] <= pw * 0.22:
            rows.append({"index": int(m.group(1)), "title": txt, "bounds": tuple(map(int, b))})
    header_text = str(header_line.get("text") or "").strip()
    row_indices = sorted({r["index"] for r in rows})
    has_thinking_tab = any(
        sheet_top <= line["bounds"][1] <= sheet_top + ph * 0.09
        and str(line.get("text") or "").strip() == "思考"
        for line in lines
    )
    tab_switch_needed = has_thinking_tab and (1 not in row_indices)
    return {
        "expanded": True,
        "sheet_bounds": tuple(map(int, sheet_phys)),
        "viewport": viewport,
        "header_text": header_text,
        "header_bounds": tuple(map(int, header_line["bounds"])),
        "count": reference_count(header_text),
        "rows": rows,
        "row_indices": row_indices,
        "tab_switch_needed": tab_switch_needed,
        "close_method": "back",
    }


def open(engine, task):
    desired = normalize_mode(engine.state.get("qianwen_mode", "fast"))
    current = engine.observe()
    # Dismiss stray citation bottom sheet if left open before starting a new question.
    if current.package == PACKAGE and reference_sheet_overlay_bounds(current) is not None:
        engine.device.press("back", expected_package=PACKAGE)
        current = engine.observe()
    # 1. Start a fresh conversation first (千问Go! mode switch only applies cleanly on a fresh chat).
    new_chat_defaults = [
        tap("description", "新建对话"),
        *label_taps(["新建对话", "开启新对话", "新对话"]),
    ]
    engine.perform(
        "qianwen.new_session",
        "进入没有旧回答的千问新对话首页",
        PACKAGE,
        lambda obs: answer_ready(obs) and not loading_visible(obs) and not _has_existing_messages(obs),
        defaults=new_chat_defaults,
        hints=["新建对话", "新对话"],
    )
    # 2. Switch top mode tab (快速 vs 千问Go!) when needed.
    current = engine.observe()
    desired_top = "go" if desired == "go" else "fast"
    if top_mode(current) != desired_top:
        target_label = "千问Go!" if desired_top == "go" else "快速"
        engine.perform(
            "qianwen.mode_switch",
            f"将千问顶部模式切换到“{target_label}”",
            PACKAGE,
            lambda obs: obs.package == PACKAGE and top_mode(obs) == desired_top,
            defaults=[tap("description", target_label), *label_taps([target_label])],
            hints=[target_label],
        )
    # 3. Toggle '思考研究' pill in 快速 mode when deep/fast mismatch.
    if desired in {"fast", "deep"}:
        current = engine.observe()
        want_deep = desired == "deep"
        cur_deep = deep_thinking_active(current)
        if cur_deep is not None and cur_deep != want_deep:
            goal = "开启千问底部“思考研究”模式" if want_deep else "关闭千问底部“思考研究”模式回到快速模式"
            engine.perform(
                "qianwen.deep_thinking",
                goal,
                PACKAGE,
                lambda obs: obs.package == PACKAGE and deep_thinking_active(obs) is want_deep,
                defaults=[tap("text", "思考研究"), *label_taps(["思考研究"])],
                hints=["思考研究"],
                risk="toggle",
            )


def focus_defaults():
    return [
        tap("text", "发消息或按住说话..."),
        tap("text", "给我布置一个任务"),
        tap("text", "发消息..."),
        tap("class_name", "android.widget.EditText"),
    ]


def send_defaults():
    return [
        tap("description", "发送消息"),
        *label_taps(["发送消息", "发送"]),
    ]


def sent(observation, task):
    if not answer_ready(observation):
        return False
    editor = edit(observation, ID)
    if editor is not None and exact(editor.get("text", "")) == exact(task["text"]):
        return False
    if loading_visible(observation):
        return True
    from ..capture_state import answer_viewport, question_bubble
    from ..images import CaptureError
    try:
        if question_bubble(observation, task["text"], answer_viewport(observation)) is not None:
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
            engine.log("qianwen_submission_confirmed_by_scroll", scrolls=step + 1, replayed=False)
            return current
    return current


def can_enter_current(observation, task) -> bool:
    return False


def enter_answer(engine, task, debug=None):
    return None


def goal_check(step, task):
    if step == "qianwen.new_session":
        return lambda obs: answer_ready(obs) and not loading_visible(obs) and not _has_existing_messages(obs)
    if step == "qianwen.mode_switch":
        return lambda obs: obs.package == PACKAGE and top_mode(obs) in {"fast", "go"}
    if step == "qianwen.deep_thinking":
        return lambda obs: obs.package == PACKAGE and deep_thinking_active(obs) is not None
    return None


def goal_for_step(step: str):
    if step == "qianwen.new_session":
        return "进入没有旧回答的千问新对话首页", ["千问前台应用", "顶部导航与底部输入栏可见且无历史问答残留"]
    if step == "qianwen.mode_switch":
        return "切换千问顶部模式（快速 / 千问Go!）", ["千问前台应用", "目标模式标签处于选中状态"]
    if step == "qianwen.deep_thinking":
        return "切换千问底部思考研究开关", ["千问前台应用", "思考研究胶囊高亮状态与目标一致"]
    return None


def answer_viewport(observation, composer_bounds):
    lw, lh = observation.logical_size
    if not answer_ready(observation):
        raise CaptureError("无法从千问对话界面确定回答视口，拒绝猜测裁剪边界")
    top = header_bottom_logical(observation) + math.ceil(lh * .005)
    bottom = bottom_bar_top_logical(observation) - math.ceil(lh * .004)
    left_rail = max(12, math.ceil(lw * .032))
    right_rail = max(4, min(24, math.ceil(lw * .015)))
    left, right = left_rail, lw - right_rail
    if not 0 <= left < right <= lw or not 0 <= top < bottom <= lh or bottom - top < lh * .30:
        raise CaptureError("千问回答视口异常，已在滚动前停止")
    return map_bounds((left, top, right, bottom), observation.logical_size, observation.physical_size)


def question_bubble_mask(r, g, b):
    return (r >= 180) & (r <= 230) & (g >= 210) & (g <= 248) & (b >= 235) & (b - r >= 25) & (b - g >= 10)


def question_bubble_from_nodes(observation, expected, viewport, content_top, mask, bubble_ocr_fn):
    pw, ph = observation.physical_size
    node_candidates = [
        node for node in observation.nodes
        if node.get("package") in ("", PACKAGE)
        and not node.get("class_name", "").endswith("EditText")
        and exact(node.get("text", "")) == expected
    ]
    for node in sorted(node_candidates, key=lambda n: n["bounds"][1], reverse=True):
        box = map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
        clamped = (max(viewport[0], box[0]), box[1], min(viewport[2], box[2]), box[3])
        if not (clamped[0] < clamped[2] and content_top < clamped[1] < clamped[3] < viewport[3]):
            continue
        if box[2] < pw * .80 or clamped[3] - clamped[1] < ph * .014 or clamped[3] - clamped[1] > (viewport[3] - viewport[1]) * .55:
            continue
        patch_sky = mask[clamped[1]:clamped[3], clamped[0]:clamped[2]]
        if patch_sky.size and float(patch_sky.mean()) >= .40:
            return {"bounds": tuple(map(int, clamped)), "text_bounds": tuple(map(int, clamped)),
                    "method": "qianwen_question_node_and_blue_bubble"}
        lines = bubble_ocr_fn(observation, clamped)
        if lines and exact("".join(str(line.get("text") or line.get("description") or "").strip() for line in lines)) == expected:
            return {"bounds": tuple(map(int, clamped)), "text_bounds": tuple(map(int, clamped)),
                    "method": "qianwen_question_node_and_exact_ocr"}
    return None


def capture_viewport_adjust(observation, base):
    pw, ph = observation.physical_size
    top, bottom = base[1], base[3]
    blockers = []
    floating = floating_scroll_button_physical(observation)
    if floating and base[1] < floating[1] < floating[3] <= base[3] + ph * .05:
        blockers.append(floating)
        bottom = min(bottom, floating[1] - math.ceil(pw * .015))
    return top, bottom, blockers


def dynamic_timer_regions(observation, frame_bounds) -> list[tuple[int, int, int, int]]:
    """Mask Qwen's animated '停止朗读' waveform icon during active auto-TTS playback."""
    if observation.package != PACKAGE:
        return []
    vl, vt, vr, vb = map(int, frame_bounds)
    fw, fh = vr - vl, vb - vt
    if fw <= 0 or fh <= 0:
        return []
    regions = []
    for node in nodes(observation):
        if str(node.get("description") or "").strip() != "停止朗读":
            continue
        pb = map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
        l = max(0, pb[0] - vl - 2)
        t = max(0, pb[1] - vt - 2)
        r = min(fw, pb[2] - vl + 2)
        b = min(fh, pb[3] - vt + 2)
        if l < r and t < b and (r - l) <= fw * 0.14 and (b - t) <= fh * 0.08:
            regions.append((int(l), int(t), int(r), int(b)))
    return regions


def completion_check(observation, viewport_physical, base_loading: bool) -> tuple[bool, bool, bool]:
    loading = base_loading or loading_visible(observation)
    complete = answer_complete_visible(observation)
    return loading, complete, complete


def citation_state(observation, viewport, expected=None):
    sheet = reference_sheet_state(observation, require_ocr=True)
    if sheet is not None:
        header_text = sheet["header_text"] or (expected or "参考来源")
        canonical = exact(header_text)
        exp_count = reference_count(expected) if expected else 0
        count_ok = (exp_count == 0 or sheet["count"] == 0 or sheet["count"] == exp_count)
        has_rows = bool(sheet["rows"]) and any(row["index"] == 1 for row in sheet["rows"])
        expanded = (has_rows or bool(sheet.get("tab_switch_needed"))) and count_ok
        return {
            "present": True,
            "expanded": bool(expanded),
            "mode": "sheet",
            "header": {"text": header_text, "bounds": sheet["header_bounds"] or sheet["viewport"], "canonical": canonical},
            "sheet": sheet,
            "method": "qianwen_reference_sheet",
        }
    title_node = reference_title_node(observation)
    if title_node is None:
        return {"present": False, "expanded": False, "header": None}
    box = map_bounds(title_node["bounds"], observation.logical_size, observation.physical_size)
    if not viewport[1] <= box[1] <= viewport[1] + (viewport[3] - viewport[1]) * .65:
        return {"present": False, "expanded": False, "header": None}
    header_text = str(title_node.get("text") or "").strip()
    canonical = exact(header_text)
    return {
        "present": True,
        "expanded": False,
        "mode": "sheet_trigger",
        "header": {"text": header_text, "bounds": tuple(box), "canonical": canonical},
        "method": "qianwen_reference_node",
    }


def citation_expand_spec(state):
    if state.get("method") != "qianwen_reference_node":
        return None
    defaults = (
        {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "text", "value": state["header"]["text"]}}]},
    )
    return defaults, (r"参考了\s*\d+\s*篇资料|思考完成[，,]\s*参考资料来自",)


def citation_sheet_close_spec():
    return (
        ({"actions": [{"type": "back"}]},),
        "关闭千问参考来源底栏并恢复当前回答正文页；返回原回答，不新建会话、不切换题目",
        (r"^(?:关闭|返回|close)$",),
        "tap",
    )
