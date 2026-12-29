"""Native Doubao (com.larus.nova) navigation, session verification and completion checks."""
from __future__ import annotations

import math
import re

from ..device import map_bounds
from ..evidence import Conflict, Missing, Proven, submission_bubble
from ..images import CaptureError
from ..triage import personal_screen
from .common import confirm_chat_submission, edit, exact, label_taps, nodes, tap


ID = "doubao"
PACKAGE = "com.larus.nova"
REENTER_SUPPORTED = False
ENTRY_STEP = None
SESSION_STEP_KIND = "new_session"
SESSION_ROLES = {"doubao.new_session": ("session_welcome",), "doubao.before_send": ("session_welcome",)}
SUPPORTS_GUIDE_OVERLAY = False
SUPPORTS_PRODUCTS = False
NEEDS_BODY_OCR = False
USE_NAVIGATION_SETTLE = True
LATEST_BUBBLE_FIRST = True
HAS_CITATION_SHEET = True
ALLOW_UNFOCUSED_SEND_READBACK = True
INPUT_HINTS = ("发消息|输入消息|输入问题|按住说话",)
SEND_HINTS = ("发送",)
ANSWER_PAGE_ERROR = "豆包当前不是可验证的对话页面，不能继续滚动"

_PLACEHOLDER_RE = re.compile(r"^(?:发消息或按住说话|发消息|发送消息|输入消息|输入问题)[…\.]*$")
_LOADING_RE = re.compile(r"^(?:停止生成|停止回答|正在思考|思考中|正在生成|生成中|加载中|联网搜索中|搜索中)$")
_REF_TITLE_RE = re.compile(r"^(?:搜索\s*\d+\s*个关键词[，,]\s*)?参考\s*(\d+)\s*篇资料$")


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


def _contains(outer, inner) -> bool:
    return (
        inner[0] >= outer[0]
        and inner[1] >= outer[1]
        and inner[2] <= outer[2]
        and inner[3] <= outer[3]
    )


def _inside_vertical(outer, inner) -> bool:
    return inner[1] >= outer[1] and inner[3] <= outer[3]


def is_placeholder_text(text: str) -> bool:
    cleaned = str(text or "").strip()
    return not cleaned or bool(_PLACEHOLDER_RE.fullmatch(cleaned))


def has_chat_draft(observation) -> bool:
    return any(node.get("resource_id") == PACKAGE + ":id/input_text"
               and not is_placeholder_text(node.get("text")) for node in nodes(observation))


def new_session_menu(observation):
    """Identify an open native sidebar, never the underlying chat or a history title."""
    if (observation.package != PACKAGE or personal_screen(observation) or loading_visible(observation)
            or has_chat_draft(observation) or _by_id(observation, "action_send")
            or _by_id(observation, "side_bar_create_conversation")):
        return None
    native = [n for n in nodes(observation) if n.get("package") == PACKAGE]

    def unique(name):
        found = [n for n in native if n.get("resource_id") == PACKAGE + ":id/" + name]
        return found[0] if len(found) == 1 else None

    panel, title = unique("side_bar_container"), unique("side_bar_merged_main_title")
    targets = [n for n in native if n.get("text") == "新对话"]
    if (not panel or not title or title.get("text") != "豆包" or len(targets) != 1
            or _short_id(targets[0]) != "tv_item_hint"):
        return None
    rows = [n for n in native if _short_id(n) == "container" and n.get("clickable")
            and _contains(panel["bounds"], n["bounds"]) and _contains(n["bounds"], targets[0]["bounds"])]
    if len(rows) != 1 or not _contains(panel["bounds"], title["bounds"]):
        return None
    left, top, right, bottom = rows[0]["bounds"]
    if not title["bounds"][3] <= top < bottom <= observation.logical_size[1] * .3:
        return None
    return map_bounds((left, title["bounds"][1], right, bottom), observation.logical_size, observation.physical_size)


def chat_with_new_session_button(observation):
    """A dismissed drawer needs a new proposal against the visible native toolbar."""
    if (observation.package != PACKAGE or not answer_ready(observation) or personal_screen(observation)
            or loading_visible(observation) or has_chat_draft(observation) or _by_id(observation, "action_send")
            or _by_id(observation, "side_bar_container")):
        return False
    header = _by_id(observation, "title_container")
    buttons = [n for n in nodes(observation) if _short_id(n) == "larus_chat_top_left_create_new_cvs"]
    return bool(header and len(buttons) == 1 and buttons[0].get("package") == PACKAGE
                and buttons[0].get("clickable") and buttons[0].get("description") == "创建新对话"
                and _contains(header["bounds"], buttons[0]["bounds"]))


def restore_navigation(observation, task, *, locating):
    """Recognize native controls only. A generated history title is never a question ID."""
    if (not answer_ready(observation) or personal_screen(observation)
            or loading_visible(observation) or has_chat_draft(observation)
            or _by_id(observation, "side_bar_container") or _by_id(observation, "action_send")):
        return None
    editor = edit(observation, ID)
    if not editor or editor.get("focused") or any(
            n.get("class_name", "").endswith("EditText") and n != editor for n in nodes(observation)):
        return None
    messages = message_list_node(observation)
    if not isinstance(submission_bubble(observation, task), Missing):
        return None
    if not locating:
        # On reconnect the native topics page can replace the submitted thread.
        # Both the semantic label and the actual toolbar hit target must agree.
        header, topic = _by_id(observation, "title_container"), _by_id(observation, "topic_text")
        buttons = [n for n in nodes(observation) if n.get("description") == "对话列表"]
        if (not header or not topic or not _contains(messages["bounds"], topic["bounds"])
                or len(buttons) != 1 or _short_id(buttons[0]) != "back_icon" or not buttons[0].get("clickable")
                or not _contains(header["bounds"], buttons[0]["bounds"])):
            return None
        return tap("description", "对话列表")["actions"][0]
    if not messages.get("scrollable") or _by_id(observation, "topic_text"):
        return None
    height = messages["bounds"][3] - messages["bounds"][1]
    return {"type": "swipe", "direction": "up", "distance_fraction": .70 * height / observation.logical_size[1],
            "target": {"kind": "node", "attr": "resource_id", "value": messages["resource_id"], "offset": [.82, .13]}}


def message_list_node(observation):
    if observation.package != PACKAGE:
        return None
    node = _by_id(observation, "message_list")
    if node is None:
        return None
    lw, lh = observation.logical_size
    b = node["bounds"]
    if b[2] - b[0] < lw * 0.9 or b[1] < lh * 0.04 or b[3] - b[1] < lh * 0.30:
        return None
    return node


def voice_mode_active(observation) -> bool:
    if observation.package != PACKAGE:
        return False
    if _by_id(observation, "input_text") is not None:
        return False
    speak_area = _by_id(observation, "speak_area")
    speak_label = _by_id(observation, "speak_normal")
    if speak_area is None:
        return False
    if speak_label is not None:
        return str(speak_label.get("text") or "").strip() == "按住说话" and _contains(speak_area["bounds"], speak_label["bounds"])
    return any(str(n.get("text") or "").strip() == "按住说话" and _contains(speak_area["bounds"], n["bounds"]) for n in nodes(observation))


def answer_ready(observation) -> bool:
    """Confirm Doubao portrait chat layout with valid message_list and input region."""
    if observation.package != PACKAGE:
        return False
    lw, lh = observation.logical_size
    if lw <= 0 or lh <= lw:
        return False
    ratio = lh / lw
    if not 1.45 <= ratio <= 2.8:
        return False
    msg_list = message_list_node(observation)
    if msg_list is None:
        return False
    text_input = _by_id(observation, "input_text")
    speak_area = _by_id(observation, "speak_area")
    composer = text_input or (speak_area if voice_mode_active(observation) else None)
    if composer is None:
        return False
    if msg_list["bounds"][3] > composer["bounds"][1]:
        return False
    return _by_id(observation, "chat_root") is not None or _by_id(observation, "title_container") is not None


def loading_visible(observation) -> bool:
    if observation.package != PACKAGE:
        return False
    if _by_id(observation, "action_stop") is not None:
        return True
    msg_list = message_list_node(observation)
    list_bounds = msg_list["bounds"] if msg_list else (0, 0, *observation.logical_size)
    for node in nodes(observation):
        if node.get("class_name", "").endswith("ProgressBar") and _inside_vertical(list_bounds, node["bounds"]):
            return True
        label = str(node.get("description") or node.get("text") or "").strip()
        if label and _LOADING_RE.fullmatch(label):
            return True
    return False


def completion_controls_variant(observation) -> str | None:
    """Verify Doubao's explicit answer-completion action toolbar inside message_list."""
    if observation.package != PACKAGE:
        return None
    msg_list = message_list_node(observation)
    if msg_list is None:
        return None
    list_bounds = msg_list["bounds"]
    copy_btn = _by_id(observation, "msg_action_copy")
    regen_btn = _by_id(observation, "msg_action_regenerate")
    if (copy_btn is not None and regen_btn is not None
            and _inside_vertical(list_bounds, copy_btn["bounds"])
            and _inside_vertical(list_bounds, regen_btn["bounds"])
            and copy_btn.get("clickable") and regen_btn.get("clickable")):
        return "copy_regenerate"

    bar = _by_id(observation, "start_action_container")
    if bar is None or not _inside_vertical(list_bounds, bar["bounds"]):
        return None
    # Doubao 15.x exposes copy/tts/like/dislike/share in start_action_container
    # (earlier versions also included msg_action_common; require the 5 core actions).
    required_actions = (
        ("msg_action_copy", "复制"),
        ("msg_action_re_tts", "朗读"),
        ("msg_action_like", "点赞"),
        ("msg_action_dislike", "点踩"),
        ("msg_action_share", "分享"),
    )
    for short_id, expected_desc in required_actions:
        node = _by_id(observation, short_id)
        if (node is None or str(node.get("description") or "").strip() != expected_desc
                or not node.get("clickable") or not node.get("enabled", True)
                or not _contains(bar["bounds"], node["bounds"])):
            return None
    return "main_conversation_toolbar"


def answer_complete_visible(observation) -> bool:
    return not loading_visible(observation) and completion_controls_variant(observation) is not None


def _welcome_kind(observation) -> str | None:
    msg_list = message_list_node(observation)
    if msg_list is None:
        return None
    welcome = _by_id(observation, "larus_mode_switch_welcome_title")
    if welcome is not None and _contains(msg_list["bounds"], welcome["bounds"]) and not welcome.get("clickable"):
        return "welcome_title"
    avatar = _by_id(observation, "onboarding")
    if avatar is not None and avatar.get("class_name") == "android.widget.ImageView" and _contains(msg_list["bounds"], avatar["bounds"]):
        for node in nodes(observation):
            text = str(node.get("text") or "").strip()
            if (not node.get("resource_id") and node.get("class_name") == "android.widget.TextView"
                    and _contains(msg_list["bounds"], node["bounds"])
                    and re.match(r"^嗨[，,]\s*我是豆包[，,]", text)
                    and re.search(r"今天有什么可以帮你的吗[？?]$", text)):
                return "onboarding_greeting"
    title = _by_id(observation, "title")
    if title is not None and str(title.get("text") or "").strip() == "新对话":
        inside_text = any(
            _contains(msg_list["bounds"], n["bounds"]) and str(n.get("text") or n.get("description") or "").strip()
            for n in nodes(observation)
        )
        if not inside_text:
            return "blank_new_chat"
    return None


def _has_existing_messages(observation) -> bool:
    if any(_short_id(n).startswith("msg_action_") for n in nodes(observation)):
        return True
    for marker in ("message_left_container", "message_right_container", "ll_reference_title",
                   "tv_reference_title", "risk_warning_content", "start_action_container"):
        if _by_id(observation, marker) is not None:
            return True
    msg_list = message_list_node(observation)
    if msg_list is not None:
        lw, lh = observation.logical_size
        # Detect right-aligned user question bubble when welcome onboarding is present
        for node in nodes(observation):
            if (node.get("class_name") == "android.widget.TextView"
                    and not node.get("resource_id")
                    and node.get("clickable")
                    and _contains(msg_list["bounds"], node["bounds"])
                    and node["bounds"][0] >= lw * 0.25
                    and node["bounds"][2] >= lw * 0.85
                    and node["bounds"][3] - node["bounds"][1] >= lh * 0.025
                    and str(node.get("text") or "").strip()):
                return True
    return False


def _learned_welcome(observation, message_list, question):
    from ..goals import role_nodes
    from ..images import _image
    import numpy as np

    headers = role_nodes(observation, "session_welcome")
    if not headers:
        return Missing("尚未找到可验证的豆包新会话欢迎标题", ("session_welcome",))
    if len(headers) != 1:
        return Conflict("欢迎标题不唯一")
    title = headers[0]
    box, window = title["bounds"], message_list["bounds"]
    label = str(title.get("text") or "").strip()
    w, h = observation.logical_size
    if (not _contains(window, box) or title.get("clickable") or title.get("focused")
            or title.get("class_name", "").endswith(("Button", "EditText"))
            or not title.get("enabled", True) or not (box[0] < w * .5 < box[2])
            or not h * .012 <= box[3]-box[1] <= h * .14 or label == question
            or not re.fullmatch(r"(?:嗨|你好|欢迎|有什么|想聊|今天|现在|我能|需要|很高兴|可以|请问|开始|聊聊|Hi|Hello).{1,38}", label, re.I)
            or not re.search(r"聊|帮|欢迎|问我|豆包|对话|你好|需要什么", label)):
        return Conflict("锚点不是消息区内独立且居中的欢迎标题")
    for item in observation.nodes:
        if item is title or item is message_list:
            continue
        b = item["bounds"]
        if b[3] <= window[1] or b[1] >= window[3]:
            continue
        if (item.get("text") == label and _contains(box, b) and not item.get("clickable")):
            continue
        if (item.get("clickable") or item.get("focused") or item.get("text") or item.get("description")
                or item.get("package") not in (None, "", PACKAGE)):
            return Conflict("欢迎区存在其他消息、遮挡或交互控件")
    # The hierarchy alone cannot exclude a canvas-rendered history or overlay.
    l, t, r, b = map_bounds(window, observation.logical_size, observation.physical_size)
    x1, y1, x2, y2 = map_bounds(box, observation.logical_size, observation.physical_size)
    pixels = np.array(_image(observation.png).crop((l, t, r, b)).convert("L"), dtype=np.int16)
    background = np.median(pixels)
    pixels[max(0, y1-t-2):y2-t+2, max(0, x1-l-2):x2-l+2] = background
    if np.mean(np.abs(pixels - background) > 20) > .002:
        return Conflict("欢迎标题之外存在未识别的正文或遮挡像素")
    return Proven("learned_welcome", ("session_welcome",))


def assess_session(observation, expected_draft=None, *, step="doubao.new_session", baseline=None):
    if observation.package != PACKAGE:
        return Conflict("当前应用不是豆包")
    if not answer_ready(observation):
        return Missing("尚未确认豆包对话窗口及消息列表")
    editor = edit(observation, ID)
    editors = [n for n in nodes(observation) if n.get("class_name", "").endswith("EditText")]
    if editor is None or len(editors) != 1:
        return Conflict("文本输入框不唯一")
    draft = str(editor.get("text") or "")
    if not is_placeholder_text(draft) and not (expected_draft is not None and draft == expected_draft):
        return Conflict("输入框中有其他草稿")
    if step == "doubao.before_send" and (not expected_draft or draft != expected_draft):
        return Conflict("发送前无法完整回读本题")
    if loading_visible(observation) or _has_existing_messages(observation):
        return Conflict("正在加载或已有历史消息")
    if kind := _welcome_kind(observation):
        return Proven(kind)
    return _learned_welcome(observation, message_list_node(observation), expected_draft)


def clean_session(observation, expected_draft: str | None = None) -> bool:
    return isinstance(assess_session(observation, expected_draft), Proven)


def can_input_editor(scene):
    editor = edit(scene, ID)
    return bool(editor and editor.get("package") == PACKAGE and not personal_screen(scene)
                and not editor.get("focused") and _short_id(editor) == "input_text"
                and editor.get("class_name") == "android.widget.EditText"
                and not _by_id(scene, "action_send") and not _by_id(scene, "side_bar_container")
                and is_placeholder_text(editor.get("text")))


def reveal_session(engine, task, scene):
    """The keyboard can shrink an empty message list until the welcome title disappears."""
    device = engine.device
    if (task.get("phase") != "input" or task.get("submission") != {"status": "unattempted"}
            or not task.get("session_evidence") or personal_screen(scene)
            or engine.state.get("inflight") or engine.state.get("pending_request") or engine.state.get("exploration")
            or not isinstance(assess_session(scene, task["text"]), Missing)
            or not message_list_node(scene) or not edit(scene, ID, focused=True)
            or not callable(getattr(device, "hide_keyboard", None))
            or not callable(getattr(device, "keyboard_visible", None)) or not device.keyboard_visible()):
        return scene
    if not device.hide_keyboard(expected_package=PACKAGE):
        return scene
    engine.log("session_keyboard_dismissed")
    return engine.observe()


def reference_title_node(observation):
    if observation.package != PACKAGE:
        return None
    node = _by_id(observation, "tv_reference_title")
    if node is not None:
        text = str(node.get("text") or "").strip()
        if _REF_TITLE_RE.fullmatch(text):
            return node
    # Fallback when Doubao renames tv_reference_title: scan visible TextViews inside message_list.
    msg_list = message_list_node(observation)
    bounds_guard = msg_list["bounds"] if msg_list is not None else None
    for cand in nodes(observation):
        if cand.get("class_name", "").endswith("EditText"):
            continue
        if bounds_guard is not None and not _inside_vertical(bounds_guard, cand["bounds"]):
            continue
        text = str(cand.get("text") or "").strip()
        if text and _REF_TITLE_RE.fullmatch(text):
            return cand
    return None


def reference_count(observation) -> int:
    node = reference_title_node(observation)
    if node is None:
        return 0
    match = _REF_TITLE_RE.fullmatch(str(node.get("text") or "").strip())
    return int(match.group(1)) if match else 0


def reference_rows_visible(observation, viewport_physical) -> list[dict]:
    """Return visible expanded citation rows (tv_reference_index + tv_reference_content)."""
    if observation.package != PACKAGE:
        return []
    vis_nodes = nodes(observation)
    pw, ph = observation.physical_size
    indexes = []
    contents = []
    for node in vis_nodes:
        sid = _short_id(node)
        if sid == "tv_reference_index":
            phys = map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
            if viewport_physical[1] <= phys[1] and phys[3] <= viewport_physical[3]:
                indexes.append((node, phys))
        elif sid == "tv_reference_content" and str(node.get("text") or "").strip():
            phys = map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
            if viewport_physical[1] <= phys[1] and phys[3] <= viewport_physical[3]:
                contents.append((node, phys))
    rows = []
    for idx_node, idx_phys in indexes:
        raw_num = re.sub(r"[.、．\s]", "", str(idx_node.get("text") or ""))
        if not raw_num.isdigit():
            continue
        num = int(raw_num)
        for content_node, content_phys in contents:
            if abs(content_phys[1] - idx_phys[1]) <= ph * 0.012:
                rows.append({
                    "index": num,
                    "title": str(content_node.get("text") or "").strip(),
                    "bounds": content_phys,
                })
                break
    return rows


def reference_sheet_state(observation, *, require_ocr: bool = True) -> dict | None:
    """Detect Doubao 16.x modal '参考资料' bottom sheet and return its scrollable viewport."""
    if observation.package != PACKAGE:
        return None
    sheet = _by_id(observation, "design_bottom_sheet")
    rv = _by_id(observation, "recyclerView")
    if sheet is None or rv is None:
        return None
    title = _by_id(observation, "bottom_sheet_title")
    close = _by_id(observation, "bottom_sheet_close")
    ref_title = reference_title_node(observation)
    has_sheet_title = title is not None and str(title.get("text") or "").strip() == "参考资料"
    has_ref_inside = ref_title is not None and _inside_vertical(rv["bounds"], ref_title["bounds"])
    if not has_sheet_title and not (close is not None and has_ref_inside):
        return None
    pw, ph = observation.physical_size
    rv_phys = map_bounds(rv["bounds"], observation.logical_size, observation.physical_size)
    sheet_phys = map_bounds(sheet["bounds"], observation.logical_size, observation.physical_size)
    # Some Android 10 / EMUI builds report a slightly inset dialog width (e.g. 991 of 1080px)
    # even though the bottom sheet visibly spans full screen width.
    full_width = rv_phys[0] <= pw * 0.05 and rv_phys[2] >= pw * 0.85
    left = 0 if full_width else max(0, int(rv_phys[0]))
    right = int(pw) if full_width else min(int(pw), int(rv_phys[2]))
    top = max(0, int(rv_phys[1]))
    bottom = min(int(ph), int(rv_phys[3]))
    if bottom - top < ph * 0.20 or right - left < pw * 0.85:
        return None
    viewport = (left, top, right, bottom)
    rows = reference_rows_visible(observation, viewport)
    header_text = str(ref_title.get("text") or "").strip() if ref_title is not None else None
    header_bounds = (
        tuple(map(int, map_bounds(ref_title["bounds"], observation.logical_size, observation.physical_size)))
        if ref_title is not None else None
    )
    close_bounds = (
        tuple(map(int, map_bounds(close["bounds"], observation.logical_size, observation.physical_size)))
        if close is not None else None
    )
    return {
        "expanded": True,
        "sheet_bounds": tuple(map(int, sheet_phys)),
        "viewport": viewport,
        "close_bounds": close_bounds,
        "header_text": header_text,
        "header_bounds": header_bounds,
        "rows": rows,
        "row_indices": sorted({row["index"] for row in rows}),
    }


def onboarding_bottom_physical(observation) -> int | None:
    """Physical bottom Y of the animated onboarding avatar when visible in message_list."""
    if observation.package != PACKAGE:
        return None
    avatar = _by_id(observation, "onboarding")
    if avatar is None or avatar.get("class_name") != "android.widget.ImageView":
        return None
    phys = map_bounds(avatar["bounds"], observation.logical_size, observation.physical_size)
    return int(phys[3])


def sticky_reference_wrapper_physical(observation):
    """Physical bounds of Doubao's sticky reference header wrapper (including fade mask)."""
    if observation.package != PACKAGE:
        return None
    wrapper = _by_id(observation, "ll_reference_title_wrapper")
    if wrapper is None:
        return None
    return map_bounds(wrapper["bounds"], observation.logical_size, observation.physical_size)


def floating_scroll_button_physical(observation):
    """Physical bounds of Doubao's floating 'back to bottom' button (container includes shadow)."""
    if observation.package != PACKAGE:
        return None
    node = _by_id(observation, "fast_button") or _by_id(observation, "fast_button_icon")
    if node is None:
        return None
    return map_bounds(node["bounds"], observation.logical_size, observation.physical_size)


def open(engine, task):
    current = engine.observe()
    if current.package == PACKAGE and voice_mode_active(current):
        engine.perform(
            "doubao.text_mode",
            "豆包当前处于语音输入模式，单次点击切换为文本输入模式",
            PACKAGE,
            lambda obs: obs.package == PACKAGE and _by_id(obs, "input_text") is not None,
            defaults=[
                tap("resource_id", f"{PACKAGE}:id/action_input"),
                *label_taps(["文本输入"]),
            ],
            hints=["文本输入"],
            risk="toggle",
        )
    defaults = [
        tap("resource_id", f"{PACKAGE}:id/larus_chat_top_left_create_new_cvs"),
        *label_taps(["创建新对话", "开启新对话", "新对话", "开启新会话"]),
    ]
    verified = engine.perform(
        "doubao.new_session",
        "进入没有旧回答的豆包新对话首页并确认文本输入框就绪",
        PACKAGE,
        lambda obs: clean_session(obs, expected_draft=task["text"]),
        defaults=defaults,
        hints=["创建新对话|开启新对话|新对话"],
    )
    verdict = assess_session(verified, task["text"])
    if not isinstance(verdict, Proven):
        raise CaptureError("豆包新会话缺少独立证据")
    task["session_evidence"] = verdict.evidence


def validate_draft(observation, task):
    return isinstance(assess_session(observation, task["text"], step="doubao.before_send"), Proven)


def focus_defaults():
    return [
        tap("resource_id", f"{PACKAGE}:id/input_text"),
        tap("class_name", "android.widget.EditText"),
        *label_taps(["发消息或按住说话...", "发消息"]),
    ]


def send_defaults():
    return [
        tap("resource_id", f"{PACKAGE}:id/action_send"),
        *label_taps(["发送"]),
    ]


def sent(observation, task) -> bool:
    return (observation.package == PACKAGE and not personal_screen(observation) and not has_chat_draft(observation)
            and isinstance(submission_bubble(observation, task), Proven))


def auto_scrolled_after_send(observation, task) -> bool:
    if observation.package != PACKAGE or personal_screen(observation) or has_chat_draft(observation):
        return False
    editor = edit(observation, ID)
    if editor is None or not is_placeholder_text(editor.get("text", "")):
        return False
    if clean_session(observation):
        return False
    return message_list_node(observation) is not None and isinstance(submission_bubble(observation, task), Missing)


def _submission_scroll(scene, step):
    box = message_list_node(scene)["bounds"]
    height = box[3] - box[1]
    x = box[0] + (box[2] - box[0]) * (0.72 if step % 2 else 0.84)
    return (x, box[1] + height * 0.22), (x, box[1] + height * 0.75)


def confirm_submission(engine, task, observation=None):
    """Read-only upward scroll if fast streaming pushed Doubao's newly sent question off-top."""
    current = observation if observation is not None else engine.observe()
    if task.get("phase") != "submitting" or current.package != PACKAGE:
        return current
    return confirm_chat_submission(engine, task, current, ID, scroll_points=_submission_scroll, max_scrolls=5)


def goal_check(step, task):
    if step == "doubao.new_session":
        return lambda obs: clean_session(obs, expected_draft=task["text"] if task else None)
    if step == "doubao.text_mode":
        return lambda obs: obs.package == PACKAGE and _by_id(obs, "input_text") is not None
    return None


def can_enter_current(observation, task) -> bool:
    return False


def enter_answer(engine, task, evidence_dir=None):
    return None


def answer_viewport(observation, composer_bounds):
    lw, lh = observation.logical_size
    msg_list = message_list_node(observation)
    if msg_list is None or not composer_bounds:
        raise CaptureError("无法从豆包消息列表和输入栏确定回答视口，拒绝猜测裁剪边界")
    mb = msg_list["bounds"]
    # Exclude Doubao's transient right-edge RecyclerView scrollbar (~1.5% width)
    # while keeping full content_view margins (~3% width) untouched.
    rail = max(4, min(20, math.ceil(lw * .015)))
    left, top = max(0, mb[0]), mb[1]
    right = min(lw, mb[2]) - rail
    bottom = min([lh * .96, mb[3], *(box[1] - lh * .012 for box in composer_bounds)])
    if not 0 <= left < right <= lw or not 0 <= top < bottom <= lh or bottom - top < lh * .30:
        raise CaptureError("豆包回答视口异常，已在滚动前停止")
    return map_bounds((left, top, right, bottom), observation.logical_size, observation.physical_size)


def question_bubble_mask(r, g, b):
    return (r <= 110) & (g >= 55) & (g <= 190) & (b >= 170) & (b - r >= 80) & (b - g >= 35)


def question_bubble_from_nodes(observation, expected, viewport, content_top, mask, bubble_ocr_fn):
    pw, ph = observation.physical_size
    node_candidates = [
        node for node in observation.nodes
        if node.get("package") in ("", PACKAGE)
        and not node.get("class_name", "").endswith("EditText")
        and not str(node.get("resource_id") or "").endswith((":id/input_text", ":id/title"))
        and exact(node.get("text", "")) == expected
    ]
    for node in sorted(node_candidates, key=lambda n: n["bounds"][1], reverse=True):
        box = map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
        clamped = (max(viewport[0], box[0]), box[1], min(viewport[2], box[2]), box[3])
        if not (clamped[0] < clamped[2] and content_top < clamped[1] < clamped[3] < viewport[3]):
            continue
        if box[2] < pw * .80 or clamped[3] - clamped[1] < ph * .014 or clamped[3] - clamped[1] > (viewport[3] - viewport[1]) * .55:
            continue
        patch_blue = mask[clamped[1]:clamped[3], clamped[0]:clamped[2]]
        if patch_blue.size and float(patch_blue.mean()) >= .40:
            return {"bounds": tuple(map(int, clamped)), "text_bounds": tuple(map(int, clamped)),
                    "method": "doubao_question_node_and_blue_bubble"}
        lines = bubble_ocr_fn(observation, clamped)
        if lines and exact("".join(str(line.get("text") or line.get("description") or "").strip() for line in lines)) == expected:
            return {"bounds": tuple(map(int, clamped)), "text_bounds": tuple(map(int, clamped)),
                    "method": "doubao_question_node_and_exact_ocr"}
    return None


def capture_viewport_adjust(observation, base):
    pw, ph = observation.physical_size
    top, bottom = base[1], base[3]
    blockers = []
    floating = floating_scroll_button_physical(observation)
    if floating and base[1] < floating[1] < floating[3] <= base[3] + ph * .05:
        blockers.append(floating)
        bottom = min(bottom, floating[1] - math.ceil(pw * .01))
    sticky_ref = sticky_reference_wrapper_physical(observation)
    if sticky_ref and abs(sticky_ref[1] - base[1]) <= max(8, math.ceil(ph * .015)) and sticky_ref[3] < bottom - ph * .25:
        blockers.append(sticky_ref)
        top = max(top, sticky_ref[3] + math.ceil(pw * .005))
    return top, bottom, blockers


def stability_bounds(observation, viewport, navigation: bool):
    if navigation and observation is not None:
        avatar_bottom = onboarding_bottom_physical(observation)
        if avatar_bottom is not None and viewport[1] < avatar_bottom < viewport[3] - (viewport[3] - viewport[1]) * .25:
            return (viewport[0], avatar_bottom + 4, viewport[2], viewport[3])
    return viewport


def completion_check(observation, viewport_physical, base_loading: bool) -> tuple[bool, bool, bool]:
    loading = base_loading or loading_visible(observation)
    complete = answer_complete_visible(observation)
    return loading, complete, complete


def citation_state(observation, viewport, expected=None):
    sheet = reference_sheet_state(observation)
    if sheet is not None:
        header_text = sheet["header_text"] or (expected or "参考资料")
        canonical = exact(sheet["header_text"]) if sheet["header_text"] else (expected or "参考资料")
        expanded = (
            bool(sheet["rows"])
            and any(row["index"] == 1 for row in sheet["rows"])
            and (expected is None or sheet["header_text"] is None or expected == canonical)
        )
        return {
            "present": True,
            "expanded": bool(expanded),
            "mode": "sheet",
            "header": {"text": header_text, "bounds": sheet["header_bounds"] or sheet["viewport"], "canonical": canonical},
            "sheet": sheet,
            "method": "doubao_reference_sheet",
        }
    title_node = reference_title_node(observation)
    if title_node is None:
        return {"present": False, "expanded": False, "header": None}
    box = map_bounds(title_node["bounds"], observation.logical_size, observation.physical_size)
    if not viewport[1] <= box[1] <= viewport[1] + (viewport[3] - viewport[1]) * .65:
        return {"present": False, "expanded": False, "header": None}
    header_text = str(title_node.get("text") or "").strip()
    canonical = exact(header_text)
    pw, ph = observation.physical_size
    region = [
        round(max(0.0, box[0] / pw - 0.04), 4),
        round(max(0.0, box[1] / ph - 0.02), 4),
        round(min(1.0, box[2] / pw + 0.04), 4),
        round(min(1.0, box[3] / ph + 0.02), 4),
    ] if pw > 0 and ph > 0 else None
    rows = reference_rows_visible(observation, viewport)
    expanded = (
        bool(rows)
        and any(row["index"] == 1 for row in rows)
        and (expected is None or expected == canonical)
    )
    return {
        "present": True,
        "expanded": bool(expanded),
        "mode": "inline",
        "header": {
            "text": header_text,
            "bounds": tuple(box),
            "canonical": canonical,
            **({"region": region} if region is not None else {}),
        },
        "method": "doubao_reference_nodes",
    }


def citation_expand_spec(state):
    if state.get("method") != "doubao_reference_nodes":
        return None
    header = state.get("header") or {}
    region = header.get("region")
    text = str(header.get("text") or "").strip()
    defaults = []
    if region is not None:
        defaults.append({"actions": [{"type": "tap", "target": {"kind": "node", "attr": "resource_id", "value": f"{PACKAGE}:id/ll_reference_title", "region": region}}]})
        defaults.append({"actions": [{"type": "tap", "target": {"kind": "node", "attr": "resource_id", "value": f"{PACKAGE}:id/tv_reference_title", "region": region}}]})
        if text:
            defaults.append({"actions": [{"type": "tap", "target": {"kind": "node", "attr": "text", "value": text, "region": region}}]})
        defaults.append({"actions": [{"type": "tap", "target": {"kind": "ocr", "pattern": r"参考\s*\d+\s*篇资料", "region": region}}]})
    defaults.append({"actions": [{"type": "tap", "target": {"kind": "node", "attr": "resource_id", "value": f"{PACKAGE}:id/ll_reference_title"}}]})
    defaults.append({"actions": [{"type": "tap", "target": {"kind": "node", "attr": "resource_id", "value": f"{PACKAGE}:id/tv_reference_title"}}]})
    if text:
        defaults.append({"actions": [{"type": "tap", "target": {"kind": "node", "attr": "text", "value": text}}]})
    return tuple(defaults), (r"参考\s*\d+\s*篇资料",)


def dynamic_media_regions(observation, frame_bounds) -> list[list[int]]:
    """Detect embedded auto-play video/media cards inside Doubao's message_list."""
    from .common import detect_dynamic_media_regions

    msg_list = message_list_node(observation)
    list_bounds = msg_list["bounds"] if msg_list is not None else None
    return detect_dynamic_media_regions(observation, frame_bounds, package=PACKAGE, container_bounds=list_bounds)


def citation_sheet_close_spec():
    defaults = (
        {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "resource_id", "value": f"{PACKAGE}:id/bottom_sheet_close"}}]},
    )
    return (
        defaults,
        "关闭豆包参考资料底栏并恢复当前回答正文页；点击底栏关闭按钮，不新建会话、不切换题目",
        (r"^(?:关闭|close)$",),
        "toggle",
    )
