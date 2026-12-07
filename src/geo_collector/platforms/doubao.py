"""Native Doubao (com.larus.nova) navigation, session verification and completion checks."""
from __future__ import annotations

import re

from ..device import map_bounds
from .common import edit, exact, label_taps, nodes, tap


ID = "doubao"
PACKAGE = "com.larus.nova"
REENTER_SUPPORTED = False
ENTRY_STEP = None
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
    if _by_id(observation, "larus_mode_switch_welcome_title") is not None:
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


def clean_session(observation, expected_draft: str | None = None) -> bool:
    """Confirm Doubao is on a clean new conversation with text input ready."""
    if not answer_ready(observation):
        return False
    editor = edit(observation, ID)
    if editor is None:
        return False
    draft = str(editor.get("text") or "")
    if not is_placeholder_text(draft) and not (expected_draft is not None and draft == expected_draft):
        return False
    if loading_visible(observation) or _has_existing_messages(observation):
        return False
    return _welcome_kind(observation) is not None


def reference_title_node(observation):
    if observation.package != PACKAGE:
        return None
    node = _by_id(observation, "tv_reference_title")
    if node is None:
        return None
    text = str(node.get("text") or "").strip()
    if _REF_TITLE_RE.fullmatch(text):
        return node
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


def reference_sheet_state(observation) -> dict | None:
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
    engine.perform(
        "doubao.new_session",
        "进入没有旧回答的豆包新对话首页并确认文本输入框就绪",
        PACKAGE,
        lambda obs: clean_session(obs, expected_draft=task["text"]),
        defaults=defaults,
        hints=["创建新对话|开启新对话|新对话"],
    )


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
    if observation.package != PACKAGE:
        return False
    from ..capture import answer_viewport, question_bubble
    from ..images import CaptureError
    try:
        return question_bubble(observation, task["text"], answer_viewport(observation)) is not None
    except CaptureError:
        return False


def auto_scrolled_after_send(observation, task) -> bool:
    if observation.package != PACKAGE or sent(observation, task):
        return False
    editor = edit(observation, ID)
    if editor is None or not is_placeholder_text(editor.get("text", "")):
        return False
    if clean_session(observation):
        return False
    return message_list_node(observation) is not None


def confirm_submission(engine, task, observation=None):
    """Read-only upward scroll if fast streaming pushed Doubao's newly sent question off-top."""
    current = observation if observation is not None else engine.observe()
    if task.get("phase") != "submitting" or current.package != PACKAGE:
        return current
    if sent(current, task) or not auto_scrolled_after_send(current, task):
        return current
    msg_list = message_list_node(current)
    if msg_list is None:
        return current
    box = msg_list["bounds"]
    height = box[3] - box[1]
    for step in range(5):
        x = box[0] + (box[2] - box[0]) * (0.72 if step % 2 else 0.84)
        engine.device.swipe((x, box[1] + height * 0.22), (x, box[1] + height * 0.75), duration=0.35, expected_package=PACKAGE)
        after = engine.observe()
        if sent(after, task):
            engine.log("doubao_submission_confirmed_by_scroll", scrolls=step + 1, replayed=False)
            return after
        current = after
    return current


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
