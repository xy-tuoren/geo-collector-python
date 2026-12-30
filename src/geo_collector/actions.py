"""Action effects inferred from the goal and the live hit target, never from the proposal."""
from __future__ import annotations

import re

from .device import logical_to_physical, validate_geometry
from .rules import LocateError, locate
from .triage import account_control, personal_screen


NAME_SEARCH = "douyin-direct.name_search"
CONFIRM_SESSION = "douyin-direct.confirm_session"
SPECIAL = {NAME_SEARCH, CONFIRM_SESSION}
_SEND = re.compile(r"(?:确认|重新|立即|点击)?(?:发送|提交)(?:问题|消息|讯息|提问|咨询)?|send|submit", re.I)
_SEARCH = frozenset({"搜索", "搜一搜", "立即搜索", "Search", "search"})
_FORBIDDEN = re.compile(r"(?:去|立即|确认)?(?:购买|支付|付款|下单|转账|订阅)|删除.*|buy|pay|delete", re.I)
_SESSION = re.compile(r"(?:开启|创建|开始|发起)?新建?(?:会话|对话|聊天)|输入问题.*|输入消息")
_NON_SEND_COMPOSER = frozenset({
    "清除", "清空", "清除搜索内容", "清空搜索框", "清除输入", "返回", "关闭", "close", "取消",
    "更多", "语音", "按住说话", "切换语音", "切换文字输入", "语音通话", "拍照", "相册", "图片",
    "上传", "添加", "附件", "工具", "联网", "深度思考", "思考研究", "历史", "历史记录", "历史对话",
    "菜单", "设置", "分享", "收藏", "点赞", "点踩", "复制", "重答", "新建对话", "新对话", "开启新会话",
})
_NON_SEND_ID_RE = re.compile(r"(?:^|_)(?:clear|close|cancel|back|voice|mic|speak|camera|photo|album|gallery|attach|plus|add|more|menu|delete|buy|pay|new_chat|new_session)(?:_|$)", re.I)


def controlled(step):
    return step in SPECIAL or step.endswith(".send")


def _contains(box, point):
    return box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]


def _labels(scene, point, *, ocr):
    w, h = scene.logical_size
    if not (0 <= point[0] < w and 0 <= point[1] < h):
        raise LocateError("动作目标超出应用窗口")
    labels = set()
    editing = False
    for node in scene.nodes:
        box = node["bounds"]
        if not _contains(box, point) or (box[2]-box[0]) * (box[3]-box[1]) >= w*h*.2:
            continue
        if node.get("package") not in (None, "", scene.package) and node.get("clickable"):
            raise LocateError("实际落点被其他应用遮挡")
        if node.get("class_name", "").endswith("EditText"):
            # The field's hint or draft can literally be “发送消息”. It is data,
            # not the neighbouring submit button. Still check overlapping controls.
            editing = True
            continue
        labels.update(str(node.get(k) or "").strip() for k in ("text", "description"))
        name = str(node.get("resource_id") or "").rsplit("/", 1)[-1].lower()
        if re.search(r"(?:^|_)(send|submit|resend)(?:_|$)", name):
            labels.add("发送")
        if re.search(r"(?:^|_)(delete|buy|pay|purchase)(?:_|$)", name):
            labels.add("购买")
        if re.search(r"(?:^|_)(?:create_)?new_(?:chat|session|conversation|cvs)(?:_|$)", name):
            labels.add("新建对话")
    if ocr and not editing:
        physical = logical_to_physical(point, scene.logical_size, scene.physical_size)
        labels.update(line["text"].strip() for line in scene.texts if line.get("confidence", 0) >= .78
                      and _contains(line["bounds"], physical))
    return {re.sub(r"\s+", "", label) for label in labels if label}


def guard_navigation(action, point, scene, state, *, exploration=True):
    validate_geometry(scene.logical_size, scene.physical_size)
    if personal_screen(scene):
        raise LocateError("当前为登录或验证页面，不能执行导航")
    readonly = state.get("mode") == "current" or state.get("phase") in {"submitted", "capture"}
    if readonly and exploration and state.get("entry") == "doubao":
        from .platforms import doubao
        if doubao.has_chat_draft(scene):
            raise LocateError("当前对话有未发送的草稿，不能探索或切换会话")
    if action["type"] == "back" and exploration and (state.get("mode") == "current" or state.get("products_resume")):
        raise LocateError("当前回答和药品终止阶段不允许探索系统返回")
    if action["type"] != "tap":
        return
    target = action.get("target", {})
    if target.get("kind") == "node" and any(
            node.get(target["attr"]) == target["value"] and node.get("enabled") is False
            and _contains(node["bounds"], point) for node in scene.nodes):
        raise LocateError("目标控件尚未启用，不能点击")
    labels = _labels(scene, point, ocr=exploration)
    fields = [n for n in scene.nodes if n.get("class_name", "").endswith("EditText")]
    if any(_SEND.fullmatch(s) or _FORBIDDEN.fullmatch(s) for s in labels):
        raise LocateError("导航不能执行发送、购买或删除操作")
    if any(account_control(label) for label in labels):
        raise LocateError("导航不能执行登录或验证操作")
    if state.get("entry") == "douyin-direct" and labels & {"确定", "确认", "确认开启"}:
        raise LocateError("新会话确认仅允许由原确认步骤执行")
    if readonly and exploration and any(_SESSION.fullmatch(s) for s in labels):
        raise LocateError("已提交题目不能通过探索重新搜索或新建会话")
    if readonly and exploration and any(_contains(n["bounds"], point) for n in fields):
        raise LocateError("已有回答模式不能聚焦输入框")
    if labels & {"搜索", "搜一搜", "立即搜索", "Search"} and (
            readonly or any(n.get("text") for n in fields)):
        raise LocateError("搜索提交由原题提交器执行")


def _expected_question(state) -> str | None:
    if not isinstance(state, dict):
        return None
    if isinstance(state.get("question"), str) and state["question"]:
        return state["question"]
    entry, index = state.get("entry"), state.get("index")
    for task in state.get("tasks") or ():
        if (task.get("entry"), task.get("index")) == (entry, index) and isinstance(task.get("text"), str):
            return task["text"]
    return None


def _repaired_send_control_valid(step, point, scene, state, *, entry, built_in_found: bool) -> bool:
    """Allow safe Agent self-healing of a redesigned send/search button when strict proofs hold.

    Never relaxes:
    - Exact EditText draft readback (must be non-empty and match task question when known)
    - Forbidden/session/auth/non-send composer blacklists
    - Spatial proximity to the verified composer/search bar (never inside typing area or answer body)
    Pure-icon fallback (without explicit send/search text) is allowed ONLY when built-in
    `send_defaults()` failed to locate any send control on the current screen.
    """
    from .platforms import PLATFORMS, douyin_direct
    from .platforms.common import edit, exact

    if not (step.endswith(".send") or step == NAME_SEARCH):
        return False
    w, h = scene.logical_size
    px, py = point

    # 1) Full label & node inspection at the hit point (including OCR and resource_id cues).
    all_labels = _labels(scene, point, ocr=True)
    if any(_FORBIDDEN.fullmatch(s) or _SESSION.fullmatch(s) or account_control(s) or s in _NON_SEND_COMPOSER for s in all_labels):
        return False
    local_nodes = []
    for node in scene.nodes:
        box = node["bounds"]
        if not _contains(box, point):
            continue
        if node.get("package") not in (None, "", scene.package):
            continue
        if node.get("enabled") is False:
            return False
        rid_short = str(node.get("resource_id") or "").rsplit("/", 1)[-1]
        if rid_short and _NON_SEND_ID_RE.search(rid_short):
            return False
        area = (box[2] - box[0]) * (box[3] - box[1])
        if area < w * h * 0.12:
            local_nodes.append(node)

    # 2) Verified non-empty EditText matching the original question (or mini-app query).
    if entry == douyin_direct.ID and step != NAME_SEARCH:
        editor = (douyin_direct.chat_state(scene) or {}).get("input") or edit(scene, entry)
    else:
        search_entry = "douyin" if step == NAME_SEARCH else entry
        editor = edit(scene, search_entry, focused=True) or edit(scene, search_entry)
    if editor is None:
        return False
    draft = str(editor.get("text") or "")
    if not draft.strip():
        return False
    if step == NAME_SEARCH:
        if exact(draft).casefold() != exact(douyin_direct.QUERY).casefold():
            return False
    elif expected := _expected_question(state):
        if draft != expected:
            return False
    eb = editor["bounds"]
    if _contains(eb, point):
        return False

    platform = PLATFORMS["douyin" if step == NAME_SEARCH else entry]
    is_search = step == NAME_SEARCH or bool(getattr(platform, "REENTER_SUPPORTED", False))
    ew, eh = max(1.0, eb[2] - eb[0]), max(1.0, eb[3] - eb[1])

    # 3) Proof A: Explicit semantic send/search label in the composer/search-bar band.
    has_semantic_send = any(
        _SEND.fullmatch(s) or (is_search and s in _SEARCH)
        for s in all_labels
    )
    if has_semantic_send:
        if is_search:
            return py <= max(eb[3] + h * 0.10, h * 0.30)
        return py >= eb[1] - max(eh * 1.2, h * 0.08)

    # 4) Proof B: Redesigned pure-icon send button adjacent to editor (only when built-in defaults drifted).
    if built_in_found:
        return False
    if any(len(s) > 2 for s in all_labels):
        return False
    in_right_band = px >= max(eb[0] + ew * 0.50, w * 0.52)
    in_vertical_band = (eb[1] - max(eh * 1.0, h * 0.05)) <= py <= (eb[3] + max(eh * 1.8, h * 0.14))
    if not (in_right_band and in_vertical_band):
        return False

    # Confirm a distinct button-sized clickable node OR non-blank visual icon texture (never blank whitespace).
    has_clickable_btn = any(
        not n.get("class_name", "").endswith("EditText")
        and n.get("clickable")
        and (n["bounds"][2] - n["bounds"][0]) <= w * 0.28
        and (n["bounds"][3] - n["bounds"][1]) <= h * 0.10
        and (n["bounds"][2] - n["bounds"][0]) * (n["bounds"][3] - n["bounds"][1]) < w * h * 0.035
        for n in local_nodes
    )
    if has_clickable_btn:
        return True
    if any(not n.get("clickable") and str(n.get("text") or "").strip() for n in local_nodes):
        return False
    png_bytes = getattr(scene, "png", None)
    if isinstance(png_bytes, (bytes, bytearray)) and png_bytes:
        try:
            import io
            import numpy as np
            from PIL import Image
            pw, ph = scene.physical_size
            ppx, ppy = logical_to_physical(point, scene.logical_size, scene.physical_size)
            hw, hh = max(8, int(pw * 0.035)), max(8, int(ph * 0.020))
            box = (max(0, int(ppx - hw)), max(0, int(ppy - hh)), min(pw, int(ppx + hw)), min(ph, int(ppy + hh)))
            if box[2] > box[0] and box[3] > box[1]:
                with Image.open(io.BytesIO(png_bytes)) as im:
                    patch = np.asarray(im.convert("RGB").crop(box), dtype=np.float32)
                return float(patch.std()) >= 12.0
        except Exception:
            return False
    return False


def guard_dispatch(step, point, scene, state, assets):
    """A click can select a known dispatch control, never redefine its purpose."""
    from .platforms import PACKAGES, PLATFORMS, douyin_direct
    validate_geometry(scene.logical_size, scene.physical_size)
    if personal_screen(scene):
        raise LocateError("当前为登录或验证页面，不能提交原题")
    entry = state.get("entry")
    if (state.get("mode") == "current" or state.get("phase") in {"submitted", "capture", "submitting"}
            or scene.package != PACKAGES.get(entry) or not step.startswith(entry + ".")):
        raise LocateError("当前应用、入口或阶段没有发送权限")
    labels = _labels(scene, point, ocr=not any(n.get("text") or n.get("description") for n in scene.nodes
                                              if _contains(n["bounds"], point)))
    if any(_FORBIDDEN.fullmatch(s) or _SESSION.fullmatch(s) or account_control(s) for s in labels):
        raise LocateError("发送步骤的目标不是原提交控件")
    if step == CONFIRM_SESSION:
        target = douyin_direct.dialog_target(scene)
        if not target or not _contains(target["bounds"], point):
            raise LocateError("只有当前新会话确认弹窗的唯一确定按钮可用")
        return
    if entry == douyin_direct.ID and step != NAME_SEARCH:
        target = douyin_direct.send_target(scene)
        if target and _contains(target["bounds"], point):
            return
        if _repaired_send_control_valid(step, point, scene, state, entry=entry, built_in_found=target is not None):
            return
        raise LocateError("未确认直达入口的发送控件")
    platform = PLATFORMS["douyin" if step == NAME_SEARCH else entry]
    defaults = platform.send_defaults()
    built_in_found = False
    for default in defaults(scene) if callable(defaults) else defaults:
        try:
            expected = locate(default["actions"][0]["target"], scene, assets)
            built_in_found = True
            if all(abs(x - y) <= 1 for x, y in zip(expected, point)):
                return
        except (ValueError, RuntimeError, OSError):
            continue
    if _repaired_send_control_valid(step, point, scene, state, entry=entry, built_in_found=built_in_found):
        return
    raise LocateError("无法将落点核实为当前唯一发送或搜索控件")
