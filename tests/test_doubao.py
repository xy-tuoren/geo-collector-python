"""Synthetic unit tests for Doubao platform support and adaptive question-top alignment."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from geo_collector.capture import (
    AnswerCapture,
    answer_viewport,
    capture_viewport,
    citation_state,
    question_bubble,
)
from geo_collector.device import Observation
from geo_collector.images import CaptureError
from geo_collector.platforms import PACKAGES, PLATFORMS, doubao
from geo_collector.recovery import StepEngine
from geo_collector.rules import RuleStore
from geo_collector.workflow import run_questions
from test_capture import FakeDevice, FakeEngine


DOUBAO_PKG = doubao.PACKAGE
W, H = 540, 1200


def _node(short_id="", *, text="", desc="", cls="android.view.View", bounds=(0, 0, 100, 50),
          clickable=False, scrollable=False, focused=False, enabled=True, package=DOUBAO_PKG):
    rid = f"{DOUBAO_PKG}:id/{short_id}" if short_id else ""
    return {
        "resource_id": rid,
        "text": text,
        "description": desc,
        "class_name": cls,
        "bounds": tuple(bounds),
        "clickable": clickable,
        "scrollable": scrollable,
        "focused": focused,
        "enabled": enabled,
        "package": package,
    }


def _png_bytes(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _base_doubao_nodes(*, voice=False, input_text="发消息或按住说话...", focused=False, include_new_btn=True):
    nodes = [
        _node("chat_root", cls="android.widget.FrameLayout", bounds=(0, 0, W, H)),
        _node("title_container", cls="android.widget.LinearLayout", bounds=(0, 50, W, 120)),
        _node("message_list", cls="androidx.recyclerview.widget.RecyclerView",
              bounds=(0, 130, W, 1000), scrollable=True),
    ]
    if include_new_btn:
        nodes.append(_node("larus_chat_top_left_create_new_cvs", desc="创建新对话",
                           cls="android.widget.ImageView", bounds=(70, 58, 132, 118), clickable=True))
    if voice:
        nodes.append(_node("speak_area", cls="android.widget.FrameLayout", bounds=(75, 1090, 410, 1155)))
        nodes.append(_node("speak_normal", text="按住说话", cls="android.widget.TextView", bounds=(180, 1105, 300, 1140)))
        nodes.append(_node("action_input", desc="文本输入", cls="android.widget.ImageView",
                           bounds=(20, 1095, 70, 1150), clickable=True))
    else:
        nodes.append(_node("input_text", text=input_text, cls="android.widget.EditText",
                           bounds=(75, 1090, 410, 1155), clickable=True, focused=focused))
        if input_text and not doubao.is_placeholder_text(input_text):
            nodes.append(_node("action_send", desc="发送", cls="android.widget.ImageView",
                               bounds=(460, 1095, 515, 1150), clickable=True))
    return nodes


def _make_obs(nodes, image=None, texts=None, *, size=(W, H), package=DOUBAO_PKG):
    im = image if image is not None else Image.new("RGB", size, "white")
    return Observation(_png_bytes(im), "<hierarchy />", package, "AliasActivity1", size, im.size, "15.1.0", nodes, list(texts or []))


def _toolbar_nodes(y=880, *, variant="15.1.0", missing=None):
    if variant == "copy_regenerate":
        return [
            _node("msg_action_copy", desc="复制", bounds=(40, y, 80, y + 40), clickable=True),
            _node("msg_action_regenerate", desc="重新生成", bounds=(100, y, 140, y + 40), clickable=True),
        ]
    bar = _node("start_action_container", cls="android.widget.LinearLayout", bounds=(20, y, 420, y + 50))
    items = [
        ("msg_action_copy", "复制", (30, y + 5, 75, y + 45)),
        ("msg_action_re_tts", "朗读", (95, y + 5, 140, y + 45)),
        ("msg_action_like", "点赞", (160, y + 5, 205, y + 45)),
        ("msg_action_dislike", "点踩", (225, y + 5, 270, y + 45)),
        ("msg_action_share", "分享", (290, y + 5, 335, y + 45)),
    ]
    return [bar, *[_node(sid, desc=desc, bounds=box, clickable=True) for sid, desc, box in items if sid != missing]]


def test_doubao_registered_in_platforms():
    assert "doubao" in PLATFORMS
    assert PACKAGES["doubao"] == "com.larus.nova"
    assert PLATFORMS["doubao"].REENTER_SUPPORTED is False
    assert PLATFORMS["doubao"].ENTRY_STEP is None


@pytest.mark.parametrize("landing", ["sidebar", "chat", "draft", "other_version", "duplicate", "no_log"])
def test_resume_observed_doubao_menu_after_second_legacy_selector_disappears(tmp_path, landing):
    from dataclasses import replace
    from geo_collector.recovery import NeedsRepair, submit_repair
    from geo_collector.storage import read_json
    from geo_collector.tasks import activate, bind_tasks

    old = _make_obs(_base_doubao_nodes() + [
        _node("back_icon", desc="对话列表", bounds=(10, 58, 65, 115), clickable=True),
        *_toolbar_nodes(),
    ])
    sidebar = _make_obs([
        _node("side_bar_container", bounds=(0, 0, 450, H)),
        _node("side_bar_merged_main_title", text="豆包", bounds=(40, 65, 92, 110)),
        _node("container", bounds=(16, 122, 430, 180), clickable=True),
        _node("tv_item_hint", text="新对话", bounds=(80, 130, 150, 170)),
    ])
    welcome = _make_obs(_base_doubao_nodes(include_new_btn=False) + [
        _node("larus_mode_switch_welcome_title", text="有什么我能帮你的吗？",
              cls="android.widget.TextView", bounds=(100, 420, 440, 480)),
    ])

    class Phone:
        serial = "doubao-legacy"
        current = old

        def __init__(self):
            self.taps = []

        def observe(self, ocr=False):
            return self.current

        def tap(self, point, expected_package):
            assert expected_package == DOUBAO_PKG
            self.taps.append(point)
            self.current = sidebar if len(self.taps) == 1 else welcome

    task = dict(entry="doubao", index=1, text="合成测试", phase="open", status="running")
    phone, root, rules = Phone(), tmp_path / "batch", RuleStore(tmp_path / "rules")
    state = dict(mode="batch", tasks=[task], cursor=0, status="running")
    bind_tasks(state, phone.serial, new=True)
    activate(state, task)
    step = "doubao.new_session"
    recipe = {"actions": [{"type": "tap", "target": {"kind": "node", "attr": "resource_id",
                           "value": DOUBAO_PKG + ":id/" + name}}
                          for name in ("back_icon", "side_bar_create_conversation")]}
    rules.promote(DOUBAO_PKG, step, recipe, replace(old, version="14.5.0"), "agent")
    with pytest.raises(NeedsRepair) as stopped:
        doubao.open(StepEngine(phone, rules, root, state), task)
    first = Path(stopped.value.request)
    assert read_json(first)["uncertain_action"] and len(phone.taps) == 1

    # Relaunch the CLI on the same device. Proving the sidebar is not
    # evidence of an empty conversation and cannot trigger a tap itself.
    state = read_json(root / "调试产物/run.json")
    task = state["tasks"][0]
    if landing == "chat":
        phone.current = old
    elif landing == "draft":
        phone.current = _make_obs(_base_doubao_nodes(input_text="尚未发送的私人草稿") + _toolbar_nodes())
    elif landing == "other_version":
        phone.current = replace(sidebar, version="another")
    elif landing == "duplicate":
        phone.current = replace(sidebar, nodes=sidebar.nodes + [_node("another", text="新对话")])
    elif landing == "no_log":
        (root / "调试产物/events.jsonl").unlink()
    with pytest.raises(NeedsRepair) as resumed:
        doubao.open(StepEngine(phone, rules, root, state), task)
    new = Path(resumed.value.request)
    if landing not in ("sidebar", "chat"):
        assert first == new and read_json(new)["uncertain_action"]
        assert len(phone.taps) == 1 and state["inflight"]["step"] == step
        return
    assert new != first and len(phone.taps) == 1
    pending = read_json(new)
    assert not pending["uncertain_action"] and not pending["readonly"]
    assert task["submission"] == {"status": "unattempted"}
    target = ({"kind": "node", "attr": "text", "value": "新对话"} if landing == "sidebar" else
              {"kind": "node", "attr": "resource_id", "value": DOUBAO_PKG + ":id/larus_chat_top_left_create_new_cvs"})
    submit_repair(new, sha256=pending["sha256"], plan={"explore": True, "actions": [
        {"type": "tap", "target": target}]})
    doubao.open(StepEngine(phone, rules, root, state), task)
    assert len(phone.taps) == 2 and phone.taps[-1] == ((115, 150) if landing == "sidebar" else (101, 88))
    assert task["session_evidence"] and task["submission"] == {"status": "unattempted"}
    assert rules.get(DOUBAO_PKG, step)["recipe"] == recipe  # no promotion before batch verification


def test_doubao_clean_session_variants_and_rejections():
    # Variant 1: larus_mode_switch_welcome_title
    welcome_nodes = _base_doubao_nodes(include_new_btn=False) + [
        _node("larus_mode_switch_welcome_title", text="有什么我能帮你的吗？",
              cls="android.widget.TextView", bounds=(100, 420, 440, 480)),
    ]
    assert doubao.clean_session(_make_obs(welcome_nodes))

    # Variant 2: onboarding avatar + greeting
    onboarding_nodes = _base_doubao_nodes() + [
        _node("onboarding", cls="android.widget.ImageView", bounds=(160, 150, 380, 370)),
        _node("", text="嗨，我是豆包，今天有什么可以帮你的吗？",
              cls="android.widget.TextView", bounds=(30, 390, 510, 440)),
    ]
    assert doubao.clean_session(_make_obs(onboarding_nodes))

    # Rejects when an existing user bubble is present alongside onboarding
    dirty_onboarding = onboarding_nodes + [
        _node("", text="冠心病吃什么中成药", cls="android.widget.TextView",
              bounds=(250, 760, 520, 825), clickable=True),
    ]
    assert not doubao.clean_session(_make_obs(dirty_onboarding))

    # Rejects when non-placeholder draft text is in input_text unless matching expected_draft
    draft_nodes = _base_doubao_nodes(input_text="已有草稿", include_new_btn=False) + [
        _node("larus_mode_switch_welcome_title", text="有什么我能帮你的吗？",
              cls="android.widget.TextView", bounds=(100, 420, 440, 480)),
    ]
    draft_obs = _make_obs(draft_nodes)
    assert not doubao.clean_session(draft_obs)
    assert doubao.clean_session(draft_obs, expected_draft="已有草稿")
    assert not doubao.clean_session(draft_obs, expected_draft="另一题")

    # Rejects when voice mode is active
    voice_nodes = _base_doubao_nodes(voice=True, include_new_btn=False) + [
        _node("larus_mode_switch_welcome_title", text="有什么我能帮你的吗？",
              cls="android.widget.TextView", bounds=(100, 420, 440, 480)),
    ]
    assert doubao.voice_mode_active(_make_obs(voice_nodes))
    assert not doubao.clean_session(_make_obs(voice_nodes))

    # Rejects when existing message toolbar/markers are present
    with_toolbar = welcome_nodes + _toolbar_nodes()
    assert not doubao.clean_session(_make_obs(with_toolbar))


def test_doubao_completion_controls_and_loading_checks():
    obs_15 = _make_obs(_base_doubao_nodes() + _toolbar_nodes(variant="15.1.0"))
    assert doubao.completion_controls_variant(obs_15) == "main_conversation_toolbar"
    assert doubao.answer_complete_visible(obs_15)

    obs_legacy = _make_obs(_base_doubao_nodes() + _toolbar_nodes(variant="copy_regenerate"))
    assert doubao.completion_controls_variant(obs_legacy) == "copy_regenerate"
    assert doubao.answer_complete_visible(obs_legacy)

    # Rejects if one required action is missing
    obs_partial = _make_obs(_base_doubao_nodes() + _toolbar_nodes(variant="15.1.0", missing="msg_action_share"))
    assert doubao.completion_controls_variant(obs_partial) is None
    assert not doubao.answer_complete_visible(obs_partial)

    # Rejects if stop button or progress bar is visible
    obs_loading = _make_obs(_base_doubao_nodes() + _toolbar_nodes() + [
        _node("action_stop", desc="停止生成", bounds=(460, 1095, 515, 1150), clickable=True),
    ])
    assert doubao.loading_visible(obs_loading)
    assert not doubao.answer_complete_visible(obs_loading)


def test_doubao_dynamic_media_regions_detects_video_surface_and_ignores_text():
    video_nodes = _base_doubao_nodes() + [
        _node("video_player_container", cls="android.view.TextureView", bounds=(40, 260, 310, 740)),
        _node("", text="这是一段正常的医学科普回答正文文字内容，不应该被识别为视频播放器卡片区域。",
              cls="android.widget.TextView", bounds=(320, 260, 520, 740)),
        # Full-width wrapper should be ignored (> 65% width)
        _node("video_feed_wrapper", cls="android.widget.FrameLayout", bounds=(0, 200, W, 900)),
    ]
    obs = _make_obs(video_nodes)
    regions = doubao.dynamic_media_regions(obs, (0, 130, W, 1000))
    assert regions == [[36, 126, 314, 614]]


def test_doubao_viewport_occlusion_question_bubble_and_citations():
    question = "冠心病吃什么中成药"
    im = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(im)
    # Royal-blue Doubao question bubble on the right
    draw.rounded_rectangle((260, 170, 520, 235), 18, fill=(56, 115, 255))

    # Non-pinned reference wrapper (Frame 1) + floating button
    nodes = _base_doubao_nodes() + [
        _node("", text=question, cls="android.widget.TextView", bounds=(260, 170, 520, 235), clickable=True),
        _node("ll_reference_title_wrapper", bounds=(16, 260, 520, 325)),
        _node("ll_reference_title", bounds=(16, 260, 440, 310), clickable=True),
        _node("tv_reference_title", text="搜索 8 个关键词，参考 57 篇资料", bounds=(38, 275, 420, 305)),
        _node("fast_button", bounds=(215, 902, 325, 1012)),
        _node("fast_button_icon", desc="回到底部", bounds=(238, 926, 302, 990)),
    ]
    obs = _make_obs(nodes, im)
    vp = answer_viewport(obs)
    # Right scrollbar rail trimmed (~1.5% of 540 = 9px)
    assert vp[0] == 0 and vp[1] == 130 and vp[2] == W - 9 and vp[3] == 1000

    # Non-pinned reference wrapper stays inside Frame 1, while fast_button is excluded
    cvp, info = capture_viewport(obs, vp)
    assert cvp[1] == 130
    assert cvp[3] < 902
    assert info["occlusion_checked"] is True

    # Question bubble matches blue node and never matches input_text
    qb = question_bubble(obs, question, vp)
    assert qb is not None
    assert qb["method"] == "doubao_question_node_and_blue_bubble"
    assert qb["bounds"] == (260, 170, 520, 235)

    # Collapsed citations detected
    c_collapsed = citation_state(obs, vp)
    assert c_collapsed["present"] is True and c_collapsed["expanded"] is False
    assert c_collapsed["method"] == "doubao_reference_nodes"

    # Expanded citations require visible row 1 with index + content
    expanded_nodes = nodes + [
        _node("tv_reference_index", text="1.", bounds=(38, 345, 62, 372)),
        _node("tv_reference_content", text="冠心病中成药临床应用指南", bounds=(70, 345, 480, 372)),
    ]
    c_expanded = citation_state(_make_obs(expanded_nodes, im), vp)
    assert c_expanded["present"] is True and c_expanded["expanded"] is True

    # Pinned sticky reference wrapper at message_list top is excluded on scrolled frames
    pinned_nodes = _base_doubao_nodes() + [
        _node("ll_reference_title_wrapper", bounds=(16, 130, 520, 196)),
        _node("tv_reference_title", text="搜索 8 个关键词，参考 57 篇资料", bounds=(38, 142, 420, 172)),
        _node("fast_button", bounds=(215, 902, 325, 1012)),
    ]
    pinned_cvp, _ = capture_viewport(_make_obs(pinned_nodes), vp)
    assert pinned_cvp[1] > 196
    assert pinned_cvp[3] < 902


def test_adaptive_position_handles_low_bubble_overshoot_and_scroll_end(tmp_path):
    # Case 1: Bubble starts at ratio ~0.58 (WorkBuddy Xiaohe q6 case) — aligns cleanly in <= 2 swipes.
    class LowBubbleDevice(FakeDevice):
        def __init__(self, *, bubble_y=378, short_doc=False):
            super().__init__(references=False)
            self.height = 600 if short_doc else 1700
            self.bubble_y = bubble_y
            self.short_doc = short_doc
            self.gain = 1.0

        def observe(self, ocr=False):
            document = Image.new("RGB", (360, self.height), "white")
            draw = ImageDraw.Draw(document)
            # Previous answer tail above the bubble
            rng = np.random.default_rng(7)
            for y in range(20, self.bubble_y - 30, 28):
                draw.text((16, y), "PREV " + " ".join(str(n) for n in rng.integers(100, 999, 8)), fill="#555555")
            draw.rounded_rectangle((90, self.bubble_y, 340, self.bubble_y + 70), 20, fill="#00bdb2")
            draw.text((120, self.bubble_y + 24), "Example full question", fill="white")
            texts = [{"text": self.question, "confidence": .99,
                      "bounds": (115, self.bubble_y + 20, 320, self.bubble_y + 44)}]
            for y in range(self.bubble_y + 95, self.height - 20, 28):
                line = "Answer content " + " ".join(str(n) for n in rng.integers(100, 999, 6))
                draw.text((16, y), line, fill="black")
                texts.append({"text": line, "confidence": .99, "bounds": (16, y, 340, y + 16)})
            screen = Image.new("RGB", (360, 800), "#eeeeee")
            screen.paste(document.crop((0, round(self.offset), 360, round(self.offset) + 600)), (0, 80))
            visible = []
            for item in texts:
                l, t, r, b = item["bounds"]
                t, b = t - self.offset + 80, b - self.offset + 80
                if 80 <= t < b <= 680:
                    visible.append({**item, "bounds": (l, t, r, b)})
            nodes = [
                {"text": "", "class_name": "android.widget.ScrollView", "scrollable": True,
                 "bounds": (0, 80, 360, 680), "package": self.package},
                {"text": "输入问题", "class_name": "android.widget.EditText",
                 "bounds": (0, 700, 360, 775), "package": self.package},
            ]
            return Observation(_png_bytes(screen), "<hierarchy />", self.package, "DoctorActivity",
                               (360, 800), (360, 800), "1", nodes, visible)

        def swipe(self, start, end, duration=.4, expected_package=None):
            self.swipes.append((start, end))
            delta = (start[1] - end[1]) * self.gain
            self.offset = max(0, min(max(0, self.height - 600), self.offset + delta))

    # Subcase A: ratio 0.58 aligns rapidly without hitting attempt cap
    dev = LowBubbleDevice(bubble_y=348)  # 348 / 600 = 0.58
    eng = FakeEngine(dev)
    cap = AnswerCapture(dev, eng)
    cap._sleep = lambda _: None
    cap.package = dev.package
    cap.viewport = (0, 80, 360, 680)
    cap.geometry = ((360, 800), (360, 800))
    obs, target = cap._position(dev.observe(), dev.question)
    ratio = (target["bounds"][1] - cap.viewport[1]) / (cap.viewport[3] - cap.viewport[1])
    assert ratio <= 0.20
    assert len(dev.swipes) <= 2

    # Subcase B: High fling gain causes overshoot, then step-back recovers cleanly
    dev_over = LowBubbleDevice(bubble_y=348)
    dev_over.gain = 2.0  # first downward swipe overshoots bubble past top
    eng_over = FakeEngine(dev_over)
    cap_over = AnswerCapture(dev_over, eng_over)
    cap_over._sleep = lambda _: None
    cap_over.package = dev_over.package
    cap_over.viewport = (0, 80, 360, 680)
    cap_over.geometry = ((360, 800), (360, 800))
    obs_over, target_over = cap_over._position(dev_over.observe(), dev_over.question)
    ratio_over = (target_over["bounds"][1] - cap_over.viewport[1]) / (cap_over.viewport[3] - cap_over.viewport[1])
    assert ratio_over <= 0.20

    # Subcase C: Physically at scroll end with short answer below -> accepted via question_top_at_scroll_end
    dev_end = LowBubbleDevice(bubble_y=320, short_doc=True)  # ratio 0.533, height == viewport (cannot scroll further)
    eng_end = FakeEngine(dev_end)
    cap_end = AnswerCapture(dev_end, eng_end)
    cap_end._sleep = lambda _: None
    cap_end.package = dev_end.package
    cap_end.viewport = (0, 80, 360, 680)
    cap_end.geometry = ((360, 800), (360, 800))
    _, target_end = cap_end._position(dev_end.observe(), dev_end.question)
    assert target_end is not None
    assert any(ev == "question_top_at_scroll_end" for ev, _ in eng_end.events)


class SyntheticDoubaoPhone:
    """Full end-to-end synthetic Doubao 15.1.0 phone with voice toggle, citations, sticky header and floating button."""

    serial = "synthetic-doubao-1"

    def __init__(self):
        self.package = DOUBAO_PKG
        self.voice_mode = True
        self.stage = "old_chat"  # old_chat | clean | answer
        self.focused = False
        self.draft = ""
        self.question = ""
        self.offset = 0.0
        self.expanded = False
        self.has_references = True
        self.doc_height = 2400
        self.calls = []

    def launch(self, package, restart=False):
        self.calls.append(("launch", package, restart))
        self.package = package

    def _hit(self, x, y, box):
        return box[0] <= x <= box[2] and box[1] <= y <= box[3]

    def tap(self, point, expected_package=None):
        x, y = point
        assert expected_package in (None, self.package)
        self.calls.append(("tap", round(x), round(y)))
        if self.voice_mode and self._hit(x, y, (20, 1095, 70, 1150)):
            self.voice_mode = False
            return
        if self.stage != "clean" and self._hit(x, y, (70, 58, 132, 118)):
            self.stage = "clean"
            self.draft = ""
            self.focused = False
            self.offset = 0.0
            self.expanded = False
            return
        if not self.voice_mode and self._hit(x, y, (75, 1090, 410, 1155)):
            self.focused = True
            return
        if not self.voice_mode and self.draft and self._hit(x, y, (460, 1095, 515, 1150)):
            self.question = self.draft
            self.draft = ""
            self.focused = False
            self.stage = "answer"
            self.has_references = ("冠心病" in self.question)
            self.expanded = False
            # Start scrolled down near bottom like Doubao streaming
            self.offset = float(self.doc_height - 870)
            return
        if self.stage == "answer" and self.has_references:
            ref_top = 130 + 180 - self.offset
            if self._hit(x, y, (16, max(130, ref_top), 440, max(130, ref_top) + 60)):
                self.expanded = not self.expanded

    def input_text(self, text, expected_package=None, clear=True):
        assert expected_package == self.package
        assert self.focused and not self.voice_mode
        self.calls.append(("input_text", text))
        self.draft = text
        # Match real Doubao 15.1.0 behavior where IME restore blurs input_text while keeping text + action_send
        self.focused = False

    def swipe(self, start, end, duration=0.4, expected_package=None):
        assert expected_package == self.package
        self.calls.append(("swipe", round(start[1] - end[1])))
        if self.stage == "answer":
            max_off = max(0, self.doc_height - 870)
            self.offset = max(0.0, min(float(max_off), self.offset + (start[1] - end[1])))

    def observe(self, ocr=False):
        if self.stage == "clean":
            nodes = _base_doubao_nodes(
                voice=self.voice_mode,
                input_text=self.draft if self.draft else "发消息或按住说话...",
                focused=self.focused,
                include_new_btn=False,
            ) + [
                _node("larus_mode_switch_welcome_title", text="有什么我能帮你的吗？",
                      cls="android.widget.TextView", bounds=(100, 420, 440, 480)),
            ]
            return _make_obs(nodes)

        if self.stage == "old_chat":
            nodes = _base_doubao_nodes(voice=self.voice_mode, focused=self.focused) + _toolbar_nodes()
            return _make_obs(nodes)

        # Render full synthetic Doubao answer document (viewport 0..540 x 130..1000, height=870)
        doc = Image.new("RGB", (W, self.doc_height), "white")
        draw = ImageDraw.Draw(doc)
        # User blue bubble near doc y=40..105
        draw.rounded_rectangle((220, 40, 520, 105), 18, fill=(56, 115, 255))
        draw.text((240, 62), self.question, fill="white")
        body_start = 150
        nodes = _base_doubao_nodes(
            voice=self.voice_mode,
            input_text=self.draft if self.draft else "发消息或按住说话...",
            focused=self.focused,
            include_new_btn=True,
        )
        texts = []
        qb_screen_top = 130 + 40 - round(self.offset)
        qb_screen_bottom = 130 + 105 - round(self.offset)
        if 130 <= qb_screen_top < qb_screen_bottom <= 1000:
            nodes.append(_node("", text=self.question, cls="android.widget.TextView",
                               bounds=(220, qb_screen_top, 520, qb_screen_bottom), clickable=True))
            texts.append({"text": self.question, "confidence": 0.99,
                          "bounds": (225, qb_screen_top + 10, 515, qb_screen_bottom - 10)})

        if self.has_references:
            # Inline reference rows at doc y=250..460 when expanded
            if self.expanded:
                for i in range(1, 5):
                    ry = 250 + (i - 1) * 44
                    draw.text((38, ry), f"{i}. Ref source {i} clinical evidence", fill="#333333")
                    sy = 130 + ry - round(self.offset)
                    if 130 <= sy <= 965:
                        nodes.append(_node("tv_reference_index", text=f"{i}.", bounds=(38, sy, 62, sy + 24)))
                        nodes.append(_node("tv_reference_content", text=f"参考资料来源{i}", bounds=(70, sy, 460, sy + 24)))
                body_start = 460
            else:
                body_start = 260

        rng = np.random.default_rng(101 if self.has_references else 202)
        for y in range(body_start, self.doc_height - 130, 32):
            line = f"Y{y:04d} " + " ".join(str(n) for n in rng.integers(1000, 9999, 7))
            draw.text((22, y), line, fill="#111111")
            sy = 130 + y - round(self.offset)
            if 130 <= sy <= 975:
                texts.append({"text": "医疗科普建议 " + line, "confidence": 0.99, "bounds": (22, sy, 500, sy + 18)})

        # Render toolbar at bottom of doc (y = doc_height - 100)
        tb_y = self.doc_height - 100
        draw.rectangle((20, tb_y, 350, tb_y + 44), fill="#f3f3f3")
        tb_screen_y = 130 + tb_y - round(self.offset)
        if 130 <= tb_screen_y and tb_screen_y + 50 <= 1000:
            nodes.extend(_toolbar_nodes(y=tb_screen_y))

        screen = Image.new("RGB", (W, H), "#f6f6f6")
        screen.paste(doc.crop((0, round(self.offset), W, round(self.offset) + 870)), (0, 130))
        sdraw = ImageDraw.Draw(screen)

        # Sticky reference wrapper pins to y=130 once scrolled past its natural position (doc y=180)
        if self.has_references:
            natural_y = 130 + 180 - round(self.offset)
            pinned = natural_y < 130 and self.offset < self.doc_height - 1000
            if natural_y >= 130 and natural_y + 66 <= 1000:
                sdraw.rectangle((16, natural_y, 520, natural_y + 66), fill="#f2f4f8")
                sdraw.text((38, natural_y + 18), "REF 57", fill="#222222")
                nodes.append(_node("ll_reference_title_wrapper", bounds=(16, natural_y, 520, natural_y + 66)))
                nodes.append(_node("ll_reference_title", bounds=(16, natural_y, 440, natural_y + 56), clickable=True))
                nodes.append(_node("tv_reference_title", text="搜索 8 个关键词，参考 57 篇资料",
                                   bounds=(38, natural_y + 14, 420, natural_y + 44)))
            elif pinned:
                sdraw.rectangle((16, 130, 520, 196), fill="#e8edf5")
                sdraw.text((38, 148), "STICKY REF 57", fill="#222222")
                nodes.append(_node("ll_reference_title_wrapper", bounds=(16, 130, 520, 196)))
                nodes.append(_node("ll_reference_title", bounds=(16, 130, 440, 186), clickable=True))
                nodes.append(_node("tv_reference_title", text="搜索 8 个关键词，参考 57 篇资料",
                                   bounds=(38, 144, 420, 174)))

        # Floating "back to bottom" button visible whenever not at bottom
        if self.offset < self.doc_height - 920:
            sdraw.ellipse((238, 926, 302, 990), fill="#ffffff", outline="#cccccc")
            nodes.append(_node("fast_button", bounds=(215, 902, 325, 1012)))
            nodes.append(_node("fast_button_icon", desc="回到底部", bounds=(238, 926, 302, 990)))

        # Simulated transient right-edge scrollbar inside x=533..539 (trimmed by answer_viewport)
        sb_y = 150 + int((self.offset / max(1, self.doc_height - 870)) * 600)
        sdraw.rectangle((534, sb_y, 538, sb_y + 90), fill="#888888")

        return _make_obs(nodes, screen, texts)

    def screenshot(self):
        return self.observe().png

    def recognize(self, observation):
        return observation.texts


@pytest.mark.parametrize("scenario", ["welcome", "no_welcome", "draft", "history", "hidden"])
def test_doubao_resume_with_ime_rechecks_welcome_before_input(tmp_path, scenario):
    class KeyboardPhone(SyntheticDoubaoPhone):
        showing = scenario != "hidden"

        def keyboard_visible(self):
            return self.showing

        def hide_keyboard(self, expected_package):
            assert expected_package == DOUBAO_PKG and self.showing
            self.calls.append(("hide",))
            self.showing = False
            return True

        def observe(self, ocr=False):
            if not self.showing and scenario == "welcome":
                return super().observe(ocr)
            items = _base_doubao_nodes(input_text="别的草稿" if scenario == "draft" else "发消息...", focused=True)
            return _make_obs(items + (_toolbar_nodes() if scenario == "history" else []))

        def input_text(self, text, **kwargs):
            assert not self.showing and kwargs["expected_package"] == DOUBAO_PKG
            self.calls.append(("input", text))
            raise RuntimeError("stop at the input boundary")

    phone = KeyboardPhone()
    phone.voice_mode, phone.stage, phone.focused = False, "clean", True
    task = dict(entry="doubao", index=1, text="新的测试问题", phase="input",
                status="failed", session_evidence="welcome_title")
    state = dict(mode="batch", tasks=[task], cursor=0, status="incomplete")
    run_questions(phone, RuleStore(tmp_path / "rules"), tmp_path / "batch", state)
    assert phone.calls == ({"welcome": [("hide",), ("input", task["text"])],
                            "no_welcome": [("hide",)]}.get(scenario, []))
    assert task["submission"] == {"status": "unattempted"}


def test_doubao_verified_native_editor_avoids_opening_keyboard_and_requires_exact_readback(tmp_path):
    class NativeEditorPhone(SyntheticDoubaoPhone):
        def input_editor(self, text, *, expected_package, editor):
            assert expected_package == DOUBAO_PKG and not editor["focused"]
            assert editor["resource_id"] == DOUBAO_PKG + ":id/input_text"
            self.calls.append(("write", text))
            self.draft = text[:-1]

    phone = NativeEditorPhone()
    phone.voice_mode, phone.stage = False, "clean"
    task = dict(entry="doubao", index=1, text="测试原题", phase="input",
                status="failed", session_evidence="welcome_title")
    state = dict(mode="batch", tasks=[task], cursor=0, status="incomplete")
    run_questions(phone, RuleStore(tmp_path / "rules"), tmp_path / "batch", state)
    assert phone.calls == [("write", "测试原题")]
    assert task["submission"] == {"status": "unattempted"}
    assert "完整回读" in task["error"]


def test_doubao_full_workflow_two_questions_with_voice_toggle_sticky_header_and_verify(tmp_path, monkeypatch):
    from geo_collector import capture as cap_mod
    from geo_collector import cli

    # Speed up quiet window for unit test while keeping all verification gates intact
    orig_init = cap_mod.AnswerCapture.__init__

    def fast_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._sleep = lambda _: None
        self.quiet_seconds = 0.0

    monkeypatch.setattr(cap_mod.AnswerCapture, "__init__", fast_init)

    phone = SyntheticDoubaoPhone()
    run_dir = tmp_path / "doubao-batch"
    questions = [
        {"index": 1, "text": "冠心病吃什么中成药"},
        {"index": 2, "text": "发烧可以吃布洛芬吗"},
    ]
    run_state = {
        "mode": "batch",
        "serial": phone.serial,
        "entries": ["doubao"],
        "questions": questions,
        "tasks": [
            {"entry": "doubao", "index": q["index"], "text": q["text"], "status": "pending", "phase": "start"}
            for q in questions
        ],
        "cursor": 0,
        "status": "pending",
        "rule_root": str(tmp_path / "rules"),
    }
    store = RuleStore(tmp_path / "rules")
    # Follow the actual delivery PNG across the batch boundary. Each image
    # needs a format check and one full reconstruction before publication.
    reads = []
    open_image = Image.open

    def read_image(file, *args, **kwargs):
        if isinstance(file, Path) and file.is_relative_to(run_dir / "交付图片"):
            reads.append(file)
        return open_image(file, *args, **kwargs)

    with monkeypatch.context() as checks:
        checks.setattr(Image, "open", read_image)
        run_questions(phone, store, run_dir, run_state)

    assert run_state["status"] == "complete", (run_state, [p.read_text() for p in run_dir.rglob("failure.json")])
    delivered = set((run_dir / "交付图片").rglob("*.png"))
    assert set(reads) == delivered and all(reads.count(path) <= 2 for path in delivered)
    assert run_state.get("agent_requests", 0) == 0
    assert all(t["status"] == "complete" and t["outcome"] == "captured" for t in run_state["tasks"])
    # Verify voice mode was toggled once on q1
    assert phone.voice_mode is False
    # Verify offline audit passes completely (seams, query identity, expanded citations, PNG outputs)
    verified = cli.verify_run(run_dir)
    assert verified["complete"] is True, verified
    assert not verified["problems"], verified
    assert verified["captured"] == 2
    assert verified["agent_requests"] == 0
    from geo_collector.log_summary import run_statistics

    stats = run_statistics(run_dir)["by_entry"]["doubao"]
    assert stats["timed_captures"] == 2
    assert stats["median_uninterrupted_seconds"] > 0


def test_drawer_state_ignores_out_of_bounds_nodes_and_keeps_compact_top_card():
    from geo_collector.capture import _product_image_boxes, drawer_state

    pkg = "com.aurora.xiaohe.aidoctor"
    size = (1080, 2400)
    nodes = [
        # Offscreen animated/recycled node outside [0, 0, 1080, 2400] must not crash map_bounds
        {"package": pkg, "class_name": "android.widget.FrameLayout", "bounds": [0, -120, 1080, 100]},
        {"package": pkg, "class_name": "androidx.recyclerview.widget.RecyclerView", "scrollable": True,
         "bounds": [0, 379, 1080, 2334]},
        # Full unclipped 2-line compact top card (h=231, matching interior 2-line card)
        {"package": pkg, "class_name": "android.widget.FrameLayout", "bounds": [55, 379, 1025, 610]},
        {"package": pkg, "class_name": "android.widget.FrameLayout", "bounds": [55, 610, 1025, 841]},
        {"package": pkg, "class_name": "android.widget.FrameLayout", "bounds": [55, 841, 1025, 1140]},
        # Genuinely clipped bottom card (h=195 < 231 * 0.92)
        {"package": pkg, "class_name": "android.widget.FrameLayout", "bounds": [55, 2139, 1025, 2334]},
    ]
    texts = [
        {"text": "参考药品", "confidence": 0.99, "bounds": (442, 278, 637, 337)},
        {"text": "倍他乐克·琥珀酸美托洛尔缓释片", "confidence": 0.99, "bounds": (250, 453, 931, 505)},
    ]
    obs = _make_obs(nodes, Image.new("RGB", size, "white"), texts, size=size, package=pkg)
    ds = drawer_state(obs)
    assert ds is not None and ds["expanded"] is True
    assert ds["first_item"] == "倍他乐克琥珀酸美托洛尔缓释片"

    boxes = sorted(_product_image_boxes(obs, ds["viewport"], canvas_cards=True), key=lambda b: b[1])
    assert len(boxes) == 3  # 3 full cards kept, clipped bottom card excluded
    assert boxes[0][1] <= ds["first_item_bounds"][3] + size[1] * 0.04


def test_drawer_ready_waits_for_blank_loading_frame_before_layout_request():
    pkg = "com.aurora.xiaohe.aidoctor"
    size = (540, 1200)
    card_img = Image.new("RGB", size, "white")
    rng = np.random.default_rng(42)
    # Draw colorful loaded medicine images inside both card photo regions
    patch1 = Image.fromarray(rng.integers(20, 235, size=(80, 80, 3), dtype=np.uint8))
    patch2 = Image.fromarray(rng.integers(20, 235, size=(80, 80, 3), dtype=np.uint8))
    card_img.paste(patch1, (38, 225))
    card_img.paste(patch2, (38, 375))

    blank_nodes = [
        {"package": pkg, "class_name": "androidx.recyclerview.widget.RecyclerView", "scrollable": True,
         "bounds": [0, 190, 540, 1165]},
    ]
    loaded_nodes = blank_nodes + [
        {"package": pkg, "class_name": "android.widget.FrameLayout", "bounds": [28, 190, 512, 340]},
        {"package": pkg, "class_name": "android.widget.FrameLayout", "bounds": [28, 340, 512, 490]},
    ]
    blank_obs = _make_obs(
        blank_nodes, Image.new("RGB", size, "white"),
        [{"text": "参考药品", "confidence": 0.99, "bounds": (220, 140, 320, 170)}],
        size=size, package=pkg,
    )
    loaded_obs = _make_obs(
        loaded_nodes, card_img,
        [
            {"text": "参考药品", "confidence": 0.99, "bounds": (220, 140, 320, 170)},
            {"text": "示例药品名称", "confidence": 0.99, "bounds": (130, 225, 420, 255)},
        ],
        size=size, package=pkg,
    )

    class BlankThenLoadedDevice:
        def __init__(self):
            self.calls = 0

        def observe(self, ocr=False):
            self.calls += 1
            return blank_obs if self.calls <= 1 else loaded_obs

        def screenshot(self):
            return self.observe().png

        def recognize(self, obs):
            return obs.texts

    dev = BlankThenLoadedDevice()
    eng = FakeEngine(dev)
    cap = AnswerCapture(dev, eng)
    cap._sleep = lambda _: None
    cap.package = pkg
    cap.geometry = (size, size)
    cap.viewport = (0, 190, 540, 1165)
    cap._settled = lambda initial=None, **kw: initial if initial is not None else dev.observe()
    res_obs, boxes = cap._drawer_ready(blank_obs)
    assert res_obs is loaded_obs
    assert len(boxes) >= 1


def test_doubao_16_reference_bottom_sheet_end_to_end_and_verify(tmp_path, monkeypatch):
    from geo_collector import capture as cap_mod
    from geo_collector import cli

    orig_init = cap_mod.AnswerCapture.__init__

    def fast_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._sleep = lambda _: None
        self.quiet_seconds = 0.0

    monkeypatch.setattr(cap_mod.AnswerCapture, "__init__", fast_init)

    class Doubao16SheetPhone(SyntheticDoubaoPhone):
        def __init__(self):
            super().__init__()
            self.voice_mode = False
            self.sheet_open = False
            self.sheet_expanded_full = False
            self.sheet_offset = 0.0
            self.sheet_doc_height = 1200

        def tap(self, point, expected_package=None):
            x, y = point
            if self.sheet_open:
                close_top = 150 if self.sheet_expanded_full else 620
                if self._hit(x, y, (20, close_top, 75, close_top + 60)):
                    self.sheet_open = False
                    self.sheet_offset = 0.0
                    self.sheet_expanded_full = False
                return
            was_expanded = self.expanded
            super().tap(point, expected_package=expected_package)
            if self.expanded and not was_expanded:
                # Doubao 16.x opens modal bottom sheet instead of expanding inline
                self.expanded = False
                self.sheet_open = True
                self.sheet_offset = 0.0
                self.sheet_expanded_full = False

        def swipe(self, start, end, duration=0.4, expected_package=None):
            if self.sheet_open:
                assert expected_package == self.package
                if not self.sheet_expanded_full and start[1] > end[1]:
                    # Simulate half-expanded BottomSheetBehavior expanding taller on first upward drag
                    self.sheet_expanded_full = True
                    return
                rv_h = 900 if self.sheet_expanded_full else 450
                max_off = max(0, self.sheet_doc_height - rv_h)
                self.sheet_offset = max(0.0, min(float(max_off), self.sheet_offset + (start[1] - end[1])))
                return
            super().swipe(start, end, duration=duration, expected_package=expected_package)

        def observe(self, ocr=False):
            if not self.sheet_open:
                return super().observe(ocr=ocr)
            sheet_top = 140 if self.sheet_expanded_full else 610
            rv_top = sheet_top + 90
            rv_bottom = 1130
            rv_h = rv_bottom - rv_top
            # Simulate EMUI Android 10 right-edge dialog inset (495 of 540px)
            doc = Image.new("RGB", (540, self.sheet_doc_height), "white")
            draw = ImageDraw.Draw(doc)
            draw.text((24, 16), "搜索 8 个关键词，参考 57 篇资料", fill=(50, 50, 50))
            rng = np.random.default_rng(19)
            row_nodes = []
            for idx in range(1, 13):
                ry = 80 + (idx - 1) * 85
                title = f"临床肥胖治疗指南与共识条目{idx:02d} ({int(rng.integers(2018, 2026))})"
                draw.text((24, ry), f"{idx}. {title}", fill=(20, 80, 210))
                sy = int(ry - self.sheet_offset + rv_top)
                if rv_top <= sy and sy + 32 <= rv_bottom:
                    row_nodes.append(_node("tv_reference_index", text=f"{idx}.", cls="android.widget.TextView", bounds=(24, sy, 62, sy + 32)))
                    row_nodes.append(_node("tv_reference_content", text=title, cls="android.widget.TextView", bounds=(64, sy, 490, sy + 32), clickable=True))
            screen = Image.new("RGB", (540, 1200), (140, 140, 140))
            ImageDraw.Draw(screen).rectangle((0, sheet_top, 540, 1200), fill="white")
            screen.paste(doc.crop((0, round(self.sheet_offset), 540, round(self.sheet_offset) + rv_h)), (0, rv_top))
            nodes = [
                _node("design_bottom_sheet", cls="android.widget.FrameLayout", bounds=(0, sheet_top, 495, rv_bottom)),
                _node("bottom_sheet_close", cls="android.widget.ImageView", bounds=(22, sheet_top + 18, 72, sheet_top + 68), clickable=True),
                _node("bottom_sheet_title", text="参考资料", cls="android.widget.TextView", bounds=(100, sheet_top + 26, 440, sheet_top + 60)),
                _node("recyclerView", cls="androidx.recyclerview.widget.RecyclerView", bounds=(0, rv_top, 495, rv_bottom), scrollable=True),
            ]
            if self.sheet_offset < 10:
                nodes.append(_node("tv_reference_title", text="搜索 8 个关键词，参考 57 篇资料", cls="android.widget.TextView",
                                   bounds=(24, rv_top + 12, 420, rv_top + 48)))
            nodes.extend(row_nodes)
            return _make_obs(nodes, screen, [])

    phone = Doubao16SheetPhone()
    run_dir = tmp_path / "doubao16-batch"
    questions = [{"index": 1, "text": "冠心病吃什么中成药"}]
    run_state = {
        "mode": "batch",
        "serial": phone.serial,
        "entries": ["doubao"],
        "questions": questions,
        "tasks": [{"entry": "doubao", "index": 1, "text": "冠心病吃什么中成药", "status": "pending", "phase": "start"}],
        "cursor": 0,
        "status": "pending",
        "rule_root": str(tmp_path / "rules"),
    }
    store = RuleStore(tmp_path / "rules")
    run_questions(phone, store, run_dir, run_state)

    assert run_state["status"] == "complete", (run_state, [p.read_text() for p in run_dir.rglob("failure.json")])
    assert run_state.get("agent_requests", 0) == 0
    assert phone.sheet_open is False
    delivery_dir = run_dir / "交付图片" / "doubao" / "001"
    assert (delivery_dir / "回答_001.png").is_file()
    assert (delivery_dir / "回答_参考资料_001.png").is_file()
    # EMUI inset width 495 must have been widened to full 540px in delivered reference sheet image.
    with Image.open(delivery_dir / "回答_参考资料_001.png") as im:
        assert im.size[0] == 540
    verified = cli.verify_run(run_dir)
    assert verified["complete"] is True and not verified["problems"], verified
    assert verified["captured"] == 1 and verified["agent_requests"] == 0


def test_doubao_late_mounting_livestream_card_settles_and_completes(tmp_path):
    """Regression for real doubao/001 timeout: a livestream card that mounts AFTER probe #3
    must still be discovered via periodic dynamic_media_regions refresh and excluded in _complete()."""
    from geo_collector.capture import AnswerCapture

    class LateLivestreamDoubaoPhone:
        serial = "doubao-late-live"
        package = DOUBAO_PKG

        def __init__(self):
            self.question = "烫伤膏哪个品牌好？"
            self.tick = 0
            self.clock_val = 0.0

        def recognize(self, obs):
            return obs.texts

        def _render_frame(self):
            self.tick += 1
            W, H = 540, 1200
            img = Image.new("RGB", (W, H), "#ffffff")
            draw = ImageDraw.Draw(img)
            draw.text((24, 150), "烫伤膏推荐如下：冰王烧烫膏、美宝湿润烧伤膏。", fill="#111111")
            nodes = _base_doubao_nodes()
            nodes.append(_node("", text="烫伤膏哪个品牌好？", cls="android.widget.TextView",
                               bounds=(200, 150, 510, 200), clickable=True))
            if self.clock_val < 3.0:
                # Active text streaming (changes every probe, NO livestream player yet!)
                draw.text((24, 220), f"正在流式输出第 {self.tick} 段文字...", fill="#111111")
                nodes.append(_node("action_stop", desc="停止生成", bounds=(460, 1085, 520, 1145), clickable=True))
            else:
                # Generation finished and mounted an auto-playing livestream card (pixels change every probe!)
                color = ((self.tick * 53) % 250, (self.tick * 97) % 250, (self.tick * 131) % 250)
                draw.rectangle((40, 260, 309, 739), fill=color)
                draw.text((24, 780), "以上建议仅供参考。", fill="#222222")
                nodes.append(_node("ttlive_player_render_view", cls="android.view.View", bounds=(40, 260, 310, 740)))
                nodes.extend(_toolbar_nodes(y=880))
            return _make_obs(nodes, img, [
                {"text": "烫伤膏推荐如下：冰王烧烫膏、美宝湿润烧伤膏。", "confidence": 0.99, "bounds": (24, 150, 500, 180)},
            ])

        def observe(self, ocr=False):
            return self._render_frame()

        def screenshot(self):
            return self._render_frame().png

        def probe_image(self):
            return self._render_frame().png

        def swipe(self, start, end, duration=0.4, expected_package=None):
            pass

    phone = LateLivestreamDoubaoPhone()

    class DummyEngine:
        state = {"entry": "doubao", "index": 1}
        def __init__(self):
            self.events = []
        def log(self, event, **fields):
            self.events.append((event, fields))
        def observe(self, ocr=False):
            return phone.observe(ocr=ocr)
        def save(self):
            pass

    eng = DummyEngine()
    cap = AnswerCapture(phone, eng, answer_page_check=doubao.answer_ready, answer_page_error=doubao.ANSWER_PAGE_ERROR)
    cap._clock = lambda: phone.clock_val
    cap._sleep = lambda dt: setattr(phone, "clock_val", phone.clock_val + max(0.05, float(dt)))
    cap.package = DOUBAO_PKG
    cap.question = phone.question
    cap.counter = 0
    cap.attempt = tmp_path / "attempt"
    cap.attempt.mkdir(parents=True, exist_ok=True)
    obs0 = phone.observe()
    cap.geometry = (tuple(obs0.logical_size), tuple(obs0.physical_size))
    cap.viewport = answer_viewport(obs0)
    cap._last = obs0

    final = cap._complete(obs0, phone.question)
    assert final is not None
    assert doubao.dynamic_media_regions(final, cap.viewport)
    assert any(ev == "answer_generation_complete" for ev, _ in eng.events)
    assert phone.clock_val < 20.0


def test_doubao_dual_livestream_carousel_switch_recognized_as_scroll_end(tmp_path):
    """Regression for real doubao/001 dual-livestream switch: when Doubao switches its single
    ttlive_player_render_view from the left card in frame N to the right card in frame N+1
    at the bottom of the answer, _stable_with_pair_media must still recognize unchanged static content."""
    from geo_collector.capture import AnswerCapture

    W, H = 540, 1200

    def _frame(left_color, active_side):
        img = Image.new("RGB", (W, H), "#ffffff")
        draw = ImageDraw.Draw(img)
        draw.text((24, 150), "烫伤膏推荐完成，以下为直播间参考：", fill="#111111")
        draw.rectangle((38, 220, 308, 680), fill=left_color)
        draw.rectangle((318, 220, 520, 680), fill=(210, 215, 220))
        draw.text((24, 740), "以上建议仅供参考，具体用药请遵医嘱。", fill="#222222")
        nodes = _base_doubao_nodes() + _toolbar_nodes(y=840)
        box = (38, 220, 308, 680) if active_side == "left" else (318, 220, 520, 680)
        nodes.append(_node("ttlive_player_render_view", cls="android.view.View", bounds=box))
        return _make_obs(nodes, img, [])

    obs_prev = _frame((20, 80, 200), "left")
    obs_curr = _frame((180, 40, 60), "right")

    class DummyEngine:
        state = {"entry": "doubao", "index": 1}

    cap = AnswerCapture(None, DummyEngine(), answer_page_check=doubao.answer_ready, answer_page_error=doubao.ANSWER_PAGE_ERROR)
    cap.package = DOUBAO_PKG
    vp = answer_viewport(obs_prev)
    ok, used_boxes = cap._stable_with_pair_media(obs_prev, obs_curr, vp, max_jitter=2)
    assert ok is True
    assert used_boxes == doubao.dynamic_media_regions(obs_prev, vp)
