"""Unit and end-to-end synthetic tests for native Qwen / 千问 (com.aliyun.tongyi)."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
import pytest

from geo_collector import cli
from geo_collector.capture import (
    AnswerCapture,
    _probe_has_user_bubble,
    answer_viewport,
    capture_viewport,
    citation_state,
    question_bubble,
)
from geo_collector.device import Observation
from geo_collector.fleet import _build_worker_command
from geo_collector.platforms import PLATFORMS, qianwen
from geo_collector.rules import RuleStore
from geo_collector.workflow import run_questions


QWEN_PKG = qianwen.PACKAGE


def _png_bytes(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _qnode(text="", desc="", rid="", cls="android.view.View", bounds=(0, 0, 100, 100),
           clickable=False, scrollable=False, focused=False, selected=False, enabled=True):
    return {
        "text": text,
        "description": desc,
        "resource_id": f"{QWEN_PKG}:id/{rid}" if rid else "",
        "class_name": cls,
        "bounds": tuple(bounds),
        "clickable": clickable,
        "scrollable": scrollable,
        "package": QWEN_PKG,
        "focused": focused,
        "selected": selected,
        "enabled": enabled,
    }


def _header_nodes(mode="fast"):
    return [
        _qnode(desc="打开侧边栏", cls="android.widget.FrameLayout", bounds=(11, 56, 66, 111), clickable=True),
        _qnode(desc="新建对话", cls="android.widget.ImageView", bounds=(66, 56, 121, 111), clickable=True),
        _qnode(desc="快速和千问Go!模式切换", cls="android.widget.FrameLayout", bounds=(168, 47, 371, 121), clickable=True),
        _qnode(desc="快速", cls="android.widget.FrameLayout", bounds=(168, 47, 270, 121), clickable=True, selected=(mode != "go")),
        _qnode(desc="千问Go!", cls="android.widget.FrameLayout", bounds=(270, 47, 371, 121), clickable=True, selected=(mode == "go")),
        _qnode(desc="开启自动语音朗读", cls="android.widget.ImageView", bounds=(419, 56, 474, 111), clickable=True),
    ]


def _composer_nodes(mode="fast", focused=False, draft="", loading=False):
    if focused:
        out = [
            _qnode(text="思考研究", cls="android.widget.TextView", bounds=(60, 502, 130, 526)),
            _qnode(text=draft if draft else "发消息...", cls="android.widget.EditText",
                   bounds=(16, 555, 518, 618), clickable=True, focused=True),
            _qnode(desc="语音输入", cls="android.widget.FrameLayout", bounds=(27, 625, 83, 681), clickable=True),
        ]
        if draft:
            out.append(_qnode(desc="发送消息", cls="android.widget.FrameLayout", bounds=(457, 625, 512, 681), clickable=True))
        return out
    placeholder = "给我布置一个任务" if mode == "go" else "发消息或按住说话..."
    out = [
        _qnode(cls="androidx.recyclerview.widget.RecyclerView", bounds=(0, 993, 540, 1060), scrollable=True),
        _qnode(text="思考研究" if mode != "go" else "云端", cls="android.widget.TextView", bounds=(60, 1023, 130, 1047)),
        _qnode(text="工作助理" if mode != "go" else "技能", cls="android.widget.TextView", bounds=(201, 1023, 271, 1047)),
        _qnode(desc="语音输入", cls="android.widget.FrameLayout", bounds=(27, 1084, 83, 1140), clickable=True),
        _qnode(text=placeholder, cls="android.widget.TextView", bounds=(86, 1097, 361, 1126)),
    ]
    if loading:
        out.append(_qnode(desc="取消", cls="android.widget.FrameLayout", bounds=(457, 1084, 512, 1140), clickable=True))
    else:
        out.append(_qnode(desc="添加附件", cls="android.widget.FrameLayout", bounds=(457, 1084, 512, 1140), clickable=True))
    return out


def _toolbar_nodes(y=935, full=True):
    actions = ["播放朗读", "分享回答", "复制回答"] + (["收藏回答", "重新生成回答"] if full else [])
    return [
        _qnode(desc=label, cls="android.widget.FrameLayout", bounds=(25 + i * 50, y, 69 + i * 50, y + 44), clickable=True)
        for i, label in enumerate(actions)
    ]


def _make_obs(nodes, image=None, texts=None, size=(540, 1200)):
    img = image if image is not None else Image.new("RGB", size, "white")
    return Observation(_png_bytes(img), "<hierarchy/>", QWEN_PKG, "com.ucpro.MainActivity", size, size, "7.7.7.3123", nodes, texts or [])


def test_qianwen_mode_normalization_and_cli_fleet_wiring(tmp_path):
    assert "qianwen" in PLATFORMS
    assert qianwen.normalize_mode(None) == "fast"
    assert qianwen.normalize_mode("快速") == "fast"
    assert qianwen.normalize_mode("思考研究") == "deep"
    assert qianwen.normalize_mode("deep") == "deep"
    assert qianwen.normalize_mode("千问Go!") == "go"
    assert qianwen.normalize_mode("go") == "go"
    with pytest.raises(ValueError, match="不支持的千问模式"):
        qianwen.normalize_mode("unknown-mode")

    parser = cli.parser()
    args = parser.parse_args(["run", "--entry", "qianwen", "--qianwen-mode", "思考研究", "--question", "测试题", "--output", str(tmp_path)])
    run_dir, state = cli.new_run(args)
    assert state["qianwen_mode"] == "deep"
    assert (run_dir / "调试产物" / "run.json").is_file()

    cmd = _build_worker_command(
        args,
        mode="run",
        shard={"serial": "dev1", "entries": ["qianwen"], "question_indices": [1], "questions": [{"index": 1, "text": "测试题"}]},
        rule_root=tmp_path / "rules",
        adb_path=None,
        device_output=tmp_path / "dev1",
    )
    assert "--qianwen-mode" in cmd and "思考研究" in cmd


def test_qianwen_clean_session_welcome_bar_vs_completion_bar_and_deep_pill():
    # Welcome screen with 3-button welcome bar must still count as clean_session and NOT complete!
    img_off = Image.new("RGB", (540, 1200), "white")
    ImageDraw.Draw(img_off).rectangle((60, 1023, 130, 1047), fill=(40, 40, 40))  # dark gray text = OFF
    nodes_welcome = (
        _header_nodes("fast")
        + [_qnode(text="嗨，我是千问，写文档、理思路...", cls="android.widget.TextView", bounds=(16, 242, 524, 350))]
        + _toolbar_nodes(y=381, full=False)
        + _composer_nodes("fast")
    )
    obs_welcome = _make_obs(nodes_welcome, img_off)
    assert qianwen.answer_ready(obs_welcome) is True
    assert qianwen.completion_toolbar_visible(obs_welcome) is False
    assert qianwen.deep_thinking_active(obs_welcome) is False
    assert qianwen.clean_session(obs_welcome, desired_mode="fast") is True
    assert qianwen.clean_session(obs_welcome, desired_mode="deep") is False

    # Indigo-blue text inside '思考研究' pill marks deep_thinking_active=True
    img_on = Image.new("RGB", (540, 1200), "white")
    ImageDraw.Draw(img_on).rectangle((60, 1023, 130, 1047), fill=(55, 70, 240))
    obs_deep = _make_obs(nodes_welcome, img_on)
    assert qianwen.deep_thinking_active(obs_deep) is True
    assert qianwen.clean_session(obs_deep, desired_mode="deep") is True
    assert qianwen.clean_session(obs_deep, desired_mode="fast") is False

    # 5-action toolbar marks answer_complete_visible=True and clean_session=False
    nodes_done = _header_nodes("fast") + _toolbar_nodes(y=935, full=True) + _composer_nodes("fast")
    obs_done = _make_obs(nodes_done, img_off)
    assert qianwen.answer_complete_visible(obs_done) is True
    assert qianwen.clean_session(obs_done, desired_mode="fast") is False

    # Sky-blue question bubble RGB [209, 233, 254] matches question_bubble and _probe_has_user_bubble
    img_q = Image.new("RGB", (540, 1200), "white")
    ImageDraw.Draw(img_q).rounded_rectangle((176, 150, 523, 210), radius=14, fill=(209, 233, 254))
    nodes_q = (
        _header_nodes("fast")
        + [_qnode(text="奥利司他和二甲双胍能一起吃吗", cls="android.widget.TextView", bounds=(176, 150, 523, 210), clickable=True)]
        + [_qnode(cls="android.widget.FrameLayout", bounds=(232, 923, 307, 998), clickable=True)]  # floating scroll btn
        + _composer_nodes("fast")
    )
    obs_q = _make_obs(nodes_q, img_q)
    vp = answer_viewport(obs_q)
    cvp, info = capture_viewport(obs_q, vp)
    assert cvp[3] < vp[3] and len(info["excluded_controls"]) == 1
    qb = question_bubble(obs_q, "奥利司他和二甲双胍能一起吃吗", vp)
    assert qb is not None and qb["method"] == "qianwen_question_node_and_blue_bubble"
    assert _probe_has_user_bubble(obs_q.png, QWEN_PKG, vp) is True


class SyntheticQianwenPhone:
    """Full synthetic Qwen 7.7.7 phone supporting fast/deep/go modes, a11y input, and 参考来源 sheet."""

    serial = "synthetic-qianwen-1"

    def __init__(self, initial_mode="fast", initial_deep=False):
        self.package = QWEN_PKG
        self.top_mode = initial_mode
        self.deep_on = initial_deep
        self.stage = "old_chat"  # old_chat | clean | answer
        self.focused = False
        self.draft = ""
        self.question = ""
        self.offset = 0.0
        self.doc_height = 2000
        self.has_references = True
        self.sheet_open = False
        self.sheet_offset = 0.0
        self.sheet_height = 1400
        self.a11y_inputs = []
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
        if self.sheet_open:
            return
        # New chat button
        if self._hit(x, y, (66, 56, 121, 111)):
            self.stage = "clean"
            self.focused = False
            self.draft = ""
            self.offset = 0.0
            return
        # Top mode switcher
        if self._hit(x, y, (168, 47, 270, 121)):
            self.top_mode = "fast"
            return
        if self._hit(x, y, (270, 47, 371, 121)):
            self.top_mode = "go"
            self.deep_on = False
            return
        # Deep thinking pill
        if self.top_mode == "fast" and not self.focused and self._hit(x, y, (40, 1000, 150, 1060)):
            self.deep_on = not self.deep_on
            return
        # Collapsed composer -> opens focused EditText
        if not self.focused and self._hit(x, y, (80, 1085, 380, 1140)):
            self.focused = True
            return
        # Send button when draft is present
        if self.focused and self.draft and self._hit(x, y, (457, 625, 512, 681)):
            self.question = self.draft
            self.draft = ""
            self.focused = False
            self.stage = "answer"
            self.offset = float(self.doc_height - 850)
            return
        # Citation trigger row
        if self.stage == "answer" and self.has_references:
            ref_y = 125 + 150 - round(self.offset)
            if self._hit(x, y, (20, ref_y - 10, 420, ref_y + 40)):
                self.sheet_open = True
                self.sheet_offset = 0.0

    def input_text(self, text, expected_package=None, clear=True, *, prefer_accessibility=False):
        assert expected_package == self.package
        # Verify workflow passes prefer_accessibility=True so Qwen never collapses EditText on IME switch!
        assert prefer_accessibility is True
        assert self.focused is True
        self.a11y_inputs.append(text)
        self.draft = text

    def press(self, key, expected_package=None):
        assert expected_package == self.package
        self.calls.append(("press", key))
        if key == "back" and self.sheet_open:
            self.sheet_open = False
            self.sheet_offset = 0.0

    def swipe(self, start, end, duration=0.4, expected_package=None):
        assert expected_package == self.package
        self.calls.append(("swipe", round(start[1] - end[1])))
        if self.sheet_open:
            max_off = max(0, self.sheet_height - 780)
            self.sheet_offset = max(0.0, min(float(max_off), self.sheet_offset + (start[1] - end[1])))
        elif self.stage == "answer":
            max_off = max(0, self.doc_height - 870)
            self.offset = max(0.0, min(float(max_off), self.offset + (start[1] - end[1])))

    def observe(self, ocr=False):
        W, H = 540, 1200
        img = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(img)
        if self.top_mode == "fast" and not self.focused:
            draw.rectangle((60, 1023, 130, 1047), fill=(55, 70, 240) if self.deep_on else (40, 40, 40))

        if self.sheet_open:
            sheet_top, sheet_bot = 295, 1178
            content_top = 375
            content_h = sheet_bot - content_top
            doc = Image.new("RGB", (W, self.sheet_height), "white")
            dd = ImageDraw.Draw(doc)
            rng = np.random.default_rng(77)
            texts = [
                {"text": "参考来源（9）", "confidence": 0.96, "bounds": (26, 321, 165, 348)},
                {"text": "千问大模型", "confidence": 0.99, "bounds": (253, 321, 367, 348)},
            ]
            for idx in range(1, 10):
                ry = 20 + (idx - 1) * 145
                dd.rounded_rectangle((18, ry, 512, ry + 125), radius=10, fill=(246, 247, 250))
                n1 = " ".join(str(n) for n in rng.integers(1000, 9999, 7))
                n2 = " ".join(str(n) for n in rng.integers(1000, 9999, 7))
                dd.text((28, ry + 20), f"SRC-{idx:02d} {n1}", fill=(20, 20, 20))
                dd.text((28, ry + 56), f"NMPA-REF-{idx:02d} {n2}", fill=(60, 60, 60))
                dd.text((28, ry + 90), f"DETAIL-{idx:02d} " + " ".join(str(n) for n in rng.integers(100, 999, 8)), fill=(90, 90, 90))
                sy = int(ry + 20 - self.sheet_offset + content_top)
                if content_top <= sy and sy + 24 <= sheet_bot:
                    texts.append({"text": f"{idx}.", "confidence": 0.99, "bounds": (34, sy, 58, sy + 24)})
                    texts.append({"text": f"权威医疗资料条目{idx}", "confidence": 0.98, "bounds": (64, sy, 340, sy + 24)})
            draw.rectangle((0, sheet_top, W, sheet_bot), fill="white")
            img.paste(doc.crop((0, round(self.sheet_offset), W, round(self.sheet_offset) + content_h)), (0, content_top))
            nodes = (
                _header_nodes(self.top_mode)
                + _composer_nodes(self.top_mode)
                + [_qnode(cls="t", bounds=(0, sheet_top, W, sheet_bot), clickable=True)]
            )
            return _make_obs(nodes, img, texts if ocr else [])

        if self.stage == "old_chat":
            nodes = _header_nodes(self.top_mode) + _toolbar_nodes(y=935, full=True) + _composer_nodes(self.top_mode, focused=self.focused, draft=self.draft)
            return _make_obs(nodes, img)

        if self.stage == "clean":
            welcome = "我是你的专属助理千问Go！健康运动..." if self.top_mode == "go" else "嗨，我是千问，写文档、理思路..."
            nodes = (
                _header_nodes(self.top_mode)
                + [_qnode(text=welcome, cls="android.widget.TextView", bounds=(16, 242, 524, 350))]
                + (_toolbar_nodes(y=381, full=False) if self.top_mode != "go" else [])
                + _composer_nodes(self.top_mode, focused=self.focused, draft=self.draft)
            )
            return _make_obs(nodes, img)

        # stage == "answer"
        doc = Image.new("RGB", (W, self.doc_height), "white")
        dd = ImageDraw.Draw(doc)
        dd.rounded_rectangle((176, 40, 523, 110), radius=14, fill=(209, 233, 254))
        dd.text((192, 62), self.question, fill=(20, 20, 20))
        if self.has_references:
            dd.text((36, 155), "REF 9 SOURCES", fill=(80, 80, 80))
        rng = np.random.default_rng(31)
        texts = []
        for y in range(220, self.doc_height - 130, 34):
            line = f"QW{y:04d} " + " ".join(str(n) for n in rng.integers(1000, 9999, 9))
            dd.text((22, y), line, fill=(20, 20, 20))
            sy = 125 + y - round(self.offset)
            if 125 <= sy <= 985:
                texts.append({"text": "千问医学解答 " + line, "confidence": 0.99, "bounds": (22, sy, 490, sy + 18)})
        vp_h = 870
        img.paste(doc.crop((0, round(self.offset), W, round(self.offset) + vp_h)), (0, 125))
        if self.top_mode == "fast" and not self.focused:
            ImageDraw.Draw(img).rectangle((60, 1023, 130, 1047), fill=(55, 70, 240) if self.deep_on else (40, 40, 40))

        nodes = _header_nodes(self.top_mode) + [_qnode(cls="androidx.recyclerview.widget.RecyclerView", bounds=(0, 0, W, 1178), scrollable=True)]
        qb_top = 125 + 40 - round(self.offset)
        qb_bot = 125 + 110 - round(self.offset)
        if 125 <= qb_top < qb_bot <= 985:
            nodes.append(_qnode(text=self.question, cls="android.widget.TextView", bounds=(176, qb_top, 523, qb_bot), clickable=True))
            texts.append({"text": self.question, "confidence": 0.99, "bounds": (185, qb_top + 10, 515, qb_bot - 10)})
        if self.has_references:
            ref_y = 125 + 150 - round(self.offset)
            if 125 <= ref_y and ref_y + 30 <= 985:
                nodes.append(_qnode(text="参考了9篇资料，来自 药监局数据中心 等", cls="android.widget.TextView", bounds=(36, ref_y, 390, ref_y + 30)))
        if self.offset < self.doc_height - vp_h - 40:
            nodes.append(_qnode(cls="android.widget.FrameLayout", bounds=(232, 923, 307, 998), clickable=True))
        else:
            nodes.extend(_toolbar_nodes(y=930, full=True))
        nodes.extend(_composer_nodes(self.top_mode, focused=self.focused, draft=self.draft))
        return _make_obs(nodes, img, texts)

    def screenshot(self):
        return self.observe().png

    def recognize(self, observation):
        if not observation.texts:
            refreshed = self.observe(ocr=True)
            observation.texts = refreshed.texts
        return observation.texts


@pytest.mark.parametrize("target_mode,init_mode,init_deep", [
    ("fast", "fast", True),   # Default fast must turn OFF stray deep thinking pill
    ("deep", "fast", False),  # Deep mode must turn ON 思考研究
    ("go", "fast", False),    # Go mode must switch top tab to 千问Go!
])
def test_qianwen_end_to_end_modes_citation_sheet_and_verify(tmp_path, monkeypatch, target_mode, init_mode, init_deep):
    from geo_collector import capture as cap_mod

    orig_init = cap_mod.AnswerCapture.__init__

    def fast_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._sleep = lambda _: None
        self.quiet_seconds = 0.0

    monkeypatch.setattr(cap_mod.AnswerCapture, "__init__", fast_init)

    phone = SyntheticQianwenPhone(initial_mode=init_mode, initial_deep=init_deep)
    run_dir = tmp_path / f"qianwen-{target_mode}"
    run_state = {
        "mode": "batch",
        "serial": phone.serial,
        "qianwen_mode": target_mode,
        "entries": ["qianwen"],
        "questions": [{"index": 1, "text": "奥利司他和二甲双胍能一起吃吗"}],
        "tasks": [{"entry": "qianwen", "index": 1, "text": "奥利司他和二甲双胍能一起吃吗", "status": "pending", "phase": "start"}],
        "cursor": 0,
        "status": "pending",
        "rule_root": str(tmp_path / "rules"),
    }
    store = RuleStore(tmp_path / "rules")
    run_questions(phone, store, run_dir, run_state)

    assert run_state["status"] == "complete", (run_state, [p.read_text() for p in run_dir.rglob("failure.json")])
    assert run_state.get("agent_requests", 0) == 0
    assert phone.a11y_inputs == ["奥利司他和二甲双胍能一起吃吗"]
    assert phone.sheet_open is False
    if target_mode == "go":
        assert phone.top_mode == "go"
    else:
        assert phone.top_mode == "fast"
        assert phone.deep_on is (target_mode == "deep")

    delivery = run_dir / "交付图片" / "qianwen" / "001"
    assert (delivery / "回答_001.png").is_file()
    assert (delivery / "回答_参考资料_001.png").is_file()

    verified = cli.verify_run(run_dir)
    assert verified["complete"] is True and not verified["problems"], verified
    assert verified["captured"] == 1 and verified["agent_requests"] == 0


def test_qianwen_deep_mode_thinking_tab_switches_to_references_tab(tmp_path, monkeypatch):
    from geo_collector import capture as cap_mod

    orig_init = cap_mod.AnswerCapture.__init__

    def fast_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._sleep = lambda _: None
        self.quiet_seconds = 0.0

    monkeypatch.setattr(cap_mod.AnswerCapture, "__init__", fast_init)

    class DeepTabPhone(SyntheticQianwenPhone):
        def __init__(self):
            super().__init__(initial_mode="fast", initial_deep=True)
            self.sheet_tab = "thinking"

        def tap(self, point, expected_package=None):
            x, y = point
            if self.sheet_open and self.sheet_tab == "thinking":
                if self._hit(x, y, (110, 310, 235, 360)):
                    self.sheet_tab = "refs"
                return
            super().tap(point, expected_package=expected_package)
            if self.sheet_open:
                self.sheet_tab = "thinking"

        def observe(self, ocr=False):
            obs = super().observe(ocr=ocr)
            if self.stage == "answer" and not self.sheet_open:
                for n in obs.nodes:
                    if "参考了9篇资料" in (n.get("text") or ""):
                        n["text"] = "思考完成，参考资料来自 药监局数据中心 等"
                return obs
            if self.sheet_open:
                # Replace single `t` node with 2-node header+body layout matching deep mode
                nodes = [n for n in obs.nodes if n.get("class_name") != "t"] + [
                    _qnode(cls="t", bounds=(0, 295, 540, 388), clickable=True),
                    _qnode(cls="t", bounds=(0, 388, 540, 1178), clickable=True),
                ]
                if self.sheet_tab == "thinking":
                    texts = [
                        {"text": "思考", "confidence": 0.99, "bounds": (24, 321, 76, 350)},
                        {"text": "参考（9）", "confidence": 0.97, "bounds": (118, 321, 222, 348)},
                        {"text": "千问大模型", "confidence": 0.99, "bounds": (280, 322, 392, 348)},
                        {"text": "已完成思考", "confidence": 0.99, "bounds": (30, 500, 200, 530)},
                    ] if ocr else []
                    return Observation(obs.png, obs.xml, obs.package, obs.activity, obs.logical_size, obs.physical_size, obs.version, nodes, texts)
                texts = [
                    t if t["text"] != "参考来源（9）" else {**t, "text": "参考（9）", "bounds": (118, 321, 222, 348)}
                    for t in obs.texts
                ] + ([{"text": "思考", "confidence": 0.99, "bounds": (24, 321, 76, 350)}] if ocr else [])
                return Observation(obs.png, obs.xml, obs.package, obs.activity, obs.logical_size, obs.physical_size, obs.version, nodes, texts)
            return obs

    phone = DeepTabPhone()
    assert qianwen.can_enter_current(phone.observe(), {"text": "x"}) is False
    run_dir = tmp_path / "qianwen-deep-tab"
    run_state = {
        "mode": "batch",
        "serial": phone.serial,
        "qianwen_mode": "deep",
        "entries": ["qianwen"],
        "questions": [{"index": 1, "text": "奥利司他和二甲双胍能一起吃吗"}],
        "tasks": [{"entry": "qianwen", "index": 1, "text": "奥利司他和二甲双胍能一起吃吗", "status": "pending", "phase": "start"}],
        "cursor": 0,
        "status": "pending",
        "rule_root": str(tmp_path / "rules"),
    }
    run_questions(phone, RuleStore(tmp_path / "rules"), run_dir, run_state)
    assert run_state["status"] == "complete"
    assert phone.sheet_tab == "refs" and phone.sheet_open is False
    verified = cli.verify_run(run_dir)
    assert verified["complete"] is True and not verified["problems"], verified
    assert (run_dir / "交付图片" / "qianwen" / "001" / "回答_参考资料_001.png").is_file()


def test_qianwen_v757_webview_sheet_tts_stop_and_inset_carousel():
    # 1) Unobfuscated WebView citation sheet overlay + inner list top
    sheet_nodes = _header_nodes("fast") + [
        _qnode(cls="com.uc.aosp.android.webkit.WebView", bounds=(0, 310, 540, 1180)),
        _qnode(cls="android.view.View", bounds=(0, 400, 540, 1180)),
    ]
    obs_sheet = _make_obs(sheet_nodes)
    sheet = qianwen.reference_sheet_state(obs_sheet, require_ocr=False)
    assert sheet is not None
    assert sheet["viewport"][0] >= 16  # excludes left HyperOS sidebar handle
    assert sheet["viewport"][1] >= 400

    # 2) '停止朗读' 4-icon completion bar + dynamic waveform mask + '关闭自动语音朗读' header
    tts_header = [
        _qnode(desc="打开侧边栏", cls="android.widget.FrameLayout", bounds=(11, 56, 66, 111), clickable=True),
        _qnode(desc="新建对话", cls="android.widget.ImageView", bounds=(66, 56, 121, 111), clickable=True),
        _qnode(desc="关闭自动语音朗读", cls="android.widget.ImageView", bounds=(419, 56, 474, 118), clickable=True),
    ]
    tts_toolbar = [
        _qnode(desc="停止朗读", cls="android.widget.FrameLayout", bounds=(25, 900, 69, 944), clickable=True),
        _qnode(desc="分享回答", cls="android.widget.FrameLayout", bounds=(75, 900, 119, 944), clickable=True),
        _qnode(desc="复制回答", cls="android.widget.FrameLayout", bounds=(125, 900, 169, 944), clickable=True),
        _qnode(desc="重新生成回答", cls="android.widget.FrameLayout", bounds=(175, 900, 219, 944), clickable=True),
    ]
    # Inset body carousel RecyclerView at y=820..880 (x=16..524) must NOT shrink bottom_bar_top_logical!
    inset_carousel = [_qnode(cls="androidx.recyclerview.widget.RecyclerView", bounds=(16, 820, 524, 880), scrollable=True)]
    obs_tts = _make_obs(tts_header + inset_carousel + tts_toolbar + _composer_nodes("fast"))
    assert qianwen.header_bottom_logical(obs_tts) == 118
    assert qianwen.bottom_bar_top_logical(obs_tts) >= 990
    assert qianwen.completion_toolbar_visible(obs_tts) is True
    vp = answer_viewport(obs_tts)
    dyn = qianwen.dynamic_timer_regions(obs_tts, vp)
    assert len(dyn) == 1
