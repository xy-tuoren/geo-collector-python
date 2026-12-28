"""Unit and end-to-end synthetic tests for standalone Wenxin / 文心 App (com.baidu.newapp)."""
from io import BytesIO

from PIL import Image, ImageDraw
import pytest

from geo_collector import cli
from geo_collector.capture import (
    answer_viewport,
    capture_viewport,
    citation_state,
    question_bubble,
)
from geo_collector.device import Observation
from geo_collector.extract import extract_task
from geo_collector.feishu import DEFAULT_ENTRY_TO_PLATFORM, PLATFORM_ALIASES
from geo_collector.images import CaptureError
from geo_collector.platforms import ENTRY_LABELS, PLATFORMS, wenxin
from geo_collector.platforms.common import edits
from geo_collector.rules import RuleStore
from geo_collector.workflow import run_questions


WX_PKG = wenxin.PACKAGE


def _png_bytes(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _wnode(text="", desc="", cls="android.view.View", bounds=(0, 0, 100, 100),
           clickable=False, scrollable=False, focused=False, enabled=True, rid=f"{WX_PKG}:id/obfuscated", pkg=WX_PKG):
    return {
        "text": text,
        "description": desc,
        "resource_id": rid,
        "class_name": cls,
        "bounds": tuple(bounds),
        "clickable": clickable,
        "scrollable": scrollable,
        "package": pkg,
        "focused": focused,
        "enabled": enabled,
    }


def _header_nodes(mode="home"):
    out = [
        _wnode(cls="android.widget.ImageView", bounds=(33, 110, 132, 209), clickable=True),
        _wnode(cls="android.widget.ImageView", bounds=(948, 110, 1047, 209), clickable=True),
    ]
    if mode == "new_chat":
        out.extend([
            _wnode(text="新对话", cls="android.widget.TextView", bounds=(464, 128, 605, 192)),
            _wnode(cls="android.widget.ImageView", bounds=(849, 110, 948, 209), clickable=True),
        ])
    else:
        out.extend([
            _wnode(text="对话", cls="android.widget.TextView", bounds=(380, 130, 468, 189)),
            _wnode(text="工作", cls="android.widget.TextView", bounds=(540, 108, 755, 212), clickable=True),
        ])
    return out


def _composer_nodes(keyboard_open=False, draft="", loading=False):
    if keyboard_open:
        out = [
            _wnode(text=draft, cls="android.widget.EditText", bounds=(66, 1097 if draft else 1155, 1014, 1235), clickable=True, focused=True),
            _wnode(cls="android.widget.ImageView", bounds=(55, 1254, 154, 1353), clickable=True),
            # Simulate MIUI Baidu IME auxiliary EditText that must be filtered out
            _wnode(text="", cls="android.widget.EditText", bounds=(934, 1408, 956, 1473),
                   clickable=True, rid="com.baidu.input_mi:id/minor_text", pkg="com.baidu.input_mi"),
        ]
        if draft:
            out.append(_wnode(cls="android.view.View", bounds=(802, 1254, 901, 1353), clickable=True))
            out.append(_wnode(cls="android.widget.ImageView", bounds=(926, 1254, 1025, 1353), clickable=True))
        else:
            out.append(_wnode(cls="android.widget.ImageView", bounds=(802, 1254, 901, 1353), clickable=True))
            out.append(_wnode(cls="android.view.View", bounds=(926, 1254, 1025, 1353), clickable=True))
        return out
    out = [
        _wnode(text="自动模式", cls="android.widget.TextView", bounds=(111, 2017, 267, 2072)),
        _wnode(text="更多技能", cls="android.widget.TextView", bounds=(428, 2017, 584, 2072)),
        _wnode(text="放心写", cls="android.widget.TextView", bounds=(745, 2017, 862, 2072)),
        _wnode(cls="android.widget.ImageView", bounds=(55, 2145, 154, 2244), clickable=True),
        _wnode(text=draft, cls="android.widget.EditText", bounds=(162, 2164, 763 if loading else 788, 2226), clickable=True),
        _wnode(text="内容由AI生成", cls="android.widget.TextView", bounds=(0, 2296, 1080, 2337)),
    ]
    if loading or draft:
        out.append(_wnode(cls="android.view.View", bounds=(802, 2145, 901, 2244), clickable=True))
        out.append(_wnode(cls="android.widget.ImageView", bounds=(926, 2145, 1025, 2244), clickable=True))
    else:
        out.append(_wnode(cls="android.widget.ImageView", bounds=(802, 2145, 901, 2244), clickable=True))
        out.append(_wnode(cls="android.view.View", bounds=(926, 2145, 1025, 2244), clickable=True))
    return out


def _draw_toolbar_pills(draw: ImageDraw.ImageDraw, y1=1720, y2=1798, with_citation=True):
    # Three left gray rounded pills (Copy / Speak / Share)
    for x1, x2 in ((55, 135), (160, 240), (265, 345)):
        draw.rounded_rectangle((x1, y1, x2, y2), radius=18, fill=(244, 244, 244))
    if with_citation:
        draw.rounded_rectangle((843, y1, 1024, y2), radius=18, fill=(244, 244, 244))
        # Three colorful favicon circles inside the right pill
        draw.ellipse((868, y1 + 20, 908, y1 + 60), fill=(210, 45, 55))
        draw.ellipse((912, y1 + 20, 952, y1 + 60), fill=(55, 150, 230))
        draw.ellipse((956, y1 + 20, 996, y1 + 60), fill=(40, 185, 140))


def _sheet_nodes(count=3, titles=None):
    titles = titles or ["便秘乳果糖要怎么吃", "乳果糖口服溶液的作用及禁忌", "为什么肠梗阻患者不能用乳果糖口服液"]
    out = [
        _wnode(cls="android.widget.FrameLayout", bounds=(0, 600, 1080, 2400), clickable=True),
        _wnode(text=f"搜索网页{count}条", cls="android.widget.TextView", bounds=(55, 655, 363, 723)),
        _wnode(cls="android.widget.ImageView", bounds=(959, 656, 1025, 722), clickable=True),
        _wnode(cls="androidx.recyclerview.widget.RecyclerView", bounds=(0, 776, 1080, 2400), scrollable=True),
    ]
    y = 776
    for title in titles:
        out.append(_wnode(cls="android.widget.FrameLayout", bounds=(55, y, 900, y + 119), clickable=True))
        out.append(_wnode(cls="android.widget.ImageView", bounds=(55, y + 4, 105, y + 54)))
        out.append(_wnode(text=title, cls="android.widget.TextView", bounds=(122, y, 900, y + 58)))
        y += 119
    return out


def _make_obs(nodes, image=None, texts=None, size=(1080, 2400)):
    img = image if image is not None else Image.new("RGB", size, "white")
    return Observation(_png_bytes(img), "<hierarchy/>", WX_PKG, f"{WX_PKG}.home.MainActivity", size, size, "5.25.0.10", nodes, texts or [])


def test_wenxin_registration_cli_and_feishu_mapping(tmp_path):
    assert "wenxin" in PLATFORMS
    assert ENTRY_LABELS["wenxin"] == "文心APP"
    assert DEFAULT_ENTRY_TO_PLATFORM["wenxin"] == "文心APP"
    assert PLATFORM_ALIASES["文心"] == "wenxin"
    assert PLATFORM_ALIASES["文小言"] == "wenxin"
    assert PLATFORM_ALIASES["百度文心助手"] == "baidu-wenxin"
    assert wenxin.NEEDS_BODY_OCR is True
    assert wenxin.HAS_CITATION_SHEET is True
    assert wenxin.HAS_BOTTOM_CITATION_SHEET is True
    assert wenxin.CITATION_SHEET_FIXED_VIEWPORT is True

    args = cli.parser().parse_args(["run", "--entry", "wenxin", "--question", "测试文心APP", "--output", str(tmp_path)])
    assert args.entry == ["wenxin"]
    run_dir, state = cli.new_run(args)
    assert state["entries"] == ["wenxin"]
    assert (run_dir / "调试产物" / "run.json").is_file()


def test_wenxin_detectors_home_ime_loading_toolbar_citation_pill_and_sheet():
    # Real Wenxin App uses com.baidu.webkit.sdk.WebView (also accept android.webkit.WebView)
    wv = _wnode(cls="com.baidu.webkit.sdk.WebView", bounds=(0, 226, 1080, 1971), clickable=True)
    wv_std = _wnode(cls="android.webkit.WebView", bounds=(0, 226, 1080, 1971), clickable=True)
    home_nodes = (
        [wv, _wnode(text="Hi，我是文心", cls="android.widget.TextView", bounds=(66, 779, 459, 867))]
        + _header_nodes("home")
        + _composer_nodes()
    )
    obs_home = _make_obs(home_nodes)
    assert wenxin.answer_ready(obs_home) is True
    assert wenxin.clean_session(_make_obs([wv_std, _wnode(text="Hi，我是文心", cls="android.widget.TextView", bounds=(66, 779, 459, 867))] + _header_nodes("new_chat") + _composer_nodes())) is True
    assert wenxin.clean_session(obs_home) is True
    assert wenxin.loading_visible(obs_home) is False
    assert wenxin.completion_toolbar_visible(obs_home) is False
    assert wenxin.header_bottom_logical(obs_home) == 226
    assert wenxin.bottom_bar_top_logical(obs_home) == 1971

    # Keyboard open + MIUI IME EditText filtered out + Send button detected
    obs_kb = _make_obs([wv] + _header_nodes("home") + _composer_nodes(keyboard_open=True, draft="乳果糖怎么吃？"))
    wx_edits = edits(obs_kb, "wenxin")
    assert len(wx_edits) == 1 and wx_edits[0]["text"] == "乳果糖怎么吃？"
    assert wenxin._send_button_node(obs_kb) is not None
    assert wenxin.loading_visible(obs_kb) is False

    # Generating state: empty draft + rightmost slot flips to ImageView (stop button)
    obs_gen = _make_obs([wv] + _header_nodes("home") + _composer_nodes(loading=True))
    assert wenxin.loading_visible(obs_gen) is True
    assert wenxin.answer_complete_visible(obs_gen) is False
    assert wenxin.clean_session(obs_gen) is False

    # Sky-blue question bubble (including per-line blue underline RGB (178,202,231)) detected via color mask + OCR
    q = "麦利通乳果糖口服溶液怎么吃？肠梗阻能用吗？"
    img_top = Image.new("RGB", (1080, 2400), "white")
    draw = ImageDraw.Draw(img_top)
    draw.rounded_rectangle((184, 290, 1025, 485), radius=28, fill=(220, 240, 255))
    draw.rectangle((222, 366, 959, 370), fill=(178, 202, 231))
    draw.rectangle((219, 436, 384, 440), fill=(178, 202, 231))
    obs_top = _make_obs(
        [wv] + _header_nodes("home") + _composer_nodes(),
        image=img_top,
        texts=[
            {"text": "麦利通乳果糖口服溶液怎么吃？肠梗阻", "bounds": (225, 328, 956, 378), "confidence": 0.98},
            {"text": "能用吗？", "bounds": (225, 400, 380, 448), "confidence": 0.98},
        ],
    )
    vp = answer_viewport(obs_top)
    qb = question_bubble(obs_top, q, vp)
    assert qb is not None
    # Intermediate frame (no bottom toolbar) trims bottom 8.5% to avoid floating down-arrow
    adj_vp, _ = capture_viewport(obs_top, vp)
    assert adj_vp[3] <= vp[3] - int(2400 * 0.08)

    # Bottom frame with 3-pill action toolbar + right citation pill
    img_bot = Image.new("RGB", (1080, 2400), "white")
    _draw_toolbar_pills(ImageDraw.Draw(img_bot), y1=1720, y2=1798, with_citation=True)
    obs_bot = _make_obs([wv] + _header_nodes("home") + _composer_nodes(), image=img_bot)
    assert wenxin.completion_toolbar_visible(obs_bot) is True
    assert wenxin.answer_complete_visible(obs_bot) is True
    cit = citation_state(obs_bot, vp)
    assert cit["present"] is True and cit["expanded"] is False and cit["mode"] == "sheet_trigger"
    expand_fn, _ = wenxin.citation_expand_spec(cit)
    expand_actions = expand_fn(obs_bot)
    assert expand_actions[0]["actions"][0]["target"]["value"] == "com.baidu.webkit.sdk.WebView"
    ox, oy = expand_actions[0]["actions"][0]["target"]["offset"]
    assert 0.80 <= ox <= 0.92 and 0.80 <= oy <= 0.92

    # Citation sheet detection ("搜索网页42条")
    obs_sheet = _make_obs(_sheet_nodes(count=42))
    sheet = wenxin.reference_sheet_state(obs_sheet)
    assert sheet is not None
    assert sheet["count"] == 42
    assert len(sheet["rows"]) == 3
    assert 109 <= sheet["viewport"][0] < 122
    assert wenxin.answer_ready(obs_sheet) is False
    cit_exp = citation_state(obs_sheet, vp, expected="wenxin_citation_pill")
    assert cit_exp["expanded"] is True and cit_exp["mode"] == "sheet"

    # New-session defaults put sidebar 2-step primary and keep top-right icon as fallback in 'new_chat' mode
    d_home = wenxin._new_session_defaults(obs_bot)
    assert len(d_home[0]["actions"]) == 2 and d_home[0]["actions"][1]["target"]["value"] == "新建对话"
    obs_nc = _make_obs([wv] + _header_nodes("new_chat") + _composer_nodes(), image=img_bot)
    d_nc = wenxin._new_session_defaults(obs_nc)
    assert len(d_nc[0]["actions"]) == 2 and d_nc[0]["actions"][1]["target"]["value"] == "新建对话"
    assert any(len(r["actions"]) == 1 and r["actions"][0]["target"]["value"] == "android.widget.ImageView" for r in d_nc[1:])

    # Overload text raises CaptureError
    obs_err = _make_obs(
        [wv] + _header_nodes("home") + _composer_nodes(),
        texts=[{"text": "当前访问人数过多，请稍后重试", "bounds": (100, 600, 800, 660)}],
    )
    with pytest.raises(CaptureError):
        wenxin.completion_check(obs_err, vp, False)


@pytest.mark.parametrize("has_citations", [True, False])
def test_wenxin_end_to_end_capture_verify_and_extract(tmp_path, monkeypatch, has_citations):
    from geo_collector import capture as cap_mod

    orig_init = cap_mod.AnswerCapture.__init__

    def fast_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._sleep = lambda _: None
        self.quiet_seconds = 0.0

    monkeypatch.setattr(cap_mod.AnswerCapture, "__init__", fast_init)

    question = "乳果糖口服溶液怎么吃？肠梗阻能用吗？"
    sheet_titles = ["便秘乳果糖要怎么吃", "乳果糖口服溶液", "为什么肠梗阻患者不能用乳果糖口服液"]
    body_canvas = Image.new("RGB", (1080, 2600), "white")
    bd = ImageDraw.Draw(body_canvas)
    bd.rounded_rectangle((260, 290, 1025, 440), radius=24, fill=(220, 240, 255))
    for idx in range(18):
        y = 500 + idx * 92
        c1 = (45 + (idx * 19) % 130, 70 + (idx * 23) % 120, 95 + (idx * 31) % 120)
        bd.rectangle((70, y, 980, y + 52), fill=c1)
        for seg in range(6):
            bd.rectangle((90 + seg * 145, y + 10, 180 + seg * 145, y + 42), fill=(245 - (idx * 11 + seg * 19) % 120, 220, 240))
    _draw_toolbar_pills(bd, y1=2240, y2=2318, with_citation=has_citations)

    sheet_img = Image.new("RGB", (1080, 2400), "white")
    sd = ImageDraw.Draw(sheet_img)
    for idx in range(4):
        y = 800 + idx * 240
        sd.rectangle((60, y, 980, y + 160), fill=(242 - idx * 8, 246, 250))
        for seg in range(5):
            sd.rectangle((80 + seg * 170, y + 30, 200 + seg * 170, y + 120), fill=(70 + idx * 30, 110 + seg * 15, 160))

    class FakeWenxinDevice:
        serial = "fake-wenxin-001"

        def __init__(self):
            self.state = "home"
            self.draft = ""
            self.scroll_y = 0
            self.sheet_open = False
            self.sidebar_open = False

        def launch(self, package, restart=False):
            assert package == WX_PKG

        def screenshot(self):
            return self.observe().png

        def recognize(self, obs):
            return obs

        def tap(self, point, expected_package=None):
            x, y = point
            if self.sidebar_open and x <= 500 and 240 <= y <= 420:
                self.sidebar_open = False
                self.state = "home"
                self.scroll_y = 0
            elif self.state == "home" and y >= 2050:
                self.state = "focused"
            elif self.state == "focused" and x >= 880 and 1200 <= y <= 1380 and self.draft:
                self.state = "chat"
                self.draft = ""
                self.scroll_y = 0
            elif self.state == "chat" and has_citations and not self.sheet_open and x >= 800 and 1500 <= y <= 1860:
                self.sheet_open = True
            elif self.state == "chat" and not self.sheet_open and x <= 160 and y <= 240:
                self.sidebar_open = True

        def input_text(self, text, expected_package=None, clear=False, prefer_accessibility=False):
            self.draft = text

        def press(self, key, expected_package=None):
            if key == "back" and self.sheet_open:
                self.sheet_open = False

        def swipe(self, start, end, duration=0.35, expected_package=None):
            if self.sheet_open:
                return
            dy = start[1] - end[1]
            if dy > 0:
                self.scroll_y = min(560, self.scroll_y + int(dy * 0.7))
            else:
                self.scroll_y = max(0, self.scroll_y + int(dy * 0.7))

        def observe(self, ocr=False, **kwargs):
            wv = _wnode(cls="com.baidu.webkit.sdk.WebView", bounds=(0, 226, 1080, 1971), clickable=True)
            if self.sheet_open:
                return _make_obs(_sheet_nodes(count=3, titles=sheet_titles), image=sheet_img.copy())
            if self.state == "home":
                nodes_list = (
                    [wv, _wnode(text="Hi，我是文心", cls="android.widget.TextView", bounds=(66, 779, 459, 867))]
                    + _header_nodes("home")
                    + _composer_nodes()
                )
                return _make_obs(nodes_list)
            if self.state == "focused":
                return _make_obs([wv] + _header_nodes("home") + _composer_nodes(keyboard_open=True, draft=self.draft))
            view = Image.new("RGB", (1080, 2400), "white")
            crop_h = min(1971, 2600 - self.scroll_y)
            view.paste(body_canvas.crop((0, self.scroll_y, 1080, self.scroll_y + crop_h)), (0, 0))
            texts = []
            if self.scroll_y <= 15:
                texts.append({"text": "乳果糖口服溶液怎么吃？", "bounds": (280, 315, 920, 365), "confidence": 0.98})
                texts.append({"text": "肠梗阻能用吗？", "bounds": (280, 375, 580, 420), "confidence": 0.98})
                texts.append({"text": "肠梗阻不能用乳果糖口服溶液，成人起始剂量每日30毫升。", "bounds": (60, 520, 960, 580), "confidence": 0.98})
            if self.scroll_y >= 450:
                texts.append({"text": "维持剂量每日10-25毫升，肠梗阻患者禁用。", "bounds": (60, 1460, 960, 1520), "confidence": 0.98})
                texts.append({"text": "小", "bounds": (162, 1690, 238, 1740), "confidence": 0.95})
            return _make_obs([wv] + _header_nodes("home") + _composer_nodes(), image=view, texts=texts)

    dev = FakeWenxinDevice()
    run_dir = tmp_path / f"wx_run_{has_citations}"
    run_state = {
        "mode": "batch",
        "serial": dev.serial,
        "entries": ["wenxin"],
        "questions": [{"index": 1, "text": question, "category": "用法用量"}],
        "tasks": [{"entry": "wenxin", "index": 1, "text": question, "category": "用法用量", "status": "pending", "phase": "start"}],
        "cursor": 0,
        "status": "pending",
        "rule_root": str(tmp_path / "rules"),
    }
    run_questions(dev, RuleStore(tmp_path / "rules"), run_dir, run_state)
    assert run_state["status"] == "complete", (run_state, [p.read_text() for p in run_dir.rglob("failure.json")])
    assert run_state.get("agent_requests", 0) == 0
    assert dev.sheet_open is False

    delivery = run_dir / "交付图片" / "wenxin" / "001"
    assert (delivery / "回答_001.png").is_file()
    assert (delivery / "回答_参考资料_001.png").is_file() is has_citations

    verified = cli.verify_run(run_dir)
    assert verified["complete"] is True and not verified["problems"], verified

    rec = extract_task(
        run_dir, {"entry": "wenxin", "index": 1, "text": question, "category": "用法用量", "status": "complete", "outcome": "captured"}
    )
    assert "肠梗阻不能用乳果糖口服溶液" in rec["answer_text"]
    assert "成人起始剂量每日30毫升" in rec["answer_text"]
    assert "肠梗阻患者禁用" in rec["answer_text"]
    assert "肠梗阻能用吗？" not in rec["answer_text"]
    assert "\n小" not in rec["answer_text"]
    if has_citations:
        assert rec["citations_found"] is True
        assert rec["citations_count"] == 3
        assert rec["citations"][0]["title"] == "便秘乳果糖要怎么吃"
    else:
        assert rec["citations_found"] is False
        assert rec["citations_count"] == 0
