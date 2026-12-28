"""Unit and end-to-end synthetic tests for native Tencent Yuanbao (com.tencent.hunyuan.app.chat)."""
from io import BytesIO

import numpy as np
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
from geo_collector.platforms import ENTRY_LABELS, PLATFORMS, yuanbao
from geo_collector.platforms.common import edits
from geo_collector.rules import RuleStore
from geo_collector.workflow import run_questions


YB_PKG = yuanbao.PACKAGE


def _png_bytes(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _ynode(text="", desc="", cls="android.view.View", bounds=(0, 0, 100, 100),
           clickable=False, scrollable=False, focused=False, enabled=True, rid="", pkg=YB_PKG):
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


def _header_nodes(in_chat=False):
    out = [
        _ynode(cls="android.widget.FrameLayout", bounds=(0, 0, 1080, 292), rid=f"{YB_PKG}:id/conversation_title_bar_blur_view"),
        _ynode(cls="android.widget.FrameLayout", bounds=(0, 0, 1080, 292), rid=f"{YB_PKG}:id/conversation_title_bar"),
        _ynode(cls="android.view.View", bounds=(0, 122, 165, 254), clickable=True, rid="ic_navigation_show"),
        _ynode(desc="抽屉页入口", cls="android.view.View", bounds=(72, 155, 138, 221)),
        _ynode(text="元宝", cls="android.widget.TextView", bounds=(198, 157, 290, 219)),
        _ynode(desc="模型回答自动朗读开关-开", cls="android.view.View", bounds=(634, 122, 766, 254), clickable=True),
        _ynode(desc="语音通话模式入口", cls="android.view.View", bounds=(766, 122, 898, 254), clickable=True),
    ]
    if in_chat:
        out.append(_ynode(desc="新建对话", cls="android.widget.ImageView", bounds=(931, 155, 997, 221), clickable=False))
    else:
        out.append(_ynode(desc="临时对话模式开关-关", cls="android.widget.ImageView", bounds=(931, 155, 997, 221), clickable=False))
    return out


def _shortcut_strip_nodes(y_top=1968):
    return [
        _ynode(cls="android.view.View", bounds=(0, y_top, 1080, y_top + 107), scrollable=True),
        _ynode(desc="快速", cls="android.view.View", bounds=(72, y_top + 32, 116, y_top + 76)),
        _ynode(text="快速", cls="android.widget.TextView", bounds=(127, y_top + 28, 203, y_top + 79)),
        _ynode(desc="AI创作", cls="android.view.View", bounds=(320, y_top + 32, 364, y_top + 76)),
        _ynode(text="AI创作", cls="android.widget.TextView", bounds=(375, y_top + 28, 487, y_top + 79)),
        _ynode(desc="拍题答疑", cls="android.view.View", bounds=(565, y_top + 32, 609, y_top + 76)),
        _ynode(text="拍题答疑", cls="android.widget.TextView", bounds=(620, y_top + 28, 772, y_top + 79)),
    ]


def _composer_nodes(keyboard_open=False, draft="", loading=False):
    if keyboard_open:
        out = [
            _ynode(text=draft, desc="" if draft else "发消息或按住说话...", cls="android.widget.EditText",
                   bounds=(55 if draft else 165, 1187, 772, 1375), clickable=True, focused=True),
            # Simulate MIUI Baidu IME auxiliary EditText that must be ignored by edits(obs, "yuanbao")
            _ynode(text="", cls="android.widget.EditText", bounds=(934, 1408, 956, 1473),
                   clickable=True, rid="com.baidu.input_mi:id/minor_text", pkg="com.baidu.input_mi"),
        ]
        if draft:
            out.append(_ynode(desc="发送消息", cls="android.widget.Button", bounds=(888, 1227, 1020, 1359), clickable=True))
        else:
            out.append(_ynode(desc="切换成语音输入", cls="android.widget.Button", bounds=(794, 1210, 904, 1375), clickable=True))
        return out
    out = [
        _ynode(cls="android.view.View", bounds=(0, 1902, 1080, 1990), rid=f"{YB_PKG}:id/input_panel_top_gradient_view"),
        _ynode(cls="androidx.compose.ui.platform.ComposeView", bounds=(0, 1907, 1080, 2356), rid=f"{YB_PKG}:id/cv_chat_input_container"),
        *_shortcut_strip_nodes(1968),
        _ynode(desc="拍照", cls="android.view.View", bounds=(77, 2158, 143, 2224)),
        _ynode(text=draft, desc="发消息或按住说话...", cls="android.widget.EditText", bounds=(165, 2108, 794, 2273), clickable=True),
        _ynode(text="内容由AI生成，注意核实", cls="android.widget.TextView", bounds=(0, 2291, 1080, 2328)),
    ]
    if loading:
        out.append(_ynode(desc="中断模型回复", cls="android.widget.Button", bounds=(888, 2125, 1020, 2257), clickable=True))
    elif draft:
        out.append(_ynode(desc="发送消息", cls="android.widget.Button", bounds=(888, 2125, 1020, 2257), clickable=True))
    else:
        out.append(_ynode(desc="切换成语音输入", cls="android.widget.Button", bounds=(794, 2108, 904, 2273), clickable=True))
    return out


def _toolbar_nodes(y=1304, with_citation=True):
    out = [
        _ynode(desc="重新生成本次模型回答", cls="android.widget.Button", bounds=(31, y, 131, y + 132), clickable=True),
        _ynode(desc="复制本次模型回答", cls="android.widget.Button", bounds=(131, y, 231, y + 132), clickable=True),
        _ynode(desc="点赞本次模型回答", cls="android.widget.Button", bounds=(231, y, 331, y + 132), clickable=True),
        _ynode(desc="点踩本次模型回答", cls="android.widget.Button", bounds=(331, y, 431, y + 132), clickable=True),
        _ynode(desc="朗读该模型回答", cls="android.widget.Button", bounds=(431, y, 531, y + 132), clickable=True),
        _ynode(desc="分享与模型的对话", cls="android.widget.Button", bounds=(531, y, 663, y + 132), clickable=True),
    ]
    if with_citation:
        out.extend([
            _ynode(cls="android.view.View", bounds=(862, y, 1017, y + 132), clickable=True),
            _ynode(text="源", cls="android.widget.TextView", bounds=(968, y + 40, 1006, y + 91), clickable=False),
        ])
    return out


def _sheet_nodes(count=3, expanded=False, rows=None, include_clipped_top=False):
    header_y = 207 if expanded else 811
    list_top = 281 if expanded else 885
    sheet_top = 116 if expanded else 720
    out = [
        _ynode(cls="android.view.View", bounds=(0, sheet_top, 1080, 2400)),
        _ynode(text=f"引用来源 {count}", cls="android.widget.TextView", bounds=(66, header_y, 297, header_y + (8 if expanded else 61))),
        _ynode(cls="android.view.View", bounds=(0, list_top, 1080, 2367 if expanded else 2400), scrollable=True),
    ]
    y = list_top
    if include_clipped_top:
        out.extend([
            _ynode(cls="android.view.View", bounds=(0, y, 1080, y + 110), clickable=True),
            _ynode(cls="android.view.View", bounds=(55, y, 1025, y + 100), clickable=True),
            _ynode(text="药品概述 本品是一种口服抗流感病毒药物...", cls="android.widget.TextView", bounds=(55, y + 10, 1025, y + 90)),
        ])
        y += 140
    for src, title, snippet in (rows or [
        ("腾讯医典权威百科库", "伊速达(玛舒拉沙韦片) - 腾讯医典", "本品适用于12岁及以上青少年和成人单纯性流感"),
        ("国家医疗保障局", "2026年国家医保药品目录调整申报材料", "玛舒拉沙韦片 20mg/片"),
        ("公众号\ufffd小青盒抗流感知识局", "伊速达说明书详细版", "单次口服40mg，无需按体重超过80kg加量"),
    ]):
        outer_y2 = min(2360, y + 327)
        inner_y1 = y + 55
        inner_y2 = min(2355, y + 271)
        out.extend([
            _ynode(cls="android.view.View", bounds=(0, y, 1080, outer_y2), clickable=True),
            _ynode(cls="android.view.View", bounds=(55, inner_y1, 1025, inner_y2), clickable=True),
            _ynode(text=src, cls="android.widget.TextView", bounds=(105, inner_y1, 520, inner_y1 + 47)),
            _ynode(text=title, cls="android.widget.TextView", bounds=(55, inner_y1 + 58, 860, inner_y1 + 109)),
            _ynode(text=snippet, cls="android.widget.TextView", bounds=(55, inner_y1 + 126, 1025, inner_y2)),
        ])
        y += 327
    return out


def _make_obs(nodes, image=None, texts=None, size=(1080, 2400)):
    img = image if image is not None else Image.new("RGB", size, "white")
    return Observation(_png_bytes(img), "<hierarchy/>", YB_PKG, f"{YB_PKG}.home.v2.YBHomeActivityV2", size, size, "2.96.0", nodes, texts or [])


def test_yuanbao_registration_cli_and_feishu_mapping(tmp_path):
    assert "yuanbao" in PLATFORMS
    assert ENTRY_LABELS["yuanbao"] == "腾讯元宝APP"
    assert DEFAULT_ENTRY_TO_PLATFORM["yuanbao"] == "腾讯元宝"
    assert PLATFORM_ALIASES["腾讯元宝"] == "yuanbao"
    assert PLATFORM_ALIASES["元宝"] == "yuanbao"
    assert yuanbao.HAS_CITATION_SHEET is True
    assert yuanbao.HAS_BOTTOM_CITATION_SHEET is True
    assert yuanbao.CITATION_SHEET_FIXED_VIEWPORT is False

    args = cli.parser().parse_args(["run", "--entry", "yuanbao", "--question", "测试腾讯元宝", "--output", str(tmp_path)])
    assert args.entry == ["yuanbao"]
    run_dir, state = cli.new_run(args)
    assert state["entries"] == ["yuanbao"]
    assert (run_dir / "调试产物" / "run.json").is_file()


def test_yuanbao_detectors_home_ime_filter_loading_bubble_fab_and_sheet():
    # 1) Clean welcome screen
    home_nodes = (
        _header_nodes(in_chat=False)
        + [
            _ynode(text="Hi，用户81a2", cls="android.widget.TextView", bounds=(72, 800, 342, 858)),
            _ynode(text="使用AI功能，得积分兑好礼", cls="android.widget.TextView", bounds=(154, 933, 608, 984)),
            _ynode(text="经常掏耳朵对身体有害吗？", cls="android.widget.TextView", bounds=(77, 1082, 533, 1133)),
        ]
        + _composer_nodes()
    )
    obs_home = _make_obs(home_nodes)
    assert yuanbao.answer_ready(obs_home) is True
    assert yuanbao.clean_session(obs_home) is True
    assert yuanbao.loading_visible(obs_home) is False
    assert yuanbao.completion_toolbar_visible(obs_home) is False
    assert yuanbao.header_bottom_logical(obs_home) == 292
    assert yuanbao.bottom_bar_top_logical(obs_home) == 1902

    # 2) Keyboard raised with auxiliary MIUI IME EditText -> edits() keeps only Yuanbao EditText
    obs_kb = _make_obs(_header_nodes(in_chat=False) + _composer_nodes(keyboard_open=True, draft="测试题"))
    yb_edits = edits(obs_kb, "yuanbao")
    assert len(yb_edits) == 1
    assert yb_edits[0]["text"] == "测试题"

    # 3) Generating state ("中断模型回复" + "正在搜索资料")
    obs_gen = _make_obs(
        _header_nodes(in_chat=True)
        + [_ynode(text="正在搜索资料", cls="android.widget.TextView", bounds=(116, 607, 362, 662))]
        + _composer_nodes(loading=True)
    )
    assert yuanbao.loading_visible(obs_gen) is True
    assert yuanbao.answer_complete_visible(obs_gen) is False
    assert yuanbao.clean_session(obs_gen) is False

    # 4) Question bubble detection on light-gray (#F1F1F1) bubble + floating scroll-down FAB trim
    q = "伊速达玛舒拉沙韦片怎么吃？体重超过80公斤需要加量吗？"
    img_top = Image.new("RGB", (1080, 2400), "white")
    draw = ImageDraw.Draw(img_top)
    draw.rounded_rectangle((252, 415, 1025, 595), radius=28, fill=(241, 241, 241))
    top_nodes = (
        _header_nodes(in_chat=True)
        + [
            _ynode(text=q, cls="android.widget.TextView", bounds=(298, 439, 977, 583)),
            _ynode(text="已处理", cls="android.widget.TextView", bounds=(55, 702, 178, 757)),
            _ynode(text="伊速达单次口服40mg，体重超过80kg无需加量。", cls="android.widget.TextView", bounds=(55, 791, 1025, 1740), clickable=True),
            _ynode(cls="androidx.compose.ui.platform.ComposeView", bounds=(433, 1753, 648, 1968),
                   rid=f"{YB_PKG}:id/compose_chat_list_arrow_down_container"),
            _ynode(desc="滚动到底部", cls="android.view.View", bounds=(442, 1762, 640, 1960)),
        ]
        + _composer_nodes()
    )
    obs_top = _make_obs(top_nodes, image=img_top)
    vp = answer_viewport(obs_top)
    assert vp[1] < 439
    qb = question_bubble(obs_top, q, vp)
    assert qb is not None
    assert qb["method"] == "yuanbao_question_node_and_gray_bubble"
    adj_vp, meta = capture_viewport(obs_top, vp)
    assert len(meta["excluded_controls"]) == 1
    assert adj_vp[3] < 1753

    # 5) Complete bottom screen with toolbar + "源" citation trigger
    obs_bot = _make_obs(
        _header_nodes(in_chat=True)
        + [_ynode(text="完整回答正文内容。", cls="android.widget.TextView", bounds=(55, 340, 1025, 1260), clickable=True)]
        + _toolbar_nodes(y=1304, with_citation=True)
        + _composer_nodes()
    )
    assert yuanbao.completion_toolbar_visible(obs_bot) is True
    assert yuanbao.answer_complete_visible(obs_bot) is True
    cit = citation_state(obs_bot, vp)
    assert cit["present"] is True
    assert cit["expanded"] is False
    assert cit["mode"] == "sheet_trigger"
    assert cit["header"]["text"] == "源"
    defaults, hints = yuanbao.citation_expand_spec(cit)
    assert defaults[0]["actions"][0]["target"]["value"] == "源"

    # 6) Half-expanded citation sheet -> row_indices starts at 1
    obs_sheet_half = _make_obs(_sheet_nodes(count=11, expanded=False))
    sheet_half = yuanbao.reference_sheet_state(obs_sheet_half)
    assert sheet_half is not None
    assert sheet_half["count"] == 11
    assert len(sheet_half["rows"]) == 3
    assert sheet_half["row_indices"] == [1, 2, 3]
    assert sheet_half["rows"][2]["source"] == "公众号·小青盒抗流感知识局"
    assert yuanbao.answer_ready(obs_sheet_half) is False

    # 7) Full-expanded citation sheet with clipped top card -> row_indices starts at 2 (prevents overwriting frame 1!)
    obs_sheet_full = _make_obs(_sheet_nodes(count=11, expanded=True, include_clipped_top=True))
    sheet_full = yuanbao.reference_sheet_state(obs_sheet_full)
    assert sheet_full is not None
    assert sheet_full["row_indices"][0] == 2
    assert 1 not in sheet_full["row_indices"]
    cit_expanded = citation_state(obs_sheet_full, vp, expected="源")
    assert cit_expanded["expanded"] is True
    assert cit_expanded["mode"] == "sheet"
    close_defaults_fn = yuanbao.citation_sheet_close_spec()[0]
    assert len(close_defaults_fn(obs_sheet_full)[0]["actions"]) == 2
    assert len(close_defaults_fn(obs_sheet_half)[0]["actions"]) == 1

    # 8) Overload banner raises CaptureError during completion_check
    obs_err = _make_obs(
        _header_nodes(in_chat=True)
        + [_ynode(text="当前排队人数过多，请稍后再试", cls="android.widget.TextView", bounds=(100, 600, 900, 680))]
        + _composer_nodes()
    )
    assert yuanbao.overload_error_visible(obs_err) is True
    with pytest.raises(CaptureError):
        yuanbao.completion_check(obs_err, vp, False)


def _draw_banded_canvas(width, height, bands):
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    for y1, y2, color, stripe in bands:
        draw.rectangle((40, y1, width - 40, y2), fill=color)
        for sx in range(60, width - 80, 48):
            draw.rectangle((sx, y1 + 8, sx + 22, y2 - 8), fill=stripe)
    return img


@pytest.mark.parametrize("has_citations", [True, False])
def test_yuanbao_end_to_end_capture_and_structured_extract(tmp_path, monkeypatch, has_citations):
    from geo_collector import capture as cap_mod

    orig_init = cap_mod.AnswerCapture.__init__

    def fast_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._sleep = lambda _: None
        self.quiet_seconds = 0.0

    monkeypatch.setattr(cap_mod.AnswerCapture, "__init__", fast_init)

    question = "乳果糖口服溶液怎么吃？"
    answer_body = "麦利通乳果糖口服溶液成人起始剂量每日30毫升，维持剂量每日10-25毫升，宜在早餐时一次服用。\n肠梗阻、半乳糖血症及尿毒症患者禁用。"

    body_canvas = Image.new("RGB", (1080, 2900), "white")
    bd = ImageDraw.Draw(body_canvas)
    bd.rounded_rectangle((280, 420, 1025, 560), radius=24, fill=(241, 241, 241))
    for idx in range(22):
        y = 620 + idx * 92
        c1 = (40 + (idx * 17) % 140, 60 + (idx * 29) % 130, 80 + (idx * 37) % 120)
        bd.rectangle((70, y, 980, y + 54), fill=c1)
        for seg in range(6):
            bd.rectangle((90 + seg * 145, y + 10, 180 + seg * 145, y + 44), fill=(250 - (idx * 9 + seg * 23) % 120, 220, 240))

    sheet_canvas = _draw_banded_canvas(
        1080,
        2400,
        [(900 + i * 280, 1120 + i * 280, (240 - i * 12, 245, 250), (80 + i * 35, 110, 150)) for i in range(4)],
    )

    class FakeYuanbaoDevice:
        serial = "fake-yuanbao-001"

        def __init__(self):
            self.state = "home"
            self.draft = ""
            self.scroll_y = 0
            self.sheet_open = False
            self.sheet_expanded = False
            self.calls = []

        def launch(self, package, restart=False):
            assert package == YB_PKG
            self.calls.append(("launch", package, restart))

        def screenshot(self):
            return self.observe().png

        def recognize(self, obs):
            return obs

        def tap(self, point, expected_package=None):
            self.calls.append(("tap", point))
            x, y = point
            if self.state == "home" and y >= 2000:
                self.state = "focused"
            elif self.state == "focused" and x >= 850 and 1180 <= y <= 1400 and self.draft:
                self.state = "chat"
                self.draft = ""
                self.scroll_y = 0
            elif self.state == "chat" and has_citations and not self.sheet_open and x >= 840 and 1250 <= y <= 1460:
                self.sheet_open = True
                self.sheet_expanded = False
            elif self.state == "chat" and not self.sheet_open and x >= 880 and y <= 260:
                self.state = "home"
                self.scroll_y = 0

        def input_text(self, text, expected_package=None, clear=False, prefer_accessibility=False):
            self.calls.append(("input_text", text))
            self.draft = text

        def press(self, key, expected_package=None):
            self.calls.append(("press", key))
            if key == "back" and self.sheet_open:
                if self.sheet_expanded:
                    self.sheet_expanded = False
                else:
                    self.sheet_open = False

        def swipe(self, start, end, duration=0.35, expected_package=None):
            self.calls.append(("swipe", start, end))
            dy = start[1] - end[1]
            if self.sheet_open:
                if dy > 0:
                    self.sheet_expanded = True
                return
            if dy > 0:
                self.scroll_y = min(700, self.scroll_y + int(dy * 0.7))
            else:
                self.scroll_y = max(0, self.scroll_y + int(dy * 0.7))

        def observe(self, ocr=False, **kwargs):
            if self.sheet_open:
                img = sheet_canvas.copy()
                nodes_list = _sheet_nodes(count=3, expanded=self.sheet_expanded)
                return _make_obs(nodes_list, image=img)
            if self.state == "home":
                nodes_list = (
                    _header_nodes(in_chat=False)
                    + [_ynode(text="Hi，用户81a2", cls="android.widget.TextView", bounds=(72, 800, 342, 858))]
                    + _composer_nodes()
                )
                return _make_obs(nodes_list)
            if self.state == "focused":
                nodes_list = _header_nodes(in_chat=False) + _composer_nodes(keyboard_open=True, draft=self.draft)
                return _make_obs(nodes_list)
            view = Image.new("RGB", (1080, 2400), "white")
            crop_h = min(1900, 2900 - self.scroll_y)
            view.paste(body_canvas.crop((0, self.scroll_y, 1080, self.scroll_y + crop_h)), (0, 0))
            nodes_list = list(_header_nodes(in_chat=True))
            if self.scroll_y <= 10:
                nodes_list.append(_ynode(text=question, cls="android.widget.TextView", bounds=(298, 439, 977, 550)))
                nodes_list.append(_ynode(text="已处理", cls="android.widget.TextView", bounds=(55, 580, 178, 630)))
            body_y1 = max(0, 640 - self.scroll_y)
            body_y2 = max(body_y1 + 200, 1960 - self.scroll_y)
            nodes_list.append(_ynode(text=answer_body, cls="android.widget.TextView", bounds=(55, body_y1, 1025, body_y2), clickable=True))
            if self.scroll_y >= 650:
                nodes_list.extend(_toolbar_nodes(y=1304, with_citation=has_citations))
                nodes_list.append(_ynode(text="乳果糖能长期喝吗？", cls="android.widget.TextView", bounds=(83, 1485, 493, 1540)))
            else:
                nodes_list.append(
                    _ynode(cls="androidx.compose.ui.platform.ComposeView", bounds=(433, 1753, 648, 1968),
                           rid=f"{YB_PKG}:id/compose_chat_list_arrow_down_container")
                )
            nodes_list.extend(_composer_nodes())
            return _make_obs(nodes_list, image=view)

    dev = FakeYuanbaoDevice()
    run_dir = tmp_path / f"yb_run_{has_citations}"
    run_state = {
        "mode": "batch",
        "serial": dev.serial,
        "entries": ["yuanbao"],
        "questions": [{"index": 1, "text": question, "category": "用法用量"}],
        "tasks": [{"entry": "yuanbao", "index": 1, "text": question, "category": "用法用量", "status": "pending", "phase": "start"}],
        "cursor": 0,
        "status": "pending",
        "rule_root": str(tmp_path / "rules"),
    }
    run_questions(dev, RuleStore(tmp_path / "rules"), run_dir, run_state)
    assert run_state["status"] == "complete", (run_state, [p.read_text() for p in run_dir.rglob("failure.json")])
    assert run_state.get("agent_requests", 0) == 0
    assert dev.sheet_open is False

    delivery = run_dir / "交付图片" / "yuanbao" / "001"
    assert (delivery / "回答_001.png").is_file()
    assert (delivery / "回答_参考资料_001.png").is_file() is has_citations

    verified = cli.verify_run(run_dir)
    assert verified["complete"] is True and not verified["problems"], verified

    extracted = extract_task(
        run_dir, {"entry": "yuanbao", "index": 1, "text": question, "category": "用法用量", "status": "complete", "outcome": "captured"}
    )
    assert extracted["answer_source"] == "xml"
    assert "成人起始剂量每日30毫升" in extracted["answer_text"]
    assert "乳果糖能长期喝吗" not in extracted["answer_text"]
    if has_citations:
        assert extracted["citations_found"] is True
        assert extracted["citations_count"] == 3
        assert extracted["citations"][0]["title"] == "伊速达(玛舒拉沙韦片) - 腾讯医典"
        assert extracted["citations"][0]["tag"] == "腾讯医典权威百科库"
        assert extracted["citations"][2]["tag"] == "公众号·小青盒抗流感知识局"
    else:
        assert extracted["citations_found"] is False
        assert extracted["citations_count"] == 0
