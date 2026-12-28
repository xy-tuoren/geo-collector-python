"""Unit and end-to-end synthetic tests for native Kimi (com.moonshot.kimichat)."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
import pytest

from geo_collector import cli
from geo_collector.capture import (
    _probe_has_user_bubble,
    answer_viewport,
    capture_viewport,
    citation_state,
    question_bubble,
)
from geo_collector.device import Observation
from geo_collector.extract import extract_task
from geo_collector.images import CaptureError
from geo_collector.platforms import ENTRY_LABELS, PLATFORMS, kimi
from geo_collector.platforms.common import edits
from geo_collector.recovery import NeedsRepair
from geo_collector.rules import RuleStore
from geo_collector.triage import classify_failure
from geo_collector.workflow import run_questions


KIMI_PKG = kimi.PACKAGE


def _png_bytes(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _knode(text="", desc="", cls="android.view.View", bounds=(0, 0, 100, 100),
           clickable=False, scrollable=False, focused=False, enabled=True):
    return {
        "text": text,
        "description": desc,
        "resource_id": "",
        "class_name": cls,
        "bounds": tuple(bounds),
        "clickable": clickable,
        "scrollable": scrollable,
        "package": KIMI_PKG,
        "focused": focused,
        "enabled": enabled,
    }


def _header_nodes(in_chat=False):
    out = [
        _knode(cls="android.view.View", bounds=(39, 89, 171, 221), clickable=True),
        _knode(desc="导航按钮", cls="android.view.View", bounds=(44, 94, 165, 215)),
        _knode(cls="android.view.View", bounds=(198, 89, 451, 221), clickable=True),
        _knode(text="快速", cls="android.widget.TextView", bounds=(231, 122, 319, 188)),
        _knode(text="进阶", cls="android.widget.TextView", bounds=(330, 122, 418, 188)),
    ]
    if in_chat:
        out.extend([
            _knode(desc="开启新会话", cls="android.widget.Button", bounds=(794, 89, 893, 221), clickable=True),
            _knode(desc="更多", cls="android.widget.Button", bounds=(893, 89, 1025, 221), clickable=True),
        ])
    else:
        out.append(_knode(desc="开启语音播报", cls="android.widget.Button", bounds=(910, 89, 1042, 221), clickable=True))
    return out


def _shortcut_strip_nodes():
    return [
        _knode(cls="android.view.View", bounds=(0, 1976, 1080, 2097), scrollable=True),
        _knode(text="新建项目", cls="android.widget.TextView", bounds=(144, 2009, 296, 2064)),
        _knode(text="3D Make", cls="android.widget.TextView", bounds=(462, 2009, 618, 2064)),
        _knode(text="PPT", cls="android.widget.TextView", bounds=(784, 2009, 855, 2064)),
        _knode(text="集群", cls="android.widget.TextView", bounds=(1021, 2009, 1080, 2064)),
    ]


def _composer_nodes(keyboard_open=False, draft="", loading=False):
    if keyboard_open:
        out = [
            _knode(cls="android.view.View", bounds=(33, 1124, 1047, 1375), clickable=True),
            # Kimi Compose EditText reports focused=False even while the keyboard is raised!
            _knode(text=draft, cls="android.widget.EditText", bounds=(77, 1131, 1003, 1263), clickable=True, focused=False),
            _knode(desc="更多输入方式", cls="android.widget.Button", bounds=(44, 1232, 176, 1364), clickable=True),
        ]
        if not draft:
            out.append(_knode(text="尽管问，带图也行", cls="android.widget.TextView", bounds=(77, 1168, 1003, 1226)))
            out.append(_knode(desc="切换至语音输入", cls="android.widget.Button", bounds=(904, 1232, 1036, 1364), clickable=True))
        else:
            out.append(_knode(desc="切换至语音输入", cls="android.widget.Button", bounds=(794, 1232, 926, 1364), clickable=True))
            out.append(_knode(desc="发送讯息", cls="android.view.View", bounds=(937, 1254, 1025, 1342), clickable=False))
        return out
    out = [
        _knode(cls="android.view.View", bounds=(33, 2130, 1047, 2284), clickable=True),
        _knode(text=draft, cls="android.widget.EditText", bounds=(198, 2141, 893, 2273), clickable=True, focused=False),
        _knode(desc="更多输入方式", cls="android.widget.Button", bounds=(55, 2141, 187, 2273), clickable=True),
        _knode(text="内容由 AI 生成", cls="android.widget.TextView", bounds=(0, 2295, 1080, 2345)),
    ]
    if loading:
        out.append(_knode(desc="停止生成", cls="android.widget.Button", bounds=(893, 2141, 1025, 2273), clickable=True))
    elif draft:
        out.append(_knode(desc="切换至语音输入", cls="android.widget.Button", bounds=(794, 2141, 926, 2273), clickable=True))
        out.append(_knode(desc="发送讯息", cls="android.view.View", bounds=(937, 2163, 1025, 2251), clickable=False))
    else:
        out.append(_knode(text="尽管问，带图也行", cls="android.widget.TextView", bounds=(198, 2178, 893, 2236)))
        out.append(_knode(desc="切换至语音输入", cls="android.widget.Button", bounds=(893, 2141, 1025, 2273), clickable=True))
    return out


def _toolbar_nodes(y=1968, with_citation=True):
    out = [
        _knode(desc="read_aloud", cls="android.widget.ImageView", bounds=(6, y, 105, y + 132), clickable=True),
        _knode(desc="复制", cls="android.widget.ImageView", bounds=(105, y, 204, y + 132), clickable=True),
        _knode(cls="android.view.View", bounds=(204, y, 303, y + 132), clickable=True),
        _knode(desc="评价回答", cls="android.view.View", bounds=(242, y + 38, 297, y + 93), clickable=False),
        _knode(desc="分享", cls="android.widget.ImageView", bounds=(303, y, 402, y + 132), clickable=True),
        _knode(desc="更多", cls="android.widget.ImageView", bounds=(402, y, 534, y + 132), clickable=True),
    ]
    if with_citation:
        out.extend([
            _knode(cls="android.view.View", bounds=(539, y, 1036, y + 132), clickable=True),
            _knode(text="引用", cls="android.widget.TextView", bounds=(684, y + 38, 760, y + 93), clickable=False),
        ])
    return out


def test_kimi_exhausted_quota_is_not_treated_as_a_queue_or_a_retry_button():
    items = _header_nodes(in_chat=True) + [
        _knode(desc="重新发送", bounds=(77, 403, 143, 469)),
        _knode(text="测试问题", bounds=(210, 350, 995, 450)),
        _knode(text="额度已用尽 去升级", cls="android.widget.TextView", bounds=(44, 546, 1036, 618)),
    ] + _composer_nodes()
    scene = _make_obs(items)
    with pytest.raises(CaptureError, match="额度已用尽"):
        kimi.completion_check(scene, answer_viewport(scene), False)
    request = {"step": "capture.review", "package": KIMI_PKG, "reason": "Kimi提示当前排队人数过多"}
    frozen = {"package": KIMI_PKG, "nodes": items}
    diagnosis = classify_failure(request, frozen)
    assert diagnosis["failure_class"] == "quota_exhausted"
    assert "auto_retry_candidate" not in diagnosis
    assert classify_failure(request, frozen, uncertain=True)["failure_class"] == "uncertain_action"
    frozen["nodes"] = [n for n in items if n.get("description") != "重新发送"]
    assert classify_failure(request, frozen)["failure_class"] != "quota_exhausted"


def _make_obs(nodes, image=None, texts=None, size=(1080, 2400)):
    img = image if image is not None else Image.new("RGB", size, "white")
    return Observation(_png_bytes(img), "<hierarchy/>", KIMI_PKG, f"{KIMI_PKG}.MainActivity", size, size, "3.2.1", nodes, texts or [])


def test_kimi_registration_and_cli_parsing(tmp_path):
    assert "kimi" in PLATFORMS
    assert ENTRY_LABELS["kimi"] == "Kimi APP"
    assert kimi.HAS_CITATION_SHEET is True
    assert kimi.HAS_BOTTOM_CITATION_SHEET is True
    args = cli.parser().parse_args(["run", "--entry", "kimi", "--question", "测试Kimi", "--output", str(tmp_path)])
    assert args.entry == ["kimi"]
    run_dir, state = cli.new_run(args)
    assert state["entries"] == ["kimi"]
    assert (run_dir / "调试产物" / "run.json").is_file()


def test_kimi_detectors_header_viewport_bubble_overload_and_sheet():
    # 1) Clean home screen with shortcut strip
    home_nodes = (
        _header_nodes(in_chat=False)
        + [_knode(text="嗨  登月者0321，今天要和 Kimi 一起做点什么", cls="android.widget.TextView", bounds=(110, 1049, 970, 1203))]
        + _shortcut_strip_nodes()
        + _composer_nodes()
    )
    obs_home = _make_obs(home_nodes)
    assert kimi.answer_ready(obs_home) is True
    assert kimi.clean_session(obs_home) is True
    assert kimi.completion_toolbar_visible(obs_home) is False
    assert kimi.overload_error_visible(obs_home) is False
    assert len(edits(obs_home, "kimi")) == 1
    assert kimi.header_bottom_logical(obs_home) == 221
    assert kimi.bottom_bar_top_logical(obs_home) < 2000

    # 2) Chat screen with scrolled inline source chip under header must NOT push header_bottom_logical down!
    #    Also prose containing "PPT" or "集群" near bottom must NOT shrink bottom_bar_top_logical!
    img_chat = Image.new("RGB", (1080, 2400), "white")
    ImageDraw.Draw(img_chat).rounded_rectangle((618, 295, 1036, 427), radius=20, fill=(245, 245, 245))
    chat_nodes = (
        _header_nodes(in_chat=True)
        + [_knode(cls="android.view.View", bounds=(132, 158, 462, 290), clickable=True)]  # scrolled chip under frosted header
        + [_knode(cls="android.view.View", bounds=(618, 295, 1036, 427), clickable=True)]
        + [_knode(text="腹泻喝水有用吗？", cls="android.widget.TextView", bounds=(651, 325, 1003, 397))]
        + [_knode(text="万卡集群和PPT对比如下", cls="android.widget.TextView", bounds=(44, 1850, 900, 1920))]
        + [_knode(cls="android.view.View", bounds=(910, 1960, 1042, 2092), clickable=True)]
        + [_knode(desc="JumpToBottom", cls="android.view.View", bounds=(948, 1998, 1003, 2053))]
        + _composer_nodes()
    )
    obs_chat = _make_obs(chat_nodes, img_chat)
    assert kimi.header_bottom_logical(obs_chat) == 221
    assert kimi.bottom_bar_top_logical(obs_chat) == 2130
    vp = answer_viewport(obs_chat)
    assert vp[1] == 281  # 221 + ceil(2400 * 0.025)
    cvp, info = capture_viewport(obs_chat, vp)
    assert cvp[3] < 1960 and len(info["excluded_controls"]) == 1
    qb = question_bubble(obs_chat, "腹泻喝水有用吗？", vp)
    assert qb is not None and qb["method"] == "kimi_question_node_and_gray_bubble"
    assert qb["bounds"] == (618, 295, 1036, 427)
    assert _probe_has_user_bubble(obs_chat.png, KIMI_PKG, vp) is True

    # 3) Peak-hour queue overload banner must never count as complete and must classify as transient_env
    overload_nodes = (
        _header_nodes(in_chat=True)
        + [_knode(desc="重新发送", cls="android.view.View", bounds=(530, 331, 596, 397))]
        + [_knode(text="腹泻喝水有用吗？", cls="android.widget.TextView", bounds=(651, 325, 1003, 397))]
        + [_knode(text="和Kimi聊天的人太多了，订阅会员可进入优先队列 去升级", cls="android.widget.TextView", bounds=(44, 474, 1036, 618))]
        + _composer_nodes()
    )
    obs_ov = _make_obs(overload_nodes, img_chat)
    assert kimi.overload_error_visible(obs_ov) is True
    assert kimi.answer_complete_visible(obs_ov) is False
    with pytest.raises(CaptureError, match="排队人数过多"):
        kimi.completion_check(obs_ov, vp, False)
    tri = classify_failure(
        {"step": "capture.review", "package": KIMI_PKG, "reason": "Kimi提示当前排队人数过多"},
        {"package": KIMI_PKG, "activity": f"{KIMI_PKG}.MainActivity", "nodes": overload_nodes, "texts": []},
    )
    assert tri["failure_class"] == "transient_env"

    # 4) Bottom completion toolbar + 引用 trigger -> 引用来源 8 native sheet
    done_nodes = _header_nodes(in_chat=True) + _toolbar_nodes(y=1968, with_citation=True) + _composer_nodes()
    obs_done = _make_obs(done_nodes)
    assert kimi.answer_complete_visible(obs_done) is True
    cit_trigger = citation_state(obs_done, vp)
    assert cit_trigger["present"] is True and cit_trigger["expanded"] is False and cit_trigger["mode"] == "sheet_trigger"
    spec = kimi.citation_expand_spec(cit_trigger)
    assert spec is not None and spec[0][0]["actions"][0]["target"]["value"] == "引用"

    sheet_nodes = [
        _knode(cls="android.view.View", bounds=(0, 1200, 1080, 2400), clickable=True),
        _knode(text="引用来源 8", cls="android.widget.TextView", bounds=(427, 1272, 653, 1338)),
        _knode(desc="关闭", cls="android.widget.Button", bounds=(910, 1239, 1042, 1371), clickable=True),
        _knode(cls="android.view.View", bounds=(44, 1387, 1036, 2400), scrollable=True),
        _knode(cls="android.view.View", bounds=(44, 1387, 1036, 1519), clickable=True),
        _knode(text="高功率大面积AI芯片液冷技术进展", cls="android.widget.TextView", bounds=(121, 1420, 734, 1486)),
        _knode(text="sciengine.com", cls="android.widget.TextView", bounds=(756, 1426, 1003, 1481)),
    ]
    obs_sheet = _make_obs(sheet_nodes)
    assert kimi.answer_ready(obs_sheet) is False
    sheet = kimi.reference_sheet_state(obs_sheet)
    assert sheet is not None and sheet["count"] == 8 and len(sheet["rows"]) == 1
    assert sheet["full_bottom"] > sheet["viewport"][3]
    assert sheet["rows"][0]["title"] == "高功率大面积AI芯片液冷技术进展"
    assert sheet["rows"][0]["source"] == "sciengine.com"
    # Trigger canonical "引用" must validate cleanly against opened sheet header "引用来源 8"!
    cit_open = citation_state(obs_sheet, vp, expected="引用")
    assert cit_open["present"] is True and cit_open["expanded"] is True and cit_open["mode"] == "sheet"


class SyntheticKimiPhone:
    """Synthetic Kimi 3.2.1 phone modeling Compose focused=False EditText, JumpToBottom FAB, and bottom 引用 sheet."""

    serial = "synthetic-kimi-1"

    def __init__(self, *, has_citations=True, overload=False):
        self.package = KIMI_PKG
        self.stage = "old_chat"  # old_chat | clean | answer
        self.keyboard_open = False
        self.draft = ""
        self.question = ""
        self.offset = 0.0
        self.doc_height = 3600
        self.has_citations = has_citations
        self.overload = overload
        self.sheet_open = False
        self.sheet_offset = 0.0
        self.sheet_rows = [
            (f"液冷技术进展资料条目{i}", f"source{i}.example.com")
            for i in range(1, 9)
        ]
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
            if self._hit(x, y, (910, 1239, 1042, 1371)):
                self.sheet_open = False
                self.sheet_offset = 0.0
            return
        if self.stage != "clean" and self._hit(x, y, (794, 89, 893, 221)):
            self.stage = "clean"
            self.keyboard_open = False
            self.draft = ""
            self.offset = 0.0
            return
        if not self.keyboard_open and self._hit(x, y, (198, 2141, 893, 2273)):
            self.keyboard_open = True
            return
        if self.draft and (self._hit(x, y, (937, 1254, 1025, 1342)) or self._hit(x, y, (937, 2163, 1025, 2251))):
            self.question = self.draft
            self.draft = ""
            self.keyboard_open = False
            self.stage = "answer"
            self.offset = 0.0 if self.overload else float(self.doc_height - 1800)
            return
        if self.stage == "answer" and not self.overload and self.has_citations:
            if self._hit(x, y, (539, 1968, 1036, 2100)) and self.offset >= self.doc_height - 1850:
                self.sheet_open = True
                self.sheet_offset = 0.0

    def input_text(self, text, expected_package=None, clear=True, *, prefer_accessibility=False):
        assert expected_package == self.package
        assert prefer_accessibility is True
        self.a11y_inputs.append(text)
        self.draft = text
        self.keyboard_open = False

    def press(self, key, expected_package=None):
        assert expected_package == self.package
        if key == "back" and self.sheet_open:
            self.sheet_open = False
            self.sheet_offset = 0.0

    def swipe(self, start, end, duration=0.4, expected_package=None):
        assert expected_package == self.package
        delta = start[1] - end[1]
        if self.sheet_open:
            total_h = len(self.sheet_rows) * 160 + 80
            max_off = max(0, total_h - 900)
            self.sheet_offset = max(0.0, min(float(max_off), self.sheet_offset + delta))
        elif self.stage == "answer" and not self.overload:
            max_off = max(0, self.doc_height - 1800)
            self.offset = max(0.0, min(float(max_off), self.offset + delta))

    def observe(self, ocr=False):
        W, H = 1080, 2400
        img = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(img)

        if self.sheet_open:
            sheet_top, list_top = 1200, 1387
            doc_h = len(self.sheet_rows) * 160 + 80
            doc = Image.new("RGB", (W, doc_h), "white")
            dd = ImageDraw.Draw(doc)
            rng = np.random.default_rng(108)
            nodes = [
                _knode(cls="android.view.View", bounds=(0, sheet_top, W, H), clickable=True),
                _knode(text=f"引用来源 {len(self.sheet_rows)}", cls="android.widget.TextView", bounds=(427, 1272, 653, 1338)),
                _knode(desc="关闭", cls="android.widget.Button", bounds=(910, 1239, 1042, 1371), clickable=True),
                _knode(cls="android.view.View", bounds=(44, list_top, 1036, H), scrollable=True),
            ]
            for idx, (title, src) in enumerate(self.sheet_rows):
                ry = idx * 160 + 16
                dd.rounded_rectangle((44, ry, 1036, ry + 132), radius=14, fill=(246, 247, 250))
                sig = " ".join(str(n) for n in rng.integers(1000, 9999, 8))
                dd.text((120, ry + 26), f"KIMI-REF-{idx + 1:02d} {sig}", fill=(25, 25, 25))
                dd.text((120, ry + 78), f"DOMAIN-{src} " + " ".join(str(n) for n in rng.integers(100, 999, 7)), fill=(90, 90, 90))
                sy1 = int(list_top + ry - self.sheet_offset)
                sy2 = sy1 + 132
                if sy1 >= list_top - 4 and sy2 <= H:
                    nodes.append(_knode(cls="android.view.View", bounds=(44, sy1, 1036, sy2), clickable=True))
                    nodes.append(_knode(text=title, cls="android.widget.TextView", bounds=(121, sy1 + 33, 730, sy1 + 99)))
                    nodes.append(_knode(text=src, cls="android.widget.TextView", bounds=(750, sy1 + 39, 1003, sy1 + 94)))
            draw.rectangle((0, sheet_top, W, H), fill="white")
            vis_h = H - list_top
            img.paste(doc.crop((0, round(self.sheet_offset), W, round(self.sheet_offset) + vis_h)), (0, list_top))
            return _make_obs(nodes, img)

        if self.stage == "old_chat":
            nodes = _header_nodes(in_chat=True) + _toolbar_nodes(y=1968, with_citation=True) + _composer_nodes(self.keyboard_open, self.draft)
            return _make_obs(nodes, img)

        if self.stage == "clean":
            nodes = (
                _header_nodes(in_chat=False)
                + [_knode(text="嗨  登月者0321，今天要和 Kimi 一起做点什么", cls="android.widget.TextView", bounds=(110, 1049, 970, 1203))]
                + ([] if self.keyboard_open else _shortcut_strip_nodes())
                + _composer_nodes(self.keyboard_open, self.draft)
            )
            return _make_obs(nodes, img)

        if self.overload:
            draw.rounded_rectangle((618, 295, 1036, 427), radius=20, fill=(245, 245, 245))
            nodes = (
                _header_nodes(in_chat=True)
                + [_knode(desc="重新发送", cls="android.view.View", bounds=(530, 331, 596, 397))]
                + [_knode(cls="android.view.View", bounds=(618, 295, 1036, 427), clickable=True)]
                + [_knode(text=self.question, cls="android.widget.TextView", bounds=(651, 325, 1003, 397))]
                + [_knode(text="和Kimi聊天的人太多了，订阅会员可进入优先队列 去升级", cls="android.widget.TextView", bounds=(44, 474, 1036, 618))]
                + _composer_nodes()
            )
            return _make_obs(nodes, img)

        # stage == "answer"
        vp_top, vp_h = 281, 1829
        doc = Image.new("RGB", (W, self.doc_height), "white")
        dd = ImageDraw.Draw(doc)
        dd.rounded_rectangle((618, 20, 1036, 152), radius=20, fill=(245, 245, 245))
        dd.text((651, 58), self.question, fill=(20, 20, 20))
        rng = np.random.default_rng(42)
        nodes = _header_nodes(in_chat=True) + [_knode(cls="android.view.View", bounds=(0, 0, W, H), scrollable=True)]
        qb_top = vp_top + 20 - round(self.offset)
        qb_bot = vp_top + 152 - round(self.offset)
        if vp_top < qb_top < qb_bot < vp_top + vp_h:
            nodes.append(_knode(cls="android.view.View", bounds=(618, qb_top, 1036, qb_bot), clickable=True))
            nodes.append(_knode(text=self.question, cls="android.widget.TextView", bounds=(651, qb_top + 30, 1003, qb_bot - 30)))

        for idx, y in enumerate(range(240, self.doc_height - 260, 72), 1):
            sig = " ".join(str(n) for n in rng.integers(1000, 9999, 10))
            dd.text((48, y), f"KIMI-LINE-{idx:02d} {sig}", fill=(25, 25, 25))
            sy = vp_top + y - round(self.offset)
            if vp_top <= sy <= vp_top + vp_h - 140:
                nodes.append(_knode(text=f"Kimi回答要点{idx}：详细分析液冷散热方案 {idx}", cls="android.widget.TextView", bounds=(48, sy, 1020, sy + 52)))

        img.paste(doc.crop((0, round(self.offset), W, round(self.offset) + vp_h)), (0, vp_top))
        if self.offset < self.doc_height - 1860:
            nodes.append(_knode(cls="android.view.View", bounds=(910, 1960, 1042, 2092), clickable=True))
            nodes.append(_knode(desc="JumpToBottom", cls="android.view.View", bounds=(948, 1998, 1003, 2053)))
        else:
            nodes.extend(_toolbar_nodes(y=1968, with_citation=self.has_citations))
        nodes.extend(_composer_nodes(self.keyboard_open, self.draft))
        return _make_obs(nodes, img)

    def screenshot(self):
        return self.observe().png

    def recognize(self, observation):
        return observation.texts


@pytest.mark.parametrize("has_citations", [True, False])
def test_kimi_end_to_end_capture_bottom_citation_sheet_verify_and_extract(tmp_path, monkeypatch, has_citations):
    from geo_collector import capture as cap_mod

    orig_init = cap_mod.AnswerCapture.__init__

    def fast_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._sleep = lambda _: None
        self.quiet_seconds = 0.0

    monkeypatch.setattr(cap_mod.AnswerCapture, "__init__", fast_init)

    phone = SyntheticKimiPhone(has_citations=has_citations)
    run_dir = tmp_path / f"kimi-cit-{has_citations}"
    q = "腹泻喝水有用吗？"
    run_state = {
        "mode": "batch",
        "serial": phone.serial,
        "entries": ["kimi"],
        "questions": [{"index": 1, "text": q}],
        "tasks": [{"entry": "kimi", "index": 1, "text": q, "status": "pending", "phase": "start"}],
        "cursor": 0,
        "status": "pending",
        "rule_root": str(tmp_path / "rules"),
    }
    run_questions(phone, RuleStore(tmp_path / "rules"), run_dir, run_state)

    assert run_state["status"] == "complete", (run_state, [p.read_text() for p in run_dir.rglob("failure.json")])
    assert run_state.get("agent_requests", 0) == 0
    assert phone.a11y_inputs == [q]
    assert phone.sheet_open is False

    delivery = run_dir / "交付图片" / "kimi" / "001"
    assert (delivery / "回答_001.png").is_file()
    assert (delivery / "回答_参考资料_001.png").is_file() is has_citations

    verified = cli.verify_run(run_dir)
    assert verified["complete"] is True and not verified["problems"], verified
    assert verified["captured"] == 1

    rec = extract_task(run_dir, {"entry": "kimi", "index": 1, "text": q, "status": "complete", "outcome": "captured"})
    assert rec["answer_source"] == "xml"
    assert "Kimi回答要点1" in rec["answer_text"]
    assert "引用" not in rec["answer_text"]
    if has_citations:
        assert rec["citations_found"] is True
        assert rec["citations_count"] == 8
        assert rec["citations"][0]["title"] == "液冷技术进展资料条目1"
        assert rec["citations"][0]["tag"] == "source1.example.com"
        assert rec["citations"][-1]["title"] == "液冷技术进展资料条目8"
    else:
        assert rec["citations_found"] is False
        assert rec["citations_count"] == 0


def test_kimi_overload_queue_pauses_cleanly_without_uncertain_send(tmp_path, monkeypatch):
    from geo_collector import capture as cap_mod

    orig_init = cap_mod.AnswerCapture.__init__

    def fast_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._sleep = lambda _: None
        self.quiet_seconds = 0.0

    monkeypatch.setattr(cap_mod.AnswerCapture, "__init__", fast_init)

    phone = SyntheticKimiPhone(overload=True)
    run_dir = tmp_path / "kimi-overload"
    q = "腹泻喝水有用吗？"
    run_state = {
        "mode": "batch",
        "serial": phone.serial,
        "entries": ["kimi"],
        "questions": [{"index": 1, "text": q}],
        "tasks": [{"entry": "kimi", "index": 1, "text": q, "status": "pending", "phase": "start"}],
        "cursor": 0,
        "status": "pending",
        "rule_root": str(tmp_path / "rules"),
    }
    with pytest.raises(NeedsRepair):
        run_questions(phone, RuleStore(tmp_path / "rules"), run_dir, run_state)
    # Submission succeeded (not uncertain_send), and capture paused cleanly on overload banner.
    assert run_state["tasks"][0]["phase"] == "capture"
    from pathlib import Path
    req_text = Path(run_state["pending_request"]).read_text(encoding="utf-8")
    assert "排队人数过多" in req_text
    assert '"uncertain_send": true' not in req_text
