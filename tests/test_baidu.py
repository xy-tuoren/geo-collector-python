"""Unit tests for Baidu Wenxin (baidu-wenxin) and Baidu Health (baidu-health) platforms."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from geo_collector.capture_state import answer_viewport, citation_state, question_bubble
from geo_collector.cli import parser
from geo_collector.device import Observation
from geo_collector.extract import extract_task
from geo_collector.images import stable, stable_with_jitter
from geo_collector.platforms import PLATFORMS, baidu_common, baidu_health, baidu_wenxin, platform_for_observation
from geo_collector.platforms.common import edits
from geo_collector.rules import locate, validate_recipe
from geo_collector.storage import write_json

PKG = "com.baidu.searchbox"


def _png_bytes(width=1080, height=2400, *, fill=(255, 255, 255), rects=()) -> bytes:
    img = Image.new("RGB", (width, height), fill)
    px = img.load()
    for (l, t, r, b), color in rects:
        for y in range(max(0, t), min(height, b)):
            for x in range(max(0, l), min(width, r)):
                px[x, y] = color
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _node(cls="android.widget.TextView", *, text="", desc="", rid="", bounds=(0, 0, 100, 50), clickable=False, focused=False, package=PKG):
    return {
        "package": package,
        "class_name": cls,
        "text": text,
        "description": desc,
        "resource_id": rid,
        "bounds": list(bounds),
        "clickable": clickable,
        "scrollable": False,
        "focused": focused,
        "enabled": True,
    }


def _obs(nodes, *, png=None, texts=(), activity="com.baidu.browser.search.LightSearchActivity"):
    return Observation(
        png=png if png is not None else _png_bytes(),
        xml="<hierarchy/>",
        package=PKG,
        activity=activity,
        logical_size=(1080, 2400),
        physical_size=(1080, 2400),
        version="15.87.0.10",
        nodes=nodes,
        texts=list(texts),
    )


def _wenxin_base_nodes(edit_text="问我问题或按住说话", *, with_send=False, keyboard_up=False, extra=()):
    ed_bounds = (51, 1186, 977, 1242) if keyboard_up else (139, 2188, 835, 2247)
    base = [
        _node("android.widget.TextView", text="文心助手", bounds=(153, 115, 337, 176)),
        _node("android.widget.ImageView", desc="newChat", bounds=(887, 119, 940, 172), clickable=True),
        _node("android.widget.ImageView", desc="close", bounds=(986, 119, 1039, 172), clickable=True),
        _node("android.webkit.WebView", text="百度文心助手", bounds=(0, 197, 1080, 2012)),
        _node("android.widget.TextView", text="对话", bounds=(114, 2051, 184, 2101)),
        _node("android.widget.EditText", text=edit_text, bounds=ed_bounds, clickable=True, focused=keyboard_up),
    ]
    if with_send:
        if keyboard_up:
            # Include tiny clear 'x' AND actual send arrow below-right to verify send button wins.
            base.append(_node("android.widget.ImageView", bounds=(977, 1192, 1035, 1230), clickable=True))
            base.append(_node("android.widget.ImageView", bounds=(951, 1272, 1041, 1362), clickable=True))
        else:
            base.append(_node("android.widget.ImageView", bounds=(937, 2173, 1027, 2263), clickable=True))
    base.extend(extra)
    return base


def _health_base_nodes(edit_text="发消息或按住说话...", *, generating=False, keyboard_up=False, extra=()):
    if generating:
        ed_bounds = (137, 2179, 934, 2235)
    elif keyboard_up:
        ed_bounds = (51, 1186, 977, 1242)
    else:
        ed_bounds = (137, 2179, 833, 2235)
    base = [
        _node("android.webkit.WebView", text="文心健康管家", bounds=(0, 0, 1080, 2355)),
        _node("android.widget.TextView", text="文心健康管家", bounds=(125, 99, 389, 157)),
        _node("android.widget.TextView", text="内容由AI生成", bounds=(125, 157, 278, 193)),
        _node("android.widget.ImageView", bounds=(784, 120, 836, 172), clickable=True),
        _node("android.widget.ImageView", bounds=(886, 120, 938, 172), clickable=True),
        _node("android.widget.ImageView", desc="close", bounds=(986, 119, 1039, 172), clickable=True),
        _node("android.widget.TextView", text="问真人医生", bounds=(110, 2040, 293, 2088), clickable=True),
        _node("android.widget.EditText", text=edit_text, bounds=ed_bounds, clickable=True, focused=keyboard_up),
    ]
    if generating:
        base.append(_node("android.widget.ImageView", bounds=(934, 2159, 1030, 2255), clickable=True))
    elif keyboard_up:
        base.append(_node("android.widget.TextView", text="发送", bounds=(876, 1266, 1030, 1358), clickable=True))
    else:
        base.append(_node("android.widget.ImageView", bounds=(842, 2171, 914, 2243), clickable=True))
        base.append(_node("android.widget.ImageView", bounds=(940, 2162, 1030, 2252), clickable=True))
    base.extend(extra)
    return base


def test_baidu_entries_registered_and_cli_accepts_both(tmp_path):
    assert "baidu-wenxin" in PLATFORMS
    assert "baidu-health" in PLATFORMS
    args = parser().parse_args(["run", "--entry", "baidu-wenxin", "baidu-health", "--question", "嗓子痛吃什么药", "--output", str(tmp_path)])
    assert args.entry == ["baidu-wenxin", "baidu-health"]


def test_platform_for_observation_disambiguates_shared_baidu_package():
    wenxin_obs = _obs(_wenxin_base_nodes())
    health_obs = _obs(_health_base_nodes())
    assert platform_for_observation(wenxin_obs) is baidu_wenxin
    assert platform_for_observation(health_obs) is baidu_health


def test_edits_ignores_ime_overlay_edittext():
    obs = _obs(
        _health_base_nodes(keyboard_up=True)
        + [_node("android.widget.EditText", text="ime", bounds=(612, 1408, 956, 1473), package="com.baidu.input_mi")]
    )
    found = edits(obs, "baidu-health")
    assert len(found) == 1
    assert found[0]["package"] == PKG


def test_wenxin_send_defaults_targets_arrow_button_not_clear_x(tmp_path):
    obs_kbd = _obs(_wenxin_base_nodes(edit_text="嗓子痛吃什么药", with_send=True, keyboard_up=True))
    recipes = baidu_wenxin.send_defaults()(obs_kbd)
    assert recipes
    validate_recipe(recipes[0])
    pt = locate(recipes[0]["actions"][0]["target"], obs_kbd, tmp_path)
    assert 950 <= pt[0] <= 1042 and 1270 <= pt[1] <= 1365

    obs_collapsed = _obs(_wenxin_base_nodes(edit_text="嗓子痛吃什么药", with_send=True, keyboard_up=False))
    recipes2 = baidu_wenxin.send_defaults()(obs_collapsed)
    pt2 = locate(recipes2[0]["actions"][0]["target"], obs_collapsed, tmp_path)
    assert 935 <= pt2[0] <= 1030 and 2170 <= pt2[1] <= 2265


def test_wenxin_placeholder_loading_completion_and_bubble():
    obs_idle_followup = _obs(_wenxin_base_nodes(
        edit_text="有哪些中成药可以缓解嗓子痛",
        with_send=False,
        extra=[
            _node("android.widget.TextView", text="下午好！想和我聊点什么？", bounds=(112, 296, 1034, 373)),
            _node("android.widget.TextView", text="图生图", bounds=(1069, 562, 1080, 626)),
            _node("android.widget.TextView", text="资讯：我国进口增速五年最快", bounds=(33, 1231, 731, 1368)),
        ],
    ))
    assert baidu_wenxin.is_placeholder_text(obs_idle_followup, "有哪些中成药可以缓解嗓子痛")
    assert baidu_wenxin.clean_session(obs_idle_followup)

    obs_loading = _obs(_wenxin_base_nodes(extra=[_node("android.widget.TextView", text="停止回答", bounds=(420, 560, 660, 640))]))
    assert baidu_wenxin.loading_visible(obs_loading)
    assert not baidu_wenxin.answer_complete_visible(obs_loading)

    obs_done = _obs(_wenxin_base_nodes(extra=[
        _node("android.widget.Button", desc="语音播报", bounds=(44, 683, 192, 752), clickable=True),
        _node("android.widget.Button", desc="复制", bounds=(211, 675, 299, 760), clickable=True),
        _node("android.widget.Button", desc="分享", bounds=(321, 675, 409, 760), clickable=True),
        _node("android.widget.Button", desc="重答", bounds=(948, 675, 1034, 760), clickable=True),
    ]))
    assert baidu_wenxin.answer_complete_visible(obs_done)
    assert not baidu_wenxin.clean_session(obs_done)

    # Question bubble matching via node + lavender-blue bubble pixels
    png = _png_bytes(rects=[((470, 320, 1020, 440), (237, 243, 255))])
    obs_q = _obs(_wenxin_base_nodes(extra=[_node("android.widget.TextView", text="嗓子痛吃什么药", bounds=(500, 340, 998, 420))]), png=png)
    vp = answer_viewport(obs_q)
    qb = question_bubble(obs_q, "嗓子痛吃什么药", vp)
    assert qb is not None
    assert qb["method"] == "baidu_wenxin_question_node_and_bubble"


def test_health_loading_completion_newchat_and_citation_sheet(tmp_path):
    obs_clean = _obs(_health_base_nodes(extra=[_node("android.widget.TextView", text="你可以这样问：", bounds=(30, 756, 1080, 794))]))
    assert baidu_health.answer_ready(obs_clean)
    assert not baidu_health.loading_visible(obs_clean)
    assert baidu_health.clean_session(obs_clean)

    # New-chat icon sits left of close
    nc_recipes = baidu_health._new_chat_defaults(obs_clean)
    pt = locate(nc_recipes[0]["actions"][0]["target"], obs_clean, tmp_path)
    assert 880 <= pt[0] <= 945 and 115 <= pt[1] <= 178

    obs_gen = _obs(_health_base_nodes(generating=True))
    assert baidu_health.loading_visible(obs_gen)

    obs_done = _obs(_health_base_nodes(extra=[
        _node("android.widget.Image", text="shareNew", bounds=(302, 1837, 352, 1886)),
        _node("android.widget.Image", text="more", bounds=(396, 1820, 478, 1903)),
        _node("android.widget.TextView", text="问真人医生", bounds=(789, 1842, 981, 1883)),
    ]))
    assert baidu_health.answer_complete_visible(obs_done)

    # Trigger node for '参考3篇权威文献'
    obs_ref_trigger = _obs(_health_base_nodes(extra=[
        _node("android.widget.TextView", text="参考3篇权威文献", bounds=(134, 464, 467, 511)),
    ]))
    vp = answer_viewport(obs_ref_trigger)
    cstate = citation_state(obs_ref_trigger, vp)
    assert cstate["present"] and not cstate["expanded"] and cstate["mode"] == "sheet_trigger"

    # Modal '参考资料' bottom sheet detection (dimmed top + pure white bottom + OCR)
    sheet_png = _png_bytes(rects=[((0, 0, 1080, 580), (125, 130, 132)), ((0, 580, 1080, 2400), (255, 255, 255))])
    obs_sheet = _obs(
        _health_base_nodes(extra=[_node("android.widget.TextView", text="参考3篇权威文献", bounds=(134, 464, 467, 511))]),
        png=sheet_png,
        texts=[
            {"text": "参考资料", "confidence": 0.99, "bounds": [45, 622, 240, 678]},
            {"text": "1.", "confidence": 0.98, "bounds": [42, 780, 82, 825]},
            {"text": "说明书", "confidence": 0.97, "bounds": [98, 780, 200, 825]},
            {"text": "布洛芬混悬液", "confidence": 0.99, "bounds": [218, 780, 520, 825]},
        ],
    )
    sheet_state = citation_state(obs_sheet, vp, "参考3篇权威文献")
    assert sheet_state["present"] and sheet_state["expanded"] and sheet_state["mode"] == "sheet"
    # Close spec must tap X/backdrop and NEVER use back
    close_defaults_fn, _, _, _ = baidu_health.citation_sheet_close_spec()
    close_recipes = close_defaults_fn(obs_sheet)
    assert all(a["type"] != "back" for rec in close_recipes for a in rec["actions"])
    close_pt = locate(close_recipes[0]["actions"][0]["target"], obs_sheet, tmp_path)
    assert close_pt[0] > 950 and 600 <= close_pt[1] <= 700


def test_extract_baidu_wenxin_and_baidu_health(tmp_path):
    run_dir = tmp_path / "run"

    # 1) baidu-wenxin: XML body extraction + inline tool citations + follow-up suggestion trimming
    wx_cap = run_dir / "调试产物" / "baidu-wenxin" / "001" / "capture-wx"
    wx_step = wx_cap / "001-body-first-frame"
    wx_step.mkdir(parents=True)
    write_json(wx_step / "observation.json", {
        "package": PKG,
        "logical_size": [1080, 2400],
        "physical_size": [1080, 2400],
        "nodes": _wenxin_base_nodes(extra=[
            _node("android.widget.TextView", text="使用工具", bounds=(44, 210, 228, 260)),
            _node("android.widget.TextView", text="百度健康", bounds=(288, 210, 473, 260)),
            _node("android.view.View", text="1.布洛芬混悬液_用法用量-百度健康", bounds=(104, 300, 1034, 360)),
            _node("android.widget.TextView", text="布洛芬混悬液仅适用于6个月以上儿童，需按体重严格控制剂量。", bounds=(44, 420, 1020, 520)),
            _node("android.widget.Button", desc="复制", bounds=(211, 675, 299, 760), clickable=True),
            _node("android.widget.TextView", text="布洛芬混悬液儿童吃多久见效", bounds=(44, 880, 700, 940)),
        ]),
        "texts": [],
    })
    write_json(run_dir / "调试产物" / "baidu-wenxin" / "001" / "answer.json", {
        "capture_dir": str(wx_cap),
        "citations_found": False,
        "citations_expanded": False,
        "frame_viewports": [{"viewport_physical": [0, 200, 1060, 2000]}],
        "seams": [],
    })
    wx_rec = extract_task(run_dir, {"entry": "baidu-wenxin", "index": 1, "text": "布洛芬混悬液儿童怎么吃", "status": "complete", "outcome": "captured"})
    assert wx_rec["answer_source"] == "xml"
    assert "6个月以上儿童" in wx_rec["answer_text"]
    assert "儿童吃多久见效" not in wx_rec["answer_text"]
    assert wx_rec["citations_found"] is True
    assert wx_rec["citations_count"] == 1
    assert "布洛芬混悬液_用法用量-百度健康" in wx_rec["citations"][0]["title"]

    # 2) baidu-health: XML body + OCR 参考资料 sheet citation merging
    hl_cap = run_dir / "调试产物" / "baidu-health" / "001" / "capture-hl"
    hl_sheet = hl_cap / "001-citation-sheet-first"
    hl_body = hl_cap / "002-body-first-frame"
    hl_sheet.mkdir(parents=True)
    hl_body.mkdir(parents=True)
    write_json(hl_sheet / "observation.json", {
        "package": PKG,
        "logical_size": [1080, 2400],
        "physical_size": [1080, 2400],
        "nodes": _health_base_nodes(extra=[_node("android.widget.TextView", text="参考2篇权威文献", bounds=(134, 464, 467, 511))]),
        "texts": [
            {"text": "参考资料", "confidence": 0.99, "bounds": [45, 622, 240, 678]},
            {"text": "1.", "confidence": 0.98, "bounds": [42, 780, 82, 825]},
            {"text": "说明书", "confidence": 0.97, "bounds": [98, 780, 200, 825]},
            {"text": "布洛芬混悬液", "confidence": 0.99, "bounds": [218, 780, 520, 825]},
            {"text": "2. 指南", "confidence": 0.98, "bounds": [36, 931, 189, 983]},
            {"text": "急性上呼吸道感染基层合理用药指南", "confidence": 0.99, "bounds": [177, 930, 926, 983]},
        ],
    })
    write_json(hl_body / "observation.json", {
        "package": PKG,
        "logical_size": [1080, 2400],
        "physical_size": [1080, 2400],
        "nodes": _health_base_nodes(extra=[
            _node("android.widget.TextView", text="参考2篇权威文献", bounds=(134, 464, 467, 511)),
            _node("android.widget.TextView", text="布洛芬混悬液儿童用量按年龄和体重对照说明书取量，不能凭感觉倒。", bounds=(68, 550, 1012, 720)),
        ]),
        "texts": [],
    })
    write_json(run_dir / "调试产物" / "baidu-health" / "001" / "answer.json", {
        "capture_dir": str(hl_cap),
        "citations_found": True,
        "citations_expanded": True,
        "citation_sheet": {
            "header": "参考2篇权威文献",
            "method": "baidu_health_reference_sheet",
            "frame_viewports": [{"viewport_physical": [0, 740, 1068, 2300]}],
        },
        "frame_viewports": [{"viewport_physical": [0, 200, 1060, 1960]}],
        "seams": [],
    })
    hl_rec = extract_task(run_dir, {"entry": "baidu-health", "index": 1, "text": "布洛芬混悬液儿童怎么吃", "status": "complete", "outcome": "captured"})
    assert hl_rec["answer_source"] == "xml"
    assert "对照说明书取量" in hl_rec["answer_text"]
    assert hl_rec["citations_count"] == 2
    assert hl_rec["citations"][0] == {"index": 1, "title": "布洛芬混悬液", "tag": "说明书"}
    assert hl_rec["citations"][1] == {"index": 2, "title": "急性上呼吸道感染基层合理用药指南", "tag": "指南"}


def test_stable_with_jitter_absorbs_1px_webview_bounce_but_rejects_real_scroll():
    a = _png_bytes(200, 400, rects=[((20, 80, 180, 96), (20, 20, 20)), ((20, 200, 180, 216), (20, 20, 20))])
    b_1px = _png_bytes(200, 400, rects=[((20, 81, 180, 97), (20, 20, 20)), ((20, 201, 180, 217), (20, 20, 20))])
    b_scroll = _png_bytes(200, 400, rects=[((20, 50, 180, 66), (20, 20, 20)), ((20, 170, 180, 186), (20, 20, 20))])
    assert not stable(a, b_1px)
    assert stable_with_jitter(a, b_1px, max_jitter=3)
    assert not stable_with_jitter(a, b_scroll, max_jitter=3)


def test_extract_baidu_wenxin_inline_shopping_drug_cards(tmp_path):
    run_dir = tmp_path / "run"
    cap = run_dir / "调试产物" / "baidu-wenxin" / "010" / "capture-shop"
    step = cap / "001-body-first-frame"
    step.mkdir(parents=True)
    write_json(step / "observation.json", {
        "package": PKG,
        "logical_size": [1080, 2400],
        "physical_size": [1080, 2400],
        "nodes": _wenxin_base_nodes(extra=[
            _node("android.widget.TextView", text="你可以查看下方的购药卡片，选择合适规格的药品。", bounds=(44, 653, 1034, 818)),
            _node("android.widget.TextView", text="[今来芬布得]布洛芬缓释胶囊 0.3g*20粒/盒[长春海外制药]止痛药", bounds=(354, 881, 1001, 931)),
            _node("android.widget.TextView", text="￥", bounds=(354, 956, 398, 1011)),
            _node("android.widget.TextView", text="9", bounds=(390, 942, 423, 1013)),
            _node("android.widget.TextView", text=".9", bounds=(420, 956, 459, 1011)),
            _node("android.widget.TextView", text="已售2.3万件", bounds=(363, 1022, 550, 1071)),
            _node("android.widget.TextView", text="非常大药房旗舰店", bounds=(354, 1093, 1001, 1134)),
            _node("android.widget.TextView", text="[感康]布洛芬缓释胶囊 0.3g*12粒 官方旗舰店", bounds=(354, 1189, 1001, 1239)),
            _node("android.widget.TextView", text="￥", bounds=(354, 1264, 398, 1319)),
            _node("android.widget.TextView", text="7", bounds=(390, 1250, 423, 1321)),
            _node("android.widget.TextView", text=".5", bounds=(420, 1264, 459, 1319)),
            _node("android.widget.TextView", text="已售334件", bounds=(363, 1330, 528, 1379)),
            _node("android.widget.TextView", text="广云堂大药房", bounds=(354, 1401, 1001, 1445)),
        ]),
        "texts": [],
    })
    write_json(run_dir / "调试产物" / "baidu-wenxin" / "010" / "answer.json", {
        "capture_dir": str(cap),
        "citations_found": False,
        "citations_expanded": False,
        "frame_viewports": [{"viewport_physical": [0, 200, 1060, 2000]}],
        "seams": [],
    })
    rec = extract_task(run_dir, {"entry": "baidu-wenxin", "index": 10, "text": "布洛芬缓释胶囊痛经吃几粒哪里能买到", "status": "complete", "outcome": "captured"})
    assert rec["has_product_card"] is True
    assert rec["product_card_mode"] == "inline"
    assert rec["product_card_count"] == 2
    assert rec["product_cards"][0]["brand"] == "今来芬布得"
    assert rec["product_cards"][0]["price"] == "¥9.9"
    assert rec["product_cards"][0]["summary"] == "非常大药房旗舰店"
    assert rec["product_cards"][1]["brand"] == "感康"
    assert rec["product_cards"][1]["price"] == "¥7.5"
    assert "非常大药房旗舰店" not in rec["answer_text"]


def test_health_answer_viewport_excludes_bottom_fade_gradient():
    obs = _obs(_health_base_nodes())
    vp = answer_viewport(obs)
    # Bottom shortcut text is at y=2040 -> bottom_bar_top=2004 -> viewport bottom must stay <= 1882 to exclude the bottom fade overlay.
    assert vp[3] <= 1882
    assert vp[3] - vp[1] >= 1500


def test_dismiss_update_installer_declines_only_cancel_button():
    installer_pkg = "com.miui.packageinstaller"
    installer_obs = Observation(
        png=_png_bytes(),
        xml="<hierarchy/>",
        package=installer_pkg,
        activity="com.miui.packageInstaller.ui.InstallPrepareAlertActivity",
        logical_size=(1080, 2400),
        physical_size=(1080, 2400),
        version="1.0",
        nodes=[
            _node("android.widget.TextView", text="百度正尝试安装应用", bounds=(132, 1762, 948, 1830), package=installer_pkg),
            _node("android.widget.Button", text="取消", bounds=(99, 2121, 523, 2259), clickable=True, package=installer_pkg),
            _node("android.widget.Button", text="继续", bounds=(556, 2121, 981, 2259), clickable=True, package=installer_pkg),
        ],
        texts=[],
    )
    after_obs = _obs(_wenxin_base_nodes())
    taps = []
    logs = []

    class FakeDevice:
        def tap(self, point, expected_package=None):
            taps.append((point, expected_package))

    class FakeEngine:
        device = FakeDevice()

        def __init__(self):
            self._calls = 0

        def observe(self):
            self._calls += 1
            return after_obs

        def log(self, event, **fields):
            logs.append((event, fields))

    res = baidu_common.dismiss_update_installer(FakeEngine(), installer_obs)
    assert res is after_obs
    assert len(taps) == 1
    assert taps[0][1] == installer_pkg
    assert 99 <= taps[0][0][0] <= 523 and 2121 <= taps[0][0][1] <= 2259
    assert logs and logs[0][0] == "baidu_update_installer_declined"


def test_health_dynamic_timer_regions_allows_ticking_promo_badge_and_rejects_oversized_mask():
    import pytest
    from geo_collector.images import CaptureError, match_overlap

    obs = _obs(_health_base_nodes(extra=[
        _node("android.widget.TextView", text="限时优惠 00:44:35", bounds=(346, 665, 583, 695)),
        _node("android.widget.TextView", text="体温38.5℃以上可服布洛芬", bounds=(68, 760, 820, 810)),
    ]))
    vp = answer_viewport(obs)
    regions = baidu_health.dynamic_timer_regions(obs, vp)
    assert len(regions) == 1
    l, t, r, b = regions[0]
    assert r - l <= (vp[2] - vp[0]) * 0.28 and b - t <= (vp[3] - vp[1]) * 0.035

    # Build two textured 600x1200 frames shifted by 200px differing ONLY inside a tiny countdown badge.
    rng = np.random.default_rng(7)
    canvas = rng.integers(30, 230, size=(1400, 600, 3), dtype=np.uint8)
    f1 = Image.fromarray(canvas[:1200])
    f2_arr = canvas[200:1400].copy()
    f2_arr[300:324, 200:320] = 255 - f2_arr[300:324, 200:320]  # simulated ticking seconds inside badge
    f2 = Image.fromarray(f2_arr)
    b1, b2 = BytesIO(), BytesIO()
    f1.save(b1, format="PNG")
    f2.save(b2, format="PNG")

    with pytest.raises(CaptureError):
        match_overlap(b1.getvalue(), b2.getvalue())
    seam = match_overlap(b1.getvalue(), b2.getvalue(), dynamic_regions=[(198, 298, 322, 326)])
    assert seam["verified"] and seam["overlap"] == 1000 and seam["dynamic_regions"] == [[198, 298, 322, 326]]

    # Oversized dynamic mask must be rejected.
    with pytest.raises(CaptureError):
        match_overlap(b1.getvalue(), b2.getvalue(), dynamic_regions=[(0, 200, 400, 400)])


def test_health_dec15_personal_center_and_two_row_composer(tmp_path):
    # 1) Redesigned '我的健康中心' bottom entry bar at y ~ 82%
    tab_obs = _obs(
        [
            _node("android.widget.TextView", text="我的健康中心", bounds=(395, 118, 685, 175)),
            _node("android.widget.TextView", text="问文心健康管家", bounds=(64, 1368, 392, 1425)),
            _node("android.widget.TextView", text="有什么健康问题尽管问我", bounds=(135, 1945, 760, 2005), clickable=True),
            _node("android.widget.TextView", text="问管家", bounds=(862, 1938, 1020, 2012), clickable=True),
        ],
        activity="com.baidu.searchbox.MainActivity",
    )
    assert baidu_health.health_tab_ready(tab_obs) is True
    open_recipes = baidu_health._open_health_chat_defaults(tab_obs)
    pt_open = locate(open_recipes[0]["actions"][0]["target"], tab_obs, tmp_path)
    assert 130 <= pt_open[0] <= 1025 and 1935 <= pt_open[1] <= 2015

    # 2) Redesigned 2-row composer ('可以问我任何问题' + '未选择就诊人' + imWelcomeModule_*)
    two_row_idle = _obs([
        _node("android.webkit.WebView", text="文心健康管家", bounds=(0, 0, 1080, 2355)),
        _node("android.widget.TextView", text="文心健康管家", bounds=(125, 117, 389, 175)),
        _node("android.widget.ImageView", desc="close", bounds=(986, 119, 1039, 172), clickable=True),
        _node("android.view.View", rid="imWelcomeModule_213269290989", bounds=(30, 244, 1080, 715)),
        _node("android.widget.EditText", text="可以问我任何问题", bounds=(51, 2046, 977, 2102), clickable=True),
        _node("android.widget.TextView", text="未选择就诊人", bounds=(151, 2150, 349, 2193)),
        _node("android.widget.ImageView", bounds=(842, 2136, 914, 2208), clickable=True),
        _node("android.widget.ImageView", bounds=(940, 2127, 1030, 2217), clickable=True),
    ])
    assert baidu_health.is_placeholder_text("可以问我任何问题") is True
    assert baidu_health.clean_session(two_row_idle) is True
    assert baidu_health.loading_visible(two_row_idle) is False

    # Active streaming replaces voice+camera below EditText with 1 single stop icon
    two_row_streaming = _obs([
        n for n in two_row_idle.nodes if tuple(n["bounds"]) != (842, 2136, 914, 2208)
    ])
    assert baidu_health.loading_visible(two_row_streaming) is True

    # Draft typed with circular send icon (no text '发送' pill) resolves via send_defaults fallback
    two_row_draft = _obs([
        _node("android.webkit.WebView", text="文心健康管家", bounds=(0, 0, 1080, 2355)),
        _node("android.widget.TextView", text="文心健康管家", bounds=(125, 117, 389, 175)),
        _node("android.widget.EditText", text="拉肚子喝水有用吗？", bounds=(51, 1186, 977, 1242), clickable=True, focused=True),
        _node("android.widget.ImageView", bounds=(940, 1267, 1030, 1357), clickable=True),
    ])
    send_recipes = baidu_health.send_defaults()(two_row_draft)
    pt_send = locate(send_recipes[-1]["actions"][0]["target"], two_row_draft, tmp_path)
    assert 940 <= pt_send[0] <= 1030 and 1267 <= pt_send[1] <= 1357


def test_wenxin_position_reacquires_deep_bubble_handles_welcome_scroll_end_and_controlled_top_swipe(tmp_path):
    """Regression test for Huawei Baidu Wenxin _position() 8x186px stall, ratio>0.65 scroll-end, and 0.18s fling."""
    from geo_collector.capture import AnswerCapture

    question = "头痛头晕失眠吃什么药"
    vp_h = 1836

    class ScrollSimDevice:
        def __init__(self, *, start_offset, doc_height=5200, bubble_doc_y=1200, jump_on_first_down=False):
            self.offset = float(start_offset)
            self.doc_height = doc_height
            self.bubble_doc_y = bubble_doc_y
            self.jump_on_first_down = jump_on_first_down
            self.jumped = False
            self.swipes = []

        def swipe(self, start, end, duration=0.4, expected_package=None):
            assert expected_package == PKG
            self.swipes.append((start, end, duration))
            dy = start[1] - end[1]  # >0 scrolls down (offset increases); <0 scrolls up (offset decreases)
            if dy > 0 and self.jump_on_first_down and not self.jumped:
                # Simulate Huawei WebView auto-jumping 2600px downward into middle of answer.
                self.jumped = True
                self.offset = min(float(self.doc_height - vp_h), self.offset + 2600.0)
                return
            self.offset = max(0.0, min(float(self.doc_height - vp_h), self.offset + dy))

        def observe(self, ocr=False):
            vp_top = 196
            qb_y1 = int(round(vp_top + self.bubble_doc_y - self.offset))
            qb_y2 = qb_y1 + 134
            rects = []
            extra = [
                _node("android.widget.TextView", text="头痛头晕失眠不能直接自行组合用药，需先区分症状类型再对症选药。", bounds=(51, min(1920, max(260, qb_y2 + 60)), 1029, min(2000, max(380, qb_y2 + 180)))),
            ]
            if vp_top < qb_y1 and qb_y2 < 2032:
                rects.append(((480, qb_y1, 1017, qb_y2), (237, 243, 255)))
                extra.append(_node("android.widget.TextView", text=question, bounds=(507, qb_y1 + 28, 990, qb_y2 - 28)))
            else:
                # Distinct marker per scroll band so stable() accurately detects movement.
                band_y = 400 + int(self.offset) % 900
                rects.append(((100, band_y, 500, band_y + 40), (40, 40, 40)))
            return _obs(_wenxin_base_nodes(extra=extra), png=_png_bytes(rects=rects))

        def screenshot(self):
            return self.observe().png

        def recognize(self, obs):
            return obs.texts

    class DummyEngine:
        def __init__(self):
            self.state = {"entry": "baidu-wenxin", "index": 1}
            self.events = []

        def log(self, event, **fields):
            self.events.append((event, fields))

    def _make_cap(dev, eng):
        cap = AnswerCapture(dev, eng, answer_page_check=baidu_wenxin.answer_ready, answer_page_error=baidu_wenxin.ANSWER_PAGE_ERROR)
        cap._sleep = lambda _: None
        cap.package = PKG
        cap.question = question
        cap.counter = 0
        cap.attempt = tmp_path / "attempt"
        cap.attempt.mkdir(parents=True, exist_ok=True)
        obs0 = dev.observe()
        cap.geometry = (tuple(obs0.logical_size), tuple(obs0.physical_size))
        cap.viewport = answer_viewport(obs0)
        cap._last = obs0
        return cap, obs0

    # 1) Bubble jumps 2600px off-screen during _position() -> re-acquires via _top() and converges <= 0.20!
    dev1 = ScrollSimDevice(start_offset=0, doc_height=5200, bubble_doc_y=1200, jump_on_first_down=True)
    eng1 = DummyEngine()
    cap1, obs1 = _make_cap(dev1, eng1)
    final_obs, target = cap1._position(obs1, question)
    assert target is not None
    ratio = (target["bounds"][1] - cap1.viewport[1]) / (cap1.viewport[3] - cap1.viewport[1])
    assert ratio <= 0.20
    assert any(ev == "question_top_reacquire" for ev, _ in eng1.events)
    # All _top() fallback swipes must stay controlled (duration >= 0.35, never Wenxin's 0.18s body fling)
    # and Wenxin swipe X must stay clear of the bottom-right ↓ floating button (<= 82% width).
    for start, end, dur in dev1.swipes:
        assert dur >= 0.35
        assert start[0] <= 1080 * 0.82

    # 2) Short answer where welcome header leaves bubble at ratio=0.665 (y=1418) at scroll-end -> accepted cleanly!
    dev2 = ScrollSimDevice(start_offset=0, doc_height=1836, bubble_doc_y=1222, jump_on_first_down=False)
    eng2 = DummyEngine()
    cap2, obs2 = _make_cap(dev2, eng2)
    _, target2 = cap2._position(obs2, question)
    assert target2 is not None
    assert any(ev == "question_top_at_scroll_end" for ev, _ in eng2.events)

    # 3) Top ceiling with bubble pushed below viewport -> reverses downward and finds bubble!
    dev3 = ScrollSimDevice(start_offset=0, doc_height=4200, bubble_doc_y=1920, jump_on_first_down=False)
    eng3 = DummyEngine()
    cap3, obs3 = _make_cap(dev3, eng3)
    _, target3 = cap3._position(obs3, question)
    assert target3 is not None
    assert (target3["bounds"][1] - cap3.viewport[1]) / (cap3.viewport[3] - cap3.viewport[1]) <= 0.20


def test_health_1589_completion_toolbar_without_sharenew(tmp_path):
    # Baidu 15.89 replaced 'shareNew' with tbLeft/more/tbRight(butlerIcon + 问真人医生).
    obs_1589 = _obs(_health_base_nodes(extra=[
        _node("android.view.View", rid="tbLeft_r2", bounds=(72, 1845, 384, 1932)),
        _node("android.widget.Image", text="more", bounds=(300, 1845, 384, 1932)),
        _node("android.view.View", rid="tbRight_r2", bounds=(693, 1845, 1008, 1932)),
        _node("android.widget.Image", text="butlerIcon", bounds=(729, 1866, 774, 1911)),
        _node("android.widget.TextView", text="问真人医生", bounds=(783, 1869, 975, 1908)),
    ]))
    assert baidu_health.completion_toolbar_visible(obs_1589) is True
    assert baidu_health.answer_complete_visible(obs_1589) is True

    # Baidu 15.89 bottom tabs omit TextView labels; android:id/tabs [0.70, 0.50] must locate the 4th tab slot.
    tabs_obs = _obs(
        [_node("android.widget.TabWidget", rid="android:id/tabs", bounds=(0, 2268, 1080, 2400))],
        activity="com.baidu.searchbox.MainActivity",
    )
    pt = locate({"kind": "node", "attr": "resource_id", "value": "android:id/tabs", "offset": [0.70, 0.50]}, tabs_obs, tmp_path)
    assert 660 <= pt[0] <= 858 and 2268 <= pt[1] <= 2400


def test_wenxin_floating_scroll_button_beats_retry_toolbar_node():
    # Regression for real baidu-wenxin/003 seam mismatch: when the completion toolbar's '重答'
    # button (y=1943..2012) appears earlier in XML than the floating scroll button (y=1877..1981),
    # floating_scroll_button_physical must still detect the higher floating button and exclude its shadow.
    obs_with_glyph = _obs(_wenxin_base_nodes(extra=[
        _node("android.view.View", bounds=(948, 1943, 1034, 2012)),
        _node("android.widget.Button", desc="重答", bounds=(948, 1943, 1034, 2012), clickable=True),
        _node("android.view.View", bounds=(954, 1877, 1058, 1981)),
        _node("android.widget.TextView", text="1条新内容", bounds=(979, 1899, 1080, 1962)),
        _node("android.widget.TextView", text="\ue6cf", bounds=(979, 1907, 1034, 1962)),
    ]))
    vp = answer_viewport(obs_with_glyph)
    fl = baidu_wenxin.floating_scroll_button_physical(obs_with_glyph)
    assert fl is not None and fl[1] <= 1877
    _, bottom, blockers = baidu_wenxin.capture_viewport_adjust(obs_with_glyph, vp)
    assert blockers == [fl]
    assert bottom <= 1843

    # Pass 2 (geometry fallback without glyph text) must also skip the '重答' toolbar container.
    obs_no_glyph = _obs(_wenxin_base_nodes(extra=[
        _node("android.view.View", bounds=(948, 1943, 1034, 2012)),
        _node("android.widget.Button", desc="重答", bounds=(948, 1943, 1034, 2012), clickable=True),
        _node("android.view.View", bounds=(954, 1877, 1058, 1981)),
    ]))
    fl2 = baidu_wenxin.floating_scroll_button_physical(obs_no_glyph)
    assert fl2 == (954, 1877, 1058, 1981)


def test_health_tab_ready_uses_ocr_fallback_for_canvas_rendered_tab():
    obs_empty = _obs([], activity="com.baidu.searchbox.MainActivity")
    assert baidu_health.health_tab_ready(obs_empty) is False

    obs_canvas = _obs(
        [],
        activity="com.baidu.searchbox.MainActivity",
        texts=[{"text": "有什么健康问题尽管问我", "confidence": 0.96, "bounds": [120, 720, 760, 790]}],
    )
    assert baidu_health.health_tab_ready(obs_canvas) is True

    obs_low_conf = _obs(
        [],
        activity="com.baidu.searchbox.MainActivity",
        texts=[{"text": "问管家", "confidence": 0.50, "bounds": [120, 720, 320, 790]}],
    )
    assert baidu_health.health_tab_ready(obs_low_conf) is False
