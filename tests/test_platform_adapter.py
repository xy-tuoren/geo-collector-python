"""Platform capture-adapter contract and decoupling invariants."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from geo_collector.capture import (
    _probe_has_user_bubble,
    answer_page_ready,
    answer_viewport,
    capture_viewport,
    citation_state,
    guide_visible,
    question_bubble,
)
from geo_collector.device import Observation
from geo_collector.goals import repair_context
from geo_collector.platforms import PLATFORMS, platform_for_package, platform_hook


def _png_bytes(width: int, height: int, *, fill=(255, 255, 255), rect=None, rect_fill=(180, 70, 220)) -> bytes:
    img = Image.new("RGB", (width, height), fill)
    if rect is not None:
        l, t, r, b = rect
        for y in range(t, b):
            for x in range(l, r):
                img.putpixel((x, y), rect_fill)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_capture_core_has_no_hardcoded_native_chat_packages():
    src_dir = Path(__file__).resolve().parents[1] / "src" / "geo_collector"
    forbidden = ("com.larus.nova", "com.aliyun.tongyi", "com.aurora.xiaohe.aidoctor", "com.baidu.searchbox")
    for filename in ("capture.py", "capture_state.py", "capture_verify.py"):
        text = (src_dir / filename).read_text(encoding="utf-8")
        for pkg in forbidden:
            assert pkg not in text, f"{filename} should dispatch via platform hooks instead of hardcoding {pkg}"


def test_platform_hook_ignores_imported_capture_helpers():
    toutiao = PLATFORMS["toutiao"]
    assert platform_hook(toutiao, "answer_viewport") is None
    assert platform_hook(PLATFORMS["doubao"], "answer_viewport") is PLATFORMS["doubao"].answer_viewport
    assert platform_hook(PLATFORMS["qianwen"], "answer_viewport") is PLATFORMS["qianwen"].answer_viewport
    assert platform_for_package("com.larus.nova") is PLATFORMS["doubao"]
    assert platform_for_package("com.aliyun.tongyi") is PLATFORMS["qianwen"]
    assert platform_for_package("com.aurora.xiaohe.aidoctor") is PLATFORMS["xiaohe"]
    assert platform_for_package("com.unknown.synthetic") is None


def test_custom_platform_plugs_into_capture_and_goals_without_core_edits(monkeypatch):
    pkg = "com.example.demoai"

    def custom_viewport(obs, composer_bounds):
        assert composer_bounds
        return (10, 120, 350, 680)

    def purple_mask(r, g, b):
        return (r >= 150) & (g <= 100) & (b >= 190)

    def adjust_viewport(obs, base):
        return base[1] + 20, base[3] - 30, [(160, 650, 200, 680)]

    def custom_citation(obs, viewport, expected=None):
        return {
            "present": True,
            "expanded": False,
            "mode": "sheet_trigger",
            "header": {"text": "Demo参考3篇", "bounds": (20, 260, 220, 300), "canonical": "Demo参考3篇"},
            "method": "demo_citation",
        }

    def goal_for_step(step):
        if step == "demo_ai.custom_step":
            return "进入Demo自定义状态", ["Demo前台应用", "自定义标记可见"]
        return None

    fake = SimpleNamespace(
        ID="demo_ai",
        PACKAGE=pkg,
        REENTER_SUPPORTED=True,
        SESSION_STEP_KIND="new_session",
        SUPPORTS_GUIDE_OVERLAY=False,
        SUPPORTS_PRODUCTS=False,
        NEEDS_BODY_OCR=False,
        USE_NAVIGATION_SETTLE=True,
        LATEST_BUBBLE_FIRST=True,
        COMPOSER_PLACEHOLDER_PATTERNS=("给Demo发任务",),
        answer_viewport=custom_viewport,
        question_bubble_mask=purple_mask,
        capture_viewport_adjust=adjust_viewport,
        citation_state=custom_citation,
        goal_for_step=goal_for_step,
    )
    monkeypatch.setitem(PLATFORMS, "demo_ai", fake)

    png = _png_bytes(360, 800, rect=(180, 160, 345, 220), rect_fill=(180, 70, 220))
    obs = Observation(
        png=png,
        xml="<hierarchy/>",
        nodes=[
            {
                "package": pkg,
                "class_name": "android.widget.TextView",
                "text": "给Demo发任务",
                "description": "",
                "bounds": (20, 700, 340, 770),
                "clickable": True,
            },
            {
                "package": pkg,
                "class_name": "android.widget.TextView",
                "text": "在这里查看历史对话",
                "description": "",
                "bounds": (20, 40, 280, 90),
            },
        ],
        logical_size=(360, 800),
        physical_size=(360, 800),
        package=pkg,
        activity=".ChatActivity",
        version="1.0.0",
        texts=[
            {"text": "发烧怎么办", "confidence": 0.99, "bounds": (190, 175, 335, 205)},
        ],
    )

    assert guide_visible(obs) is False
    assert answer_page_ready(obs) is True
    vp = answer_viewport(obs)
    assert vp == (10, 120, 350, 680)
    adj_vp, info = capture_viewport(obs, vp)
    assert adj_vp == (10, 140, 350, 650)
    assert info["excluded_controls"] == [[160, 650, 200, 680]]
    assert _probe_has_user_bubble(png, pkg, vp) is True
    bubble = question_bubble(obs, "发烧怎么办", vp)
    assert bubble is not None
    assert bubble["method"] == "exact_ocr_and_coloured_bubble"
    cit = citation_state(obs, vp)
    assert cit["present"] is True and cit["method"] == "demo_citation"

    ctx = repair_context(
        {"entry": "demo_ai", "index": 1, "phase": "capture", "tasks": [{"entry": "demo_ai", "index": 1, "text": "发烧怎么办"}]},
        "demo_ai.custom_step",
        "需要自定义步骤",
    )
    assert ctx["objective"]["description"] == "进入Demo自定义状态"
    assert ctx["objective"]["required_evidence"] == ["Demo前台应用", "自定义标记可见"]

    ctx_recover = repair_context(
        {"entry": "demo_ai", "index": 1, "phase": "capture", "tasks": [{"entry": "demo_ai", "index": 1, "text": "发烧怎么办"}]},
        "capture.review",
        "重测",
    )
    assert "recover.reenter-answer" in ctx_recover["allowed_resolutions"]
