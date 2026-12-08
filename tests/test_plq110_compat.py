from __future__ import annotations

import io
from PIL import Image, ImageDraw

from geo_collector.capture_state import drawer_state, product_state
from geo_collector.device import Observation
from geo_collector.platforms import doubao, douyin_direct


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _node(
    text: str = "",
    bounds: list[int] | None = None,
    cls: str = "android.widget.TextView",
    *,
    package: str = "",
    rid: str = "",
    desc: str = "",
    clickable: bool = False,
    scrollable: bool = False,
    focused: bool = False,
) -> dict:
    return {
        "text": text,
        "description": desc,
        "resource_id": rid,
        "class_name": cls,
        "bounds": bounds or [0, 0, 100, 100],
        "clickable": clickable,
        "scrollable": scrollable,
        "focused": focused,
        "enabled": True,
        "package": package,
    }


def test_xiaohe_360_compose_product_header_arrow_triggers_drawer_mode():
    img = Image.new("RGB", (1272, 2800), (255, 255, 255))
    obs = Observation(
        png=_png_bytes(img),
        xml="<hierarchy/>",
        package="com.aurora.xiaohe.aidoctor",
        activity="com.aurora.xiaohe.aidoctor.MainActivity",
        version="3.6.0",
        logical_size=(1272, 2800),
        physical_size=(1272, 2800),
        nodes=[
            _node("参考药品", [65, 690, 290, 770], package="com.aurora.xiaohe.aidoctor"),
            _node(
                "",
                [1096, 651, 1253, 808],
                cls="android.view.View",
                package="com.aurora.xiaohe.aidoctor",
                clickable=True,
            ),
        ],
        texts=[],
    )
    state = product_state(obs, (0, 440, 1272, 2260))
    assert state["present"] is True
    assert state["mode"] == "drawer"
    assert state["reason"] == "product_list_arrow"


def test_doubao_1450_blank_new_chat_detected_as_welcome():
    img = Image.new("RGB", (1272, 2800), (255, 255, 255))
    base_nodes = [
        _node("新对话", [480, 160, 790, 240], package=doubao.PACKAGE, rid=f"{doubao.PACKAGE}:id/title"),
        _node("", [0, 280, 1272, 2380], cls="androidx.recyclerview.widget.RecyclerView", package=doubao.PACKAGE, rid=f"{doubao.PACKAGE}:id/message_list"),
        _node("发消息或按住说话...", [180, 2500, 1020, 2630], cls="android.widget.EditText", package=doubao.PACKAGE),
    ]
    blank = Observation(
        png=_png_bytes(img),
        xml="<hierarchy/>",
        package=doubao.PACKAGE,
        activity=f"{doubao.PACKAGE}.MainActivity",
        version="14.5.0",
        logical_size=(1272, 2800),
        physical_size=(1272, 2800),
        nodes=base_nodes,
        texts=[],
    )
    assert doubao._welcome_kind(blank) == "blank_new_chat"

    non_blank = Observation(
        png=_png_bytes(img),
        xml="<hierarchy/>",
        package=doubao.PACKAGE,
        activity=f"{doubao.PACKAGE}.MainActivity",
        version="14.5.0",
        logical_size=(1272, 2800),
        physical_size=(1272, 2800),
        nodes=base_nodes + [_node("历史提问消息", [600, 420, 1200, 520], package=doubao.PACKAGE)],
        texts=[],
    )
    assert doubao._welcome_kind(non_blank) is None


def test_douyin_direct_high_dpi_up_arrow_detected():
    # Simulate PLQ110 1272x2800 composer with ~6.05% width black circular up-arrow button.
    img = Image.new("RGB", (1272, 2800), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    # White composer card
    draw.rounded_rectangle([56, 2215, 1216, 2646], radius=36, fill=(255, 255, 255))
    # Solid black circle: diameter = 77 px (6.05% of 1272), center = (1114, 2535)
    cx, cy, r = 1114, 2535, 38
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(15, 15, 15))
    # White upward arrow inside black circle
    draw.line([(cx, cy + 16), (cx, cy - 16)], fill=(255, 255, 255), width=6)
    draw.line([(cx - 13, cy - 4), (cx, cy - 17), (cx + 13, cy - 4)], fill=(255, 255, 255), width=6)

    nodes = [
        _node("", [0, 0, 1272, 2800], cls="android.widget.FrameLayout", package=douyin_direct.PACKAGE),
        _node("关闭", [1113, 176, 1244, 288], package=douyin_direct.PACKAGE, clickable=True),
        _node("小荷AI医生", [242, 196, 574, 263], package=douyin_direct.PACKAGE),
        _node("", [56, 2215, 1216, 2646], cls="android.view.ViewGroup", package=douyin_direct.PACKAGE),
        _node(
            "发烧吃什么退烧药",
            [116, 2266, 1156, 2434],
            cls="android.widget.EditText",
            package=douyin_direct.PACKAGE,
            clickable=True,
            focused=True,
        ),
    ]
    xml = '<hierarchy><node class="android.widget.EditText" bounds="[116,2266][1156,2434]" hint="发送消息" password="false"/></hierarchy>'
    obs = Observation(
        png=_png_bytes(img),
        xml=xml,
        package=douyin_direct.PACKAGE,
        activity="com.tt.miniapphost.placeholder.MiniAppHostActivity0",
        version="39.2.0",
        logical_size=(1272, 2800),
        physical_size=(1272, 2800),
        nodes=nodes,
        texts=[],
    )
    target = douyin_direct.send_target(obs)
    assert target is not None
    assert target["method"] == "up_arrow_pixels"
    bx = (target["bounds"][0] + target["bounds"][2]) / 2
    by = (target["bounds"][1] + target["bounds"][3]) / 2
    assert abs(bx - cx) <= 15 and abs(by - cy) <= 15


def test_douyin_direct_inline_leaf_viewgroup_thumbnails_and_fixed_modal_drawer():
    img = Image.new("RGB", (1272, 2800), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Two colorful medicine box thumbnails in the inline card area
    draw.rectangle([154, 1792, 322, 1960], fill=(240, 200, 40))
    draw.rectangle([180, 1820, 290, 1930], fill=(200, 40, 40))
    draw.rectangle([154, 2044, 322, 2212], fill=(40, 180, 80))
    draw.rectangle([180, 2070, 290, 2180], fill=(250, 250, 250))

    inline_obs = Observation(
        png=_png_bytes(img),
        xml="<hierarchy/>",
        package=douyin_direct.PACKAGE,
        activity="com.tt.miniapphost.placeholder.MiniAppHostActivity0",
        version="39.2.0",
        logical_size=(1272, 2800),
        physical_size=(1272, 2800),
        nodes=[
            _node("", [98, 1750, 1174, 2238], cls="android.view.ViewGroup", package=douyin_direct.PACKAGE),
            _node("", [154, 1792, 322, 1960], cls="android.view.ViewGroup", package=douyin_direct.PACKAGE),
            _node("", [936, 1820, 1118, 1932], cls="android.view.ViewGroup", package=douyin_direct.PACKAGE),
            _node("", [154, 2044, 322, 2212], cls="android.view.ViewGroup", package=douyin_direct.PACKAGE),
            _node("", [936, 2072, 1118, 2184], cls="android.view.ViewGroup", package=douyin_direct.PACKAGE),
        ],
        texts=[
            {"text": "参考药品", "confidence": 0.99, "bounds": [90, 1624, 337, 1697]},
            {"text": "上海信谊天平·布洛...", "confidence": 0.98, "bounds": [350, 1803, 872, 1869]},
            {"text": "购买", "confidence": 1.0, "bounds": [968, 1840, 1087, 1910]},
            {"text": "泰宝·布洛芬缓释胶囊", "confidence": 0.98, "bounds": [350, 2056, 872, 2120]},
            {"text": "购买", "confidence": 1.0, "bounds": [966, 2091, 1087, 2161]},
        ],
    )
    ps = product_state(inline_obs, (0, 424, 1272, 2238))
    assert ps["present"] is True and ps["mode"] == "inline"
    assert ps["complete"] is True and ps["images_ready"] is True
    assert ps["image_regions_checked"] == 2

    # Fixed-height MiniApp modal drawer titled "全部药品"
    drawer_obs = Observation(
        png=_png_bytes(img),
        xml="<hierarchy/>",
        package=douyin_direct.PACKAGE,
        activity="com.tt.miniapphost.placeholder.MiniAppHostActivity0",
        version="39.2.0",
        logical_size=(1272, 2800),
        physical_size=(1272, 2800),
        nodes=[
            _node("", [0, 1169, 1272, 2744], cls="android.view.ViewGroup", package=douyin_direct.PACKAGE),
            _node(
                "",
                [4, 1383, 1268, 2740],
                cls="androidx.recyclerview.widget.RecyclerView",
                package=douyin_direct.PACKAGE,
                scrollable=True,
            ),
        ],
        texts=[
            {"text": "全部药品", "confidence": 0.99, "bounds": [511, 1254, 759, 1327]},
            {"text": "上海信谊天平·布洛芬...", "confidence": 0.99, "bounds": [327, 1495, 906, 1557]},
        ],
    )
    ds = drawer_state(drawer_obs)
    assert ds is not None
    assert ds["expanded"] is True
    assert ds["first_item"] == "上海信谊天平布洛芬"
