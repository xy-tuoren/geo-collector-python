"""Shared Baidu App (com.baidu.searchbox) helpers for 文心助手 and 文心健康管家."""
from __future__ import annotations

import re

from .common import exact, nodes, tap


PACKAGE = "com.baidu.searchbox"
WENXIN_ID = "baidu-wenxin"
HEALTH_ID = "baidu-health"

_MAIN_TAB_LABELS = frozenset({"百度", "视频", "健康", "我的"})


def _label(node) -> str:
    return str(node.get("text") or node.get("description") or "").strip()


def tight_region(bounds, logical_size, pad: float = 0.01) -> list[float]:
    """Convert logical bounds into a bounded normalized region for semantic node targeting."""
    lw, lh = logical_size
    x1, y1, x2, y2 = bounds
    rx1 = max(0.0, min(0.99, x1 / lw - pad))
    ry1 = max(0.0, min(0.99, y1 / lh - pad))
    rx2 = max(rx1 + 0.01, min(1.0, x2 / lw + pad))
    ry2 = max(ry1 + 0.01, min(1.0, y2 / lh + pad))
    return [round(rx1, 4), round(ry1, 4), round(rx2, 4), round(ry2, 4)]


def detect_subentry(observation) -> str | None:
    """Identify whether an active Baidu screen is 文心助手 or 文心健康管家."""
    if observation is None or observation.package != PACKAGE:
        return None
    lw, lh = observation.logical_size
    if lw <= 0 or lh <= 0:
        return None
    vis = nodes(observation)
    for node in vis:
        b = node["bounds"]
        if b[3] <= lh * 0.16:
            txt = str(node.get("text") or "").strip()
            if txt == "文心助手":
                return WENXIN_ID
            if txt == "文心健康管家":
                return HEALTH_ID
    for node in vis:
        if node.get("class_name") == "android.webkit.WebView":
            txt = str(node.get("text") or "").strip()
            if "文心健康管家" in txt:
                return HEALTH_ID
            if "文心助手" in txt:
                return WENXIN_ID
    return None


def portrait_geometry_ok(observation) -> bool:
    lw, lh = observation.logical_size
    return lw > 0 and lh > lw and 1.45 <= lh / lw <= 2.8


def is_main_tabs_visible(observation) -> bool:
    """True when Baidu MainActivity's bottom TabWidget bar is visible."""
    if observation.package != PACKAGE:
        return False
    lw, lh = observation.logical_size
    vis = nodes(observation)
    for node in vis:
        if node.get("resource_id") == "android:id/tabs" and node["bounds"][1] >= lh * 0.85:
            return True
    seen = {
        str(node.get("text") or "").strip()
        for node in vis
        if node["bounds"][1] >= lh * 0.88 and str(node.get("text") or "").strip() in _MAIN_TAB_LABELS
    }
    return len(seen) >= 3


def center_ai_tab_defaults(observation) -> list[dict]:
    """Semantic defaults targeting the bottom-center 文心助手 tab inside android:id/tabs."""
    if observation.package != PACKAGE:
        return []
    if not is_main_tabs_visible(observation):
        return [{"actions": [{"type": "back"}]}]
    lw, lh = observation.logical_size
    vis = nodes(observation)
    tabs_box = next(
        (n["bounds"] for n in vis if n.get("resource_id") == "android:id/tabs" and n["bounds"][1] >= lh * 0.85),
        None,
    )
    # Primary: clickable FrameLayout strictly in the center slot (44%..56% width, never touching 视频 20..40% or 健康 60..80%).
    candidates = []
    for node in vis:
        b = node["bounds"]
        if b[1] < lh * 0.88 or b[3] > lh:
            continue
        if tabs_box is not None and (b[0] < tabs_box[0] or b[2] > tabs_box[2] or b[1] < tabs_box[1]):
            continue
        w = b[2] - b[0]
        if w > lw * 0.26:
            continue
        cx = (b[0] + b[2]) / 2
        if not (lw * 0.44 <= cx <= lw * 0.56):
            continue
        cls = str(node.get("class_name") or "")
        if cls == "android.widget.FrameLayout" and node.get("clickable"):
            candidates.append((0, abs(cx - lw * 0.5), cls, b))
        elif cls == "android.widget.ImageView" and w >= lw * 0.05:
            candidates.append((1, abs(cx - lw * 0.5), cls, b))
    defaults = [{
        "actions": [{
            "type": "tap",
            "target": {"kind": "node", "attr": "resource_id", "value": "android:id/tabs", "offset": [0.5, 0.5]},
        }]
    }]
    for _, _, cls, b in sorted(candidates, key=lambda item: (item[0], item[1])):
        defaults.append({
            "actions": [{
                "type": "tap",
                "target": {"kind": "node", "attr": "class_name", "value": cls, "region": tight_region(b, (lw, lh), pad=0.005)},
            }]
        })
    return defaults


def close_chat_defaults(observation=None) -> list[dict]:
    """Dismiss an active LightSearchActivity / SwanApp overlay back to MainActivity."""
    return [
        tap("description", "close", [0.80, 0.0, 1.0, 0.16]),
        {"actions": [{"type": "back"}]},
    ]


def baidu_edit_node(observation):
    """Return the unique in-package EditText for com.baidu.searchbox, ignoring IME overlays."""
    if observation.package != PACKAGE:
        return None
    fields = [
        node for node in nodes(observation)
        if node.get("package") == PACKAGE and node.get("class_name", "").endswith("EditText")
    ]
    return fields[0] if len(fields) == 1 else None


def combined_bubble_mask(r, g, b):
    """Union of 文心助手 lavender-blue bubble and 文心健康管家 mint-teal bubble."""
    wenxin_mask = (
        (r >= 225) & (r <= 248)
        & (g >= 232) & (g <= 252)
        & (b >= 245)
        & (b - r >= 10)
        & (g - r >= 2)
    )
    health_mask = (
        (r >= 155) & (r <= 205)
        & (g >= 218) & (g <= 250)
        & (b >= 218) & (b <= 250)
        & (g - r >= 35)
        & (b - r >= 35)
        & (abs(g - b) <= 22)
    )
    return wenxin_mask | health_mask


def dismiss_update_installer(engine, observation=None, package: str = PACKAGE):
    """Decline unsolicited OS package-installer update prompts triggered when Baidu launches.

    Strictly taps only an explicit '取消' button inside a packageinstaller dialog (never '继续'/'安装').
    """
    from ..device import DeviceError
    current = observation if observation is not None else engine.observe()
    for _ in range(2):
        pkg = str(current.package or "")
        if "packageinstaller" not in pkg.lower():
            return current
        cancel = next(
            (
                n for n in current.nodes
                if n.get("package") == pkg
                and n.get("clickable")
                and str(n.get("text") or "").strip() == "取消"
                and len(n.get("bounds") or ()) == 4
            ),
            None,
        )
        if cancel is None:
            return current
        bx = (cancel["bounds"][0] + cancel["bounds"][2]) / 2
        by = (cancel["bounds"][1] + cancel["bounds"][3]) / 2
        try:
            engine.device.tap((bx, by), expected_package=pkg)
            engine.log("baidu_update_installer_declined", installer_package=pkg)
        except DeviceError:
            pass
        current = engine.observe()
    return current


def reuse_foreground(engine, package: str = PACKAGE) -> bool:
    """Reuse Baidu if already foreground (after declining any unsolicited update-installer dialog)."""
    current = dismiss_update_installer(engine, engine.observe(), package)
    return current.package == package


def ensure_main_tabs(engine, package: str = PACKAGE) -> None:
    """Close any open chat/subpage until Baidu MainActivity bottom tabs are visible."""
    import time
    from ..device import DeviceError
    current = dismiss_update_installer(engine, engine.observe(), package)
    if current.package != package or is_main_tabs_visible(current):
        return
    if "MainActivity" in str(current.activity or ""):
        for _ in range(4):
            time.sleep(0.5)
            current = dismiss_update_installer(engine, engine.observe(), package)
            if is_main_tabs_visible(current):
                return
    for _ in range(5):
        if current.package != package:
            engine.device.launch(package, restart=False)
            current = dismiss_update_installer(engine, engine.observe(), package)
            if is_main_tabs_visible(current):
                return
        try:
            close_node = next(
                (
                    n for n in nodes(current)
                    if str(n.get("description") or "").strip() == "close"
                    and n["bounds"][3] <= current.logical_size[1] * 0.16
                ),
                None,
            )
            if close_node is not None:
                bx = (close_node["bounds"][0] + close_node["bounds"][2]) / 2
                by = (close_node["bounds"][1] + close_node["bounds"][3]) / 2
                engine.device.tap((bx, by), expected_package=package)
            else:
                engine.device.press("back", expected_package=package)
        except DeviceError:
            pass
        current = dismiss_update_installer(engine, engine.observe(), package)
        if is_main_tabs_visible(current):
            return
    engine.device.launch(package, restart=True)
    for _ in range(6):
        time.sleep(0.5)
        current = dismiss_update_installer(engine, engine.observe(), package)
        if is_main_tabs_visible(current):
            return


def match_question_node(observation, expected, viewport, content_top, mask, bubble_ocr_fn, method_prefix: str):
    """Shared node-first question bubble matcher for Baidu WebView chat screens."""
    from ..device import map_bounds
    pw, ph = observation.physical_size
    candidates = [
        node for node in nodes(observation)
        if not node.get("class_name", "").endswith("EditText")
        and exact(node.get("text", "")) == expected
    ]
    for node in sorted(candidates, key=lambda n: n["bounds"][1], reverse=True):
        box = map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
        clamped = (max(viewport[0], box[0]), box[1], min(viewport[2], box[2]), box[3])
        if not (clamped[0] < clamped[2] and content_top < clamped[1] < clamped[3] < viewport[3]):
            continue
        # Right-aligned user question bubble sits on the right half (x2 >= 75% width).
        if box[2] < pw * 0.75 or clamped[3] - clamped[1] < ph * 0.012 or clamped[3] - clamped[1] > (viewport[3] - viewport[1]) * 0.55:
            continue
        pad_x = max(8, int(pw * 0.025))
        pad_y = max(8, int(ph * 0.012))
        padded = (
            max(viewport[0], clamped[0] - pad_x),
            max(content_top + 1, clamped[1] - pad_y),
            min(viewport[2], clamped[2] + pad_x),
            min(viewport[3], clamped[3] + pad_y),
        )
        patch = mask[padded[1]:padded[3], padded[0]:padded[2]]
        if patch.size and float(patch.mean()) >= 0.25:
            return {
                "bounds": tuple(map(int, padded)),
                "text_bounds": tuple(map(int, clamped)),
                "method": f"{method_prefix}_node_and_bubble",
            }
        lines = bubble_ocr_fn(observation, padded)
        if lines and exact("".join(str(line.get("text") or line.get("description") or "").strip() for line in lines)) == expected:
            return {
                "bounds": tuple(map(int, padded)),
                "text_bounds": tuple(map(int, clamped)),
                "method": f"{method_prefix}_node_and_exact_ocr",
            }
    return None
