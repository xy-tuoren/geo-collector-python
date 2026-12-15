"""Declarative, hot-updatable platform profile overrides stored in RuleStore and portable bundles."""
from __future__ import annotations

from dataclasses import replace
import math
import re
from typing import Any

import numpy as np


META_PACKAGE = "__collector_profile__"

ALLOWED_PROFILE_KEYS = frozenset({
    "entry",
    "bubble_rgb",
    "loading_patterns",
    "completion_markers",
    "citation_title_patterns",
    "shortcut_labels",
    "viewport_trim",
    "swipe_duration",
})

_TRIM_LIMITS = {
    "top": 0.12,
    "bottom": 0.14,
    "left": 0.08,
    "right": 0.08,
}


def _check_safe_regex(pattern: str, field_name: str) -> None:
    if not isinstance(pattern, str) or not 1 <= len(pattern) <= 160:
        raise ValueError(f"{field_name} 正则表达式长度必须在 1～160 字符之间")
    if re.search(r"\([^)]*[+*][^)]*\)[+*]", pattern):
        raise ValueError(f"{field_name} 包含可能导致回溯卡死的嵌套量词")
    try:
        re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"{field_name} 正则表达式无效：{exc}") from exc


def validate_profile(profile: Any) -> dict[str, Any]:
    """Strictly validate a declarative platform profile override."""
    from .platforms import PACKAGES

    if not isinstance(profile, dict) or not profile:
        raise ValueError("profile 必须是非空对象")
    unknown = set(profile) - ALLOWED_PROFILE_KEYS
    if unknown:
        raise ValueError(f"profile 包含不支持的字段：{sorted(unknown)}")
    override_keys = set(profile) - {"entry"}
    if not override_keys:
        raise ValueError("profile 至少需要提供一个覆盖参数")

    cleaned: dict[str, Any] = {}
    if "entry" in profile:
        entry = profile["entry"]
        if not isinstance(entry, str) or entry not in PACKAGES:
            raise ValueError(f"profile.entry 不受支持：{entry}")
        cleaned["entry"] = entry

    if "bubble_rgb" in profile:
        rgb = profile["bubble_rgb"]
        if not isinstance(rgb, dict) or set(rgb) != {"r", "g", "b"}:
            raise ValueError("bubble_rgb 必须包含 r、g、b 三个通道区间")
        norm_rgb: dict[str, list[int]] = {}
        spans = []
        for ch in ("r", "g", "b"):
            pair = rgb[ch]
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in pair)):
                raise ValueError(f"bubble_rgb.{ch} 必须是两个整数 [min, max]")
            lo, hi = int(pair[0]), int(pair[1])
            if not (0 <= lo <= hi <= 255):
                raise ValueError(f"bubble_rgb.{ch} 必须在 0～255 之间且 min <= max")
            norm_rgb[ch] = [lo, hi]
            spans.append(hi - lo)
        if min(spans) > 140:
            raise ValueError("bubble_rgb 范围过宽，不能覆盖大面积背景色")
        if norm_rgb["r"][0] <= 250 <= norm_rgb["r"][1] and norm_rgb["g"][0] <= 250 <= norm_rgb["g"][1] and norm_rgb["b"][0] <= 250 <= norm_rgb["b"][1]:
            if all(norm_rgb[ch][1] >= 252 for ch in ("r", "g", "b")) and all(norm_rgb[ch][0] <= 240 for ch in ("r", "g", "b")):
                raise ValueError("bubble_rgb 不能包含纯白背景色 (255,255,255)")
        cleaned["bubble_rgb"] = norm_rgb

    for regex_field in ("loading_patterns", "citation_title_patterns"):
        if regex_field in profile:
            items = profile[regex_field]
            if not isinstance(items, list) or not 1 <= len(items) <= 12:
                raise ValueError(f"{regex_field} 必须是 1～12 条正则列表")
            for pat in items:
                _check_safe_regex(pat, regex_field)
            cleaned[regex_field] = list(items)

    for token_field in ("completion_markers", "shortcut_labels"):
        if token_field in profile:
            items = profile[token_field]
            if not isinstance(items, list) or not 1 <= len(items) <= 16:
                raise ValueError(f"{token_field} 必须是 1～16 个非空文本列表")
            tokens = []
            for tok in items:
                if not isinstance(tok, str) or not 1 <= len(tok.strip()) <= 40:
                    raise ValueError(f"{token_field} 单项长度必须在 1～40 字符之间")
                tokens.append(tok.strip())
            cleaned[token_field] = tokens

    if "viewport_trim" in profile:
        trim = profile["viewport_trim"]
        if not isinstance(trim, dict) or not trim or (set(trim) - set(_TRIM_LIMITS)):
            raise ValueError("viewport_trim 只接受非空 top/bottom/left/right 比例")
        norm_trim: dict[str, float] = {}
        for side, val in trim.items():
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(val):
                raise ValueError(f"viewport_trim.{side} 必须是有效数值")
            fval = float(val)
            limit = _TRIM_LIMITS[side]
            if not (0.0 <= fval <= limit):
                raise ValueError(f"viewport_trim.{side} 必须在 0～{limit} 之间")
            norm_trim[side] = round(fval, 4)
        cleaned["viewport_trim"] = norm_trim

    if "swipe_duration" in profile:
        dur = profile["swipe_duration"]
        if isinstance(dur, bool) or not isinstance(dur, (int, float)) or not np.isfinite(dur) or not (0.12 <= float(dur) <= 0.65):
            raise ValueError("swipe_duration 必须在 0.12～0.65 秒之间")
        cleaned["swipe_duration"] = round(float(dur), 3)

    return cleaned


def merge_profiles(*profiles: dict[str, Any] | None) -> dict[str, Any]:
    """Merge lower-to-higher precedence profile dicts (lists append uniquely, scalars/dicts override)."""
    merged: dict[str, Any] = {}
    for prof in profiles:
        if not isinstance(prof, dict):
            continue
        for key, val in prof.items():
            if key in ("loading_patterns", "citation_title_patterns", "completion_markers", "shortcut_labels"):
                cur = list(merged.get(key, []))
                for item in val:
                    if item not in cur:
                        cur.append(item)
                merged[key] = cur
            elif key == "viewport_trim":
                cur_trim = dict(merged.get("viewport_trim", {}))
                cur_trim.update(val)
                merged["viewport_trim"] = cur_trim
            else:
                merged[key] = val
    return merged


def attach_profile(observation, profile: dict[str, Any]):
    """Attach merged profile metadata onto observation without polluting target-package nodes."""
    if not profile:
        return observation
    nodes = [dict(n) for n in observation.nodes if n.get("package") != META_PACKAGE]
    nodes.append({
        "package": META_PACKAGE,
        "class_name": "collector.PlatformProfile",
        "collector_role": "platform_profile",
        "bounds": (0, 0, 0, 0),
        "text": "",
        "description": "",
        "profile": dict(profile),
    })
    return replace(observation, nodes=nodes)


def get_profile(observation) -> dict[str, Any]:
    if observation is None:
        return {}
    for node in getattr(observation, "nodes", ()):
        if node.get("package") == META_PACKAGE and isinstance(node.get("profile"), dict):
            return node["profile"]
    return {}


def profile_needs_ocr(profile: dict[str, Any]) -> bool:
    return bool(
        profile
        and any(k in profile for k in ("loading_patterns", "completion_markers", "citation_title_patterns", "shortcut_labels"))
    )


def profile_bubble_mask(observation, r, g, b):
    rgb = get_profile(observation).get("bubble_rgb")
    if not isinstance(rgb, dict):
        return None
    r_lo, r_hi = rgb["r"]
    g_lo, g_hi = rgb["g"]
    b_lo, b_hi = rgb["b"]
    return (r >= r_lo) & (r <= r_hi) & (g >= g_lo) & (g <= g_hi) & (b >= b_lo) & (b <= b_hi)


def profile_loading_visible(observation, physical_labels: list[dict]) -> bool:
    patterns = get_profile(observation).get("loading_patterns")
    if not patterns:
        return False
    compiled = [re.compile(p) for p in patterns]
    for item in [*observation.nodes, *physical_labels]:
        if item.get("package") == META_PACKAGE:
            continue
        txt = str(item.get("text") or item.get("description") or "").strip()
        if txt and any(rx.search(txt) for rx in compiled):
            return True
    return False


def profile_completion_visible(observation, viewport_physical) -> bool:
    markers = get_profile(observation).get("completion_markers")
    if not markers:
        return False
    from .device import map_bounds
    marker_set = set(markers)
    vt, vb = viewport_physical[1], viewport_physical[3]
    for node in observation.nodes:
        if node.get("package") not in ("", observation.package):
            continue
        txt = str(node.get("text") or "").strip()
        desc = str(node.get("description") or "").strip()
        if txt in marker_set or desc in marker_set:
            pb = map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
            if vt - 20 <= pb[1] < pb[3] <= vb + 40:
                return True
    for line in getattr(observation, "texts", ()):
        if line.get("confidence", 0) < 0.75:
            continue
        txt = str(line.get("text") or "").strip()
        b = line.get("bounds", ())
        if txt in marker_set and len(b) == 4 and vt - 20 <= b[1] < b[3] <= vb + 40:
            return True
    return False


def profile_citation_state(observation, viewport_physical, expected=None) -> dict | None:
    patterns = get_profile(observation).get("citation_title_patterns")
    if not patterns:
        return None
    from .device import map_bounds
    compiled = [re.compile(p) for p in patterns]
    max_y = viewport_physical[1] + (viewport_physical[3] - viewport_physical[1]) * 0.65
    for node in observation.nodes:
        if node.get("package") not in ("", observation.package) or str(node.get("class_name") or "").endswith("EditText"):
            continue
        txt = str(node.get("text") or "").strip()
        if not txt or not any(rx.search(txt) for rx in compiled):
            continue
        pb = map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
        if viewport_physical[1] <= pb[1] <= max_y:
            canonical = re.sub(r"\s+", "", txt)
            return {
                "present": True,
                "expanded": False,
                "header": {"text": txt, "bounds": tuple(map(int, pb)), "canonical": canonical},
                "method": "profile_citation_pattern",
            }
    for line in getattr(observation, "texts", ()):
        if line.get("confidence", 0) < 0.78:
            continue
        txt = str(line.get("text") or "").strip()
        b = line.get("bounds", ())
        if txt and len(b) == 4 and viewport_physical[1] <= b[1] <= max_y and any(rx.search(txt) for rx in compiled):
            canonical = re.sub(r"\s+", "", txt)
            return {
                "present": True,
                "expanded": False,
                "header": {"text": txt, "bounds": tuple(map(int, b)), "canonical": canonical},
                "method": "profile_citation_pattern",
            }
    return None


def profile_shortcut_bottom_physical(observation, base_viewport) -> int | None:
    labels = get_profile(observation).get("shortcut_labels")
    if not labels:
        return None
    from .device import map_bounds
    label_set = set(labels)
    ph = observation.physical_size[1]
    pad = math.ceil(ph * 0.012)
    tops = []
    for node in observation.nodes:
        if node.get("package") not in ("", observation.package):
            continue
        txt = str(node.get("text") or node.get("description") or "").strip()
        if txt in label_set:
            pb = map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
            if ph * 0.58 <= pb[1] < base_viewport[3]:
                tops.append(max(int(ph * 0.55), int(pb[1]) - pad))
    for line in getattr(observation, "texts", ()):
        if line.get("confidence", 0) < 0.78:
            continue
        txt = str(line.get("text") or "").strip()
        b = line.get("bounds", ())
        if txt in label_set and len(b) == 4 and ph * 0.58 <= b[1] < base_viewport[3]:
            tops.append(max(int(ph * 0.55), int(b[1]) - pad))
    return min(tops) if tops else None
