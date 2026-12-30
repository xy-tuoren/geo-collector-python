from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .storage import file_lock, read_json, write_json


class LocateError(RuntimeError):
    pass


UI_LABELS = {"搜索", "发送", "发送讯息", "发送消息", "新会话", "开启新会话", "新建对话", "新对话", "对话", "工作", "自动模式", "查看全文", "免费咨询", "立即咨询", "开始咨询", "进入小程序",
             "关闭", "close", "返回", "更多", "输入问题", "按住说话", "切换文字输入", "查看全部药品", "全部药品", "小荷AI医生",
             "搜你想看的", "小荷AI医生小程序", "小程序", "小荷AI医生智能总结", "引用", "源", "导航按钮", "抽屉页入口"}
_KNOWN_SHORT_IDS = {"tab", "nav", "top", "end", "msg", "btn", "img", "txt", "bar", "tag", "row", "box", "web",
                    "tip", "dot", "num", "all", "new", "add", "del", "sub", "key", "url", "app", "pic", "map",
                    "log", "pin", "opt", "yes", "go", "ok", "no", "up", "id", "tv", "iv", "et", "rv", "bg", "ic"}


def is_obfuscated_id(value: str | None) -> bool:
    """Detect R8/ProGuard short, symbol-mangled, or placeholder obfuscated resource IDs (e.g. :id/2vk, :id/nl=, :id/obfuscated)."""
    if not value or ":id/" not in value:
        return False
    package, short = value.split(":id/", 1)
    if package == "android" or not short:
        return False
    if short.lower() in {"obfuscated", "unknown", "none"}:
        return True
    if re.search(r"[^A-Za-z0-9_]", short) or short[0].isdigit():
        return True
    return len(short) <= 3 and "_" not in short and short.lower() not in _KNOWN_SHORT_IDS


def normalized(text):
    return re.sub(r"[\W_]+", "", str(text), flags=re.UNICODE).casefold()


def center(bounds):
    return ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)


def validate_recipe(recipe):
    if isinstance(recipe, dict) and "perception" in recipe:
        from .goals import validate_perception
        return validate_perception(recipe)
    if isinstance(recipe, dict) and set(recipe) == {"route"}:
        route = recipe["route"]
        if not isinstance(route, list) or not 1 <= len(route) <= 32:
            raise ValueError("目标路径需要1～32个已观察步骤")
        for hop in route:
            if not isinstance(hop, dict) or set(hop) != {"action", "before", "after"}:
                raise ValueError("路径必须包含动作和前后页面证据")
            validate_recipe({"actions": [hop["action"]]})
            for guard in (hop["before"], hop["after"]):
                if (not isinstance(guard, dict) or set(guard) != {"activity", "anchors"}
                        or not isinstance(guard["activity"], str) or not guard["activity"]
                        or not isinstance(guard["anchors"], list) or len(guard["anchors"]) > 8):
                    raise ValueError("路径页面证据无效")
                for target in guard["anchors"]:
                    validate_recipe({"actions": [{"type": "tap", "target": target}]})
                    if target["kind"] != "node":
                        raise ValueError("路径结构证据必须为节点")
        return recipe
    if isinstance(recipe, dict) and set(recipe) == {"profile"}:
        from .profiles import validate_profile
        return {"profile": validate_profile(recipe["profile"])}
    if isinstance(recipe, dict) and set(recipe) == {"interrupt"}:
        interrupt = recipe["interrupt"]
        if not isinstance(interrupt, dict) or set(interrupt) != {"detect", "actions"}:
            raise ValueError("中断规则需要 detect 目标和 actions 动作")
        detect = interrupt["detect"]
        validate_recipe({"actions": [{"type": "tap", "target": detect}]})
        if detect.get("kind") not in {"node", "ocr"} or "offset" in detect:
            raise ValueError("中断检测只能依据节点或文字，不能用偏移或模板")
        validate_recipe({"actions": interrupt["actions"]})
        if len(interrupt["actions"]) > 3:
            raise ValueError("关闭中断最多三个动作")
        return recipe
    if isinstance(recipe, dict) and set(recipe) == {"layout"}:
        layout = recipe["layout"]
        if not isinstance(layout, dict):
            raise ValueError("布局修复必须为对象")
        role = layout.get("role")
        if role == "exclude_band":
            if set(layout) - {"role", "target", "edge", "margin_fraction"}:
                raise ValueError("exclude_band 只接受 role、target、edge 和 margin_fraction")
            if layout.get("edge") not in {"top", "bottom"}:
                raise ValueError("exclude_band 的 edge 必须为 top 或 bottom")
            target = layout.get("target", {})
            if not isinstance(target, dict) or target.get("kind") not in {"node", "ocr"} or "offset" in target:
                raise ValueError("exclude_band 必须使用真实节点或 OCR 锚点，不能用偏移或裸坐标")
            validate_recipe({"actions": [{"type": "tap", "target": target}]})
            margin = layout.get("margin_fraction")
            if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not np.isfinite(margin) or not .005 <= float(margin) <= .08:
                raise ValueError("exclude_band 的 margin_fraction 必须在 0.005～0.08 之间")
            return recipe
        if set(layout) - {"role", "target", "photo_region"}:
            raise ValueError("布局修复只接受 role、节点 target 和可选 photo_region")
        if role not in {"answer_container", "product_list", "product_images"}:
            raise ValueError("未知布局角色")
        target = layout.get("target", {})
        if target.get("kind") != "node" or "offset" in target:
            raise ValueError("布局必须使用真实层级节点，不能保存裸裁剪坐标")
        validate_recipe({"actions": [{"type": "tap", "target": target}]})
        region = layout.get("photo_region")
        if region is not None:
            if role != "product_images":
                raise ValueError("仅药品卡片允许相对图片区域")
            # Reuse the existing normalized-region validator.
            validate_recipe({"actions": [{"type": "tap", "target": {**target, "region": region}}]})
            if min(region[2] - region[0], region[3] - region[1]) < .15:
                raise ValueError("图片区域过小，不能用于判断整张照片已加载")
        return recipe
    if not isinstance(recipe, dict) or set(recipe) - {"actions", "explore", "transient"}:
        raise ValueError("修复只接受 actions，不接受代码或自定义成功判据。")
    actions = recipe.get("actions")
    if not isinstance(actions, list) or not 1 <= len(actions) <= 6:
        raise ValueError("每个修复需要 1～6 个动作。")
    if "explore" in recipe and (recipe["explore"] is not True or len(actions) != 1):
        raise ValueError("explore每次只执行一个观察过的动作")
    if "transient" in recipe and (recipe["transient"] is not True or len(actions) != 1):
        raise ValueError("transient每次只执行一个观察过的排障动作")
    for action in actions:
        if not isinstance(action, dict):
            raise ValueError("修复动作必须为对象。")
        kind = action.get("type")
        if kind not in {"tap", "back", "swipe"}:
            raise ValueError("修复动作只支持 tap/back/swipe；输入和发送由流程管理。")
        if kind == "tap" or (kind == "swipe" and "target" in action):
            target = action.get("target", {})
            if not isinstance(target, dict):
                raise ValueError("定位方案必须为对象。")
            if target.get("kind") not in {"node", "ocr", "template"}:
                raise ValueError("点击需要节点、文字锚点或图像模板定位，不能保存裸坐标。")
            if target["kind"] == "node" and target.get("attr") not in {"text", "description", "resource_id", "class_name"}:
                raise ValueError("未知节点属性。")
            if target["kind"] == "ocr" and (not isinstance(target.get("pattern"), str) or len(target["pattern"]) > 256):
                raise ValueError("OCR pattern 必须是最多 256 字符的正则表达式。")
            if target["kind"] == "ocr":
                if re.search(r"\([^)]*[+*][^)]*\)[+*]", target["pattern"]):
                    raise ValueError("OCR 正则表达式包含可能导致回溯卡死的嵌套量词")
                try:
                    re.compile(target["pattern"])
                except re.error as error:
                    raise ValueError(f"OCR 正则表达式无效：{error}") from error
            if target["kind"] == "node" and (not isinstance(target.get("value"), str) or not target["value"]):
                raise ValueError("节点属性值不能为空。")
            region = target.get("region", [0, 0, 1, 1])
            if (not isinstance(region, (list, tuple)) or len(region) != 4
                    or not all(isinstance(v, (float, int)) and np.isfinite(v) and 0 <= v <= 1 for v in region)
                    or region[0] >= region[2] or region[1] >= region[3]):
                raise ValueError("无效定位区域。")
            if target["kind"] == "template":
                if not isinstance(target.get("file"), str):
                    raise ValueError("模板文件无效。")
                for key in ("screen_size", "point"):
                    value = target.get(key)
                    if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(isinstance(n, (float, int)) and np.isfinite(n) and n >= 0 for n in value):
                        raise ValueError("模板坐标无效。")
                if min(target["screen_size"]) <= 0:
                    raise ValueError("模板尺寸无效。")
            offset = target.get("offset", [.5, .5])
            if len(offset) != 2 or not all(isinstance(n, (int, float)) and np.isfinite(n) and -2 <= n <= 3 for n in offset):
                raise ValueError("文字/控件锚点偏移不合法。")
        if kind == "swipe" and action.get("direction") not in {"up", "down"}:
            raise ValueError("滑动仅支持 up/down。")
        if kind == "swipe":
            distance = action.get("distance_fraction", .37)
            if not isinstance(distance, (int, float)) or not np.isfinite(distance) or not .05 <= distance <= .8:
                raise ValueError("滑动距离必须为屏幕高度的5%～80%。")
    return recipe


def apply_layout(recipe, observation):
    """Detection-only aliases; original XML, PNG and action selectors are retained."""
    from dataclasses import replace
    from .device import validate_geometry
    validate_recipe(recipe)
    validate_geometry(observation.logical_size, observation.physical_size)
    layout = recipe["layout"]
    target, role = layout["target"], layout["role"]
    w, h = observation.logical_size
    if role == "exclude_band":
        from .goals import role_matches
        matches = role_matches(target, observation, observation.nodes)
        if not matches:
            raise LocateError("排除条带锚点不存在")
        edge = layout["edge"]
        margin = h * float(layout["margin_fraction"])
        marker_role = "exclude_top" if edge == "top" else "exclude_bottom"
        nodes = [dict(node) for node in observation.nodes if node.get("collector_role") != marker_role]
        if edge == "top":
            anchor_bottom = max(item["bounds"][3] for item in matches)
            if anchor_bottom > h * .35:
                raise LocateError("顶部排除锚点不在屏幕上半区")
            band = [0, anchor_bottom, w, min(h * .40, anchor_bottom + margin)]
        else:
            anchor_top = min(item["bounds"][1] for item in matches)
            if anchor_top < h * .55:
                raise LocateError("底部排除锚点不在屏幕下半区")
            band = [0, max(h * .50, anchor_top - margin), w, anchor_top]
        if band[3] <= band[1]:
            raise LocateError("排除条带区域无效")
        nodes.append({
            "package": observation.package,
            "bounds": band,
            "class_name": "collector.ExcludeBand",
            "text": "",
            "collector_role": marker_role,
            "layout_hint": True,
            "exclude_margin": float(layout["margin_fraction"]),
        })
        return replace(observation, nodes=nodes)
    matches = {tuple(node["bounds"]): node for node in observation.nodes
               if node.get("package") == observation.package and node.get(target["attr"]) == target["value"]
               and in_region(node["bounds"], (w, h), target.get("region", [0, 0, 1, 1]))}
    if not matches or (role != "product_images" and len(matches) != 1):
        raise LocateError("布局目标不存在或容器不唯一")
    nodes = [dict(node) for node in observation.nodes]
    for box, node in matches.items():
        l, t, r, b = box
        if not 0 <= l < r <= w or not 0 <= t < b <= h:
            raise LocateError("布局节点越过有效窗口")
        if role != "product_images":
            if r - l < w * .65 or b - t < h * .35:
                raise LocateError("布局容器不足以覆盖正文或药品列表")
            for item in nodes:
                if tuple(item["bounds"]) == box:
                    item["scrollable"] = True
        else:
            region = layout.get("photo_region", [0, 0, 1, 1])
            photo = [l + (r-l) * region[0], t + (b-t) * region[1], l + (r-l) * region[2], t + (b-t) * region[3]]
            bw, bh = photo[2] - photo[0], photo[3] - photo[1]
            if not w * .075 <= bw <= w * .5 or not .6 <= bw / bh <= 1.7:
                raise LocateError("药品图片区域尺寸异常")
            nodes.append({"package": observation.package, "bounds": photo, "class_name": "android.widget.ImageView", "text": "", "layout_hint": True})
    return replace(observation, nodes=nodes)


def in_region(bounds, size, region):
    x, y = center(bounds)
    return region[0] <= x / size[0] <= region[2] and region[1] <= y / size[1] <= region[3]


def _match_template(template_image: Image.Image, target: dict, observation) -> tuple[float, float]:
    import cv2
    region = target.get("region", [0, 0, 1, 1])
    if len(region) != 4 or not all(0 <= float(v) <= 1 for v in region):
        raise LocateError("无效定位区域")
    physical = observation.physical_size
    logical = observation.logical_size
    scale = physical[0] / target["screen_size"][0]
    template = template_image.resize((max(2, round(template_image.width * scale)), max(2, round(template_image.height * scale))))
    gray = cv2.cvtColor(np.asarray(Image.open(io.BytesIO(observation.png)).convert("RGB")), cv2.COLOR_RGB2GRAY)
    patch = cv2.cvtColor(np.asarray(template), cv2.COLOR_RGB2GRAY)
    l, t, r, b = (round(v * physical[i % 2]) for i, v in enumerate(region))
    area = gray[t:b, l:r]
    if np.std(patch) < 10 or area.shape[0] < patch.shape[0] or area.shape[1] < patch.shape[1]:
        raise LocateError("模板无信息或尺寸不兼容")
    scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    masked = scores.copy()
    masked[max(0, y - patch.shape[0] // 2):y + patch.shape[0] // 2 + 1, max(0, x - patch.shape[1] // 2):x + patch.shape[1] // 2 + 1] = -1
    if score < .91 or (masked.size and float(masked.max()) >= score - .045):
        raise LocateError("模板未唯一匹配，需重新定位")
    px = l + x + target["point"][0] * scale
    py = t + y + target["point"][1] * scale
    return (px * logical[0] / physical[0], py * logical[1] / physical[1])


def _collapse_nested_boxes(boxes, size):
    """Collapse parent-child duplicate wrappers of one single button into its innermost box."""
    unique = list({tuple(b): b for b in boxes if len(b) == 4 and b[2] > b[0] and b[3] > b[1]}.values())
    if len(unique) <= 1 or len(size) != 2 or not all(size):
        return unique
    ordered = sorted(unique, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    inner, outer = ordered[0], ordered[-1]
    sw, sh = float(size[0]), float(size[1])
    ow, oh = outer[2] - outer[0], outer[3] - outer[1]
    iw, ih = inner[2] - inner[0], inner[3] - inner[1]
    if ow * oh > sw * sh * .15 or oh > sh * .25:
        return unique
    if iw < ow * .35 or ih < oh * .35:
        return unique
    icx, icy = center(inner)
    ocx, ocy = center(outer)
    if abs(icx - ocx) > ow * .25 or abs(icy - ocy) > oh * .25:
        return unique
    if all(outer[0] <= b[0] <= inner[0] and outer[1] <= b[1] <= inner[1]
           and inner[2] <= b[2] <= outer[2] and inner[3] <= b[3] <= outer[3] for b in ordered):
        return [inner]
    return unique


def locate(target, observation, assets: Path):
    kind = target["kind"]
    region = target.get("region", [0, 0, 1, 1])
    if len(region) != 4 or not all(0 <= float(v) <= 1 for v in region):
        raise LocateError("无效定位区域")
    physical = observation.physical_size
    logical = observation.logical_size
    boxes = []
    if kind == "node":
        boxes = [node["bounds"] for node in observation.nodes
                 if node.get(target["attr"]) == target.get("value")
                 and in_region(node["bounds"], logical, region)]
    elif kind == "ocr":
        for line in observation.texts:
            if line.get("confidence", 0) >= .75 and re.search(target["pattern"], line["text"]) and in_region(line["bounds"], physical, region):
                b = line["bounds"]
                boxes.append([b[0] * logical[0] / physical[0], b[1] * logical[1] / physical[1], b[2] * logical[0] / physical[0], b[3] * logical[1] / physical[1]])
    elif kind == "template":
        file = (assets / target.get("file", "")).resolve()
        if not file.is_relative_to(assets.resolve()) or file.suffix != ".png":
            raise LocateError("模板必须在本地规则目录内")
        return _match_template(Image.open(file).convert("RGB"), target, observation)
    if kind == "node":
        unique = _collapse_nested_boxes(boxes, logical)
    else:
        unique = list({tuple(b): b for b in boxes if b[2] > b[0] and b[3] > b[1]}.values())
    if len(unique) != 1:
        raise LocateError(f"定位要求唯一目标，实际匹配 {len(unique)} 个")
    box = unique[0]
    ox, oy = target.get("offset", [.5, .5])
    point = (box[0] + (box[2] - box[0]) * ox, box[1] + (box[3] - box[1]) * oy)
    if not (0 <= point[0] < logical[0] and 0 <= point[1] < logical[1]):
        raise LocateError("锚点偏移越过屏幕边界")
    return point


def generalize_region(target: dict, observation, original_bounds=None) -> dict:
    """Widen a synthesized ±0.005 region to the broadest resilient band that stays unique."""
    kind = target.get("kind")
    if kind not in {"node", "ocr"} or "region" not in target or observation is None:
        return target
    get = observation.get if isinstance(observation, dict) else lambda key, default=None: getattr(observation, key, default)
    size = get("logical_size", (0, 0)) if kind == "node" else get("physical_size", (0, 0))
    if len(size) != 2 or not all(size):
        return target
    nodes = get("nodes", ())
    texts = get("texts", ())
    pkg = get("package", "")
    expected = tuple(original_bounds) if original_bounds is not None else None

    def unique_in_band(band) -> bool:
        if kind == "node":
            raw = [n["bounds"] for n in nodes
                   if n.get(target["attr"]) == target.get("value")
                   and len(n.get("bounds", ())) == 4 and n["bounds"][2] > n["bounds"][0] and n["bounds"][3] > n["bounds"][1]
                   and in_region(n["bounds"], size, band)]
            raw_scoped = [n["bounds"] for n in nodes
                          if n.get(target["attr"]) == target.get("value") and n.get("package", "") in ("", None, pkg)
                          and len(n.get("bounds", ())) == 4 and n["bounds"][2] > n["bounds"][0] and n["bounds"][3] > n["bounds"][1]
                          and in_region(n["bounds"], size, band)]
            boxes = _collapse_nested_boxes(raw, size)
            scoped = _collapse_nested_boxes(raw_scoped, size)
            if len(boxes) != 1 or len(scoped) != 1 or tuple(boxes[0]) != tuple(scoped[0]):
                return False
            if expected is None:
                return True
            matched = tuple(boxes[0])
            return matched == expected or (expected[0] <= matched[0] and expected[1] <= matched[1]
                                           and matched[2] <= expected[2] and matched[3] <= expected[3])
        boxes75 = {tuple(l["bounds"]) for l in texts
                   if l.get("confidence", 0) >= .75 and re.search(target["pattern"], l.get("text", ""))
                   and len(l.get("bounds", ())) == 4 and l["bounds"][2] > l["bounds"][0] and l["bounds"][3] > l["bounds"][1]
                   and in_region(l["bounds"], size, band)}
        boxes78 = {tuple(l["bounds"]) for l in texts
                   if l.get("confidence", 0) >= .78 and re.search(target["pattern"], l.get("text", ""))
                   and len(l.get("bounds", ())) == 4 and l["bounds"][2] > l["bounds"][0] and l["bounds"][3] > l["bounds"][1]
                   and in_region(l["bounds"], size, band)}
        return len(boxes75) == 1 and boxes75 == boxes78 and (expected is None or boxes75 == {expected})

    if kind == "node" and target.get("attr") == "resource_id" and not is_obfuscated_id(target.get("value")):
        if unique_in_band([0, 0, 1, 1]):
            return {k: v for k, v in target.items() if k != "region"}

    if original_bounds is not None and len(original_bounds) == 4:
        nx = (original_bounds[0] + original_bounds[2]) / 2 / size[0]
        ny = (original_bounds[1] + original_bounds[3]) / 2 / size[1]
        padded = [round(max(0.0, original_bounds[0] / size[0] - .08), 3),
                  round(max(0.0, original_bounds[1] / size[1] - .10), 3),
                  round(min(1.0, original_bounds[2] / size[0] + .08), 3),
                  round(min(1.0, original_bounds[3] / size[1] + .10), 3)]
    else:
        reg = target["region"]
        nx, ny = (reg[0] + reg[2]) / 2, (reg[1] + reg[3]) / 2
        padded = [round(max(0.0, reg[0] - .08), 3), round(max(0.0, reg[1] - .10), 3),
                  round(min(1.0, reg[2] + .08), 3), round(min(1.0, reg[3] + .10), 3)]

    bands = []
    if ny <= .20:
        bands.extend([[0, 0, 1, .22], [0, 0, .48, .22], [.52, 0, 1, .22]])
    if ny >= .80:
        bands.extend([[0, .78, 1, 1], [0, .78, .48, 1], [.52, .78, 1, 1]])
    if .12 <= ny <= .82:
        bands.extend([[0, .12, 1, .85], [0, .12, .55, .85], [.45, .12, 1, .85]])
    if padded[0] < padded[2] and padded[1] < padded[3]:
        bands.append(padded)

    for band in bands:
        if band[0] <= nx <= band[2] and band[1] <= ny <= band[3] and unique_in_band(band):
            return {**target, "region": list(band)}
    return target


def present(target, observation):
    """Whether a node/OCR target is visible at all; uniqueness is not required."""
    region = target.get("region", [0, 0, 1, 1])
    if target["kind"] == "node":
        return any(node.get(target["attr"]) == target.get("value") and node.get("package") in (None, "", observation.package)
                   and in_region(node["bounds"], observation.logical_size, region) for node in observation.nodes)
    if target["kind"] == "ocr":
        return any(line.get("confidence", 0) >= .78 and re.search(target["pattern"], line["text"])
                   and in_region(line["bounds"], observation.physical_size, region) for line in observation.texts)
    return False


def infer_target(observation, physical_point, assets: Path | None, hints=(), *, save_assets=True):
    px, py = map(float, physical_point)
    pw, ph = observation.physical_size
    lw, lh = observation.logical_size
    if not (0 <= px < pw and 0 <= py < ph):
        raise ValueError("点击位置不在原始截图内")
    x, y = px * lw / pw, py * lh / ph
    nodes = sorted((n for n in observation.nodes if n["bounds"][0] <= x <= n["bounds"][2] and n["bounds"][1] <= y <= n["bounds"][3]), key=lambda n: (n["bounds"][2] - n["bounds"][0]) * (n["bounds"][3] - n["bounds"][1]))
    for node in nodes:
        for attr in ["resource_id", "description"]:
            value = node.get(attr)
            if attr == "resource_id" and is_obfuscated_id(value):
                continue
            if attr == "description" and (value not in UI_LABELS or any(re.search(hint, value or "") for hint in hints)):
                continue
            if value and len(value) < 100 and len(_collapse_nested_boxes([n["bounds"] for n in observation.nodes if n.get(attr) == value], (lw, lh))) == 1:
                b = node["bounds"]
                if (b[2] - b[0]) <= lw * .65 and (b[3] - b[1]) <= lh * .15 and (b[2] - b[0]) * (b[3] - b[1]) < lw * lh * .08:
                    return {"kind": "node", "attr": attr, "value": value, "offset": [(x - b[0]) / max(1, b[2] - b[0]), (y - b[1]) / max(1, b[3] - b[1])]}
    for hint in hints:
        matching = [line for line in observation.texts if re.search(hint, line["text"]) and line.get("confidence", 0) >= .75]
        if len(matching) == 1:
            b = matching[0]["bounds"]
            ox, oy = (px - b[0]) / max(1, b[2] - b[0]), (py - b[1]) / max(1, b[3] - b[1])
            if -1 <= ox <= 2 and -1 <= oy <= 2:
                return {"kind": "ocr", "pattern": hint, "offset": [ox, oy]}
    for node in nodes:
        value = node.get("text", "")
        # Only known UI controls are stable labels; questions and counts are data.
        if value in UI_LABELS:
            if len(_collapse_nested_boxes([n["bounds"] for n in observation.nodes if n.get("text") == value], (lw, lh))) == 1:
                b = node["bounds"]
                if (b[2] - b[0]) * (b[3] - b[1]) < lw * lh * .15:
                    return {"kind": "node", "attr": "text", "value": value, "offset": [(x-b[0])/max(1, b[2]-b[0]), (y-b[1])/max(1, b[3]-b[1])]}
    image = Image.open(io.BytesIO(observation.png)).convert("RGB")
    half_w, half_h = pw * .04, ph * .022
    box = [max(0, int(px - half_w)), max(0, int(py - half_h)), min(pw, int(px + half_w)), min(ph, int(py + half_h))]
    patch = image.crop(box)
    if np.asarray(patch).std() < 12:
        raise ValueError("该位置没有可复用视觉特征，请提供文字或控件定位方案")
    encoded = io.BytesIO(); patch.save(encoded, format="PNG")
    name = hashlib.sha256(encoded.getvalue()).hexdigest() + ".png"
    target = {"kind": "template", "file": name, "screen_size": [pw, ph], "point": [px - box[0], py - box[1]],
              "region": [max(0, px / pw - .3), max(0, py / ph - .18), min(1, px / pw + .3), min(1, py / ph + .18)]}
    try:
        _match_template(patch, target, observation)
    except LocateError as error:
        raise ValueError(f"该位置的视觉特征在当前屏幕不唯一或不可靠：{error}") from error
    if save_assets:
        if assets is None:
            raise ValueError("保存视觉模板需要规则资源目录")
        assets.mkdir(parents=True, exist_ok=True)
        (assets / name).write_bytes(encoded.getvalue())
    return target


FAILURE_LIMIT = 3
VERSION_HISTORY = 8
RULE_BUNDLE_FORMAT = "geo-collector-rule-bundle"
RULE_BUNDLE_VERSION = 1


def _recipe_template_files(obj) -> set[str]:
    """Collect template filenames referenced anywhere inside a validated recipe."""
    found: set[str] = set()
    if isinstance(obj, dict):
        if obj.get("kind") == "template" and isinstance(obj.get("file"), str):
            found.add(obj["file"])
        for val in obj.values():
            found.update(_recipe_template_files(val))
    elif isinstance(obj, list):
        for item in obj:
            found.update(_recipe_template_files(item))
    return found


def _recipe_uses_template(recipe) -> bool:
    return bool(_recipe_template_files(recipe))


def rule_eligible(rule, version=None):
    """Active rules, plus rules that were only disabled on a different app version."""
    if version and (version == rule.get("invalidated_version") or version in rule.get("blocked_versions", [])):
        return False
    if rule.get("active"):
        return True
    invalidated = rule.get("invalidated_version")
    return bool(invalidated and version and invalidated != version)


class RuleStore:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.file = self.root / "rules.json"
        self.assets = self.root / "templates"
        self._cache_stat: tuple[int, int] | None = None
        self._cache_data: dict | None = None

    def _write_data(self, value: dict) -> None:
        write_json(self.file, value)
        self._cache_stat = None
        self._cache_data = None

    def all(self):
        if not self.file.exists():
            self._cache_stat = None
            self._cache_data = None
            return {"version": 1, "rules": {}}
        try:
            st = self.file.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
        if sig is not None and sig == self._cache_stat and self._cache_data is not None:
            return deepcopy(self._cache_data)
        data = read_json(self.file)
        self._cache_stat = sig
        self._cache_data = deepcopy(data)
        return data

    def candidates(self, package, step, observation=None, *, entry=None, catalog=None):
        """Same activity is required; semantic rules generalize across portrait aspect ratios.

        A rule verified on another version is still tried, so an app update does
        not discard every learned locator at once. Pure semantic (node/OCR) rules
        tolerate up to 15% aspect-ratio variation across portrait phones, while
        pixel template rules stay within 2%. Exact version and ratio rank first.
        """
        latest = (catalog if catalog is not None else self.all())["rules"].get(f"{package}:{step}")
        if not latest:
            return []
        candidates = [latest, *reversed(latest.get("variants", []))]
        version = observation.version if observation else None

        def _ratio_diff(rule):
            if not observation:
                return 0.0
            size = rule.get("screen_size") or observation.logical_size
            return abs((size[0] / size[1]) / (observation.logical_size[0] / observation.logical_size[1]) - 1)

        def compatible(rule):
            if not rule_eligible(rule, version):
                return False
            if entry and rule.get("entry") and entry != rule["entry"]:
                return False
            if entry and not rule.get("entry"):
                from .platforms import PACKAGES
                siblings = [name for name, pkg in PACKAGES.items() if pkg == package]
                # Old generic selectors have no verifiable owner in a shared APK.
                if len(siblings) > 1 and not (
                    step.startswith(entry + ".") or step in ("profile.default", "profile." + entry)
                    or (entry == "douyin-direct" and step in {"perception.session_welcome", "perception.session_divider"})
                ):
                    return False
            if not observation:
                return True
            if "profile" in rule.get("recipe", {}):
                return True
            if rule.get("activity") and rule.get("activity") != observation.activity:
                return False
            tol = .02 if _recipe_uses_template(rule.get("recipe", {})) else .15
            return _ratio_diff(rule) <= tol

        def rank(rule):
            known = version is not None and (rule.get("app_version") == version or version in rule.get("verified_versions", []))
            if "profile" in rule.get("recipe", {}):
                # A reuse receipt can be committed after its replacement. Profiles
                # are declarative updates, so receipt time and screen ratio must
                # not undo a newer verified revision.
                applicable = not version or known or rule.get("app_version") == "profile-override"
                return (0 if applicable else 1, 0, rule.get("failures", 0), -rule["revision"])
            exact_ratio = _ratio_diff(rule) <= .02
            return (0 if known else 1, 0 if exact_ratio else 1, rule.get("failures", 0), -(rule.get("last_success_at") or rule.get("verified_at") or 0))

        return sorted([rule for rule in candidates if compatible(rule)], key=rank)

    def get(self, package, step, observation=None, *, entry=None):
        return next(iter(self.candidates(package, step, observation, entry=entry)), None)

    def interrupts(self, package, observation=None, *, entry=None):
        """Learned dialogs/overlays for one app, each as (step, rule)."""
        prefix = f"{package}:interrupt."
        found = []
        catalog = self.all()
        for key in catalog["rules"]:
            if key.startswith(prefix):
                step = key[len(package) + 1:]
                rule = next(iter(self.candidates(package, step, observation, entry=entry, catalog=catalog)), None)
                if rule and "interrupt" in rule.get("recipe", {}):
                    found.append((step, rule))
        return found

    def promote(self, package, step, recipe, observation, source, *, adoption_id=None, entry=None):
        validated = validate_recipe(recipe)
        with file_lock(self.root / ".rules.lock"):
            value = self.all()
            key = f"{package}:{step}"
            previous = value["rules"].get(key)
            if adoption_id and any(r.get("adoption_id") == adoption_id for r in self._rules(value, package, step)):
                return
            revision = max((r["revision"] for r in self._rules(value, package, step)), default=0) + 1
            if previous:
                write_json(self.root / "history" / f"{hashlib.sha256(key.encode()).hexdigest()[:16]}-{previous['revision']}.json", previous)
            variants = [*previous.get("variants", []), {k: v for k, v in previous.items() if k != "variants"}] if previous else []
            value["rules"][key] = {"revision": revision, "active": True, "recipe": validated, "source": source,
                                    **({"adoption_id": adoption_id} if adoption_id else {}),
                                    **({"entry": entry} if entry else {}),
                                    "verified_at": time.time(), "app_version": observation.version, "activity": observation.activity,
                                    "screen_size": list(observation.logical_size), "verified_versions": [observation.version],
                                    "successes": 0, "failures": 0, "variants": variants}
            self._write_data(value)

    def _rules(self, value, package, step, revision=None):
        entry = value["rules"].get(f"{package}:{step}")
        if not entry:
            return []
        return [rule for rule in [entry, *entry.get("variants", [])] if revision is None or rule["revision"] == revision]

    def record_success(self, package, step, revision, observation, *, adoption_id=None):
        with file_lock(self.root / ".rules.lock"):
            value = self.all()
            changed = False
            for rule in self._rules(value, package, step, revision):
                if not rule_eligible(rule, observation.version):
                    continue
                if adoption_id:
                    receipts = rule.setdefault("success_receipts", [])
                    if adoption_id in receipts:
                        continue
                    receipts.append(adoption_id)
                versions = [v for v in rule.get("verified_versions", [rule.get("app_version")]) if v and v != observation.version]
                rule.get("version_failures", {}).pop(observation.version, None)
                if previous := rule.pop("invalidated_version", None):
                    rule["blocked_versions"] = sorted({previous, *rule.get("blocked_versions", [])})
                rule.update(active=True, failures=0, successes=rule.get("successes", 0) + 1, last_success_at=time.time(),
                            verified_versions=[*versions[-(VERSION_HISTORY - 1):], observation.version])
                changed = True
            if changed:
                self._write_data(value)

    def invalidate(self, package, step, reason, revision=None, version=None, *, immediate=False):
        """Count a failure; disable the rule after FAILURE_LIMIT in a row or when immediate."""
        with file_lock(self.root / ".rules.lock"):
            value = self.all()
            rules = self._rules(value, package, step, revision)
            for rule in rules:
                failures = rule.get("failures", 0) + 1
                if version:
                    counts = rule.setdefault("version_failures", {})
                    failures = counts[version] = counts.get(version, 0) + 1
                rule.update(failures=failures, last_failure_at=time.time(), last_error=reason)
                if immediate or failures >= FAILURE_LIMIT:
                    rule.update(active=False, invalidated_at=time.time(), reason=reason)
                    if version:
                        previous = rule.get("invalidated_version")
                        rule["blocked_versions"] = sorted({version, *rule.get("blocked_versions", [])}
                                                          | ({previous} if previous else set()))
                        rule["invalidated_version"] = version
                    else:
                        rule.pop("invalidated_version", None)
            if rules:
                self._write_data(value)

    def health(self):
        """Per-rule status for `geo-collect rules`; recipes are omitted."""
        report = []
        for key, entry in self.all()["rules"].items():
            for rule in [entry, *entry.get("variants", [])]:
                report.append({"step": key, "revision": rule.get("revision"), "active": bool(rule.get("active")),
                               **({"entry": rule["entry"]} if rule.get("entry") else {}),
                               **({"blocked_versions": list(rule["blocked_versions"])} if rule.get("blocked_versions") else {}),
                               "source": rule.get("source"), "kind": next(iter(rule.get("recipe", {})), None),
                               "app_version": rule.get("app_version"), "verified_versions": rule.get("verified_versions", [rule.get("app_version")]),
                               "activity": rule.get("activity"), "successes": rule.get("successes", 0), "failures": rule.get("failures", 0),
                               "last_error": rule.get("last_error") or rule.get("reason"),
                               "invalidated_version": rule.get("invalidated_version")})
        return report

    def set_profile(self, entry: str, profile: dict, *, app_version: str = "profile-override") -> dict:
        from types import SimpleNamespace
        from .platforms import PACKAGES
        from .profiles import validate_profile
        if entry not in PACKAGES:
            raise ValueError(f"未知平台入口：{entry}")
        package = PACKAGES[entry]
        cleaned = validate_profile({**profile, "entry": entry})
        step = f"profile.{entry}"
        obs_stub = SimpleNamespace(version=app_version, activity="", logical_size=[1080, 2400])
        self.promote(package, step, {"profile": cleaned}, obs_stub, "profile")
        return {"entry": entry, "package": package, "step": step, "profile": cleaned}

    def get_profile(self, entry: str, observation=None) -> dict:
        from .platforms import PACKAGES
        from .profiles import merge_profiles
        if entry not in PACKAGES:
            raise ValueError(f"未知平台入口：{entry}")
        package = PACKAGES[entry]
        default_rule = self.get(package, "profile.default", observation, entry=entry)
        entry_rule = self.get(package, f"profile.{entry}", observation, entry=entry)
        p_def = (default_rule or {}).get("recipe", {}).get("profile")
        p_ent = (entry_rule or {}).get("recipe", {}).get("profile")
        return merge_profiles(p_def, p_ent)

    def export_bundle(self, destination: Path, *, include_lessons: bool = True, packages: set[str] | None = None) -> dict:
        """Export active, validated rules, referenced templates, and optional active lessons to a portable ZIP."""
        destination = Path(destination).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.root / ".rules.lock"):
            raw = self.all()
            exported_rules: dict[str, dict] = {}
            template_bytes: dict[str, bytes] = {}
            template_hashes: dict[str, str] = {}
            pkg_set: set[str] = set()
            for key, top in raw.get("rules", {}).items():
                pkg = key.split(":", 1)[0]
                if packages and pkg not in packages:
                    continue
                portable = []
                for entry in [top, *reversed(top.get("variants", []))]:
                    if not entry.get("active"):
                        continue
                    recipe = entry.get("recipe")
                    try:
                        validate_recipe(recipe)
                    except ValueError:
                        continue
                    needed = _recipe_template_files(recipe)
                    missing_asset = False
                    staged: dict[str, bytes] = {}
                    for fname in needed:
                        if Path(fname).name != fname:
                            missing_asset = True
                            break
                        asset_path = (self.assets / fname).resolve()
                        if not asset_path.is_relative_to(self.assets) or not asset_path.is_file():
                            missing_asset = True
                            break
                        staged[fname] = asset_path.read_bytes()
                    if missing_asset:
                        continue
                    for fname, data in staged.items():
                        template_bytes[fname] = data
                        template_hashes[fname] = hashlib.sha256(data).hexdigest()
                    versions = [v for v in entry.get("verified_versions", [entry.get("app_version")]) if v]
                    portable.append({
                        **({"entry": entry["entry"]} if entry.get("entry") else {}),
                        "blocked_versions": list(entry.get("blocked_versions", [])),
                        "recipe": recipe,
                        "source": entry.get("source", "agent"),
                        "app_version": entry.get("app_version"),
                        "verified_versions": versions[-VERSION_HISTORY:],
                        "activity": entry.get("activity"),
                        "screen_size": list(entry.get("screen_size") or []),
                    })
                if portable:
                    exported_rules[key] = {**portable[0], "variants": list(reversed(portable[1:]))}
                    pkg_set.add(pkg)
            exported_lessons = []
            if include_lessons:
                from .lessons import LessonStore
                lstore = LessonStore(self.root)
                for item in lstore.list(include_inactive=False):
                    if packages and item.get("package") and item["package"] not in packages:
                        continue
                    exported_lessons.append({
                        "entry": item.get("entry", ""),
                        "package": item.get("package", ""),
                        "step": item.get("step", ""),
                        "activity": item.get("activity", ""),
                        "match_texts": list(item.get("match_texts") or []),
                        "strategy": item.get("strategy", "note"),
                        "role": item.get("role"),
                        "note": item.get("note", ""),
                        "source": item.get("source", "agent"),
                    })
            from .playbook import PlaybookStore
            pb_store = PlaybookStore(self.root)
            exported_playbooks, pb_templates = pb_store.export_entries(packages=packages)
            exported_media_masks = pb_store.export_media_masks(packages=packages)
            for fname, data in pb_templates.items():
                template_bytes[fname] = data
                template_hashes[fname] = hashlib.sha256(data).hexdigest()
            for item in (*exported_playbooks, *exported_media_masks):
                if item.get("package"):
                    pkg_set.add(item["package"])
            manifest = {
                "format": RULE_BUNDLE_FORMAT,
                "version": RULE_BUNDLE_VERSION,
                "exported_at": time.time(),
                "rule_count": len(exported_rules),
                "playbook_count": len(exported_playbooks),
                "media_mask_count": len(exported_media_masks),
                "template_count": len(template_bytes),
                "lesson_count": len(exported_lessons),
                "packages": sorted(pkg_set),
                "template_hashes": template_hashes,
            }
            with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
                archive.writestr("rules.json", json.dumps({"version": 1, "rules": exported_rules}, ensure_ascii=False, indent=2))
                if exported_playbooks or exported_media_masks:
                    archive.writestr(
                        "playbooks.json",
                        json.dumps(
                            {"version": 1, "playbooks": exported_playbooks, "media_masks": exported_media_masks},
                            ensure_ascii=False,
                            indent=2,
                        ),
                    )
                if include_lessons:
                    archive.writestr("lessons.json", json.dumps({"version": 1, "lessons": exported_lessons}, ensure_ascii=False, indent=2))
                for fname, data in sorted(template_bytes.items()):
                    archive.writestr(f"templates/{fname}", data)
        return {
            "bundle": str(destination),
            "exported_rules": len(exported_rules),
            "exported_playbooks": len(exported_playbooks),
            "exported_media_masks": len(exported_media_masks),
            "exported_templates": len(template_bytes),
            "exported_lessons": len(exported_lessons),
            "packages": sorted(pkg_set),
        }

    def import_bundle(self, source: Path, *, include_lessons: bool = True, replace: bool = False) -> dict:
        """Validate and merge a portable rule bundle into this RuleStore safely."""
        source = Path(source).resolve()
        if not source.is_file():
            raise ValueError(f"规则包文件不存在：{source}")
        with zipfile.ZipFile(source, "r") as archive:
            for member in archive.namelist():
                if member.startswith("/") or ".." in Path(member).parts:
                    raise ValueError(f"规则包包含非法路径：{member}")
            try:
                manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
                payload = json.loads(archive.read("rules.json").decode("utf-8"))
            except (KeyError, ValueError, UnicodeDecodeError) as exc:
                raise ValueError("规则包缺少有效的 manifest.json 或 rules.json") from exc
            if manifest.get("format") != RULE_BUNDLE_FORMAT or manifest.get("version") != RULE_BUNDLE_VERSION:
                raise ValueError("不支持的规则包格式或版本")
            incoming_rules = payload.get("rules")
            if not isinstance(incoming_rules, dict):
                raise ValueError("规则包 rules 字段无效")
            expected_hashes = manifest.get("template_hashes") or {}
            if not isinstance(expected_hashes, dict):
                raise ValueError("规则包 template_hashes 无效")
            validated_templates: dict[str, bytes] = {}
            for fname, digest in expected_hashes.items():
                if Path(fname).name != fname:
                    raise ValueError(f"非法模板文件名：{fname}")
                try:
                    data = archive.read(f"templates/{fname}")
                except KeyError as exc:
                    raise ValueError(f"规则包缺少模板文件：{fname}") from exc
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"模板文件校验失败：{fname}")
                validated_templates[fname] = data
            from .platforms import PACKAGES
            validated_rules = []
            for key, top in incoming_rules.items():
                if ":" not in key or not isinstance(top, dict) or not isinstance(top.get("variants", []), list):
                    raise ValueError(f"无效规则条目：{key}")
                pkg = key.split(":", 1)[0]
                for ordinal, item in enumerate([top, *top.get("variants", [])]):
                    if not isinstance(item, dict) or ordinal and "variants" in item:
                        raise ValueError(f"无效规则变体：{key}")
                    owner = item.get("entry")
                    if owner is not None and (not isinstance(owner, str) or PACKAGES.get(owner) != pkg):
                        raise ValueError(f"入口与应用不匹配：{key}")
                    for field in ("verified_versions", "blocked_versions"):
                        values = item.get(field, [])
                        if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
                            raise ValueError(f"规则版本字段无效：{key}")
                    size = item.get("screen_size", [])
                    if size and (not isinstance(size, list) or len(size) != 2
                                 or not all(type(n) is int and n > 0 for n in size)):
                        raise ValueError(f"规则屏幕尺寸无效：{key}")
                    recipe = validate_recipe(item.get("recipe"))
                    for fname in _recipe_template_files(recipe):
                        if fname not in validated_templates:
                            raise ValueError(f"规则 {key} 引用的模板未在规则包中校验：{fname}")
                    validated_rules.append((key, {**item, "recipe": recipe}, ordinal == 0))
            incoming_lessons = []
            if include_lessons and "lessons.json" in archive.namelist():
                try:
                    lpayload = json.loads(archive.read("lessons.json").decode("utf-8"))
                    if isinstance(lpayload.get("lessons"), list):
                        incoming_lessons = lpayload["lessons"]
                except (ValueError, UnicodeDecodeError) as exc:
                    raise ValueError("规则包 lessons.json 无效") from exc
            incoming_playbooks = []
            incoming_media_masks = []
            if "playbooks.json" in archive.namelist():
                from .playbook import playbook_template_files, validate_media_mask_entry, validate_playbook_entry
                try:
                    ppayload = json.loads(archive.read("playbooks.json").decode("utf-8"))
                    if not isinstance(ppayload.get("playbooks", []), list):
                        raise ValueError("playbooks 字段无效")
                    for item in ppayload.get("playbooks", []):
                        validated_pb = validate_playbook_entry(item)
                        for fname in playbook_template_files(validated_pb):
                            if fname not in validated_templates:
                                raise ValueError(f"Playbook 引用的模板未在规则包中校验：{fname}")
                        incoming_playbooks.append(validated_pb)
                    raw_masks = ppayload.get("media_masks", [])
                    if not isinstance(raw_masks, list):
                        raise ValueError("media_masks 字段无效")
                    for mitem in raw_masks:
                        incoming_media_masks.append(validate_media_mask_entry(mitem))
                except (ValueError, UnicodeDecodeError) as exc:
                    raise ValueError(f"规则包 playbooks.json 无效：{exc}") from exc

        added = merged = variants_added = replaced = templates_copied = 0
        with file_lock(self.root / ".rules.lock"):
            if validated_templates:
                self.assets.mkdir(parents=True, exist_ok=True)
                for fname, data in validated_templates.items():
                    target_path = (self.assets / fname).resolve()
                    if not target_path.is_relative_to(self.assets):
                        raise ValueError(f"非法模板路径：{fname}")
                    if not target_path.exists() or target_path.read_bytes() != data:
                        target_path.write_bytes(data)
                        templates_copied += 1
            value = self.all()
            now = time.time()
            for key, item, is_top in validated_rules:
                versions = [v for v in (item.get("verified_versions") or [item.get("app_version")]) if v]
                fresh_rule = {
                    **({"entry": item["entry"]} if item.get("entry") else {}),
                    "blocked_versions": list(item.get("blocked_versions", [])),
                    "revision": 1,
                    "active": True,
                    "recipe": item["recipe"],
                    "source": item.get("source", "bundle"),
                    "verified_at": now,
                    "app_version": item.get("app_version"),
                    "activity": item.get("activity"),
                    "screen_size": list(item.get("screen_size") or []),
                    "verified_versions": versions[-VERSION_HISTORY:],
                    "successes": 0,
                    "failures": 0,
                }
                existing = value["rules"].get(key)
                if not existing:
                    value["rules"][key] = {**fresh_rule, "variants": []}
                    added += 1
                    continue
                variants = existing.setdefault("variants", [])
                rows = [existing, *variants]
                match = next((v for v in rows if v.get("recipe") == fresh_rule["recipe"]
                              and v.get("entry") == fresh_rule.get("entry")
                              and v.get("activity") == fresh_rule["activity"]
                              and (not _recipe_uses_template(fresh_rule["recipe"])
                                   or v.get("screen_size") == fresh_rule["screen_size"])), None)
                if match:
                    combined = list(dict.fromkeys([*match.get("verified_versions", []), *versions]))
                    match["verified_versions"] = combined[-VERSION_HISTORY:]
                    match["blocked_versions"] = sorted(set(match.get("blocked_versions", []))
                                                       | set(fresh_rule["blocked_versions"]))
                    if match is existing or not (replace and is_top):
                        merged += 1
                        continue
                fresh_rule["revision"] = max(int(row.get("revision", 0)) for row in rows) + 1
                if replace and is_top:
                    history = f"{hashlib.sha256(key.encode()).hexdigest()[:16]}-{existing.get('revision', 0)}.json"
                    write_json(self.root / "history" / history, existing)
                    # Move an existing variant with its counters and version bans intact.
                    prior = [v for v in variants if v is not match]
                    prior.append({k: v for k, v in existing.items() if k != "variants"})
                    value["rules"][key] = {**(match or fresh_rule), "variants": prior}
                    replaced += 1
                else:
                    variants.append(fresh_rule)
                    variants_added += 1
            self._write_data(value)

        pb_stats = {"playbooks_added": 0, "playbooks_merged": 0, "playbooks_replaced": 0}
        mask_stats = {"media_masks_added": 0, "media_masks_merged": 0, "media_masks_replaced": 0}
        if incoming_playbooks or incoming_media_masks:
            from .playbook import PlaybookStore
            pb_store = PlaybookStore(self.root)
            if incoming_playbooks:
                pb_stats = pb_store.merge_entries(incoming_playbooks, replace=replace)
            if incoming_media_masks:
                mask_stats = pb_store.merge_media_masks(incoming_media_masks, replace=replace)
        lessons_imported = 0
        if include_lessons and incoming_lessons:
            from .lessons import LessonStore
            lstore = LessonStore(self.root)
            for spec in incoming_lessons:
                if isinstance(spec, dict) and spec.get("note"):
                    lstore.add(spec)
                    lessons_imported += 1
        return {
            "bundle": str(source),
            "added": added,
            "merged": merged,
            "variants_added": variants_added,
            "replaced": replaced,
            **pb_stats,
            **mask_stats,
            "templates_copied": templates_copied,
            "lessons_imported": lessons_imported,
        }

    def sync_from(self, source: Path, *, include_lessons: bool = True, replace: bool = False, packages: set[str] | None = None) -> dict:
        """One-command team sync from either a portable ZIP bundle or another shared rule directory."""
        import tempfile
        source = Path(source).resolve()
        if source.is_file():
            return {"direction": "from_bundle", **self.import_bundle(source, include_lessons=include_lessons, replace=replace)}
        if not source.is_dir():
            raise ValueError(f"同步源路径不存在：{source}")
        if source == self.root:
            raise ValueError("同步源与当前规则目录相同")
        peer = RuleStore(source)
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "sync.zip"
            peer.export_bundle(bundle, include_lessons=include_lessons, packages=packages)
            result = self.import_bundle(bundle, include_lessons=include_lessons, replace=replace)
        return {"direction": "from_dir", "source_dir": str(source), **{k: v for k, v in result.items() if k != "bundle"}}

    def sync_to(self, destination: Path, *, include_lessons: bool = True, replace: bool = False, packages: set[str] | None = None) -> dict:
        """One-command team push to either a portable ZIP bundle or a shared rule directory."""
        import tempfile
        destination = Path(destination).resolve()
        if destination.suffix.lower() == ".zip":
            return {"direction": "to_bundle", **self.export_bundle(destination, include_lessons=include_lessons, packages=packages)}
        if destination == self.root:
            raise ValueError("同步目标与当前规则目录相同")
        destination.mkdir(parents=True, exist_ok=True)
        peer = RuleStore(destination)
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "sync.zip"
            self.export_bundle(bundle, include_lessons=include_lessons, packages=packages)
            result = peer.import_bundle(bundle, include_lessons=include_lessons, replace=replace)
        return {"direction": "to_dir", "target_dir": str(destination), **{k: v for k, v in result.items() if k != "bundle"}}
