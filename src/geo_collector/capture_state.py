"""Stateless capture scene detectors, viewport resolvers, and platform hook dispatch."""
from __future__ import annotations

from collections import OrderedDict
from difflib import SequenceMatcher
from functools import lru_cache
import hashlib
import logging
import re
import unicodedata
import xml.etree.ElementTree as ET

import numpy as np
from PIL import ImageStat

from .carousels import product_carousels
from .device import map_bounds, validate_geometry
from .goals import role_labels, role_nodes
from .images import CaptureError, _image, _match_overlap_images, crop_image, stable
from .rules import normalized


NUMBER = r"[0-9零〇一二三四五六七八九十百两]+"
ITEM = NUMBER + r"(?:篇|份|条|部|本|项)(?:药品说明书?|说明书|医学文献|临床文献|文献|医学资料|临床指南|指南|专家共识)"
TITLE = r"^参考" + ITEM + r"(?:(?:以及|和|及|与|、|\+|&)" + ITEM + r")*$"
TITLE_HINT = r"^参考[0-9零〇一二三四五六七八九十百两]+(?:篇|份|条|部|本|项).*(?:文献|资料|指南|共识|说明书?|说明)[\s\^∧︿⌃˄∨⌄vVへ~～]*$"
_UNKNOWN_CITATION_HEADER = re.compile(
    r"^(?:参考|根据)(?:了|以上|以下|权威|相关|共)?"
    + NUMBER
    + r"(?:篇|份|条|部|本|项|个)[^，。；：！？]*(?:文献|资料|指南|共识|说明)"
)
SOURCE = re.compile(r"^(?:药监局|医学文献|药品说明书?|临床指南|指南|专家共识|期刊)$")
NON_MONOGRAPH_HEADER_ITEM = re.compile(
    r"(" + NUMBER + r")(?:篇|份|条|部|本|项)(?!药品说明书?|说明书)(?:医学文献|临床文献|文献|医学资料|临床指南|指南|专家共识)"
)
NUMBERED_CITATION_ROW = re.compile(r"^\s*(\d{1,2})\s*[.、．]\s*(.+)$")
_BARE_CITATION_NUM_ROW = re.compile(r"^\s*(\d{1,2})\s*[.、．]\s*$")
MONOGRAPH_ROW_PATTERN = re.compile(
    r"(?:_|__|\s)?药品说明(?:书)?(?:\s*药监局)?(?:\s*[.…>›»]*)$"
    r"|(?:_|__)药品说[.…]+$"
    r"|(?:_|__)说明书(?:\s*药监局)?(?:\s*[.…>›»]*)$"
    r"|药监局(?:\s*[.…>›»]*)$"
)
MONOGRAPH_TAG_PATTERN = re.compile(r"^(?:药监局|药品说明书?)(?:\s*[.…>›»]*)$")
CITATION_DETAIL_LOADING = re.compile(r"加载中|正在加载")
CITATION_DETAIL_ERROR = re.compile(r"加载失败|网络异常|网络错误|重新加载|页面无法访问|内容加载失败")
CITATION_DETAIL_CUES = re.compile(r"医学文献|临床文献|临床指南|专家共识|医学资料|发布期刊|发布时间|内容摘要|查看资料原文|文献详情|期刊|摘要|上传")
PRODUCT_TITLE = r"^(?:参考|推荐)药品(?:\s*[（(]?[0-9]+(?:种|个|款)[)）]?)?$"
DRAWER_TITLE = r"^(?:参考|推荐|全部)药品(?:\s*[（(]?[0-9]+(?:种|个|款)[)）]?)?$"
PRODUCT_ENTRY = r"^(?:查看(?:全部|所有)(?:参考|推荐)?药品|全部药品|更多药品)\s*(?:[>›〉》»→⟩]\s*)?$"
GUIDE_HINT = r"^在这里查看[「『“\"]?历史对话[」』”\"]?$"
SESSION_DIVIDER_PATTERN = re.compile(r"^已开始新(?:会话|对话)(?:[,，]下拉查看历史消息)?$")
_MINIAPP_SHORTCUT_CONTROL_RE = re.compile(r"报告解读|立即下载|打开APP|[\+＋]?看病报销|拍报告|拍患处|拍药盒|拍药品|就医", re.I)
_BASE_COMPOSER_PLACEHOLDERS = ("输入问题", "输入消息", "发送消息", "发消息", "按住说话")


def is_session_divider_label(text: str) -> bool:
    """True for Douyin Xiaohe mini-app new-session dividers (e.g. 已开始新会话 / 已开始新对话，下拉查看历史消息)."""
    return bool(SESSION_DIVIDER_PATTERN.fullmatch(_exact_question(text)))


def _platform_for(package: str, observation=None):
    from .platforms import platform_for_observation, platform_for_package
    if observation is not None:
        return platform_for_observation(observation)
    return platform_for_package(package)


def _platform_hook(platform, name: str):
    from .platforms import platform_hook
    return platform_hook(platform, name)


def _default_question_bubble_mask(r, g, b):
    return (
        (r <= 100) & (g >= 150) & (g <= 240) & (b >= 85) & (b <= 235)
        & (g - r >= 70) & (b - r >= 45) & (np.abs(g - b) <= 105)
    )


def _bubble_mask_for(package: str, r, g, b, observation=None):
    platform = _platform_for(package, observation)
    if observation is None:
        pkg_mask_fn = _platform_hook(platform, "package_question_bubble_mask")
        if pkg_mask_fn is not None:
            return pkg_mask_fn(r, g, b)
    mask_fn = _platform_hook(platform, "question_bubble_mask")
    base_mask = mask_fn(r, g, b) if mask_fn is not None else _default_question_bubble_mask(r, g, b)
    if observation is not None:
        from .profiles import profile_bubble_mask
        extra = profile_bubble_mask(observation, r, g, b)
        if extra is not None:
            return base_mask | extra
    return base_mask


def guide_visible(observation):
    platform = _platform_for(observation.package, observation)
    if platform is not None and not getattr(platform, "SUPPORTS_GUIDE_OVERLAY", True):
        return False
    return any(normalized(_label(item)) == "在这里查看历史对话" for item in [*observation.nodes, *_ocr(observation)])


def _composer_bounds(observation):
    w, h = observation.logical_size
    platform = _platform_for(observation.package, observation)
    extra = getattr(platform, "COMPOSER_PLACEHOLDER_PATTERNS", ()) if platform is not None else ()
    placeholder_re = re.compile(r"^(?:" + "|".join((*_BASE_COMPOSER_PLACEHOLDERS, *extra)) + r")")
    nodes = [n for n in observation.nodes if n.get("package") in ("", observation.package)]
    editors = [n["bounds"] for n in nodes
               if (n.get("class_name", "").endswith("EditText") or placeholder_re.match(_label(n)))
               and 0 <= n["bounds"][0] < n["bounds"][2] <= w and h * .6 <= n["bounds"][1] < n["bounds"][3] <= h
               and n["bounds"][2] - n["bounds"][0] >= w * .4]
    containers = [n["bounds"] for n in nodes
                  if h * .6 <= n["bounds"][1] < n["bounds"][3] <= h
                  and n["bounds"][2] - n["bounds"][0] >= w * .4
                  and n["bounds"][3] - n["bounds"][1] <= h * .2]
    for line in _ocr(observation):
        if not placeholder_re.match(_label(line)):
            continue
        box = map_bounds(line["bounds"], observation.physical_size, observation.logical_size)
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        editors.extend(parent for parent in containers
                       if parent[0] <= center[0] <= parent[2] and parent[1] <= center[1] <= parent[3])
    return list(dict.fromkeys(map(tuple, editors)))


def answer_page_ready(observation):
    """A sidebar's scroll container is not the answer's visible composer."""
    return bool(_composer_bounds(observation))


def _label(item):
    return str(item.get("text") or item.get("description") or "").strip()


def _exact_question(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text)))


def _ocr(observation):
    return [line for line in observation.texts if line.get("confidence", 0) >= .78]


def _sort_reading_order(lines: list[dict]) -> list[dict]:
    """Group OCR boxes into visual text rows before sorting left-to-right within each row."""
    if len(lines) <= 1:
        return lines
    by_cy = sorted(lines, key=lambda item: ((item["bounds"][1] + item["bounds"][3]) / 2, item["bounds"][0]))
    rows: list[list[dict]] = []
    for item in by_cy:
        b = item["bounds"]
        cy = (b[1] + b[3]) / 2
        ih = max(1, b[3] - b[1])
        if rows:
            prev_top = min(x["bounds"][1] for x in rows[-1])
            prev_bot = max(x["bounds"][3] for x in rows[-1])
            prev_cy = (prev_top + prev_bot) / 2
            prev_h = max(1, prev_bot - prev_top)
            if abs(cy - prev_cy) <= min(ih, prev_h) * 0.60:
                rows[-1].append(item)
                continue
        rows.append([item])
    ordered: list[dict] = []
    for row in rows:
        row.sort(key=lambda item: item["bounds"][0])
        ordered.extend(row)
    return ordered


def _bubble_ocr(observation, box):
    """Lines inside a verified coloured bubble; include wrapped tails lowered by dashed entity underlines."""
    lines = [
        line for line in observation.texts
        if line.get("confidence", 0) >= .65
        and box[0] <= line["bounds"][0] < line["bounds"][2] <= box[2]
        and box[1] <= line["bounds"][1] < line["bounds"][3] <= box[3]
    ]
    if not any(line.get("confidence", 0) >= .78 for line in lines):
        return []
    return _sort_reading_order(lines)


_ROI_OCR_ENGINE = None
_ROI_OCR_CACHE: OrderedDict[tuple, list[dict]] = OrderedDict()


def _roi_bubble_ocr(observation, box, expected: str) -> list[dict]:
    """Re-run RapidOCR at native 1:1 pixel resolution on a verified bubble ROI when
    full-screen downscaled OCR near-missed fine glyphs (e.g. 'Ⅲ' aliased to 'II')."""
    global _ROI_OCR_ENGINE
    if not observation.png or not expected:
        return []
    coarse_lines = _bubble_ocr(observation, box)
    coarse_text = _exact_question("".join(_label(line) for line in coarse_lines))
    if not coarse_text or SequenceMatcher(None, coarse_text, expected).ratio() < 0.55:
        return []
    pw, ph = observation.physical_size
    key = (hashlib.blake2b(observation.png, digest_size=16).digest(), tuple(map(int, box)), expected)
    if key in _ROI_OCR_CACHE:
        _ROI_OCR_CACHE.move_to_end(key)
        return _ROI_OCR_CACHE[key]
    best_lines: list[dict] = []
    try:
        from PIL import Image
        if _ROI_OCR_ENGINE is None:
            from .device import get_rapidocr
            _ROI_OCR_ENGINE = get_rapidocr()
        src_img = _image(observation.png)
        # A coloured background can change recognition of fine strokes. Read
        # the unpadded bubble in luminance too, with the same exact-text gate.
        for pad, scale, grayscale in ((8, 1, False), (0, 1, True), (20, 1, False), (8, 3, False)):
            cl = max(0, int(box[0]) - pad)
            ct = max(0, int(box[1]) - pad)
            cr = min(pw, int(box[2]) + pad)
            cb = min(ph, int(box[3]) + pad)
            rw, rh = cr - cl, cb - ct
            if rw < 24 or rh < 16:
                continue
            cropped = src_img.crop((cl, ct, cr, cb))
            if grayscale:
                cropped = cropped.convert("L").convert("RGB")
            if scale > 1:
                cropped = cropped.resize((rw * scale, rh * scale), Image.Resampling.BICUBIC)
            roi_arr = np.asarray(cropped, dtype=np.uint8)
            result = _ROI_OCR_ENGINE(roi_arr, use_det=True, use_cls=False, use_rec=True, text_score=0.5)
            boxes, texts, scores = (getattr(result, k, None) for k in ("boxes", "txts", "scores"))
            lines: list[dict] = []
            if boxes is not None and texts is not None and scores is not None and len(boxes) == len(texts) == len(scores):
                for rbox, text, score in zip(boxes, texts, scores):
                    conf = float(score)
                    if conf < 0.65:
                        continue
                    coords = [(float(pt[0]) / scale, float(pt[1]) / scale) for pt in rbox]
                    xs, ys = zip(*coords)
                    lb = (
                        cl + max(0, int(min(xs))),
                        ct + max(0, int(min(ys))),
                        cl + min(rw, int(np.ceil(max(xs)))),
                        ct + min(rh, int(np.ceil(max(ys)))),
                    )
                    if lb[0] < lb[2] and lb[1] < lb[3]:
                        lines.append({"text": str(text), "confidence": conf, "bounds": lb})
            if any(line.get("confidence", 0) >= 0.78 for line in lines):
                lines = _sort_reading_order(lines)
                best_lines = lines
                if _exact_question("".join(_label(line) for line in lines)) == expected:
                    break
    except Exception:
        best_lines = []
    _ROI_OCR_CACHE[key] = best_lines
    while len(_ROI_OCR_CACHE) > 32:
        _ROI_OCR_CACHE.popitem(last=False)
    return best_lines


def answer_viewport(observation):
    """Physical viewport from actual input/scroll bounds and fixed headers."""
    if guide_visible(observation):
        raise CaptureError("历史对话引导浮层遮挡底层层级，需先关闭引导再识别回答视口")
    lw, lh = observation.logical_size
    validate_geometry(observation.logical_size, observation.physical_size)
    platform = _platform_for(observation.package, observation)
    custom_viewport = _platform_hook(platform, "answer_viewport")
    if custom_viewport is not None:
        return custom_viewport(observation, _composer_bounds(observation))
    nodes = [node for node in observation.nodes if node.get("package") in ("", observation.package)]
    scrolls = [node["bounds"] for node in nodes if node.get("scrollable")
               and node["bounds"][2] - node["bounds"][0] >= lw * .65
               and node["bounds"][3] - node["bounds"][1] >= lh * .35]
    scroll = max(scrolls, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), default=None)
    inputs = _composer_bounds(observation)
    if not scroll and not inputs:
        raise CaptureError("无法从滚动区域或输入栏确定回答视口，拒绝猜测底部裁剪")
    top = lh * .08
    if scroll and scroll[1] < lh * .2:
        top = max(top, scroll[1])
    for node in nodes:
        if node["bounds"][3] < lh * .20 and re.fullmatch(r"小荷AI医生|关闭|close", _label(node), re.I):
            top = max(top, node["bounds"][3] + lh * .006)
    for line in _ocr(observation):
        if line["bounds"][3] < observation.physical_size[1] * .25 and "AI回答仅供参考" in _label(line):
            top = max(top, line["bounds"][3] * lh / observation.physical_size[1] + lh * .006)
    if (observation.package == "com.ss.android.article.news" and scroll
            and any(node.get("resource_id", "").endswith(":id/title") and _label(node) == "小荷AI医生"
                    and node["bounds"][3] < lh * .12 for node in nodes)
            and any(node.get("class_name", "").endswith("EditText") and node["bounds"][1] > lh * .70 for node in nodes)):
        has_branded_title = any(
            (node.get("resource_id") == observation.package + ":id/title" or "BrowserActivity" in observation.activity)
            and _label(node) == "小荷AI医生" and node["bounds"][3] <= lh * .12
            for node in nodes
        )
        webs = [node["bounds"] for node in nodes if node.get("class_name") == "android.webkit.WebView"
                and (_label(node) == "小荷AI医生" or (_label(node) == "" and has_branded_title))
                and node["bounds"][2] - node["bounds"][0] >= lw * .90
                and node["bounds"][3] - node["bounds"][1] >= lh * .50]
        # The legacy Toutiao notice belongs directly below its WebView header;
        # matching prose farther inside the answer is not a crop boundary.
        for label in _physical_labels(observation) if webs else ():
            box = map_bounds(label["bounds"], observation.physical_size, observation.logical_size)
            if (re.match(r"^AI生成非医疗诊断", _label(label)) and box[3] < lh * .20
                    and box[3] - box[1] <= lh * .05
                    and any(web[0] <= box[0] < box[2] <= web[2] and 0 <= box[1] - web[1] <= lh * .04 for web in webs)):
                top = max(top, box[3] + lh * .006)
    bottom = min([lh * .96, *([scroll[3]] if scroll else []), *(box[1] - lh * .012 for box in inputs)])
    # Mini-app shortcut strips sit above the composer but outside the answer.
    # Require several known controls in one real, compact full-width container;
    # a mention of a control in answer prose cannot become a crop boundary.
    controls = [map_bounds(line["bounds"], observation.physical_size, observation.logical_size)
                for line in _ocr(observation)
                if _MINIAPP_SHORTCUT_CONTROL_RE.fullmatch(_label(line))]
    controls += [node["bounds"] for node in nodes if _MINIAPP_SHORTCUT_CONTROL_RE.fullmatch(_label(node))]
    if inputs:
        input_top = min(box[1] for box in inputs)
        strips = []
        for node in nodes:
            box = node["bounds"]
            if (box[2] - box[0] < lw * .85 or not lh * .65 <= box[1] < box[3] <= input_top
                    or box[3] - box[1] > lh * .12 or input_top - box[3] > lh * .065):
                continue
            contained = {tuple(control) for control in controls
                         if box[0] <= control[0] < control[2] <= box[2]
                         and box[1] <= control[1] < control[3] <= box[3]}
            if len(contained) >= 2:
                strips.append(box)
        if strips:
            bottom = min(bottom, min(box[1] for box in strips))
    for strip_node in role_nodes(observation, "shortcut_strip"):
        box = strip_node["bounds"]
        if lh * .55 <= box[1] < bottom and box[3] - box[1] <= lh * .14:
            bottom = min(bottom, box[1])
    content_boxes = [node["bounds"] for node in nodes
                     if node["bounds"][2] - node["bounds"][0] >= lw * .90
                     and lh * .07 <= node["bounds"][1] < lh * .20
                     and node["bounds"][3] - node["bounds"][1] >= lh * .35
                     and abs(node["bounds"][3] - bottom) <= lh * .008]
    if content_boxes:
        top = max(top, min(box[1] for box in content_boxes))
    patient_labels = [node["bounds"] for node in nodes if re.fullmatch(r"(?:不选|选择|切换)咨询人", _label(node))]
    patient_labels += [map_bounds(line["bounds"], observation.physical_size, observation.logical_size)
                       for line in _ocr(observation) if re.fullmatch(r"(?:不选|选择|切换)咨询人", _label(line))]
    for node in nodes:
        row = node["bounds"]
        if (row[2] - row[0] < lw * .90 or not lh * .04 <= row[1] < row[3] <= lh * .22
                or row[3] - row[1] > lh * .10):
            continue
        if any(row[0] <= label[0] < label[2] <= row[2] and row[1] <= label[1] < label[3] <= row[3] for label in patient_labels):
            # Short answers expose the same body container with scrollable=false.
            # Its adjacency to the fixed patient row is the boundary evidence.
            adjacent = [box for box in content_boxes if 0 <= box[1] - row[3] <= lh * .02]
            if adjacent:
                top = max(top, max(box[1] for box in adjacent))
    left, right = (max(0, scroll[0]), min(lw, scroll[2])) if scroll else (0, lw)
    if not 0 <= top < bottom <= lh or bottom - top < lh * .35:
        raise CaptureError("回答视口异常，已在滚动前停止")
    return map_bounds((left, top, right, bottom), observation.logical_size, observation.physical_size)


def session_boundary(observation, viewport):
    """Read the empty-session marker; it may turn into a time after sending."""
    if observation.package != "com.ss.android.ugc.aweme" or "miniapp" not in observation.activity.lower():
        return None
    width = observation.physical_size[0]
    markers = [line["bounds"] for line in _physical_labels(observation)
               if is_session_divider_label(_label(line))
               and viewport[1] <= line["bounds"][1] < line["bounds"][3] <= viewport[3]
               and line["bounds"][2] - line["bounds"][0] < width * .75
               and abs((line["bounds"][0] + line["bounds"][2]) / 2 - width / 2) < width * .15]
    return max(markers, key=lambda box: box[3], default=None)


def question_bubble(observation, question, viewport):
    """Exact OCR inside a complete right-side coloured bubble, including wraps."""
    expected = _exact_question(question)
    if not expected:
        raise CaptureError("问题不能为空")
    boundary = session_boundary(observation, viewport)
    content_top = boundary[3] if boundary else viewport[1]
    platform = _platform_for(observation.package, observation)
    latest_first = (
        bool(getattr(platform, "LATEST_BUBBLE_FIRST", False))
        or (observation.package == "com.ss.android.ugc.aweme" and "miniapp" in observation.activity.lower())
    )
    learned = sorted(role_nodes(observation, "question"), key=lambda node: node["bounds"][1], reverse=latest_first)
    for node in learned:
        box = map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
        if not viewport[0] <= box[0] < box[2] <= viewport[2] or not content_top < box[1] < box[3] < viewport[3]:
            continue
        if box[3] - box[1] > (viewport[3] - viewport[1]) * .55:
            continue
        # Even a learned role cannot turn a composer or an entire answer into a question.
        if any(n.get("class_name", "").endswith("EditText") and n["bounds"][0] < node["bounds"][2]
               and n["bounds"][2] > node["bounds"][0] and n["bounds"][1] < node["bounds"][3]
               and n["bounds"][3] > node["bounds"][1] for n in observation.nodes):
            continue
        lines = _bubble_ocr(observation, box)
        text = "".join(_label(line) for line in lines)
        if _exact_question(text) != expected:
            lines = _roi_bubble_ocr(observation, box, expected) or lines
            text = "".join(_label(line) for line in lines)
        if _exact_question(text) == expected:
            return {"bounds": tuple(map(int, box)), "text_bounds": tuple(map(int, box)), "method": "learned_question_role_and_exact_ocr"}
    rgb = np.asarray(_image(observation.png), dtype=np.int16)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    mask = _bubble_mask_for(observation.package, r, g, b, observation)
    node_matcher = _platform_hook(platform, "question_bubble_from_nodes")
    if node_matcher is not None:
        matched = node_matcher(observation, expected, viewport, content_top, mask, _bubble_ocr)
        if matched is not None:
            return matched
    left, top, right, bottom = map(int, viewport)
    area = mask[top:bottom, left:right]
    width, height = right - left, bottom - top
    rows = (area.sum(axis=1) >= width * .12) & area[:, int(width * .88):].any(axis=1)
    edges = np.diff(np.r_[False, rows, False].astype(np.int8))
    candidates = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
    for start, end in reversed(candidates) if latest_first else candidates:
        if start <= 1 or end >= height - 1 or end - start < observation.physical_size[1] * .014:
            continue
        yy, xx = np.nonzero(area[start:end])
        box = (int(xx.min()) + left, int(start + top), int(xx.max()) + left + 1, int(end + top))
        if box[1] <= content_top:
            continue
        if area[start:end, xx.min():xx.max() + 1].mean() < .58:
            continue
        lines = _bubble_ocr(observation, box)
        if _exact_question("".join(_label(line) for line in lines)) != expected:
            lines = _roi_bubble_ocr(observation, box, expected) or lines
        if _exact_question("".join(_label(line) for line in lines)) == expected:
            return {"bounds": box, "text_bounds": (min(line["bounds"][0] for line in lines), min(line["bounds"][1] for line in lines), max(line["bounds"][2] for line in lines), max(line["bounds"][3] for line in lines)), "method": "exact_ocr_and_coloured_bubble"}
    return None


def _probe_has_user_bubble(probe, package, viewport):
    """Fast pixel-only early-stop check for a right-aligned user bubble (including clipped edges)."""
    arr = probe if isinstance(probe, np.ndarray) else np.asarray(_image(probe), dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return False
    ph, pw = arr.shape[:2]
    left = max(0, min(pw, int(viewport[0])))
    top = max(0, min(ph, int(viewport[1])))
    right = max(0, min(pw, int(viewport[2])))
    bottom = max(0, min(ph, int(viewport[3])))
    width, height = right - left, bottom - top
    if width < 20 or height < 20:
        return False
    patch = arr[top:bottom, left:right].astype(np.int16, copy=False)
    r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
    area = _bubble_mask_for(package, r, g, b)
    rows = (area.sum(axis=1) >= width * .12) & area[:, int(width * .88):].any(axis=1)
    if not rows.any():
        return False
    edges = np.diff(np.r_[False, rows, False].astype(np.int8))
    min_band = max(6, int(ph * .006))
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if end - start < min_band:
            continue
        _, xx = np.nonzero(area[start:end])
        if len(xx) and area[start:end, xx.min():xx.max() + 1].mean() >= .50:
            return True
    return False


def latest_user_bubble(observation, viewport):
    """Return the nearest visible user bubble, including a clipped/unread one.

    Unlike question_bubble this never skips a different question to find the
    requested text in older history.  Direct MiniApp recovery uses it while
    walking backwards from the independently verified latest answer end.
    """
    rgb = np.asarray(_image(observation.png), dtype=np.int16)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    mask = _bubble_mask_for(observation.package, r, g, b, observation)
    left, top, right, bottom = map(int, viewport)
    area = mask[top:bottom, left:right]
    width, height = right - left, bottom - top
    rows = (area.sum(axis=1) >= width * .12) & area[:, int(width * .88):].any(axis=1)
    edges = np.diff(np.r_[False, rows, False].astype(np.int8))
    for start, end in reversed(list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))):
        yy, xx = np.nonzero(area[start:end])
        if not len(xx) or area[start:end, xx.min():xx.max() + 1].mean() < .58:
            continue
        # Keep edge fragments: otherwise an unread latest question could be
        # skipped and an older identical question accepted in its place.
        clipped = start <= 1 or end >= height - 1
        if not clipped and end - start < observation.physical_size[1] * .014:
            continue
        box = (int(xx.min()) + left, int(start + top), int(xx.max()) + left + 1, int(end + top))
        lines = _bubble_ocr(observation, box)
        text_box = (min(line["bounds"][0] for line in lines), min(line["bounds"][1] for line in lines),
                    max(line["bounds"][2] for line in lines), max(line["bounds"][3] for line in lines)) if lines else box
        return {"bounds": box, "text_bounds": text_box, "text": "".join(_label(line) for line in lines),
                "complete": not clipped, "clipped_top": bool(start <= 1), "clipped_bottom": bool(end >= height - 1),
                "method": "latest_user_bubble_after_verified_tail"}
    return None


def direct_question_bubble(observation, question, viewport):
    candidate = latest_user_bubble(observation, viewport)
    boundary = session_boundary(observation, viewport)
    if boundary and (not candidate or candidate["bounds"][1] <= boundary[3]):
        raise CaptureError("最新新会话分界之后没有本题气泡，不能继续进入旧会话")
    if not candidate or not candidate["complete"]:
        return None
    expected = _exact_question(question)
    if _exact_question(candidate["text"]) != expected:
        roi_lines = _roi_bubble_ocr(observation, candidate["bounds"], expected)
        if roi_lines and _exact_question("".join(_label(line) for line in roi_lines)) == expected:
            candidate = {
                **candidate,
                "text": "".join(_label(line) for line in roi_lines),
                "text_bounds": (
                    min(line["bounds"][0] for line in roi_lines),
                    min(line["bounds"][1] for line in roi_lines),
                    max(line["bounds"][2] for line in roi_lines),
                    max(line["bounds"][3] for line in roi_lines),
                ),
            }
    if _exact_question(candidate["text"]) != expected:
        raise CaptureError("从最新回答末尾遇到的第一条用户问题不匹配或无法完整识别，不能跳过它查找旧同题")
    return candidate


def direct_scroll_seam(before, after, viewport, direction):
    """Verify read-scroll continuity on both sides of the floating center CTA.

    No image is altered for delivery. Independent left/right original pixels
    must agree on displacement and retain an overlap; the full screenshot is
    still used to detect the nearest question on every observation.
    """
    if stable(before.png, after.png, bounds=viewport):
        return {"verified": True, "unchanged": True, "shift": 0, "direction": direction}
    left, top, right, bottom = viewport
    width, height = right - left, bottom - top
    regions = [(left, top, left + round(width * .40), bottom),
               (left + round(width * .62), top, right, bottom)]
    pairs = (after, before) if direction == "up" else (before, after)
    seams = [_match_overlap_images(crop_image(pairs[0].png, region), crop_image(pairs[1].png, region))
             for region in regions]
    if (abs(seams[0]["shift"] - seams[1]["shift"]) > 2
            or min(seam["overlap"] for seam in seams) < height * .30
            or not 0 < max(seam["shift"] for seam in seams) <= height * .70):
        raise CaptureError("最新问题回溯的两侧位移或重叠不一致，不能继续查找旧同题")
    return {"verified": True, "unchanged": False, "direction": direction,
            "shift": max(seam["shift"] for seam in seams), "regions": [list(region) for region in regions], "seams": seams}


def _direct_scroll_button(observation, base):
    """Recognize the MiniApp's unlabelled, non-clickable white down button."""
    if observation.package != "com.ss.android.ugc.aweme" or "miniapp" not in observation.activity.lower():
        return None
    from .platforms.douyin_direct import chat_state
    if not chat_state(observation):
        return None
    lw, lh = observation.logical_size
    groups = {}
    for node in observation.nodes:
        if node.get("package") == observation.package and not _label(node) and not node.get("resource_id"):
            groups.setdefault(tuple(node["bounds"]), set()).add(node.get("class_name"))
    candidates = []
    for box, classes in groups.items():
        if not {"android.widget.ScrollView", "android.widget.HorizontalScrollView", "android.widget.LinearLayout"}.issubset(classes):
            continue
        width, height = box[2] - box[0], box[3] - box[1]
        if not (lw * .075 <= width <= lw * .16 and .9 <= width / max(height, 1) <= 1.1
                and lw * .45 <= (box[0] + box[2]) / 2 <= lw * .55 and lh * .65 <= box[1] < box[3] <= lh * .92):
            continue
        physical = map_bounds(box, observation.logical_size, observation.physical_size)
        if not base[1] < physical[1] < physical[3] <= base[3] or base[3] - physical[3] > observation.physical_size[1] * .12:
            continue
        icons = [b for b, c in groups.items() if "android.widget.ImageView" in c
                 and box[0] < b[0] < b[2] < box[2] and box[1] < b[1] < b[3] < box[3]
                 and .30 <= (b[2] - b[0]) / width <= .60 and .30 <= (b[3] - b[1]) / height <= .60
                 and abs(sum(b[::2]) - sum(box[::2])) <= width * .12
                 and abs(sum(b[1::2]) - sum(box[1::2])) <= height * .12]
        if len(icons) != 1:
            continue
        pixels = np.asarray(crop_image(observation.png, physical))
        yy, xx = np.indices(pixels.shape[:2])
        radius = np.sqrt(((xx + .5) / pixels.shape[1] - .5) ** 2 + ((yy + .5) / pixels.shape[0] - .5) ** 2)
        ring = (radius > .31) & (radius < .44)
        if np.mean(np.min(pixels, axis=2)[ring] > 245) < .96 or np.mean(pixels[radius > .6]) >= 250:
            continue
        icon = np.asarray(crop_image(observation.png, map_bounds(icons[0], observation.logical_size, observation.physical_size)))
        y, x = np.where(np.max(icon, axis=2) < 140)
        ih, iw = icon.shape[:2]
        if (not .06 <= len(x) / (ih * iw) <= .30 or not len(x)
                or not .55 <= (x.max() - x.min()) / iw <= .95
                or not .25 <= (y.max() - y.min()) / ih <= .65
                or abs((x.min() + x.max()) / 2 - iw / 2) > iw * .10):
            continue
        design = np.column_stack([np.ones(len(x)), np.abs(x - (x.min() + x.max()) / 2)])
        fit = np.linalg.lstsq(design, y, rcond=None)[0]
        if (not -1.5 <= fit[1] <= -.5 or not ih * .55 <= fit[0] <= ih * .90
                or np.sqrt(np.mean((design @ fit - y) ** 2)) > ih * .08):
            continue
        candidates.append(physical)
    return candidates[0] if len(candidates) == 1 else None


def capture_viewport(observation, base):
    """Exclude verified floating scroll buttons while retaining original pixels."""
    top, bottom = base[1], base[3]
    blockers = []
    platform = _platform_for(observation.package, observation)
    adjust_fn = _platform_hook(platform, "capture_viewport_adjust")
    if adjust_fn is not None:
        adj_top, adj_bottom, adj_blockers = adjust_fn(observation, base)
        top = max(top, adj_top)
        bottom = min(bottom, adj_bottom)
        blockers.extend(adj_blockers)
    direct = _direct_scroll_button(observation, base)
    if direct:
        blockers.append(direct)
        # The MiniApp has a large soft shadow outside its accessibility box.
        bottom = min(bottom, direct[1] - (direct[2] - direct[0]) * .5)
    ph = observation.physical_size[1]
    for item in role_labels(observation, "floating_control"):
        fbox = item["bounds"]
        if not (base[1] <= fbox[1] < fbox[3] <= base[3] + ph * .04) or fbox[3] - fbox[1] > ph * .14:
            continue
        if fbox[1] >= base[1] + (base[3] - base[1]) * .65:
            blockers.append(fbox)
            bottom = min(bottom, int(fbox[1]) - round(ph * .005))
        elif fbox[3] <= base[1] + (base[3] - base[1]) * .25:
            blockers.append(fbox)
            top = max(top, int(fbox[3]) + round(ph * .005))
    for band in role_labels(observation, "exclude_top"):
        bbox = band["bounds"]
        if bbox[3] > top and bbox[3] < bottom - ph * .25:
            cap_top = bbox[3]
            bubble = latest_user_bubble(observation, base)
            if bubble is not None and bubble["bounds"][1] < cap_top:
                cap_top = max(top, bubble["bounds"][1] - round(ph * .006))
            if cap_top > top:
                blockers.append((base[0], int(top), base[2], int(cap_top)))
                top = cap_top
    for band in role_labels(observation, "exclude_bottom"):
        bbox = band["bounds"]
        if bbox[1] < bottom and bbox[1] > top + ph * .25:
            blockers.append((base[0], int(bbox[1]), base[2], int(bottom)))
            bottom = bbox[1]
    from .profiles import get_profile, profile_shortcut_bottom_physical
    prof_shortcut_bot = profile_shortcut_bottom_physical(observation, base)
    if prof_shortcut_bot is not None and prof_shortcut_bot < bottom and prof_shortcut_bot > top + ph * .25:
        blockers.append((base[0], int(prof_shortcut_bot), base[2], int(bottom)))
        bottom = prof_shortcut_bot
    left, right = int(base[0]), int(base[2])
    trim = get_profile(observation).get("viewport_trim")
    if isinstance(trim, dict) and trim:
        pw = observation.physical_size[0]
        if trim.get("top", 0) > 0:
            cand_top = int(base[1] + round(ph * float(trim["top"])))
            bubble = latest_user_bubble(observation, base)
            if bubble is not None and bubble["bounds"][1] < cand_top:
                cand_top = max(int(top), bubble["bounds"][1] - round(ph * .006))
            if cand_top > top and cand_top < bottom - ph * .25:
                blockers.append((left, int(top), right, cand_top))
                top = cand_top
        if trim.get("bottom", 0) > 0:
            cand_bot = int(base[3] - round(ph * float(trim["bottom"])))
            if cand_bot < bottom and cand_bot > top + ph * .25:
                blockers.append((left, cand_bot, right, int(bottom)))
                bottom = cand_bot
        if trim.get("left", 0) > 0:
            left = max(left, int(base[0] + round(pw * float(trim["left"]))))
        if trim.get("right", 0) > 0:
            right = min(right, int(base[2] - round(pw * float(trim["right"]))))
    bounds = (left, int(top), right, int(bottom))
    if bounds[3] - bounds[1] < ph * .30:
        raise CaptureError("浮动控件使正式正文视口过小，无法可靠采集")
    return bounds, {"occlusion_checked": True, "viewport_physical": list(bounds), "excluded_controls": [list(box) for box in blockers]}


def learned_dynamic_regions(observation, frame_bounds) -> list[tuple[int, int, int, int]]:
    """Convert learned dynamic_region roles into tight frame-relative seam masks."""
    vl, vt, vr, vb = map(int, frame_bounds)
    fw, fh = vr - vl, vb - vt
    if fw <= 0 or fh <= 0:
        return []
    regions = []
    total_area = 0
    for item in role_labels(observation, "dynamic_region"):
        pb = item["bounds"]
        if pb[3] <= vt or pb[1] >= vb or pb[2] <= vl or pb[0] >= vr:
            continue
        pad = 4
        l = max(0, int(pb[0]) - vl - pad)
        t = max(0, int(pb[1]) - vt - pad)
        r = min(fw, int(pb[2]) - vl + pad)
        b = min(fh, int(pb[3]) - vt + pad)
        if not (0 <= l < r <= fw and 0 <= t < b <= fh):
            continue
        if (r - l) > fw * .28 or (b - t) > fh * .035:
            continue
        area = (r - l) * (b - t)
        if total_area + area > fw * fh * .008:
            continue
        box = (l, t, r, b)
        if box not in regions:
            regions.append(box)
            total_area += area
        if len(regions) >= 2:
            break
    return regions


def _parse_zh_number(raw):
    if raw.isdigit():
        return int(raw)
    digits = {char: index for index, char in enumerate("零一二三四五六七八九")}
    digits.update({"〇": 0, "两": 2})
    value, pending = 0, 0
    for char in raw:
        if char in digits:
            pending = digits[char]
        elif char in "十百":
            value += (pending or 1) * (10 if char == "十" else 100)
            pending = 0
    return value + pending


def _reference_count(text):
    compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or ""))
    return sum(_parse_zh_number(raw) for raw in re.findall(r"(" + NUMBER + r")(?:篇|份|条|部|本|项)", compact))


def _literature_count(text):
    compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or ""))
    if _reference_count(compact) == 0:
        return None
    return sum(_parse_zh_number(raw) for raw in NON_MONOGRAPH_HEADER_ITEM.findall(compact))


def _is_monograph_row(line, all_lines, width, *, next_row_y=None):
    match = NUMBERED_CITATION_ROW.match(_label(line))
    title = match.group(2).strip() if match else _label(line)
    if MONOGRAPH_ROW_PATTERN.search(title):
        return True
    box = line["bounds"]
    row_h = max(box[3] - box[1], 1)
    row_cy = (box[1] + box[3]) / 2
    wrap_limit = box[3] + row_h * 1.9
    if next_row_y is not None:
        wrap_limit = min(wrap_limit, next_row_y - 2)
    for other in all_lines:
        if other is line:
            continue
        other_text = _label(other).strip()
        if not other_text:
            continue
        obox = other["bounds"]
        other_h = max(obox[3] - obox[1], 1)
        other_cy = (obox[1] + obox[3]) / 2
        if obox[0] >= box[2] - width * .03 and abs(other_cy - row_cy) <= max(row_h, other_h) * .85:
            if MONOGRAPH_TAG_PATTERN.fullmatch(other_text) or MONOGRAPH_ROW_PATTERN.search(other_text):
                return True
        if (box[3] - row_h * .25 <= other_cy <= wrap_limit
                and obox[0] >= box[0] - width * .04
                and not NUMBERED_CITATION_ROW.match(other_text)
                and not _BARE_CITATION_NUM_ROW.match(other_text)):
            if MONOGRAPH_TAG_PATTERN.fullmatch(other_text) or MONOGRAPH_ROW_PATTERN.search(other_text):
                return True
    return False


def _merge_split_citation_numbers(lines, width):
    """Rejoin bare numbered prefixes (e.g. '14.') split horizontally from their title text."""
    merged = []
    consumed = set()
    for idx, line in enumerate(lines):
        if idx in consumed:
            continue
        bare = _BARE_CITATION_NUM_ROW.match(_label(line))
        if not bare:
            merged.append(line)
            continue
        box = line["bounds"]
        row_h = max(box[3] - box[1], 1)
        row_cy = (box[1] + box[3]) / 2
        siblings = []
        for j, other in enumerate(lines):
            if j == idx or j in consumed:
                continue
            obox = other["bounds"]
            other_h = max(obox[3] - obox[1], 1)
            other_cy = (obox[1] + obox[3]) / 2
            if (obox[0] >= box[2] - width * .02
                    and abs(other_cy - row_cy) <= max(row_h, other_h) * .65):
                siblings.append((j, other))
        if not siblings:
            merged.append(line)
            continue
        siblings.sort(key=lambda pair: pair[1]["bounds"][0])
        for j, _ in siblings:
            consumed.add(j)
        all_boxes = [box, *(s["bounds"] for _, s in siblings)]
        joined_title = " ".join(_label(s) for _, s in siblings if _label(s)).strip()
        merged.append({
            **line,
            "text": f"{bare.group(1)}. {joined_title}",
            "bounds": (
                min(b[0] for b in all_boxes),
                min(b[1] for b in all_boxes),
                max(b[2] for b in all_boxes),
                max(b[3] for b in all_boxes),
            ),
        })
    return merged


def citation_detail_rows(observation, viewport, header=None, *, min_index=1, max_total=None):
    """Parse sequential expanded citation rows and separate literature from drug monographs."""
    width, height = observation.physical_size
    raw_lines = sorted(_ocr(observation), key=lambda item: (item["bounds"][1], item["bounds"][0]))
    lines = _merge_split_citation_numbers(raw_lines, width)
    try:
        safe_viewport, _ = capture_viewport(observation, viewport)
        safe_bottom = safe_viewport[3]
    except CaptureError:
        safe_bottom = viewport[3]
    if header is not None and header["bounds"][3] >= viewport[1]:
        search_top = header["bounds"][3] - height * .008
        anchor_x = header["bounds"][0]
        start_num = 1
    else:
        search_top = viewport[1]
        anchor_x = None
        start_num = min_index
    matched = []
    prev_num, prev_bottom = None, None
    for line in lines:
        box = line["bounds"]
        if box[1] < search_top or box[3] > viewport[3]:
            continue
        if anchor_x is not None and abs(box[0] - anchor_x) > width * .06:
            continue
        match = NUMBERED_CITATION_ROW.match(_label(line))
        if not match:
            continue
        num, title = int(match.group(1)), match.group(2).strip()
        if max_total and num > max_total:
            break
        if prev_num is None:
            if header is not None and header["bounds"][3] >= viewport[1]:
                if num != 1:
                    continue
            elif not (start_num <= num <= start_num + 2):
                continue
            anchor_x = box[0] if anchor_x is None else anchor_x
        else:
            gap = box[1] - prev_bottom
            step = num - prev_num
            # Allow wrapped 2-3 line titles (<= 0.14*H) and a single OCR-missed
            # row index (step == 2 within 0.20*H) without dropping the tail of a long list.
            if step == 1:
                if gap > height * .14:
                    break
            elif step == 2 and gap <= height * .20 and (max_total is None or num <= max_total):
                pass
            else:
                break
        matched.append((num, title, line))
        prev_num, prev_bottom = num, box[3]
    rows = []
    for idx, (num, title, line) in enumerate(matched):
        box = line["bounds"]
        next_row_y = matched[idx + 1][2]["bounds"][1] if idx + 1 < len(matched) else None
        monograph = _is_monograph_row(line, raw_lines, width, next_row_y=next_row_y)
        safe = box[1] >= viewport[1] + height * .005 and box[3] <= safe_bottom
        rows.append({
            "index": num,
            "text": _label(line),
            "title": title,
            "bounds": tuple(box),
            "is_monograph": monograph,
            "safe": safe,
        })
    return {
        "rows": rows,
        "literature": [row for row in rows if not row["is_monograph"]],
        "monographs": [row for row in rows if row["is_monograph"]],
        "max_index": rows[-1]["index"] if rows else 0,
    }


def _citation_detail_loading(observation):
    if any(node.get("package") in ("", observation.package) and node.get("class_name", "").endswith("ProgressBar")
           for node in observation.nodes):
        return True
    return any(CITATION_DETAIL_LOADING.search(_label(line)) for line in _physical_labels(observation))


def _citation_detail_error(observation):
    if network_error_visible(observation):
        return True
    return any(CITATION_DETAIL_ERROR.search(_label(line)) for line in _physical_labels(observation))


def citation_scroll_bounds(observation):
    # The MiniApp detail header and fixed source button do not scroll.
    width, height = observation.physical_size
    return 0, int(height * .13), width, int(height * .83)


@lru_cache(maxsize=2)
def _citation_body_visible(png):
    """Use the same lossless frame for the pre-OCR and final blank-page check."""
    image = _image(png)
    body = image.crop((0, int(image.height * .12), image.width, int(image.height * .88)))
    return max(ImageStat.Stat(body).stddev) >= 8.0


def _citation_detail_valid(observation, list_title, expected_package):
    if observation.package != expected_package or answer_page_ready(observation):
        return False
    if _citation_detail_loading(observation) or _citation_detail_error(observation):
        return False
    _, h = observation.physical_size
    if not _citation_body_visible(observation.png):
        return False
    labels = [_label(line) for line in _physical_labels(observation) if line["bounds"][1] >= h * .06]
    joined = " ".join(labels)
    corpus = normalized(joined)
    if not (CITATION_DETAIL_CUES.search(joined) or len(corpus) >= 40):
        return False
    needle = normalized(re.sub(r"[…\.]+$", "", list_title or ""))
    if len(needle) >= 4:
        probe = needle[:min(len(needle), 16)]
        prefix = probe[:min(len(probe), 6)]
        if prefix not in corpus:
            windows = any(probe[i:i + 4] in corpus for i in range(max(0, len(probe) - 3)))
            char_overlap = sum(1 for ch in probe if ch in corpus) / len(probe)
            if not (windows and char_overlap >= .6):
                return False
    return True


def _extract_citation_detail_title(observation, list_title):
    h = observation.physical_size[1]
    needle = normalized(re.sub(r"[…\.]+$", "", list_title or ""))
    probe = needle[:min(len(needle), 6)]
    candidates = [_label(line) for line in _physical_labels(observation)
                  if h * .10 <= line["bounds"][1] <= h * .28 and 6 <= len(normalized(_label(line))) <= 80]
    if probe:
        matched = [text for text in candidates if probe in normalized(text)]
        if matched:
            return max(matched, key=lambda text: len(normalized(text)))
    return list_title


def _collapsed_reference_preview(observation, header, lines):
    """Two real reference previews do not prove a larger panel is expanded."""
    if _reference_count(header.get("canonical", header["text"])) <= 2:
        return False
    box = header["bounds"]
    height, width = observation.physical_size[1], observation.physical_size[0]
    rows = [line for line in lines if re.match(r"^[12][.、．]", _label(line))
            and box[3] <= line["bounds"][1] <= box[3] + height * .08]
    first = next((line for line in rows if re.match(r"^1[.、．]", _label(line))), None)
    second = next((line for line in rows if re.match(r"^2[.、．]", _label(line))), None)
    if not first or not second:
        return False
    following = sorted((line for line in lines if second["bounds"][3] < line["bounds"][1] <= second["bounds"][3] + height * .08
                        and abs(line["bounds"][0] - box[0]) <= width * .04), key=lambda line: line["bounds"][1])
    # An explicit upward indicator is stronger than the preview heuristic.
    upward = re.search(r"[\^∧︿⌃˄へ]\s*$", header["text"])
    return bool(not upward and following and not re.match(r"^3[.、．]", _label(following[0])))


def _citation_sheet_state(observation, *, require_ocr: bool = True):
    platform = _platform_for(observation.package, observation)
    if platform is None or not getattr(platform, "HAS_CITATION_SHEET", False):
        return None
    fn = _platform_hook(platform, "reference_sheet_state")
    if fn is None:
        return None
    return fn(observation, require_ocr=require_ocr)


def citation_state(observation, viewport, expected=None):
    lines = _ocr(observation)
    learned = role_labels(observation, "citations_header")
    if learned:
        header = learned[0]
        canonical = _exact_question(header["text"])
        box = header["bounds"]
        rows = [row for row in role_labels(observation, "citations_rows") if box[3] <= row["bounds"][1] < row["bounds"][3] <= viewport[3]
                and len(normalized(row["text"])) >= 6]
        # Learning a title does not require learning its changing article names.
        # Retain independently observed, adjacent numbered bibliography rows.
        rows.extend(line for line in lines if re.match(r"^\s*[12][.、．]", _label(line))
                    and box[3] <= line["bounds"][1] <= box[3] + observation.physical_size[1] * .075
                    and line["bounds"][3] <= viewport[3] and len(normalized(_label(line))) >= 6)
        bibliography = any(re.search(r"说明书|指南|共识|研究|分析|文献|规范|doi|pubmed|(?:19|20)\d{2}|[…]{1,3}|\.{2,}$", row["text"], re.I) for row in rows)
        source = any(SOURCE.fullmatch(_label(line)) and any(abs(line["bounds"][1] - row["bounds"][1]) <= observation.physical_size[1] * .025 for row in rows) for line in lines)
        return {"present": True, "expanded": bool(rows) and (bibliography or source) and (expected is None or expected == canonical)
                and not _collapsed_reference_preview(observation, {**header, "canonical": canonical}, lines),
                "header": {**header, "canonical": canonical}, "method": "learned_roles_with_visible_reference_text"}
    platform = _platform_for(observation.package, observation)
    custom_citation = _platform_hook(platform, "citation_state")
    if custom_citation is not None:
        state = custom_citation(observation, viewport, expected)
        if state.get("present"):
            return state
        from .profiles import profile_citation_state
        prof_cit = profile_citation_state(observation, viewport, expected)
        return prof_cit if prof_cit is not None else state
    from .profiles import profile_citation_state
    prof_cit = profile_citation_state(observation, viewport, expected)
    if prof_cit is not None:
        return prof_cit
    headers = []
    for line in lines:
        box = line["bounds"]
        if not viewport[1] <= box[1] <= viewport[1] + (viewport[3] - viewport[1]) * .58:
            continue
        text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", _label(line)))
        plain = re.sub(r"[\^∧︿⌃˄∨⌄vVへ~～]+$", "", text)
        if re.fullmatch(TITLE, plain):
            headers.append({**line, "canonical": plain})
        elif _UNKNOWN_CITATION_HEADER.match(plain):
            raise CaptureError("发现未知引用资料标题，不能按无引用交付")
    if len(headers) > 1:
        raise CaptureError("视口包含多个引用标题，无法确认本题引用范围")
    if not headers:
        return {"present": False, "expanded": False, "header": None}
    header = headers[0]
    box = header["bounds"]
    rows = [line for line in lines if re.match(r"^\s*[12][.、．]", _label(line))
            and box[3] <= line["bounds"][1] <= box[3] + observation.physical_size[1] * .075]
    immediate = [line for line in rows if line["bounds"][1] <= box[3] + observation.physical_size[1] * .035]
    bibliography = any(re.search(r"说明书|指南|共识|研究|分析|文献|规范|(?:19|20)\d{2}|[…]{1,3}|\.{2,}$", _label(line)) for line in immediate)
    source = any(SOURCE.fullmatch(_label(label)) and abs(label["bounds"][1] - row["bounds"][1]) <= max(row["bounds"][3] - row["bounds"][1], label["bounds"][3] - label["bounds"][1])
                 for row in immediate for label in lines)
    sequential = {re.match(r"^\s*([12])", _label(line)).group(1) for line in rows} == {"1", "2"}
    expanded = ((bibliography or source or sequential) and (expected is None or header["canonical"] == expected)
                and not _collapsed_reference_preview(observation, header, lines))
    return {"present": True, "expanded": bool(expanded), "header": header}


def _product_header_arrows(observation, heading_box):
    """Find right-side expand arrows aligned with a 参考药品/推荐药品 heading (ImageView or Compose View)."""
    lw, lh = observation.logical_size
    ph = observation.physical_size[1]
    hy = (heading_box[1] + heading_box[3]) / 2
    hh = max(heading_box[3] - heading_box[1], 1)
    arrows = []
    for node in observation.nodes:
        if node.get("package") not in ("", observation.package):
            continue
        cls = node.get("class_name", "")
        nb = node["bounds"]
        if nb[0] <= lw * .70:
            continue
        is_img = cls.endswith("ImageView")
        is_compose_arrow = (
            cls.endswith(".View") and bool(node.get("clickable")) and not _label(node)
            and nb[2] - nb[0] <= lw * .18 and nb[3] - nb[1] <= lh * .10
        )
        if not (is_img or is_compose_arrow):
            continue
        if abs((nb[1] + nb[3]) / 2 * ph / lh - hy) < hh * 1.5:
            arrows.append(node)
    return arrows


def product_state(observation, viewport, pending=False, image_evidence=False, text_only_evidence=False):
    entries = [(line["text"], line["bounds"]) for line in _ocr(observation)]
    entries += [(_label(node), map_bounds(node["bounds"], observation.logical_size, observation.physical_size))
                for node in observation.nodes if node.get("package") in ("", observation.package)
                and _label(node) and 0 <= node["bounds"][0] < node["bounds"][2] <= observation.logical_size[0]
                and 0 <= node["bounds"][1] < node["bounds"][3] <= observation.logical_size[1]]
    entries += [(row["text"], row["bounds"]) for row in role_labels(observation, "products_entry")
                if re.fullmatch(PRODUCT_ENTRY, row["text"].strip())]
    entries += [("参考药品", row["bounds"]) for row in role_labels(observation, "products_header")]
    visible = [(text, box) for text, box in entries if viewport[1] <= (box[1] + box[3]) / 2 <= viewport[3]]
    if any(re.fullmatch(PRODUCT_ENTRY, text.strip()) for text, _ in visible):
        return {"present": True, "mode": "drawer", "complete": False, "reason": "expandable_product_list"}
    headings = [(text, box) for text, box in visible if re.fullmatch(PRODUCT_TITLE, text.strip())]
    if pending and not headings:
        headings = [("参考药品", (viewport[0], viewport[1], viewport[2], viewport[1]))]
    for text, box in headings:
        purchases = [candidate for other, candidate in visible
                     if ("去购买" in other or other.strip() == "购买")
                     and box[3] <= candidate[1] < box[3] + observation.physical_size[1] * .40]
        arrows = _product_header_arrows(observation, box)
        if arrows:
            return {"present": True, "mode": "drawer", "complete": False, "reason": "product_list_arrow"}
        image_boxes = _product_image_boxes(observation, (viewport[0], box[3], viewport[2], viewport[3]))
        images_ready = all(np.asarray(_image(observation.png).crop(candidate), dtype=np.float32).std(axis=(0, 1)).max() >= 12 for candidate in image_boxes)
        aligned = {normalized(other) for other, candidate in visible if box[3] < candidate[1] < box[3] + observation.physical_size[1] * .25
                   and abs(candidate[0] - box[0]) <= observation.physical_size[0] * .04
                   and other.strip() not in ("去购买", "参考药品", "推荐药品") and len(normalized(other)) >= 2}
        full_width_name = any(normalized(_label(node)) in aligned and node["bounds"][2] - node["bounds"][0] >= observation.logical_size[0] * .65
                              for node in observation.nodes if _label(node) and node.get("package") in ("", observation.package))
        pw, ph = observation.physical_size
        compact_text_card = False
        if not image_boxes and purchases:
            cta = min(purchases, key=lambda c: c[1])
            if cta[0] >= pw * .65:
                raw_fragments = []
                for other, candidate in visible:
                    norm_other = normalized(other)
                    if (not norm_other or len(norm_other) < 2
                            or other.strip() in ("去购买", "购买", "参考药品", "推荐药品")
                            or not (box[3] < candidate[1] < box[3] + ph * .25)
                            or candidate[0] < box[0] - pw * .02
                            or candidate[2] > cta[0] + pw * .02
                            or candidate[3] < cta[1] - ph * .04
                            or candidate[1] > cta[3] + ph * .05):
                        continue
                    raw_fragments.append(tuple(candidate))
                # Merge horizontal OCR fragments split by a centered floating scroll-to-bottom button.
                merged_rows: list[list[float]] = []
                for frag in sorted(raw_fragments, key=lambda c: (c[1], c[0])):
                    fh = max(1.0, frag[3] - frag[1])
                    placed = False
                    for row in merged_rows:
                        ov = min(row[3], frag[3]) - max(row[1], frag[1])
                        rh = max(1.0, row[3] - row[1])
                        if ov >= min(fh, rh) * .5:
                            row[0] = min(row[0], frag[0])
                            row[1] = min(row[1], frag[1])
                            row[2] = max(row[2], frag[2])
                            row[3] = max(row[3], frag[3])
                            placed = True
                            break
                    if not placed:
                        merged_rows.append([float(frag[0]), float(frag[1]), float(frag[2]), float(frag[3])])
                left_limit = min(box[0] + pw * .065, pw * .16)
                stacked = [r for r in sorted(merged_rows, key=lambda c: c[1]) if r[0] <= left_limit]
                if len(stacked) >= 2:
                    lefts = [r[0] for r in stacked]
                    widest = max(r[2] - r[0] for r in stacked)
                    rightmost = max(r[2] for r in stacked)
                    if (max(lefts) - min(lefts) <= pw * .025
                            and widest >= pw * .18
                            and rightmost >= pw * .28):
                        compact_text_card = True
        text_only = not image_boxes and (text_only_evidence or (len(aligned) >= 2 and full_width_name) or compact_text_card)
        card_anchors = purchases or [
            candidate for other, candidate in visible
            if box[3] <= candidate[1] < box[3] + observation.physical_size[1] * .40
            and candidate[3] <= viewport[3]
            and (re.search(r"参考价\s*\d|[¥￥]\s*\d", other.strip())
                 or re.fullmatch(r"处方药|非处方药|OTC|医保[甲乙丙]类", other.strip(), re.I))
        ]
        if not card_anchors:
            return {"present": True, "mode": "inline", "complete": False, "first_item_confirmed": False, "images_ready": images_ready,
                    "image_regions_checked": len(image_boxes), "text_only": text_only, "pending": True}
        last = max(candidate[3] for candidate in card_anchors)
        if image_boxes:
            last = max(last, max((candidate[3] for candidate in image_boxes
                                  if candidate[1] >= box[3] and candidate[3] <= viewport[3] and candidate[1] < last), default=last))
        item_seen = any(
            other.strip() not in ("参考药品", "推荐药品", "去购买", "购买")
            and not re.fullmatch(r"处方药|非处方药|OTC|医保[甲乙丙]类", other.strip(), re.I)
            and not re.match(r"^(?:参考价|[¥￥]|[0-9]+(?:\.[0-9]+)?\s*(?:mg|ml|g|片|粒|袋|支|盒)(?:\W|$))", other.strip(), re.I)
            and len(normalized(other)) >= 2 and box[3] < candidate[1] < last
            for other, candidate in visible
        )
        image_boxes = [candidate for candidate in image_boxes if candidate[3] <= last]
        ready = images_ready and (bool(image_boxes) or image_evidence or text_only)
        return {"present": True, "mode": "inline", "complete": item_seen and ready, "first_item_confirmed": item_seen, "images_ready": ready,
                "image_regions_checked": len(image_boxes), "text_only": text_only, "image_requirement": "none" if text_only else "loaded_images",
                "text_only_evidence": "full_width_name_and_description" if text_only else None, "pending": False}
    return {"present": False, "mode": "none", "complete": True, "first_item_confirmed": True, "end_confirmed": True, "images_ready": True, "seams_verified": True}


def _physical_labels(observation):
    labels = list(_ocr(observation))
    labels += [{"text": _label(node), "bounds": map_bounds(node["bounds"], observation.logical_size, observation.physical_size)}
               for node in observation.nodes if node.get("package") in ("", observation.package) and _label(node)
               and 0 <= node["bounds"][0] < node["bounds"][2] <= observation.logical_size[0]
               and 0 <= node["bounds"][1] < node["bounds"][3] <= observation.logical_size[1]]
    return labels


def drawer_state(observation):
    """Identify an overlay by its title and separate list below that title."""
    lw, lh = observation.logical_size
    w, h = observation.physical_size
    labels = _physical_labels(observation)
    headings = [line for line in labels if re.fullmatch(DRAWER_TITLE, _label(line))]
    headings += [{**row, "text": "参考药品"} for row in role_labels(observation, "products_header")]
    candidates = []
    for header in headings:
        hb = header["bounds"]
        for node in observation.nodes:
            is_list = node.get("scrollable") or node.get("class_name", "").endswith("RecyclerView")
            if node.get("package") not in ("", observation.package) or not is_list:
                continue
            nb = node["bounds"]
            if not (0 <= nb[0] < nb[2] <= lw and 0 <= nb[1] < nb[3] <= lh):
                continue
            box = map_bounds(nb, observation.logical_size, observation.physical_size)
            if (box[2] - box[0] >= w * .75 and box[3] >= h * .85 and box[3] - box[1] >= h * .22
                    and hb[3] - h * .025 <= box[1] <= hb[3] + h * .10 and hb[1] < h * .70):
                candidates.append((header, box))
    if not candidates:
        return None
    header, viewport = min(candidates, key=lambda pair: pair[1][1])
    hb = header["bounds"]
    panels = [map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
              for node in observation.nodes if node.get("package") in ("", observation.package)
              and 0 <= node["bounds"][0] < node["bounds"][2] <= lw
              and 0 <= node["bounds"][1] < node["bounds"][3] <= lh]
    panels = [box for box in panels if box[0] <= min(hb[0], viewport[0]) and box[2] >= max(hb[2], viewport[2])
              and 0 <= hb[1] - box[1] <= h * .10 and box[3] >= viewport[3]]
    panel = min(panels, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), default=None)
    panel_top = panel[1] if panel else hb[1]
    # A complete top card needs its name below the actual list boundary.
    names = [line for line in labels if viewport[0] <= line["bounds"][0] < line["bounds"][2] <= viewport[2]
             and viewport[1] < line["bounds"][1] < viewport[1] + h * .16
             and len(normalized(_label(line))) >= 2
             and not re.fullmatch(r"参考药品|推荐药品|全部药品|处方药|非处方药|OTC|医保[甲乙丙]类|去购买|购买|关闭|返回|拖动柄", _label(line), re.I)
             and not re.match(r"^(?:参考价|[¥￥]|[0-9]+(?:\.[0-9]+)?\s*(?:mg|ml|g|片|粒|袋|支|盒)(?:\W|$))", _label(line), re.I)]
    names.sort(key=lambda line: (line["bounds"][1], line["bounds"][0]))
    if len(names) > 1:
        photo_boxes = _product_image_boxes(observation, viewport, canvas_cards=True)
        if photo_boxes:
            non_photo = [
                line for line in names
                if not any(
                    pb[0] <= (line["bounds"][0] + line["bounds"][2]) / 2 <= pb[2]
                    and pb[1] <= (line["bounds"][1] + line["bounds"][3]) / 2 <= pb[3]
                    for pb in photo_boxes
                )
            ]
            if non_photo:
                names = non_photo
    fixed_modal_sheet = (
        "miniapp" in (observation.activity or "").lower()
        and normalized(_label(header)) == "全部药品"
        and viewport[3] - viewport[1] >= h * .40
    )
    return {"header": header, "viewport": viewport, "panel_top": panel_top,
            "expanded": (panel_top < h * .20 and viewport[3] - viewport[1] >= h * .60) or fixed_modal_sheet,
            "first_item": normalized(_label(names[0])) if names else None,
            "first_item_bounds": names[0]["bounds"] if names else None}


def _drawer_background_nodes(observation, viewport) -> set[tuple[str, tuple[int, int, int, int]]]:
    """Return (class_name, logical_bounds) keys present in XML strictly outside the drawer RecyclerView."""
    xml = getattr(observation, "xml", "") or ""
    if "RecyclerView" not in xml:
        return set()
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return set()
    lw, lh = observation.logical_size
    pw, ph = observation.physical_size
    inside_keys: set[tuple[str, tuple[int, int, int, int]]] = set()
    outside_keys: set[tuple[str, tuple[int, int, int, int]]] = set()
    matched_recycler = False

    def visit(element, inside=False):
        nonlocal matched_recycler
        attrs = element.attrib
        pkg = attrs.get("package", "")
        cls = attrs.get("class", "")
        match = re.fullmatch(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]", attrs.get("bounds", ""))
        raw = tuple(map(int, match.groups())) if match else None
        physical = None
        if raw and raw[0] < raw[2] and raw[1] < raw[3]:
            vis = (max(0, raw[0]), max(0, raw[1]), min(lw, raw[2]), min(lh, raw[3]))
            if vis[0] < vis[2] and vis[1] < vis[3]:
                physical = map_bounds(vis, (lw, lh), (pw, ph))
        own = (
            cls.endswith("RecyclerView")
            and physical is not None
            and tuple(physical) == tuple(viewport)
            and pkg in ("", observation.package)
        )
        if own:
            matched_recycler = True
        in_drawer = inside or own
        if raw is not None and pkg in ("", observation.package):
            (inside_keys if in_drawer else outside_keys).add((cls, raw))
        for child in element:
            visit(child, in_drawer)

    visit(root)
    return (outside_keys - inside_keys) if matched_recycler else set()


def _product_image_boxes(observation, viewport, *, canvas_cards=False):
    """ImageView or unlabelled square Compose leaf regions, in physical pixels."""
    w, h = observation.logical_size
    background_nodes = _drawer_background_nodes(observation, viewport) if canvas_cards else set()
    candidates = set()
    for node in observation.nodes:
        if node.get("package") not in ("", observation.package) or _label(node):
            continue
        box = node["bounds"]
        if (background_nodes and not node.get("layout_hint")
                and (node.get("class_name", ""), tuple(box)) in background_nodes):
            continue
        bw, bh = box[2] - box[0], box[3] - box[1]
        if not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h and w * .075 <= bw <= w * (.5 if node.get("layout_hint") else .40) and .6 <= bw / max(bh, 1) <= 1.7):
            continue
        cls = node.get("class_name", "")
        image_class = cls.endswith("ImageView")
        view_group_leaf = (
            cls == "android.view.ViewGroup"
            and .85 <= bw / max(bh, 1) <= 1.2
            and not any(
                child is not node and child.get("package") in ("", observation.package)
                and box[0] <= child["bounds"][0] < child["bounds"][2] <= box[2]
                and box[1] <= child["bounds"][1] < child["bounds"][3] <= box[3]
                and tuple(child["bounds"]) != tuple(box)
                for child in observation.nodes
            )
        )
        if not image_class and not cls.endswith(".View") and not view_group_leaf:
            continue
        if any(_label(child) and box[0] <= child["bounds"][0] < child["bounds"][2] <= box[2]
               and box[1] <= child["bounds"][1] < child["bounds"][3] <= box[3] for child in observation.nodes):
            continue
        physical = map_bounds(box, observation.logical_size, observation.physical_size)
        if view_group_leaf and any(
            re.fullmatch(r"去?购买|药物指南|查看说明书", _label(line))
            and physical[0] <= (line["bounds"][0] + line["bounds"][2]) / 2 <= physical[2]
            and physical[1] <= (line["bounds"][1] + line["bounds"][3]) / 2 <= physical[3]
            for line in _ocr(observation)
        ):
            continue
        if (viewport[0] <= physical[0] < physical[2] <= viewport[2]
                and viewport[1] <= physical[1] < physical[3] <= viewport[3]):
            candidates.add(tuple(physical))
    if canvas_cards:
        # Some pages draw medicine photos directly inside card containers.
        labels = _ocr(observation)
        pw, ph = observation.physical_size
        lists = [map_bounds(node["bounds"], observation.logical_size, observation.physical_size)
                 for node in observation.nodes if node.get("package") in ("", observation.package)
                 and node.get("class_name", "").endswith("RecyclerView")
                 and 0 <= node["bounds"][0] < node["bounds"][2] <= w
                 and 0 <= node["bounds"][1] < node["bounds"][3] <= h]
        # Restrict the clipping check to horizontal descendants of this drawer,
        # including a one-card row that Android marks as non-scrollable.
        horizontal_rows = product_carousels(observation, viewport, include_static=True) if lists else []
        card_boxes = []
        for node in observation.nodes:
            if node.get("package") not in ("", observation.package) or node.get("class_name") != "android.widget.FrameLayout":
                continue
            nb = node["bounds"]
            if not (0 <= nb[0] < nb[2] <= w and 0 <= nb[1] < nb[3] <= h):
                continue
            box = map_bounds(nb, observation.logical_size, observation.physical_size)
            bw, bh = box[2] - box[0], box[3] - box[1]
            if (bw >= pw * .75 and ph * .08 <= bh <= ph * .25
                    and viewport[0] <= box[0] < box[2] <= viewport[2] and viewport[1] <= box[1] < box[3] <= viewport[3]
                    and any(area[0] <= box[0] and box[2] <= area[2] and area[1] <= box[1] < box[3] <= area[3] for area in lists)):
                # A clipped carousel row can be as short as a compact list item.
                # Its centre is not a photo. Use the actual card/photo evidence below.
                if ((box[1] == viewport[1] or box[3] == viewport[3])
                        and any(box[0] <= l < r <= box[2] and box[1] <= t < b <= box[3] and r - l >= bw * .8
                                for l, t, r, b in horizontal_rows)):
                    continue
                card_boxes.append(box)
        interior_heights = [box[3] - box[1] for box in card_boxes
                            if box[1] > viewport[1] + ph * .005 and box[3] < viewport[3] - ph * .005]
        edge_min = min(ph * .12, min(interior_heights) * .92) if interior_heights else ph * .12
        for box in card_boxes:
            bw, bh = box[2] - box[0], box[3] - box[1]
            if bh < edge_min and (box[1] <= viewport[1] + ph * .005 or box[3] >= viewport[3] - ph * .005):
                continue
            side = min(round(bh * .5), round(pw * .18))
            left = box[0] + round(bw * .03)
            top = box[1] + (bh - side) // 2
            candidates.add((left, top, left + side, top + side))
        # Douyin cards use the repeated name and CTA to bound a larger photo.
        homoglyphs = str.maketrans("奧膠腸顆劑藥黴浴", "奥胶肠颗剂药霉溶")

        def _fold(value):
            return normalized(value).translate(homoglyphs)

        for node in observation.nodes:
            if node.get("package") not in ("", observation.package) or _label(node) or node.get("class_name") != "android.view.ViewGroup":
                continue
            nb = node["bounds"]
            if background_nodes and (node.get("class_name", ""), tuple(nb)) in background_nodes:
                continue
            if not (0 <= nb[0] < nb[2] <= w and 0 <= nb[1] < nb[3] <= h):
                continue
            box = map_bounds(nb, observation.logical_size, observation.physical_size)
            bw, bh = box[2] - box[0], box[3] - box[1]
            if not (pw * .15 <= bw <= pw * .5 and .35 <= bw / max(bh, 1) <= .85
                    and viewport[0] <= box[0] < box[2] <= viewport[2] and viewport[1] <= box[1] < box[3] <= viewport[3]):
                continue
            names = [line for line in labels if 0 <= box[1] - line["bounds"][3] <= ph * .06
                     and len(normalized(_label(line))) >= 2]
            inside = sorted([line for line in observation.texts if line.get("confidence", 0) >= .50
                             and box[0] <= line["bounds"][0] < line["bounds"][2] <= box[2]
                             and box[1] + bh * .35 <= line["bounds"][1] < line["bounds"][3] <= box[1] + bh * .85],
                            key=lambda line: (line["bounds"][1], line["bounds"][0]))
            buttons = [line for line in labels if re.fullmatch(r"查看说明书|药物指南", _label(line))
                       and box[0] <= line["bounds"][0] < line["bounds"][2] <= box[2]
                       and box[1] + bh * .65 <= line["bounds"][1] < line["bounds"][3] <= box[3]]
            matched_card = False
            for name in names:
                repeats, expected = [], _fold(_label(name))
                for index, line in enumerate(inside):
                    if line.get("confidence", 0) < .78:
                        continue
                    combined, previous = "", None
                    for part in inside[index:]:
                        if previous and (part["bounds"][1] - previous["bounds"][3] > ph * .016
                                         or abs(part["bounds"][0] - line["bounds"][0]) > pw * .025):
                            break
                        combined += _fold(_label(part))
                        exact_or_ellipsis = (
                            combined == expected
                            or (_label(part).rstrip().endswith(("...", "…")) and expected.startswith(combined))
                        )
                        fuzzy_cjk = (
                            len(expected) >= 4
                            and abs(len(combined) - len(expected)) <= 1
                            and SequenceMatcher(None, combined, expected).ratio() >= .78
                        )
                        if exact_or_ellipsis or fuzzy_cjk:
                            repeats.append(line)
                            break
                        if not expected.startswith(combined) and len(combined) >= len(expected) + 1:
                            break
                        previous = part
                for repeated in repeats:
                    valid_buttons = [btn for btn in buttons if repeated["bounds"][3] < btn["bounds"][1]]
                    photo_bottom = repeated["bounds"][1] - bw * .02
                    if valid_buttons and .6 <= bw / max(photo_bottom - box[1], 1) <= 1.7:
                        candidates.add((box[0], box[1], box[2], int(photo_bottom)))
                        matched_card = True
            if not matched_card and buttons and box[1] - viewport[1] <= ph * .05:
                # Top card whose section heading scrolled above the drawer header:
                # use the left-aligned card title between the square photo and CTA.
                btn_top = min(btn["bounds"][1] for btn in buttons)
                titles = [
                    line for line in inside
                    if line.get("confidence", 0) >= .78
                    and box[1] + bh * .42 <= line["bounds"][1] <= btn_top - bh * .12
                    and line["bounds"][0] - box[0] <= bw * .15
                    and len(normalized(_label(line))) >= 2
                ]
                if titles:
                    photo_bottom = titles[0]["bounds"][1] - bw * .02
                    if .6 <= bw / max(photo_bottom - box[1], 1) <= 1.7:
                        candidates.add((box[0], box[1], box[2], int(photo_bottom)))
    return sorted(candidates, key=lambda box: (box[1], box[0]))


def product_image_evidence(observation, viewport):
    boxes = _product_image_boxes(observation, viewport, canvas_cards=True)
    loading = any(re.search(r"加载中|加载失败|重新加载|点击重试", _label(line)) and viewport[1] <= line["bounds"][1] < viewport[3]
                  for line in _physical_labels(observation))
    image = _image(observation.png)
    missing = []
    for box in boxes:
        pixels = np.asarray(image.crop(box), dtype=np.float32)
        h, w = pixels.shape[:2]
        interior = pixels[round(h * .10):round(h * .90), round(w * .10):round(w * .90)]
        if not interior.size or interior.std(axis=(0, 1)).max() < 12:
            missing.append(box)
    return {"ready": bool(boxes) and not loading and not missing, "regions": boxes,
            "loading_indicator": loading, "unready_regions": missing}


def _product_images_ready(observation, viewport):
    evidence = product_image_evidence(observation, viewport)
    return evidence["ready"], evidence["regions"]


def _answer_content_visible(observation, viewport, question):
    expected = normalized(question)
    question_box = question_bubble(observation, question, viewport) if expected else None
    content_top = question_box["bounds"][3] if question_box else viewport[1]
    for line in _physical_labels(observation):
        text, box = _label(line), line["bounds"]
        value = normalized(text)
        if not content_top <= box[1] < box[3] <= viewport[3] or len(value) < 6 or value in expected:
            continue
        if (re.match(r"^(?:小荷AI医生|AI回答仅供参考|AI生成|本回答由AI生成|内容由\s*AI\s*生成|豆包|嗨[，,]我是豆包|嗨\s+.*Kimi|和\s*Kimi\s*聊天的人太多了|订阅会员可进入优先队列|尽管问|有什么我能帮你的吗|为你推荐|停止生成|停止回答|正在思考|思考中|生成中|正在生成|加载中|联网搜索中|你还可以问|猜你想问|搜索\s*\d+\s*个关键词)", text, re.I)
                or re.fullmatch(r"(?:发送消息|发消息或按住说话[…\.]*|按住说话|输入问题|输入消息|开启新会话|新会话|报告解读|立即下载|打开APP|[\+＋]?看病报销|拍患处|拍报告|拍药品|免费咨询|参考药品|推荐药品|对话|AI\s*创作|拍题答疑|出行用豆包|升级订阅|新建项目|3D\s*Make|PPT|集群|快速|进阶|Kimi|引用)", text, re.I)
                or is_session_divider_label(text)
                or re.fullmatch(TITLE, re.sub(r"\s+", "", text)) or value.isdigit()):
            continue
        if re.search(r"[A-Za-z\u4e00-\u9fff]", text):
            return True
    return False


def network_error_visible(observation):
    labels = [_label(line) for line in _physical_labels(observation)]
    return any(re.fullmatch(r"网络不稳定[，,]?请重试", text) for text in labels) and "重试" in labels


def _visible_products_entry(observation, viewport):
    """Return only a genuine visible all/more-medicines label, never a role alias."""
    candidates = [line for line in _physical_labels(observation)
                  if re.fullmatch(PRODUCT_ENTRY, _label(line))
                  and viewport[0] <= line["bounds"][0] < line["bounds"][2] <= viewport[2]
                  and viewport[1] < line["bounds"][1] < line["bounds"][3] < viewport[3]]
    unique = []
    for line in candidates:
        box = line["bounds"]
        if not any(abs(box[0] - other["bounds"][0]) < observation.physical_size[0] * .04
                   and abs(box[1] - other["bounds"][1]) < observation.physical_size[1] * .02
                   for other in unique):
            unique.append(line)
    return unique[0] if len(unique) == 1 else None
