"""Zero-extra-OCR capture-time structured extraction for collected GEO runs.

Extracts answer body text, expanded citations/sheets, and structured drug cards
directly from the XML hierarchy and RapidOCR lines already persisted in each
step's `observation.json` during normal collection.  Never triggers network calls
or external models; optional local CPU OCR fallback can be enabled explicitly
when historical frames lack saved OCR text.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from .platforms import PLATFORMS
from .storage import read_json

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_PUA_ONLY_RE = re.compile(r"^[\ue000-\uf8ff\s]+$")
_WHITESPACE_RE = re.compile(r"\s+")
_NORM_DEDUPE_RE = re.compile(r"[\s·・\.…\-—_:：,，。!！?？()（）\[\]【】]+")
_CLOCK_RE = re.compile(r"^\d{1,2}:\d{2}(?:\s+.*)?$")
_NUMBERED_CITATION_RE = re.compile(r"^(\d{1,2})\s*[.、．]\s*(.*)$")
_CITATION_HEADER_RE = re.compile(r"^参考(?:了)?\s*\d+\s*篇.*|^参考(?:资料|来源|文献)(?:\s*[（(]\d+[)）])?$|^引用来源(?:\s*\d+)?$|^搜索全网\s*\d+\s*篇资料$")
_CITATION_COUNT_RE = re.compile(r"(?:参考(?:了)?\s*(\d+)\s*篇(?:[^0-9]+(\d+)\s*篇)?|参考(?:资料|来源|文献)\s*[（(](\d+)[)）]|引用来源\s*(\d+))")
_PRODUCT_HEADING_RE = re.compile(r"^(?:参考|推荐|全部)药品(?:\s*[（(]?[0-9]+(?:种|个|款)[)）]?)?$")
_PRODUCT_CTA_RE = re.compile(r"^(?:去?购买|药物指南|查看说明书|查看全部药品|全部药品|更多药品)$")
_TAG_RE = re.compile(r"^(?:医保[甲乙丙]类|原研药|国家基药|处方药|非处方药|OTC|权威论著|指南|药监局|人卫社|科普)$", re.I)
_PRICE_RE = re.compile(r"(?:参考价\s*[\d\.~\-]+(?:元)?|[¥￥]\s*[\d\.]+)")
_SPEC_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:mg|ml|g|克|毫克|毫升|片|粒|袋|支|盒|瓶|%|μg|ug|iu)", re.I)
_CHROME_EXACT = {
    "小荷AI医生",
    "AI医生",
    "千问",
    "豆包",
    "Kimi",
    "文心助手",
    "百度文心助手",
    "文心健康管家",
    "内容由AI生成",
    "内容由 AI 生成",
    "尽管问，带图也行",
    "尽管问，或做个任务...",
    "升级订阅",
    "新建项目",
    "3D Make",
    "PPT",
    "集群",
    "快速",
    "进阶",
    "引用",
    "重新发送",
    "使用工具",
    "百度健康",
    "health_icon",
    "问真人医生",
    "拍视频",
    "答题得现金",
    "涨知识领福利",
    "对话",
    "AI生视频",
    "双12问文心",
    "拍题答疑",
    "问我问题或按住说话",
    "发消息或按住说话...",
    "发消息或按住说话",
    "shareNew",
    "more",
    "butlerIcon",
    "1条新内容",
    "表格",
    "tableCopy",
    "tablePreview",
    "•",
    "确定",
    "下拉加载历史对话",
    "重答",
    "听",
    "不选择咨询人",
    "不选择咨询人，随便聊聊",
    "本人",
    "本人，新增咨询人档案",
    "新建咨询人",
    "输入问题 或 按住说话",
    "输入问题或按住说话",
    "发送消息",
    "按住说话",
    "报告解读",
    "拍患处",
    "拍药品",
    "就医推荐",
    "复制",
    "语音播报",
    "点赞",
    "点踩",
    "分享",
    "有用",
    "历史记录",
    "开启新会话",
    "语音通话",
    "关闭",
    "更多",
    "点击退出小程序",
    "打开APP",
    "看病报销",
    "+看病报销",
    "结合历史对话 >",
    "参考药品",
    "推荐药品",
    "全部药品",
    "查看全部药品",
    "药物指南",
    "查看说明书",
    "购买",
    "去购买",
    "X",
    "×",
    "←",
    ">",
}
_CHROME_PREFIXES = (
    "AI生成非医疗诊断",
    "AI生成仅供参考",
    "本回答由AI生成",
    "以上内容由AI生成",
    "内容由 AI 生成",
    "尽管问",
    "和Kimi聊天的人太多了",
    "在这里查看",
    "已开始新会话",
    "已开始新对话",
)
_CITATION_TAG_RE = re.compile(r"^(?:人卫社|药监局|权威论著|临床指南|指南|科普|期刊|共识|百科|医学文献|说明书|药品说明书)$")
_FOLLOWUP_PROMPT_RE = re.compile(r"^以上来自小荷医典问答")


def normalize_question(text: str) -> str:
    cleaned = _ZERO_WIDTH_RE.sub("", str(text or ""))
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def make_unique_key(entry: str, question: str, category: str = "") -> str:
    norm_entry = normalize_question(entry)
    norm_q = normalize_question(question)
    norm_cat = normalize_question(category)
    if norm_cat:
        return f"{norm_cat}|{norm_entry}|{norm_q}"
    return f"{norm_entry}|{norm_q}"


def _norm_dedupe(text: str) -> str:
    cleaned = _ZERO_WIDTH_RE.sub("", str(text or ""))
    return _NORM_DEDUPE_RE.sub("", cleaned).casefold()


def _is_chrome(text: str) -> bool:
    stripped = normalize_question(text)
    if not stripped:
        return True
    if _PUA_ONLY_RE.fullmatch(stripped):
        return True
    if stripped.startswith(("new_guide_", "SourceCapHeader", "vita_groupIcon")):
        return True
    if stripped in _CHROME_EXACT:
        return True
    if _CLOCK_RE.match(stripped) and len(stripped) <= 18:
        return True
    if any(stripped.startswith(prefix) for prefix in _CHROME_PREFIXES):
        return True
    if re.fullmatch(r"\d{1,3}%?", stripped) and len(stripped) <= 4:
        return True
    if re.fullmatch(r"[54]G[A-Za-z0-9]*", stripped):
        return True
    return False


def _load_step_observation(step_dir: Path, *, ocr_fallback: bool = False, ocr_engine: list[Any] | None = None) -> dict[str, Any] | None:
    obs_file = step_dir / "observation.json"
    if not obs_file.is_file():
        return None
    try:
        obs = read_json(obs_file)
    except (OSError, ValueError):
        return None
    if not isinstance(obs, dict):
        return None
    if ocr_fallback and not obs.get("texts"):
        png = step_dir / "screen.png"
        if png.is_file():
            obs = dict(obs)
            obs["texts"] = _run_local_ocr(png, ocr_engine)
            obs["_ocr_fallback_used"] = True
    return obs


def _run_local_ocr(png: Path, holder: list[Any] | None = None) -> list[dict[str, Any]]:
    from PIL import Image
    import numpy as np
    from rapidocr import RapidOCR
    from .device import rapidocr_params

    engine = holder[0] if holder else None
    if engine is None:
        try:
            engine = RapidOCR(params=rapidocr_params())
        except TypeError:
            engine = RapidOCR()
        if holder is not None:
            holder.append(engine)
    arr = np.asarray(Image.open(png).convert("RGB"))
    res = engine(arr, use_det=True, use_cls=False, use_rec=True, text_score=0.5)
    boxes = getattr(res, "boxes", None)
    txts = getattr(res, "txts", None)
    scores = getattr(res, "scores", None)
    items: list[dict[str, Any]] = []
    if boxes is None or txts is None:
        return items
    for idx, txt in enumerate(txts):
        box = boxes[idx]
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        conf = float(scores[idx]) if scores is not None and idx < len(scores) else 0.9
        items.append({
            "text": str(txt),
            "confidence": conf,
            "bounds": [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))],
        })
    return items


def _step_sort_key(path: Path) -> tuple[int, str]:
    m = re.match(r"^(\d+)-", path.name)
    return (int(m.group(1)) if m else 999999, path.name)


def _find_capture_dir(debug_dir: Path, answer: dict[str, Any] | None) -> Path | None:
    if isinstance(answer, dict):
        for key in ("frame_files",):
            files = answer.get(key)
            if isinstance(files, list) and files:
                candidate = Path(files[0]).parent
                if candidate.is_dir():
                    return candidate
        products = answer.get("products")
        if isinstance(products, dict):
            pfiles = products.get("frame_files")
            if isinstance(pfiles, list) and pfiles:
                candidate = Path(pfiles[0]).parent
                if candidate.is_dir():
                    return candidate
    if not debug_dir.is_dir():
        return None
    candidates = sorted(
        (p for p in debug_dir.iterdir() if p.is_dir() and p.name.startswith("capture-")),
        key=lambda p: ((p / "capture.json").is_file(), p.stat().st_mtime),
        reverse=True,
    )
    return candidates[0] if candidates else None


def _box_contains(outer: list[int], inner: list[int]) -> bool:
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


def _xml_leaf_text_nodes(
    obs: dict[str, Any],
    viewport: list[float] | tuple[float, ...] | None = None,
) -> list[dict[str, Any]]:
    """Return non-empty leaf XML text nodes within viewport, avoiding parent/child duplicates."""
    lw, lh = obs.get("logical_size") or obs.get("physical_size") or [1080, 2400]
    pw, ph = obs.get("physical_size") or [lw, lh]
    sx, sy = (pw / max(lw, 1)), (ph / max(lh, 1))
    raw: list[dict[str, Any]] = []
    for node in obs.get("nodes", []):
        txt = normalize_question(node.get("text") or "")
        b = node.get("bounds")
        if not txt or not isinstance(b, list) or len(b) != 4:
            continue
        if b[2] <= b[0] or b[3] <= b[1]:
            continue
        pb = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
        if viewport is not None:
            cy = (pb[1] + pb[3]) / 2
            if cy < viewport[1] - 4 or cy > viewport[3] + 4:
                continue
        raw.append({"text": txt, "bounds": b, "pbounds": pb, "node": node})

    # Drop container nodes whose bounds strictly wrap a smaller text node with overlapping content
    # (or known layout/WebView wrappers). Disjoint sibling overlays (e.g. collapsed WebView tool drawers
    # or inline bold View spans) are preserved.
    leaves: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        b = item["bounds"]
        area = (b[2] - b[0]) * (b[3] - b[1])
        cls = str(item["node"].get("class_name") or "")
        item_norm = _norm_dedupe(item["text"])
        is_container_cls = cls.endswith(("Layout", "ViewGroup", "RecyclerView", "ScrollView", "WebView"))
        is_container = False
        for j, other in enumerate(raw):
            if i == j:
                continue
            ob = other["bounds"]
            oarea = (ob[2] - ob[0]) * (ob[3] - ob[1])
            if oarea < area and _box_contains(b, ob):
                other_norm = _norm_dedupe(other["text"])
                if is_container_cls or (other_norm and item_norm and other_norm in item_norm):
                    is_container = True
                    break
        if not is_container:
            leaves.append(item)
    # Deduplicate identical bounds + text (common in WebView accessibility trees).
    deduped: list[dict[str, Any]] = []
    seen: set[tuple[tuple[int, ...], str]] = set()
    for item in sorted(leaves, key=lambda x: (x["bounds"][1], x["bounds"][0])):
        key = (tuple(item["bounds"]), item["text"])
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def _parse_product_card_lines(lines: list[str], *, rank: int) -> dict[str, Any] | None:
    cleaned = [normalize_question(line) for line in lines if normalize_question(line)]
    cleaned = [line for line in cleaned if not _PRODUCT_CTA_RE.fullmatch(line)]
    if not cleaned:
        return None
    title = cleaned[0]
    if len(_norm_dedupe(title)) < 2:
        return None
    rest = cleaned[1:]
    brand, generic = "", title
    if re.search(r"[·・]", title):
        parts = re.split(r"[·・]", title, maxsplit=1)
        brand, generic = parts[0].strip(), parts[1].strip()
    price = ""
    tags: list[str] = []
    spec = ""
    for item in rest:
        if not price and _PRICE_RE.search(item):
            price = item
        elif _TAG_RE.fullmatch(item):
            if item not in tags:
                tags.append(item)
        elif not spec and (_SPEC_RE.search(item) or len(item) <= 32):
            spec = item
    return {
        "rank": rank,
        "raw_title": title,
        "brand": brand,
        "generic_name": generic,
        "spec": spec,
        "price": price,
        "tags": tags,
        "truncated": title.rstrip().endswith(("...", "…")),
    }


def _merge_card(existing: dict[str, Any], incoming: dict[str, Any]) -> None:
    if existing.get("truncated") and not incoming.get("truncated") and len(incoming["raw_title"]) > len(existing["raw_title"]):
        existing["raw_title"] = incoming["raw_title"]
        existing["brand"] = incoming["brand"]
        existing["generic_name"] = incoming["generic_name"]
        existing["truncated"] = False
    if not existing.get("spec") and incoming.get("spec"):
        existing["spec"] = incoming["spec"]
    if not existing.get("price") and incoming.get("price"):
        existing["price"] = incoming["price"]
    for tag in incoming.get("tags", []):
        if tag not in existing["tags"]:
            existing["tags"].append(tag)


def _extract_drawer_cards(
    product_steps: list[dict[str, Any]],
    drawer_viewport: list[int] | None,
) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}
    for obs in product_steps:
        pw, ph = obs.get("physical_size") or obs.get("logical_size") or [1080, 2400]
        lw, lh = obs.get("logical_size") or [pw, ph]
        sx, sy = pw / max(lw, 1), ph / max(lh, 1)
        vp = drawer_viewport or [0, int(ph * 0.12), pw, int(ph * 0.98)]

        # Collect FrameLayout card containers inside the drawer viewport.
        raw_boxes: list[list[float]] = []
        for node in obs.get("nodes", []):
            if node.get("class_name") != "android.widget.FrameLayout":
                continue
            b = node.get("bounds")
            if not isinstance(b, list) or len(b) != 4:
                continue
            pb = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
            bw, bh = pb[2] - pb[0], pb[3] - pb[1]
            if bw >= pw * 0.72 and ph * 0.06 <= bh <= ph * 0.28 and pb[1] >= vp[1] - 8 and pb[3] <= vp[3] + 24:
                raw_boxes.append(pb)

        if raw_boxes:
            heights = sorted(b[3] - b[1] for b in raw_boxes)
            ref_h = heights[len(heights) // 2]
            card_boxes = [b for b in raw_boxes if (b[3] - b[1]) >= ref_h * 0.72]
            card_boxes.sort(key=lambda b: b[1])
            ocr_lines = obs.get("texts") or []
            xml_leaves = _xml_leaf_text_nodes(obs, vp)
            for cb in card_boxes:
                cb_w = cb[2] - cb[0]
                x_cut = cb[0] + cb_w * 0.18
                x_max = cb[2] - cb_w * 0.10
                # Prefer XML if this card has >= 1 non-CTA XML leaf; otherwise capture-time OCR.
                xml_hits = [
                    (item["pbounds"][1], item["pbounds"][0], item["text"])
                    for item in xml_leaves
                    if cb[1] <= (item["pbounds"][1] + item["pbounds"][3]) / 2 <= cb[3]
                    and item["pbounds"][0] >= x_cut
                    and (item["pbounds"][0] + item["pbounds"][2]) / 2 <= x_max
                    and not _PRODUCT_CTA_RE.fullmatch(item["text"])
                ]
                if xml_hits:
                    chosen = sorted(xml_hits)
                else:
                    ocr_hits = []
                    for item in ocr_lines:
                        tb = item.get("bounds")
                        txt = normalize_question(item.get("text") or "")
                        if not txt or not isinstance(tb, list) or len(tb) != 4:
                            continue
                        if _PRODUCT_CTA_RE.fullmatch(txt):
                            continue
                        cy = (tb[1] + tb[3]) / 2
                        cx = (tb[0] + tb[2]) / 2
                        if cb[1] <= cy <= cb[3] and tb[0] >= x_cut and cx <= x_max:
                            ocr_hits.append((tb[1], tb[0], txt))
                    chosen = sorted(ocr_hits)
                parsed = _parse_product_card_lines([x[2] for x in chosen], rank=len(cards) + 1)
                if not parsed:
                    continue
                key = _norm_dedupe(parsed["raw_title"])
                if key in by_key:
                    _merge_card(by_key[key], parsed)
                else:
                    by_key[key] = parsed
                    cards.append(parsed)
        else:
            # Fallback when drawer doesn't expose FrameLayout cards: group right-column OCR by vertical gaps.
            x_cut = pw * 0.20
            x_max = pw * 0.88
            rows: list[tuple[int, int, str]] = []
            for item in obs.get("texts") or []:
                tb = item.get("bounds")
                txt = normalize_question(item.get("text") or "")
                if not txt or not isinstance(tb, list) or len(tb) != 4:
                    continue
                if _PRODUCT_CTA_RE.fullmatch(txt) or _PRODUCT_HEADING_RE.fullmatch(txt) or _is_chrome(txt):
                    continue
                cy = (tb[1] + tb[3]) / 2
                if vp[1] <= cy <= vp[3] and tb[0] >= x_cut and (tb[0] + tb[2]) / 2 <= x_max:
                    rows.append((tb[1], tb[0], txt))
            rows.sort()
            groups: list[list[tuple[int, int, str]]] = []
            for row in rows:
                if not groups or row[0] - groups[-1][-1][0] > ph * 0.045:
                    groups.append([row])
                else:
                    groups[-1].append(row)
            for grp in groups:
                parsed = _parse_product_card_lines([x[2] for x in grp], rank=len(cards) + 1)
                if not parsed:
                    continue
                key = _norm_dedupe(parsed["raw_title"])
                if key in by_key:
                    _merge_card(by_key[key], parsed)
                else:
                    by_key[key] = parsed
                    cards.append(parsed)

    for idx, card in enumerate(cards, 1):
        card["rank"] = idx
    return cards


def _extract_baidu_shop_cards(xml_leaves: list[dict[str, Any]], pw: float, ph: float) -> list[dict[str, Any]]:
    """Extract Baidu Wenxin inline pharmacy shopping cards (right-of-thumbnail title + ￥price + sales/store)."""
    right_nodes = [
        item for item in xml_leaves
        if item["pbounds"][0] >= pw * 0.25 and item["pbounds"][2] <= pw * 0.98
    ]
    # Anchor each card on its currency symbol ('￥' / '¥') that is followed by a positive price number on the same row.
    price_anchors: list[tuple[float, float, str]] = []
    for item in right_nodes:
        txt = item["text"]
        if txt not in {"￥", "¥"} and not re.fullmatch(r"[￥¥]\s*\d+(?:\.\d+)?", txt):
            continue
        pb = item["pbounds"]
        cy = (pb[1] + pb[3]) / 2
        if txt in {"￥", "¥"}:
            parts = sorted(
                (
                    (other["pbounds"][0], other["text"])
                    for other in right_nodes
                    if other["pbounds"][0] >= pb[2] - pw * 0.02
                    and other["pbounds"][0] <= pb[2] + pw * 0.16
                    and abs(((other["pbounds"][1] + other["pbounds"][3]) / 2) - cy) <= ph * 0.018
                    and re.fullmatch(r"\d+|\.\d+|\d+\.\d+", other["text"])
                ),
                key=lambda pair: pair[0],
            )
            price_str = ("¥" + "".join(p for _, p in parts)) if parts else ""
        else:
            price_str = "¥" + re.sub(r"^[￥¥]\s*", "", txt)
        if not price_str or re.fullmatch(r"¥0+(?:\.0+)?", price_str):
            # Skip '免费咨询 ¥0' doctor cards.
            continue
        price_anchors.append((pb[1], pb[3], price_str))

    if not price_anchors:
        return []
    price_anchors.sort(key=lambda x: x[0])
    cards: list[dict[str, Any]] = []
    for idx, (py1, py2, price_str) in enumerate(price_anchors):
        prev_y = price_anchors[idx - 1][1] if idx > 0 else py1 - ph * 0.08
        next_y = price_anchors[idx + 1][0] if idx + 1 < len(price_anchors) else py2 + ph * 0.12
        # Title sits directly above the price row (within ~6% screen height).
        title_candidates = [
            item for item in right_nodes
            if max(prev_y, py1 - ph * 0.065) <= item["pbounds"][1] < py1
            and len(_norm_dedupe(item["text"])) >= 4
            and not re.match(r"^(?:已售|满\d|假一赔十|免费咨询|去咨询)", item["text"])
        ]
        if not title_candidates:
            continue
        title_item = max(title_candidates, key=lambda x: x["pbounds"][1])
        raw_title = title_item["text"]
        # Sales / promo tags + store name sit directly below the price row.
        below = [
            item for item in right_nodes
            if py2 - 4 <= item["pbounds"][1] <= min(next_y - ph * 0.025, py2 + ph * 0.10)
            and item["text"] not in {"展开", "收起"}
            and not _is_chrome(item["text"])
        ]
        # Require at least one e-commerce cue (sales/promo/pharmacy/store) so prose prices never false-trigger.
        has_ecom_cue = any(
            re.search(r"已售|大药房|旗舰店|药房|药店|医药|满\d|假一赔十|官旗|正品", item["text"])
            for item in [*below, title_item]
        )
        if not has_ecom_cue:
            continue
        tags: list[str] = []
        store = ""
        for item in sorted(below, key=lambda x: (x["pbounds"][1], x["pbounds"][0])):
            t = item["text"]
            if re.match(r"^(?:已售|假一赔十|满\d|包邮|正品|官方|先用后付)", t):
                if t not in tags:
                    tags.append(t)
            elif not store and len(t) >= 3:
                store = t
        brand = ""
        generic = raw_title
        bm = re.match(r"^[\[【]([^\]】]{1,20})[\]】]\s*(.+)$", raw_title)
        if bm:
            brand = bm.group(1).strip()
            generic = bm.group(2).strip()
        spec_m = _SPEC_RE.search(raw_title)
        spec = spec_m.group(0).strip() if spec_m else ""
        cards.append({
            "rank": len(cards) + 1,
            "brand": brand,
            "generic_name": generic,
            "raw_title": raw_title,
            "spec": spec,
            "price": price_str,
            "tags": tags,
            "summary": store,
        })
    return cards


def _extract_inline_cards(body_steps: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float | None]:
    """Extract inline 参考药品/推荐药品 cards (XML horizontal carousel or OCR vertical rows)."""
    cards: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}
    heading_y_seen: float | None = None

    for obs in body_steps:
        pw, ph = obs.get("physical_size") or obs.get("logical_size") or [1080, 2400]
        lw, lh = obs.get("logical_size") or [pw, ph]
        sx, sy = pw / max(lw, 1), ph / max(lh, 1)

        xml_leaves = _xml_leaf_text_nodes(obs)
        # 1) Check XML horizontal carousel (e.g. Xiaohe 3.6.0).
        xml_heading = next((item for item in xml_leaves if _PRODUCT_HEADING_RE.fullmatch(item["text"])), None)
        if xml_heading is not None:
            y_top = xml_heading["pbounds"][3]
            heading_y_seen = y_top
            guides = [
                item for item in xml_leaves
                if _PRODUCT_CTA_RE.fullmatch(item["text"]) and item["pbounds"][1] > y_top
            ]
            if guides:
                y_bot = max(g["pbounds"][3] for g in guides)
                card_nodes = [
                    item for item in xml_leaves
                    if y_top < item["pbounds"][1] < y_bot
                    and not _PRODUCT_CTA_RE.fullmatch(item["text"])
                    and not _is_chrome(item["text"])
                ]
                # Cluster by X-overlap (horizontal carousel columns).
                clusters: list[list[dict[str, Any]]] = []
                for item in sorted(card_nodes, key=lambda x: (x["pbounds"][0], x["pbounds"][1])):
                    placed = False
                    for cluster in clusters:
                        x0 = min(c["pbounds"][0] for c in cluster)
                        x1 = max(c["pbounds"][2] for c in cluster)
                        if not (item["pbounds"][2] < x0 - pw * 0.03 or item["pbounds"][0] > x1 + pw * 0.03):
                            cluster.append(item)
                            placed = True
                            break
                    if not placed:
                        clusters.append([item])
                for cluster in clusters:
                    lines = [c["text"] for c in sorted(cluster, key=lambda x: (x["pbounds"][1], x["pbounds"][0]))]
                    parsed = _parse_product_card_lines(lines, rank=len(cards) + 1)
                    if not parsed:
                        continue
                    key = _norm_dedupe(parsed["raw_title"])
                    if key in by_key:
                        _merge_card(by_key[key], parsed)
                    else:
                        by_key[key] = parsed
                        cards.append(parsed)
                if cards:
                    continue

        # 1b) Check Baidu inline pharmacy shopping cards (e.g. Wenxin 购药卡片).
        baidu_cards = _extract_baidu_shop_cards(xml_leaves, pw, ph)
        if baidu_cards:
            for parsed in baidu_cards:
                key = _norm_dedupe(parsed["raw_title"])
                if key in by_key:
                    _merge_card(by_key[key], parsed)
                else:
                    by_key[key] = parsed
                    cards.append(parsed)
            continue

        # 2) Check OCR vertical inline cards (e.g. Douyin MiniApp 参考药品).
        ocr_lines = obs.get("texts") or []
        ocr_heading = next(
            (item for item in ocr_lines if _PRODUCT_HEADING_RE.fullmatch(normalize_question(item.get("text") or ""))),
            None,
        )
        if ocr_heading is not None:
            y_top = ocr_heading["bounds"][3]
            heading_y_seen = y_top
            ctas = sorted(
                (
                    item for item in ocr_lines
                    if _PRODUCT_CTA_RE.fullmatch(normalize_question(item.get("text") or ""))
                    and item["bounds"][1] > y_top
                    and normalize_question(item.get("text") or "") in ("购买", "去购买")
                ),
                key=lambda x: x["bounds"][1],
            )
            for cta in ctas:
                cy = (cta["bounds"][1] + cta["bounds"][3]) / 2
                band_top = cy - ph * 0.045
                band_bot = cy + ph * 0.055
                row_lines = sorted(
                    (
                        (item["bounds"][1], item["bounds"][0], normalize_question(item.get("text") or ""))
                        for item in ocr_lines
                        if band_top <= (item["bounds"][1] + item["bounds"][3]) / 2 <= band_bot
                        and pw * 0.24 <= item["bounds"][0]
                        and item["bounds"][2] <= cta["bounds"][0] + pw * 0.02
                        and not _PRODUCT_CTA_RE.fullmatch(normalize_question(item.get("text") or ""))
                    )
                )
                parsed = _parse_product_card_lines([r[2] for r in row_lines], rank=len(cards) + 1)
                if not parsed:
                    continue
                key = _norm_dedupe(parsed["raw_title"])
                if key in by_key:
                    _merge_card(by_key[key], parsed)
                else:
                    by_key[key] = parsed
                    cards.append(parsed)

    for idx, card in enumerate(cards, 1):
        card["rank"] = idx
    return cards, heading_y_seen


def _extract_citations(
    citation_steps: list[dict[str, Any]],
    body_steps: list[dict[str, Any]],
    citation_sheet_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    by_idx: dict[int, dict[str, Any]] = {}
    detail_titles: list[dict[str, Any]] = []
    expected_total: int | None = None
    saw_citation_header = False

    def _parse_expected(text: str) -> int | None:
        m = _CITATION_COUNT_RE.search(text)
        if not m:
            return None
        nums = [int(g) for g in m.groups() if g is not None]
        return sum(nums) if nums else None

    if isinstance(citation_sheet_meta, dict) and citation_sheet_meta.get("header"):
        expected_total = _parse_expected(str(citation_sheet_meta["header"]))
        saw_citation_header = True

    sheet_vp = None
    if isinstance(citation_sheet_meta, dict):
        fvs = citation_sheet_meta.get("frame_viewports") or []
        if fvs and isinstance(fvs[0], dict):
            sheet_vp = fvs[0].get("viewport_physical")

    # 0) Native unnumbered citation bottom sheets (e.g. Kimi '引用来源 N' rows with title + domain).
    is_kimi_sheet = (
        isinstance(citation_sheet_meta, dict) and citation_sheet_meta.get("method") == "kimi_reference_sheet"
    ) or any(
        "citation-sheet" in str(obs.get("_step_name") or "") and obs.get("package") == "com.moonshot.kimichat"
        for obs in citation_steps
    )
    if is_kimi_sheet:
        kimi_items: list[dict[str, Any]] = []
        kimi_by_key: dict[str, dict[str, Any]] = {}
        for obs in citation_steps:
            if "citation-sheet" not in str(obs.get("_step_name") or ""):
                continue
            lw_obs, lh_obs = obs.get("logical_size") or obs.get("physical_size") or [1080, 2400]
            pkg_nodes = [
                n for n in obs.get("nodes", [])
                if n.get("package") in ("", None, obs.get("package"))
                and isinstance(n.get("bounds"), list) and len(n["bounds"]) == 4
            ]
            list_candidates = [
                n["bounds"] for n in pkg_nodes
                if n.get("scrollable") and n["bounds"][2] - n["bounds"][0] >= lw_obs * 0.70
                and n["bounds"][3] >= lh_obs * 0.80
            ]
            list_box = min(list_candidates, key=lambda b: b[1]) if list_candidates else [0, int(lh_obs * 0.55), lw_obs, lh_obs]
            row_views = sorted(
                (
                    n["bounds"] for n in pkg_nodes
                    if n.get("clickable")
                    and n["bounds"][0] >= list_box[0] - 8 and n["bounds"][2] <= list_box[2] + 8
                    and n["bounds"][1] >= list_box[1] - 4 and n["bounds"][3] <= list_box[3] + 4
                    and n["bounds"][2] - n["bounds"][0] >= lw_obs * 0.70
                    and lh_obs * 0.025 <= n["bounds"][3] - n["bounds"][1] <= lh_obs * 0.12
                ),
                key=lambda b: b[1],
            )
            text_nodes = [
                n for n in pkg_nodes
                if n.get("class_name") == "android.widget.TextView"
                and normalize_question(n.get("text") or "")
                and n["bounds"][1] >= list_box[1] - 4 and n["bounds"][3] <= list_box[3] + 4
            ]
            for rb in row_views:
                children = sorted(
                    (
                        n for n in text_nodes
                        if rb[0] <= n["bounds"][0] and n["bounds"][2] <= rb[2]
                        and rb[1] - 4 <= n["bounds"][1] and n["bounds"][3] <= rb[3] + 4
                    ),
                    key=lambda n: (n["bounds"][0], n["bounds"][1]),
                )
                if not children:
                    continue
                title = normalize_question(children[0].get("text") or "")
                tag = normalize_question(children[1].get("text") or "") if len(children) >= 2 else ""
                key = _norm_dedupe(title)
                if not key:
                    continue
                existing = kimi_by_key.get(key)
                if existing is None:
                    item = {"index": len(kimi_items) + 1, "title": title, "tag": tag}
                    kimi_by_key[key] = item
                    kimi_items.append(item)
                else:
                    if len(title) > len(existing["title"]) and existing["title"].endswith(("...", "…")):
                        existing["title"] = title
                    if tag and not existing["tag"]:
                        existing["tag"] = tag
        if kimi_items:
            return kimi_items

    # 1) Parse numbered citations from citation steps + first 3 body frames (for multi-screen inline lists).
    scan_obs = list(citation_steps) + body_steps[:3]
    for obs in scan_obs:
        step_name = str(obs.get("_step_name") or "")
        if "citation-detail" in step_name:
            ocr_lines = [
                normalize_question(item.get("text") or "")
                for item in (obs.get("texts") or [])
                if not _is_chrome(item.get("text") or "")
            ]
            if ocr_lines:
                detail_titles.append({
                    "title": ocr_lines[0],
                    "meta": " | ".join(ocr_lines[1:4]),
                })
            continue

        pw, ph = obs.get("physical_size") or obs.get("logical_size") or [1080, 2400]
        is_sheet = "citation-sheet" in step_name
        vp_filter = sheet_vp if is_sheet else None
        ocr_sheet = is_sheet and isinstance(citation_sheet_meta, dict) and citation_sheet_meta.get("method") in {
            "baidu_health_reference_sheet",
            "qianwen_reference_sheet",
        }

        # Collect candidate lines with bounds from OCR + XML.
        entries: list[tuple[list[float], str]] = []
        if ocr_sheet:
            for item in obs.get("texts") or []:
                txt = normalize_question(item.get("text") or "")
                tb = item.get("bounds")
                if txt and isinstance(tb, list) and len(tb) == 4:
                    if vp_filter is None or vp_filter[1] <= (tb[1] + tb[3]) / 2 <= vp_filter[3]:
                        entries.append((tb, txt))
        else:
            if not is_sheet:
                for item in obs.get("texts") or []:
                    txt = normalize_question(item.get("text") or "")
                    tb = item.get("bounds")
                    if txt and isinstance(tb, list) and len(tb) == 4:
                        entries.append((tb, txt))
            for item in _xml_leaf_text_nodes(obs, vp_filter):
                entries.append((item["pbounds"], item["text"]))
            if is_sheet and not entries:
                for item in obs.get("texts") or []:
                    txt = normalize_question(item.get("text") or "")
                    tb = item.get("bounds")
                    if txt and isinstance(tb, list) and len(tb) == 4:
                        if vp_filter is None or vp_filter[1] <= (tb[1] + tb[3]) / 2 <= vp_filter[3]:
                            entries.append((tb, txt))

        header_lines = [(b, t) for b, t in entries if _CITATION_HEADER_RE.match(t)]
        wenxin_tool_headers = [(b, t) for b, t in entries if t in {"使用工具", "百度健康"} or re.match(r"^搜索全网\d+篇资料$", t)]
        if header_lines:
            saw_citation_header = True
            for _, t in header_lines:
                parsed_n = _parse_expected(t)
                if parsed_n and (expected_total is None or parsed_n > expected_total):
                    expected_total = parsed_n
        elif wenxin_tool_headers:
            # Baidu Wenxin embeds numbered tool sources (e.g. '1.布洛芬混悬液_用法用量-百度健康') directly under '使用工具 百度健康'.
            header_lines = wenxin_tool_headers
            saw_citation_header = True

        # Also inspect full XML header outside sheet_vp for sheet total count.
        if is_sheet and expected_total is None:
            for item in _xml_leaf_text_nodes(obs):
                if _CITATION_HEADER_RE.match(item["text"]):
                    parsed_n = _parse_expected(item["text"])
                    if parsed_n:
                        expected_total = parsed_n
                        saw_citation_header = True
                        break

        if not header_lines and not is_sheet:
            # Allow continuation numbered citations on the immediately following frame
            # only if we already saw a citation header and still need higher indices.
            if not (saw_citation_header and by_idx and (expected_total is None or max(by_idx) < expected_total)):
                continue
            header_y = 0.0
            continuation_only = True
        else:
            header_y = min((b[1] for b, _ in header_lines), default=0.0)
            continuation_only = False

        tags_by_y = [
            (b, t) for b, t in entries
            if (b[0] >= pw * 0.72 or (ocr_sheet and b[0] <= pw * 0.35)) and _CITATION_TAG_RE.fullmatch(t)
        ]
        max_prev = max(by_idx) if by_idx else 0
        for b, txt in entries:
            if b[1] < header_y:
                continue
            m = _NUMBERED_CITATION_RE.match(txt)
            if not m:
                continue
            num = int(m.group(1))
            title = m.group(2).strip()
            cy = (b[1] + b[3]) / 2
            # On OCR sheets where index ('1.'), badge ('说明书' or '2. 指南'), and title sit in separate boxes on the same row,
            # join all right-hand non-tag fragments sharing this row's vertical band.
            tag = ""
            if ocr_sheet and (len(title) < 2 or _CITATION_TAG_RE.fullmatch(title)):
                if _CITATION_TAG_RE.fullmatch(title):
                    tag = title
                row_parts = sorted(
                    (
                        (rb[0], rtxt) for rb, rtxt in entries
                        if rb[0] > b[2] - 24 and rb[0] > b[0] + 10
                        and abs(((rb[1] + rb[3]) / 2) - cy) <= ph * 0.022
                        and not _CITATION_TAG_RE.fullmatch(rtxt)
                    ),
                    key=lambda pair: pair[0],
                )
                title = " ".join(part for _, part in row_parts).strip()
            if not title or len(title) < 2:
                continue
            # Strip leading inline badge token (e.g. '说明书 布洛芬混悬液' -> tag='说明书', title='布洛芬混悬液').
            badge_m = re.match(r"^(说明书|药品说明书|指南|临床指南|文献|医学文献|共识|百科|科普)\s+(.+)$", title)
            if badge_m:
                tag = tag or badge_m.group(1)
                title = badge_m.group(2).strip()
            if continuation_only:
                if num <= max_prev:
                    continue
                if expected_total is not None and num > expected_total:
                    continue
                if num > max_prev + 6:
                    continue
            if not tag:
                for tb, ttxt in tags_by_y:
                    tcy = (tb[1] + tb[3]) / 2
                    if abs(tcy - cy) <= ph * 0.025:
                        tag = ttxt
                        break
            existing = by_idx.get(num)
            if existing is None:
                by_idx[num] = {"index": num, "title": title, "tag": tag}
            else:
                if len(title) > len(existing["title"]) and existing["title"].endswith(("...", "…")):
                    existing["title"] = title
                if tag and not existing["tag"]:
                    existing["tag"] = tag

    result = [by_idx[k] for k in sorted(by_idx)]
    if result and detail_titles:
        for detail in detail_titles:
            dn = _norm_dedupe(detail["title"])
            for item in result:
                tn = _norm_dedupe(item["title"])
                if dn and tn and (dn in tn or tn in dn):
                    if item["title"].endswith(("...", "…")) and len(detail["title"]) >= 3:
                        item["title"] = detail["title"]
                    if detail["meta"]:
                        item["detail"] = detail["meta"]
                    break
    return result


def _extract_body_text(
    entry: str,
    question: str,
    body_steps: list[dict[str, Any]],
    frame_viewports: list[dict[str, Any]],
    seams: list[dict[str, Any]],
    citations: list[dict[str, Any]] | None = None,
    inline_cards: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Extract clean deduplicated answer body text. Returns (text, source)."""
    norm_q = _norm_dedupe(question)
    cite_norms = {_norm_dedupe(f"{c['index']}.{c['title']}") for c in (citations or [])}
    cite_norms.update(_norm_dedupe(c["title"]) for c in (citations or []))
    cite_tag_norms = {_norm_dedupe(c["tag"]) for c in (citations or []) if c.get("tag")}
    card_norms: set[str] = set()
    for card in (inline_cards or []):
        for field in (card.get("raw_title"), card.get("summary"), card.get("price"), *(card.get("tags") or [])):
            if field:
                card_norms.add(_norm_dedupe(str(field)))
    if not body_steps:
        return "", "none"

    # Special fast path for Doubao: single full-body XML TextView node contains verbatim answer.
    if entry == "doubao":
        best_text = ""
        for obs in body_steps:
            for node in obs.get("nodes", []):
                raw = _ZERO_WIDTH_RE.sub("", str(node.get("text") or "")).strip()
                if not raw or _is_chrome(raw):
                    continue
                if _norm_dedupe(raw) == norm_q:
                    continue
                if len(raw) > len(best_text):
                    best_text = raw
        if len(best_text) >= 15:
            cleaned_lines = [line.strip() for line in best_text.splitlines() if line.strip()]
            return "\n".join(cleaned_lines), "xml"

    # Generic XML path (Xiaohe, Toutiao, Qianwen, etc.).
    xml_lines: list[str] = []
    xml_seen: set[str] = set()
    for i, obs in enumerate(body_steps):
        vp = frame_viewports[min(i, len(frame_viewports) - 1)].get("viewport_physical") if frame_viewports else None
        leaves = _xml_leaf_text_nodes(obs, vp)
        product_cutoff_y: float | None = None
        for item in leaves:
            if _PRODUCT_HEADING_RE.fullmatch(item["text"]):
                product_cutoff_y = item["pbounds"][1]
                break
        # Cut off Baidu Wenxin / Kimi follow-up suggestion pills or bottom controls below the completion toolbar.
        toolbar_cutoff_y: float | None = None
        if entry in {"baidu-wenxin", "kimi"}:
            lw_obs, lh_obs = obs.get("logical_size") or [1080, 2400]
            pw_obs, ph_obs = obs.get("physical_size") or [lw_obs, lh_obs]
            toolbar_descs = {"语音播报", "复制", "重答"} if entry == "baidu-wenxin" else {"read_aloud", "复制", "分享"}
            for node in obs.get("nodes") or []:
                desc = str(node.get("description") or "").strip()
                if desc in toolbar_descs and node.get("clickable"):
                    nb = node.get("bounds")
                    if isinstance(nb, list) and len(nb) == 4:
                        py1 = nb[1] * ph_obs / max(lh_obs, 1)
                        if vp is None or vp[1] <= py1 <= vp[3] + 20:
                            toolbar_cutoff_y = min(toolbar_cutoff_y, py1) if toolbar_cutoff_y is not None else py1
        for item in leaves:
            if product_cutoff_y is not None and item["pbounds"][1] >= product_cutoff_y:
                continue
            if toolbar_cutoff_y is not None and item["pbounds"][1] >= toolbar_cutoff_y:
                continue
            txt = item["text"]
            if _is_chrome(txt) or _CITATION_HEADER_RE.match(txt):
                continue
            norm = _norm_dedupe(txt)
            if not norm or norm == norm_q or norm in xml_seen:
                continue
            if entry == "baidu-wenxin" and (norm in cite_norms or norm in card_norms or txt in {"￥", "¥", "展开", "收起"} or re.fullmatch(r"\.\d+", txt)):
                continue
            if entry == "kimi" and (norm in cite_tag_norms or re.match(r"^(?:规划使用.*引用|已深度思考|思考过程)$", txt)):
                continue
            # Exclude Xiaohe/Toutiao quick follow-up pill lists below "以上来自小荷医典问答" only? Keep them?
            # Actually keep actual answer text; drop pure single-word UI badges.
            xml_seen.add(norm)
            xml_lines.append(txt)

    xml_text = "\n".join(xml_lines).strip()
    if len(xml_text) >= 25:
        return xml_text, "xml"

    # Capture-time RapidOCR fallback (Douyin, Douyin-direct MiniApp, etc.).
    # Deduplicate identical consecutive frames (end-probes) by screenshot_hash first.
    unique_steps: list[tuple[int, dict[str, Any]]] = []
    last_hash = None
    for idx, obs in enumerate(body_steps):
        h = obs.get("screenshot_hash")
        if h and h == last_hash:
            continue
        last_hash = h
        unique_steps.append((idx, obs))

    use_seams = len(unique_steps) == len(seams) + 1 and len(seams) > 0
    ocr_lines: list[str] = []
    recent_norms: list[str] = []
    used_fallback_ocr = any(obs.get("_ocr_fallback_used") for _, obs in unique_steps)
    in_product_section = False

    for frame_idx, (orig_idx, obs) in enumerate(unique_steps):
        vp = (
            frame_viewports[min(frame_idx, len(frame_viewports) - 1)].get("viewport_physical")
            if frame_viewports
            else None
        )
        pw, ph = obs.get("physical_size") or obs.get("logical_size") or [1080, 2400]
        y_min = (vp[1] + (8.0 if frame_idx > 0 else 0.0)) if vp else ph * 0.14
        y_max = vp[3] if vp else ph * 0.86
        if use_seams and frame_idx > 0:
            overlap = float(seams[frame_idx - 1].get("overlap") or 0)
            y_min = max(y_min, (vp[1] if vp else 0) + overlap - 14.0)

        items = sorted(
            (item for item in (obs.get("texts") or []) if isinstance(item.get("bounds"), list) and len(item["bounds"]) == 4),
            key=lambda x: (x["bounds"][1], x["bounds"][0]),
        )
        citation_header_y = next(
            (it["bounds"][1] for it in items if _CITATION_HEADER_RE.match(normalize_question(it.get("text") or ""))),
            None,
        )
        for item in items:
            tb = item["bounds"]
            cy = (tb[1] + tb[3]) / 2
            if cy < y_min or cy > y_max:
                continue
            if frame_idx > 0 and vp and tb[1] < vp[1] - 4:
                # Drop lines severely clipped across the top viewport edge on scrolled frames.
                continue
            txt = normalize_question(item.get("text") or "")
            if not txt:
                continue
            if _PRODUCT_HEADING_RE.fullmatch(txt):
                in_product_section = True
                continue
            if in_product_section:
                continue
            if _is_chrome(txt):
                continue
            if _CITATION_HEADER_RE.match(txt) or _CITATION_TAG_RE.fullmatch(txt):
                continue
            if citation_header_y is not None and tb[1] >= citation_header_y and _NUMBERED_CITATION_RE.match(txt):
                continue
            norm = _norm_dedupe(txt)
            if not norm or norm == norm_q:
                continue
            if norm in cite_norms or (cite_norms and any(cn and len(cn) >= 6 and (norm in cn or cn in norm) for cn in cite_norms)):
                continue
            if item.get("confidence", 1.0) < 0.72 and len(norm) <= 10:
                continue
            if norm in recent_norms[-18:]:
                continue
            ocr_lines.append(txt)
            recent_norms.append(norm)

    ocr_text = "\n".join(ocr_lines).strip()
    if ocr_text:
        return ocr_text, ("ocr_fallback" if used_fallback_ocr else "capture_ocr")
    return xml_text, ("xml" if xml_text else "none")


def extract_task(
    run_dir: Path,
    task: dict[str, Any],
    *,
    ocr_fallback: bool = False,
    ocr_engine: list[Any] | None = None,
) -> dict[str, Any]:
    """Extract a single task's structured record from its saved debug artifacts."""
    entry = str(task.get("entry") or "")
    index = int(task.get("index") or 0)
    question = str(task.get("text") or task.get("question") or "")
    category = str(task.get("category") or "").strip()
    status = str(task.get("status") or "")
    outcome = str(task.get("outcome") or "")

    debug_dir = run_dir / "调试产物" / entry / f"{index:03d}"
    answer_file = debug_dir / "answer.json"
    answer: dict[str, Any] | None = None
    if answer_file.is_file():
        try:
            answer = read_json(answer_file)
        except (OSError, ValueError):
            answer = None

    platform = PLATFORMS.get(entry)
    active_products = bool(getattr(platform, "SUPPORTS_PRODUCTS", True)) if platform is not None else True
    product_scan_coverage = "active" if active_products else "passive_only"

    record: dict[str, Any] = {
        "unique_key": make_unique_key(entry, question, category),
        "category": category,
        "entry": entry,
        "index": index,
        "question": question,
        "normalized_question": normalize_question(question),
        "status": status,
        "outcome": outcome or (answer.get("outcome") if isinstance(answer, dict) else ""),
        "has_product_card": False,
        "product_card_mode": "none",
        "product_scan_coverage": product_scan_coverage,
        "product_card_count": 0,
        "product_cards": [],
        "citations_found": bool(answer.get("citations_found")) if isinstance(answer, dict) else False,
        "citations_expanded": bool(answer.get("citations_expanded")) if isinstance(answer, dict) else False,
        "citations_count": 0,
        "citations": [],
        "answer_source": "none",
        "answer_char_count": 0,
        "answer_text": "",
        "image_paths": list(answer.get("image_paths") or []) if isinstance(answer, dict) else [],
        "run_directory": str(run_dir.resolve()),
    }

    if record["outcome"] == "entry_not_found" or answer is None:
        return record

    cap_dir = _find_capture_dir(debug_dir, answer)
    if cap_dir is None:
        return record

    body_steps: list[dict[str, Any]] = []
    product_steps: list[dict[str, Any]] = []
    citation_steps: list[dict[str, Any]] = []

    for sub in sorted((p for p in cap_dir.iterdir() if p.is_dir()), key=_step_sort_key):
        name = sub.name
        if "failure" in name:
            continue
        if "product" in name:
            obs = _load_step_observation(sub, ocr_fallback=ocr_fallback, ocr_engine=ocr_engine)
            if obs is not None:
                obs["_step_name"] = name
                product_steps.append(obs)
        elif "citation" in name:
            obs = _load_step_observation(sub, ocr_fallback=ocr_fallback, ocr_engine=ocr_engine)
            if obs is not None:
                obs["_step_name"] = name
                citation_steps.append(obs)
        elif name.endswith("-first-frame") or name.endswith("-scroll"):
            obs = _load_step_observation(sub, ocr_fallback=ocr_fallback, ocr_engine=ocr_engine)
            if obs is not None:
                obs["_step_name"] = name
                body_steps.append(obs)

    # 1) Citations first so body extraction can cleanly skip already-parsed citation rows.
    citations = _extract_citations(
        citation_steps,
        body_steps,
        citation_sheet_meta=answer.get("citation_sheet") if isinstance(answer.get("citation_sheet"), dict) else None,
    )
    record["citations"] = citations
    record["citations_count"] = len(citations)
    if citations and not record["citations_found"]:
        record["citations_found"] = True

    # 2) Drug cards (drawer > inline > passive heading check) — extract before body text so inline shop cards can be separated cleanly.
    products_meta = answer.get("products") if isinstance(answer.get("products"), dict) else {}
    drawer_vp = products_meta.get("viewport_physical") if isinstance(products_meta, dict) else None
    drawer_cards = _extract_drawer_cards(product_steps, drawer_vp) if product_steps else []
    inline_cards, inline_heading_y = _extract_inline_cards(body_steps)

    # 3) Answer body text
    frame_viewports = answer.get("frame_viewports") or []
    seams = answer.get("seams") or []
    answer_text, answer_source = _extract_body_text(
        entry, question, body_steps, frame_viewports, seams, citations=citations, inline_cards=inline_cards
    )
    record["answer_text"] = answer_text
    record["answer_source"] = answer_source
    record["answer_char_count"] = len(answer_text)

    if drawer_cards:
        record["has_product_card"] = True
        record["product_card_mode"] = "drawer"
        record["product_cards"] = drawer_cards
        record["product_card_count"] = len(drawer_cards)
    elif inline_cards:
        record["has_product_card"] = True
        record["product_card_mode"] = "inline"
        record["product_cards"] = inline_cards
        record["product_card_count"] = len(inline_cards)
    elif products_meta.get("present") or inline_heading_y is not None:
        record["has_product_card"] = True
        record["product_card_mode"] = str(products_meta.get("mode") or "inline")

    return record


CSV_COLUMNS = [
    "unique_key",
    "category",
    "entry",
    "index",
    "question",
    "status",
    "outcome",
    "has_product_card",
    "product_card_mode",
    "product_scan_coverage",
    "product_card_count",
    "product_card_names",
    "product_cards_json",
    "citations_found",
    "citations_count",
    "citations_summary",
    "answer_source",
    "answer_char_count",
    "answer_text",
    "image_paths",
    "run_directory",
]


def _write_exports(records: list[dict[str, Any]], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "extracted.jsonl"
    csv_path = output_dir / "extracted.csv"

    with jsonl_path.open("w", encoding="utf-8") as jf:
        for rec in records:
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with csv_path.open("w", encoding="utf-8-sig", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            cards = rec.get("product_cards") or []
            cites = rec.get("citations") or []
            writer.writerow({
                "unique_key": rec["unique_key"],
                "category": rec["category"],
                "entry": rec["entry"],
                "index": rec["index"],
                "question": rec["question"],
                "status": rec["status"],
                "outcome": rec["outcome"],
                "has_product_card": rec["has_product_card"],
                "product_card_mode": rec["product_card_mode"],
                "product_scan_coverage": rec["product_scan_coverage"],
                "product_card_count": rec["product_card_count"],
                "product_card_names": " | ".join(c["raw_title"] for c in cards),
                "product_cards_json": json.dumps(cards, ensure_ascii=False),
                "citations_found": rec["citations_found"],
                "citations_count": rec["citations_count"],
                "citations_summary": " | ".join(f"{c['index']}.{c['title']}" for c in cites),
                "answer_source": rec["answer_source"],
                "answer_char_count": rec["answer_char_count"],
                "answer_text": rec["answer_text"],
                "image_paths": " | ".join(rec.get("image_paths") or []),
                "run_directory": rec["run_directory"],
            })
    return jsonl_path, csv_path


def extract_run(
    directory: Path,
    *,
    output_dir: Path | None = None,
    ocr_fallback: bool = False,
) -> dict[str, Any]:
    """Extract all tasks in a single batch directory or a multi-device fleet directory."""
    directory = Path(directory).resolve()
    fleet_file = directory / "fleet.json"
    ocr_engine: list[Any] = []
    records: list[dict[str, Any]] = []

    if fleet_file.is_file():
        fleet = read_json(fleet_file)
        seen_dirs: set[Path] = set()
        for row in list(fleet.get("devices", [])) + list(fleet.get("shards", [])):
            shard_dir = row.get("run_directory") if isinstance(row, dict) else None
            if not shard_dir:
                continue
            sub_dir = Path(shard_dir).resolve()
            if sub_dir in seen_dirs:
                continue
            seen_dirs.add(sub_dir)
            run_file = sub_dir / "调试产物" / "run.json"
            if not run_file.is_file():
                continue
            state = read_json(run_file)
            for task in state.get("tasks", []):
                records.append(extract_task(sub_dir, task, ocr_fallback=ocr_fallback, ocr_engine=ocr_engine))
        records.sort(key=lambda r: (r["entry"], r["index"]))
    else:
        run_file = directory / "调试产物" / "run.json"
        if not run_file.is_file():
            raise ValueError(f"未找到批次状态文件：{run_file}")
        state = read_json(run_file)
        for task in state.get("tasks", []):
            records.append(extract_task(directory, task, ocr_fallback=ocr_fallback, ocr_engine=ocr_engine))

    target_dir = Path(output_dir).resolve() if output_dir is not None else (directory / "结构化数据")
    jsonl_path, csv_path = _write_exports(records, target_dir)

    with_cards = sum(1 for r in records if r["has_product_card"])
    total_cards = sum(r["product_card_count"] for r in records)
    return {
        "run_directory": str(directory),
        "tasks": len(records),
        "captured": sum(1 for r in records if r["outcome"] == "captured"),
        "with_product_card": with_cards,
        "total_product_cards": total_cards,
        "jsonl": str(jsonl_path),
        "csv": str(csv_path),
    }
