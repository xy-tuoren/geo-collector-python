"""Set-of-Mark (SoM) visual grounding and short-handle (`ref`) builder for Agent takeover.

Generates a separate `screen-som.png` copy with numbered bounding boxes (`e1..`, `o1..`, `ic1..`)
and a compact `refs.json` manifest. NEVER modifies the lossless original `screen.png` evidence.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .storage import read_json, write_json


_COLORS = {
    "input": (30, 136, 229),   # Blue
    "node": (229, 57, 53),     # Crimson
    "ocr": (46, 125, 50),      # Emerald
    "icon": (245, 124, 0),     # Amber
}


def _box_overlap_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    inter_w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    inter_h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    smaller = min(max(1.0, (a[2] - a[0]) * (a[3] - a[1])), max(1.0, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / smaller


def build_interactive_refs(
    observation,
    *,
    request: dict | None = None,
    limit: int = 36,
    max_ocr: int = 12,
    max_icons: int = 6,
) -> list[dict[str, Any]]:
    """Build pruned interactive refs (`e1..`, `o1..`, `ic1..`) with physical coordinates and targets."""
    from .handoff import _rank_nodes, _relevance, _target, detect_pure_icons
    from .rules import generalize_region

    if isinstance(observation, dict):
        package = str(observation.get("package") or "")
        logical_size = tuple(observation.get("logical_size") or (0, 0))
        physical_size = tuple(observation.get("physical_size") or (0, 0))
        raw_nodes = list(observation.get("nodes") or [])
        raw_texts = list(observation.get("texts") or [])
        png_bytes = observation.get("png") if isinstance(observation.get("png"), (bytes, bytearray)) else None
        obs_for_gen = observation
    else:
        package = str(getattr(observation, "package", "") or "")
        logical_size = tuple(getattr(observation, "logical_size", (0, 0)))
        physical_size = tuple(getattr(observation, "physical_size", (0, 0)))
        raw_nodes = list(getattr(observation, "nodes", []) or [])
        raw_texts = list(getattr(observation, "texts", []) or [])
        png_bytes = getattr(observation, "png", None)
        obs_for_gen = observation

    if len(logical_size) != 2 or not all(logical_size) or len(physical_size) != 2 or not all(physical_size):
        return []
    lw, lh = float(logical_size[0]), float(logical_size[1])
    pw, ph = float(physical_size[0]), float(physical_size[1])
    sx, sy = pw / lw, ph / lh
    req = dict(request or {})

    eligible = [
        node for node in raw_nodes
        if node.get("package", "") in ("", None, package)
        and node.get("enabled", True)
        and len(node.get("bounds") or ()) == 4
        and node["bounds"][2] > node["bounds"][0]
        and node["bounds"][3] > node["bounds"][1]
        and _target(node, logical_size) is not None
    ]
    ranked = _rank_nodes(eligible, logical_size, req)

    items: list[dict[str, Any]] = []
    covered_physical: list[tuple[float, float, float, float, float]] = []
    node_boxes_with_label: list[tuple[tuple[float, float, float, float], str]] = []

    for idx, node in enumerate(ranked[:limit], 1):
        ref = f"e{idx}"
        nb = node["bounds"]
        pb = [
            max(0, min(int(pw), int(round(nb[0] * sx)))),
            max(0, min(int(ph), int(round(nb[1] * sy)))),
            max(0, min(int(pw), int(round(nb[2] * sx)))),
            max(0, min(int(ph), int(round(nb[3] * sy)))),
        ]
        if pb[2] <= pb[0] or pb[3] <= pb[1]:
            continue
        cx = round((pb[0] + pb[2]) / 2.0, 1)
        cy = round((pb[1] + pb[3]) / 2.0, 1)
        label = str(node.get("text") or node.get("description") or "").strip()[:80]
        rid = str(node.get("resource_id") or "")
        cls = str(node.get("class_name") or "").rsplit(".", 1)[-1]
        is_input = cls.endswith("EditText")
        target = _target(node, logical_size, obs_for_gen)
        entry: dict[str, Any] = {
            "ref": ref,
            "kind": "input" if is_input else "node",
            "point": [cx, cy],
            "bounds_physical": pb,
            "target": target,
        }
        if label:
            entry["label"] = label
        if rid:
            entry["resource_id"] = rid
        if cls:
            entry["class"] = cls
        if node.get("clickable"):
            entry["clickable"] = True
        if node.get("focused"):
            entry["focused"] = True
        if is_input:
            entry["input"] = True
        items.append(entry)
        node_boxes_with_label.append((tuple(map(float, pb)), label))
        if (pb[2] - pb[0]) <= pw * 0.22 and (pb[3] - pb[1]) <= ph * 0.12:
            covered_physical.append((float(pb[0]), float(pb[1]), float(pb[2]), float(pb[3]), 0.45))

    for line in raw_texts:
        tb = line.get("bounds") or ()
        if float(line.get("confidence", 0)) >= 0.45 and len(tb) == 4:
            covered_physical.append((float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3]), 0.18))

    import re
    ocr_lines = [line for line in raw_texts if float(line.get("confidence", 0)) >= 0.78 and len(line.get("bounds") or ()) == 4]
    ocr_lines.sort(key=lambda line: -_relevance(line.get("text", ""), req))
    ocr_count = 0
    for line in ocr_lines:
        if ocr_count >= max_ocr:
            break
        txt = str(line.get("text") or "").strip()
        if not txt:
            continue
        tb = [int(round(v)) for v in line["bounds"]]
        if tb[2] <= tb[0] or tb[3] <= tb[1]:
            continue
        tb_f = tuple(map(float, tb))
        # Skip OCR lines already identically covered by a ranked XML control.
        if any(
            lbl and lbl.casefold() == txt.casefold() and _box_overlap_ratio(nb_f, tb_f) >= 0.60
            for nb_f, lbl in node_boxes_with_label
        ):
            continue
        ocr_count += 1
        ref = f"o{ocr_count}"
        raw_ocr = {
            "kind": "ocr",
            "pattern": "^" + re.escape(txt) + "$",
            "region": [
                max(0.0, tb[0] / pw - 0.005),
                max(0.0, tb[1] / ph - 0.005),
                min(1.0, tb[2] / pw + 0.005),
                min(1.0, tb[3] / ph + 0.005),
            ],
        }
        target = generalize_region(raw_ocr, obs_for_gen, tuple(tb))
        items.append({
            "ref": ref,
            "kind": "ocr",
            "label": txt[:80],
            "ocr": True,
            "point": [round((tb[0] + tb[2]) / 2.0, 1), round((tb[1] + tb[3]) / 2.0, 1)],
            "bounds_physical": tb,
            "target": target,
        })

    icons = detect_pure_icons(png_bytes, logical_size, physical_size, covered_physical, max_icons=max_icons)
    for idx, icon in enumerate(icons, 1):
        items.append({
            "ref": f"ic{idx}",
            "kind": "icon",
            "icon": True,
            "point": list(icon["point"]),
            "bounds_physical": list(icon["bounds"]),
            "target": {"kind": "icon_point", "point": list(icon["point"]), "bounds": list(icon["bounds"])},
        })
    return items


def compact_ref_view(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return token-efficient control summaries (without internal target specs)."""
    out: list[dict[str, Any]] = []
    for item in items:
        row: dict[str, Any] = {
            "ref": item["ref"],
            "point": item["point"],
            "bounds_physical": item["bounds_physical"],
        }
        for key in ("label", "resource_id", "class", "clickable", "focused", "input", "ocr", "icon"):
            if item.get(key):
                row[key] = item[key]
        out.append(row)
    return out


def render_som_image(png_bytes: bytes, items: list[dict[str, Any]]) -> bytes:
    """Overlay crisp numbered Set-of-Mark badges onto a copy of `png_bytes`."""
    with Image.open(io.BytesIO(png_bytes)) as src:
        canvas = src.convert("RGB")
    if not items:
        buf = io.BytesIO()
        canvas.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()

    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    font = ImageFont.load_default()
    line_w = max(2, min(4, round(w / 360)))
    placed_pills: list[tuple[int, int, int, int]] = []

    for item in items:
        box = item.get("bounds_physical")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x1, y1, x2, y2 = (int(v) for v in box)
        if x2 <= x1 or y2 <= y1:
            continue
        color = _COLORS.get(str(item.get("kind") or "node"), _COLORS["node"])
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_w)
        label = str(item.get("ref") or "")
        if not label:
            continue
        tb = draw.textbbox((0, 0), label, font=font)
        tw = max(12, tb[2] - tb[0])
        th = max(10, tb[3] - tb[1])
        pad_x, pad_y = 4, 2
        pw_box, ph_box = tw + pad_x * 2, th + pad_y * 2

        # Try top-left above box, then top-left inside box, then top-right inside box.
        candidates = [
            (max(0, min(w - pw_box, x1)), max(0, y1 - ph_box)),
            (max(0, min(w - pw_box, x1)), max(0, min(h - ph_box, y1))),
            (max(0, min(w - pw_box, x2 - pw_box)), max(0, min(h - ph_box, y1))),
            (max(0, min(w - pw_box, x1)), max(0, min(h - ph_box, y2 - ph_box))),
        ]
        chosen = candidates[0]
        for cx1, cy1 in candidates:
            rect = (cx1, cy1, cx1 + pw_box, cy1 + ph_box)
            if not any(_box_overlap_ratio(rect, prev) > 0.25 for prev in placed_pills):
                chosen = (cx1, cy1)
                break
        px1, py1 = chosen
        pill = (px1, py1, px1 + pw_box, py1 + ph_box)
        placed_pills.append(pill)
        draw.rectangle(pill, fill=color)
        draw.text((px1 + pad_x, py1 + pad_y), label, fill=(255, 255, 255), font=font)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def save_som_artifacts(
    directory: Path,
    observation,
    *,
    request: dict | None = None,
    limit: int = 36,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Build interactive refs and save `screen-som.png` + `refs.json` beside `screen.png`."""
    directory = Path(directory)
    items = build_interactive_refs(observation, request=request, limit=limit)
    png_bytes = observation.get("png") if isinstance(observation, dict) else getattr(observation, "png", None)
    if not isinstance(png_bytes, (bytes, bytearray)) or not png_bytes:
        return None, compact_ref_view(items)
    som_path = directory / "screen-som.png"
    som_path.write_bytes(render_som_image(bytes(png_bytes), items))
    pkg = observation.get("package") if isinstance(observation, dict) else getattr(observation, "package", "")
    act = observation.get("activity") if isinstance(observation, dict) else getattr(observation, "activity", "")
    write_json(
        directory / "refs.json",
        {
            "sha256": hashlib.sha256(png_bytes).hexdigest(),
            "package": str(pkg or ""),
            "activity": str(act or ""),
            "items": items,
        },
        fsync=False,
    )
    return str(som_path), compact_ref_view(items)


def render_handoff_som(directory: Path, candidates: list[dict], observation: dict, png_bytes: bytes | None) -> str | None:
    """Render `screen-som.png` for a paused `handoff` scene using its exact frozen candidate IDs (`n1`, `o1`, `ic1`)."""
    if not png_bytes or not candidates:
        return None
    pw, ph = observation.get("physical_size") or (0, 0)
    lw, lh = observation.get("logical_size") or (0, 0)
    if not (pw and ph and lw and lh):
        return None
    sx, sy = pw / lw, ph / lh
    nodes_by_pos: list[tuple[tuple[float, float], list[int], bool]] = []
    for n in observation.get("nodes") or []:
        b = n.get("bounds") or ()
        if len(b) == 4 and b[2] > b[0] and b[3] > b[1]:
            at = (round((b[0] + b[2]) / lw * 50), round((b[1] + b[3]) / lh * 50))
            pb = [int(round(b[0] * sx)), int(round(b[1] * sy)), int(round(b[2] * sx)), int(round(b[3] * sy))]
            nodes_by_pos.append((at, pb, str(n.get("class_name") or "").endswith("EditText")))

    som_items: list[dict[str, Any]] = []
    for row in candidates:
        cid = str(row.get("id") or "")
        if not cid:
            continue
        if isinstance(row.get("bounds"), (list, tuple)) and len(row["bounds"]) == 4:
            som_items.append({"ref": cid, "kind": "icon" if row.get("icon") else "node", "bounds_physical": list(row["bounds"])})
            continue
        at = tuple(row.get("at") or ())
        if len(at) != 2:
            continue
        matched_box = None
        kind = "ocr" if row.get("ocr") else ("input" if row.get("input") else "node")
        if row.get("ocr"):
            label = str(row.get("label") or "")
            for line in observation.get("texts") or []:
                tb = line.get("bounds") or ()
                if len(tb) == 4 and str(line.get("text") or "").startswith(label[:24]):
                    lat = (round((tb[0] + tb[2]) / pw * 50), round((tb[1] + tb[3]) / ph * 50))
                    if lat == at:
                        matched_box = [int(v) for v in tb]
                        break
        else:
            for nat, pb, _ in nodes_by_pos:
                if nat == at:
                    matched_box = pb
                    break
        if matched_box is None:
            cx, cy = int(at[0] / 50.0 * pw), int(at[1] / 50.0 * ph)
            hw, hh = max(16, int(pw * 0.04)), max(12, int(ph * 0.02))
            matched_box = [max(0, cx - hw), max(0, cy - hh), min(int(pw), cx + hw), min(int(ph), cy + hh)]
        som_items.append({"ref": cid, "kind": kind, "bounds_physical": matched_box})

    if not som_items:
        return None
    som_path = Path(directory) / "screen-som.png"
    try:
        som_path.write_bytes(render_som_image(png_bytes, som_items))
        return str(som_path)
    except Exception:
        return None


def resolve_ref(run_dir: Path, ref: str, *, expected_package: str | None = None) -> dict[str, Any]:
    """Resolve a short handle (`e1`, `o1`, `ic1`, or handoff `n1`) from the latest saved scene."""
    clean = str(ref or "").strip()
    if not clean:
        raise ValueError("ref 不能为空")
    root = Path(run_dir).resolve() / "调试产物"
    agent_dir = root / "agent"
    if agent_dir.is_dir():
        scenes = sorted(
            (p for p in agent_dir.iterdir() if p.is_dir() and (p / "refs.json").is_file()),
            key=lambda p: p.name,
            reverse=True,
        )
        if scenes:
            manifest = read_json(scenes[0] / "refs.json")
            pkg = str(manifest.get("package") or "")
            if expected_package and pkg and pkg != expected_package:
                raise ValueError(f"最新观察 refs 属于 {pkg}，与当前应用 {expected_package} 不符，请先重新 observe")
            for item in manifest.get("items") or []:
                if item.get("ref") == clean:
                    return item
    # Also allow referencing frozen handoff candidate IDs (`n1`, `o1`, `ic1`) from pending request.
    run_file = root / "run.json"
    if run_file.is_file():
        state = read_json(run_file)
        pending = state.get("pending_request")
        if pending and Path(pending).is_file():
            cand_file = Path(pending).parent / "candidates.json"
            if cand_file.is_file():
                table = read_json(cand_file)
                target = (table.get("targets") or {}).get(clean)
                if target is not None:
                    row = next((c for c in (table.get("candidates") or []) if c.get("id") == clean), {})
                    return {"ref": clean, "target": target, "point": target.get("point"), "label": row.get("label")}
    raise ValueError(f"未在最新观察中找到句柄 {clean!r}，请先调用 observe 获取最新控件列表")
