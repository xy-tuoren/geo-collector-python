"""Local diagnostics only. A pair replay cannot advance a capture checkpoint."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil, floor
from pathlib import Path
from uuid import uuid4

from .images import SeamError, image_size, match_overlap, match_product_overlap, seam_code
from .storage import write_json


MATCHER_VERSION = 1


@dataclass(frozen=True)
class FailedPair:
    scope: str
    previous_file: Path
    previous: bytes
    current: bytes
    viewports: tuple[dict, dict]
    expected_shift: float | None
    dynamic_regions: list
    physical_size: tuple[int, int]
    logical_size: tuple[int, int]
    app_version: str
    media_regions: list = None  # type: ignore[assignment]

    def save(self, error, attempt, state):
        # Save only a terminal rejection. Failed intermediate backtracks must
        # neither replace the pair being diagnosed nor count as accepted frames.
        source = self.previous_file.resolve()
        if source.parent != attempt.resolve() or source.read_bytes() != self.previous:
            raise ValueError("接缝上帧与本次采集断点不符")
        directory = attempt / ("seam-" + uuid4().hex)
        directory.mkdir()
        rows = []
        for name, pixels, info in zip(("previous", "current"), (self.previous, self.current), self.viewports):
            dest = directory / (name + ".png")
            dest.write_bytes(pixels)
            rows.append({"path": str(dest), "sha256": sha256(pixels).hexdigest(),
                         "viewport_physical": list(info["viewport_physical"]),
                         "excluded_controls": info.get("excluded_controls", [])})
        revisions = {item["step"]: item["revision"] for item in state.get("rule_uses", {}).values()
                     if item["step"].startswith(("layout.", "profile.", "perception."))}
        for bucket in ("layout_candidates", "profile_candidates", "flow_candidates"):
            for step, item in state.get(bucket, {}).items():
                if item.get("used"):
                    revisions[step] = sha256(json.dumps(item["recipe"], sort_keys=True).encode()).hexdigest()
        diagnostic = {"code": error.code, "details": error.details, "scope": self.scope,
                      "attempt": str(attempt), "source": source.name, "frames": rows,
                      "physical_size": list(self.physical_size), "logical_size": list(self.logical_size),
                      "expected_shift": self.expected_shift, "dynamic_regions": self.dynamic_regions,
                      "app_version": self.app_version, "matcher_version": MATCHER_VERSION,
                      "rule_revisions": revisions}
        if self.media_regions:
            diagnostic["media_regions"] = list(self.media_regions)
        write_json(directory / "diagnostic.json", diagnostic)
        return diagnostic


def _load_frames(request, diagnostic):
    from .storage import read_json
    entry, index = request["entry"], request["question_index"]
    root = Path(request["run_directory"]).resolve() / "调试产物"
    debug = root / entry / f"{index:03d}"
    attempt = Path(diagnostic["attempt"]).resolve()
    if (debug.resolve() != debug or not debug.is_relative_to(root) or attempt.parent != debug
            or not attempt.name.startswith("capture-") or diagnostic["matcher_version"] != MATCHER_VERSION):
        raise ValueError("接缝证据不属于本题采集尝试或算法版本")
    rows = diagnostic["frames"]
    directory = Path(rows[0]["path"]).resolve().parent
    metadata = (directory / "diagnostic.json").resolve()
    if (directory.parent != attempt or not directory.name.startswith("seam-")
            or metadata.parent != directory or read_json(metadata) != diagnostic or len(rows) != 2):
        raise ValueError("接缝诊断记录不匹配")
    frames = []
    width, height = diagnostic["physical_size"]
    for row, name in zip(rows, ("previous", "current")):
        path = Path(row["path"]).resolve()
        if path != directory / (name + ".png"):
            raise ValueError("接缝帧不在同一次诊断内")
        raw = path.read_bytes()
        left, top, right, bottom = row["viewport_physical"]
        if (sha256(raw).hexdigest() != row["sha256"] or not 0 <= left < right <= width
                or not 0 <= top < bottom <= height
                or image_size(raw) != (ceil(right) - floor(left), ceil(bottom) - floor(top))):
            raise ValueError("接缝原帧或有效视口已变化")
        frames.append(raw)
    return frames


def review_pair(request):
    """Reapply the exact matcher and masks. No feedback into match thresholds or navigation."""
    code = seam_code(request)
    if not code:
        return None
    diagnostic = request.get("seam")
    result = {"code": code, "pair_check": "unavailable", "requires_resume": True}
    if not diagnostic:
        return result  # A legacy message cannot prove which frames or masks were used.
    try:
        frames = _load_frames(request, diagnostic)
        scope = diagnostic["scope"]
        if scope not in {"body", "products", "product_horizontal", "citation_sheet"}:
            raise ValueError("未知接缝范围")
        media_regions = diagnostic.get("media_regions") or []
        result.update(scope=scope, expected_shift=diagnostic["expected_shift"],
                      matcher_version=MATCHER_VERSION, dynamic_regions=diagnostic["dynamic_regions"],
                      viewports=[f["viewport_physical"] for f in diagnostic["frames"]])
        if media_regions:
            result["media_regions"] = media_regions
        diag_details = diagnostic.get("details") or {}
        for key in ("diff_bbox", "band_errors", "outside_diff_mean", "suspected_dynamic_media", "best_single_band_overlap"):
            if key in diag_details:
                result[key] = diag_details[key]
        try:
            if scope == "product_horizontal":
                from .carousels import horizontal_overlap
                if diagnostic["dynamic_regions"] or media_regions or diagnostic["expected_shift"] is not None:
                    raise ValueError("横向药品接缝不能使用蒙版或手势位移作为依据")
                seam = horizontal_overlap(*frames)
            elif scope == "products":
                seam = match_product_overlap(*frames, expected_shift=diagnostic["expected_shift"])
            else:
                seam = match_overlap(*frames, expected_shift=diagnostic["expected_shift"],
                                     dynamic_regions=diagnostic["dynamic_regions"],
                                     media_regions=media_regions or None)
        except SeamError as error:
            result.update(pair_check="reproduced" if error.code == code else "different_error", replay_code=error.code)
            for key in ("diff_bbox", "band_errors", "outside_diff_mean", "suspected_dynamic_media", "best_single_band_overlap"):
                if key in error.details:
                    result[key] = error.details[key]
        else:
            result.update(pair_check="pair_only", shift=seam["shift"], overlap=seam["overlap"])
    except (OSError, KeyError, TypeError, ValueError, IndexError, OverflowError):
        result.update(pair_check="invalid", reason="接缝帧、视口、版本或本题记录不匹配")
    return result
