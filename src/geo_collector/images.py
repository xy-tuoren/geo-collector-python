"""Lossless viewport crops and conservative, content-verified scroll seams."""

from __future__ import annotations

from io import BytesIO
from math import ceil, floor, isfinite
from functools import lru_cache

import numpy as np
from PIL import Image, UnidentifiedImageError


class CaptureError(ValueError):
    """The supplied frames cannot establish a safe capture."""


SEAM_MESSAGES = {
    "weak_bands": "No matching overlap supported by multiple informative content bands",
    "pixel_mismatch": "Candidate overlap failed original-pixel verification",
    "ambiguous": "Multiple distinct overlaps match; refusing to crop ambiguous content",
    "medicine_anchors": "Medicine overlap lacks two independent unique content anchors",
}


class SeamError(CaptureError):
    """A failed overlap proof. Never accept a suggested shift as a fallback."""

    def __init__(self, code, **details):
        self.code = code
        self.details = details
        super().__init__(SEAM_MESSAGES[code])


def seam_code(request):
    if request.get("step") != "capture.review":
        return None
    if isinstance(request.get("seam"), dict):
        code = request["seam"].get("code")
        return code if code in SEAM_MESSAGES else None
    return next((code for code, message in SEAM_MESSAGES.items() if request.get("reason") == message), None)


@lru_cache(maxsize=16)
def _image(png: bytes) -> Image.Image:
    # Read-only shared images; sixteen frames bound memory while reusing PNG decoding.
    try:
        with Image.open(BytesIO(png)) as source:
            if source.format != "PNG":
                raise CaptureError("Capture frames must be PNG images")
            source.load()
            return source.convert("RGB")
    except (UnidentifiedImageError, OSError, TypeError) as error:
        raise CaptureError("Invalid PNG capture") from error


def _png(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG", compress_level=1)
    return output.getvalue()


def image_size(png: bytes) -> tuple[int, int]:
    return _image(png).size


def crop_image(png: bytes, bounds) -> Image.Image:
    """Return a detached RGB crop for pixel checks without a PNG round trip."""
    image = _image(png)
    if len(bounds) != 4 or any(not isinstance(value, (int, float)) or not isfinite(value) for value in bounds):
        raise CaptureError("Crop bounds must contain four finite physical coordinates")
    left, top, right, bottom = bounds
    if right <= left or bottom <= top:
        raise CaptureError("Crop bounds have no visible area")
    # Round outward: fractional bounds must not silently remove edge pixels.
    box = max(0, floor(left)), max(0, floor(top)), min(image.width, ceil(right)), min(image.height, ceil(bottom))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise CaptureError("Crop bounds lie outside the image")
    return image.crop(box)


def crop(png: bytes, bounds) -> bytes:
    return _png(crop_image(png, bounds))


def same_pixels(first: Image.Image, second: Image.Image) -> bool:
    """Compare decoded pixels and their geometry, independent of PNG metadata."""
    return first.mode == second.mode and first.size == second.size and first.tobytes() == second.tobytes()


Frame = bytes | np.ndarray | Image.Image


def _rgb_array(frame: Frame) -> np.ndarray:
    if isinstance(frame, np.ndarray):
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise CaptureError("Probe frame must be HxWx3 RGB")
        return frame if frame.dtype == np.uint8 else frame.astype(np.int16, copy=False)
    if isinstance(frame, Image.Image):
        if frame.mode != "RGB":
            raise CaptureError("Probe image must be RGB")
        return np.asarray(frame)
    return np.asarray(_image(frame), dtype=np.uint8)


def _stability_pair(a, b, bounds):
    try:
        first, second = _rgb_array(a), _rgb_array(b)
    except CaptureError:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return None
        raise
    if first.shape != second.shape:
        return None
    if bounds is None:
        return first, second
    height, width = first.shape[:2]
    left, top, right, bottom = (floor(v) if i < 2 else ceil(v) for i, v in enumerate(bounds))
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise CaptureError("Stability region lies outside the image")
    return first[top:bottom, left:right], second[top:bottom, left:right]


def _quiet_strips(first, second, threshold, changed_fraction, exclude_boxes=None):
    # Do not average away a line of moving text on an otherwise blank screen.
    # Work one strip at a time and stop as soon as one disqualifies the pair.
    if np.array_equal(first, second):
        return True
    mask = None
    if exclude_boxes:
        h, w = first.shape[:2]
        boxes = _validate_media_regions(exclude_boxes, w, h)
        mask = np.ones((h, w), dtype=bool)
        for l, t, r, b in boxes:
            mask[t:b, l:r] = False
        if float(mask.mean()) < 0.40:
            return False
    strip_masks = np.array_split(mask, 8) if mask is not None else [None] * 8
    for a, b, m in zip(np.array_split(first, 8), np.array_split(second, 8), strip_masks):
        if not a.size:
            continue
        delta = np.subtract(a, b, dtype=np.int16)
        np.abs(delta, out=delta)
        if m is not None:
            if not m.any():
                continue
            masked_delta = delta[m]
            if masked_delta.mean() > threshold:
                return False
            changed = masked_delta[:, 0] + masked_delta[:, 1] + masked_delta[:, 2] > 54
            if np.count_nonzero(changed) / changed.size > changed_fraction:
                return False
        else:
            if delta.mean() > threshold:
                return False
            # Mean channel difference > 18 iff the sum of RGB differences > 54.
            changed = delta[:, :, 0] + delta[:, :, 1] + delta[:, :, 2] > 54
            if np.count_nonzero(changed) / changed.size > changed_fraction:
                return False
    return True


def stable(a: Frame, b: Frame, threshold: float = 2.0, *, bounds=None, exclude_boxes=None) -> bool:
    if not isfinite(threshold) or threshold < 0:
        raise CaptureError("Stability threshold must be finite and nonnegative")
    pair = _stability_pair(a, b, bounds)
    return pair is not None and _quiet_strips(*pair, threshold, .008, exclude_boxes=exclude_boxes)


def stable_with_jitter(a: Frame, b: Frame, max_jitter: int = 3, threshold: float = 0.8, *, bounds=None, exclude_boxes=None) -> bool:
    """Compare the same viewport allowing only bounded vertical WebView bounce."""
    if not isfinite(threshold) or threshold < 0:
        raise CaptureError("Stability threshold must be finite and nonnegative")
    pair = _stability_pair(a, b, bounds)
    if pair is None:
        return False
    first, second = pair
    if _quiet_strips(first, second, 2.0, .008, exclude_boxes=exclude_boxes):
        return True
    if max_jitter <= 0 or len(first) <= max_jitter * 4:
        return False
    for dy in range(-max_jitter, max_jitter + 1):
        if dy == 0:
            continue
        slice_a = first[dy:] if dy > 0 else first[:dy]
        slice_b = second[:-dy] if dy > 0 else second[-dy:]
        sh = slice_a.shape[0]
        shifted_boxes = None
        if exclude_boxes:
            shifted_boxes = [
                [l, max(0, t - max(0, dy)), r, min(sh, b - max(0, dy))]
                for (l, t, r, b) in exclude_boxes
                if max(0, t - max(0, dy)) < min(sh, b - max(0, dy))
            ] or None
        if _quiet_strips(slice_a, slice_b, threshold, .004, exclude_boxes=shifted_boxes):
            return True
    return False


def _overlap_errors(previous: np.ndarray, current: np.ndarray, overlaps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Score every suffix/prefix alignment with an FFT and prefix sums."""
    rows, width = previous.shape
    size = 1 << (rows + current.shape[0] - 2).bit_length()
    transform = np.fft.rfft(previous, size, axis=0) * np.fft.rfft(current[::-1], size, axis=0)
    correlation = np.fft.irfft(transform.sum(axis=1), size)
    dot = correlation[rows + current.shape[0] - overlaps - 1]

    def sums(values):
        return np.r_[0.0, np.cumsum(values.sum(axis=1))], np.r_[0.0, np.cumsum((values * values).sum(axis=1))]

    a, aa = sums(previous)
    b, bb = sums(current)
    count = overlaps * width
    a_sum, a_square = a[-1] - a[rows - overlaps], aa[-1] - aa[rows - overlaps]
    b_sum, b_square = b[overlaps], bb[overlaps]
    a_variance = np.maximum(0, a_square / count - (a_sum / count) ** 2)
    b_variance = np.maximum(0, b_square / count - (b_sum / count) ** 2)
    informative = (a_variance > 0.0004) & (b_variance > 0.0004)
    error = np.maximum(0, (a_square + b_square - 2 * dot) / count) / np.maximum(1e-8, a_variance + b_variance)
    return error, informative


def _unique_anchor_at(array, patch, rows, channels, expected):
    """Discard impossible alignments, then test the entire RGB strip at every survivor."""
    # A single channel exceeding 18 rules out a match. Sampling only rejects
    # positions, so even a blank sample cannot manufacture a unique anchor.
    height = len(patch)
    offsets = np.arange(len(array) - height + 1)
    samples = array.reshape(len(array), -1)[offsets[:, None] + rows, channels]
    reference = patch.reshape(height, -1)[rows, channels]
    possible = np.all(np.abs(samples.astype(np.int16) - reference) <= 18, axis=1)
    found = False
    for y in np.flatnonzero(possible):
        difference = np.abs(array[y:y + height].astype(np.int16) - patch)
        if difference.max() <= 18 and float(difference.mean()) <= 2:
            if abs(y - expected) > 2:
                return False
            if y == expected:
                found = True
    return found


def _unique_content_anchors(first: Image.Image, second: Image.Image, overlap: int) -> list[dict]:
    """Find two disjoint original-pixel strips unique in both whole frames.

    Repeated medicine footers can be a valid short suffix/prefix match as well
    as part of the real, longer overlap. They cannot prove displacement: every
    strip in that shorter match also occurs elsewhere in both frames. Unique
    image/text content may establish it without trusting gesture distance.
    """
    arrays = [np.asarray(image) for image in (first, second)]
    height = max(48, round(min(first.height, second.height) * .10))
    shift = first.height - overlap
    anchors = []
    last_end = 0
    offsets = sorted(set([*range(0, max(0, overlap - height + 1), max(1, height // 2)), overlap - height]))
    for offset in offsets:
        if offset < last_end or offset < 0:
            continue
        patch = arrays[1][offset:offset + height]
        if float(patch.std()) < 20:
            continue
        # Sample contrasts along the scroll axis so fixed vertical borders
        # cannot monopolize every dark and bright sample.
        step = max(1, height // 32)
        samples = patch.reshape(height, -1)[::step]
        contrast = samples - samples.mean(axis=0, dtype=np.float32)
        rows = np.tile(np.arange(0, height, step), 2)
        channels = np.concatenate((contrast.argmin(axis=1), contrast.argmax(axis=1)))
        patch16 = patch.astype(np.int16)
        if all(_unique_anchor_at(array, patch16, rows, channels, expected)
               for array, expected in zip(arrays, (shift + offset, offset))):
            anchors.append({"previous": [0, shift + offset, first.width, shift + offset + height],
                            "current": [0, offset, second.width, offset + height]})
            last_end = offset + height
            if len(anchors) == 2:
                return anchors
    return []


def _validate_dynamic_regions(regions, width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Validate tight frame-relative dynamic regions (e.g., live 1s promo countdown badges)."""
    if not regions:
        return []
    if not isinstance(regions, (list, tuple)) or len(regions) > 2:
        raise CaptureError("Dynamic seam regions must contain at most 2 tight rectangles")
    validated = []
    total_area = 0
    for box in regions:
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(isinstance(v, bool) or not isinstance(v, int) for v in box)):
            raise CaptureError("Dynamic seam region must be 4 integer coordinates")
        l, t, r, b = box
        if not (0 <= l < r <= width and 0 <= t < b <= height):
            raise CaptureError("Dynamic seam region lies outside frame bounds")
        if (r - l) > width * 0.28 or (b - t) > height * 0.035:
            raise CaptureError("Dynamic seam region exceeds tight badge size limit")
        total_area += (r - l) * (b - t)
        validated.append((l, t, r, b))
    if total_area > width * height * 0.008:
        raise CaptureError("Total dynamic seam region area exceeds 0.8% limit")
    return validated


def _validate_media_regions(regions, width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Validate embedded dynamic media rectangles (e.g. auto-playing video/animation cards).

    Unlike tight 0.8% badge masks, embedded video cards can occupy one side of a chat bubble
    (up to 65% width and 48% frame area) provided at least 30% horizontal static width remains
    for 3-band independent verification and unmasked pixels still pass strict original-pixel checks.
    """
    if not regions:
        return []
    if not isinstance(regions, (list, tuple)) or len(regions) > 2:
        raise CaptureError("Dynamic media regions must contain at most 2 rectangles")
    validated = []
    total_area = 0
    for box in regions:
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(isinstance(v, bool) or not isinstance(v, int) for v in box)):
            raise CaptureError("Dynamic media region must be 4 integer coordinates")
        l, t, r, b = box
        if not (0 <= l < r <= width and 0 <= t < b <= height):
            raise CaptureError("Dynamic media region lies outside frame bounds")
        if (r - l) > width * 0.65:
            raise CaptureError("Dynamic media region exceeds 65% horizontal width limit")
        total_area += (r - l) * (b - t)
        validated.append((l, t, r, b))
    if total_area > width * height * 0.48:
        raise CaptureError("Total dynamic media region area exceeds 48% limit")
    return validated


def _static_column_bands(width: int, media_boxes: list[tuple[int, int, int, int]],
                         base_bands=((0.04, 0.32), (0.36, 0.64), (0.68, 0.96))) -> tuple[tuple[float, float], ...]:
    """Place 3 independent vertical bands strictly inside horizontal columns free of media masks."""
    blocked = np.zeros(width, dtype=bool)
    for l, _, r, _ in media_boxes:
        blocked[max(0, l):min(width, r)] = True
    free = ~blocked
    edges = np.diff(np.r_[False, free, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    runs = sorted(((int(e - s), int(s), int(e)) for s, e in zip(starts, ends)), reverse=True)
    if runs and runs[0][0] >= max(24, int(width * 0.30)):
        span_px, s, _ = runs[0]
        start, span = s / width, span_px / width
        return tuple((start + l * span, start + r * span) for l, r in base_bands)
    # Fallback for centered media cards: split 3 bands across uncovered left + right spans if >= 35% width is free.
    usable = [(s, e) for ln, s, e in runs if ln >= max(16, int(width * 0.14))]
    if sum(e - s for s, e in usable) >= max(36, int(width * 0.35)):
        usable.sort()
        chosen: list[tuple[float, float]] = []
        if len(usable) >= 2:
            s0, e0 = usable[0]
            s1, e1 = usable[-1]
            span0, span1 = (e0 - s0) / width, (e1 - s1) / width
            chosen.append((s0 / width + 0.08 * span0, s0 / width + 0.92 * span0))
            chosen.append((s1 / width + 0.06 * span1, s1 / width + 0.48 * span1))
            chosen.append((s1 / width + 0.52 * span1, s1 / width + 0.94 * span1))
            return tuple(chosen)
    raise CaptureError("Dynamic media regions leave insufficient static horizontal width (<30%)")


def _diagnose_seam_failure(first: Image.Image, second: Image.Image, overlaps: np.ndarray,
                           errors: np.ndarray, information: np.ndarray, bands) -> dict:
    """Compute compact per-band errors and pixel-diff bounding box to guide self-healing."""
    diag: dict = {}
    if not information.any():
        return diag
    masked_err = np.where(information, errors, np.inf)
    best_per_ov = masked_err.min(axis=0)
    best_idx = int(np.argmin(best_per_ov))
    best_err = float(best_per_ov[best_idx])
    if not isfinite(best_err):
        return diag
    cand_ov = int(overlaps[best_idx])
    band_errs = [
        round(float(errors[b, best_idx]), 6) if bool(information[b, best_idx]) else None
        for b in range(len(bands))
    ]
    diag["best_single_band_overlap"] = cand_ov
    diag["best_single_band_shift"] = int(first.height - cand_ov)
    diag["band_errors"] = band_errs
    if best_err <= 0.03 and cand_ov > 0:
        arr1 = np.asarray(first, dtype=np.int16)[-cand_ov:]
        arr2 = np.asarray(second, dtype=np.int16)[:cand_ov]
        diff = np.abs(arr1 - arr2)
        hot = diff.max(axis=2) > 18
        ys, xs = np.where(hot)
        if ys.size > 0:
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            diag["diff_bbox"] = [x1, y1, x2, y2]
            outside = diff.copy()
            outside[y1:y2, x1:x2] = 0
            outside_px = max(1, cand_ov * first.width - (x2 - x1) * (y2 - y1))
            outside_mean = float(outside.sum()) / (outside_px * 3.0)
            diag["outside_diff_mean"] = round(outside_mean, 4)
            bw, bh = x2 - x1, y2 - y1
            diag["suspected_dynamic_media"] = bool(
                outside_mean <= 0.5
                and first.width * 0.12 <= bw <= first.width * 0.65
                and bh >= max(24, int(cand_ov * 0.08))
                and (bw * bh) <= first.width * first.height * 0.48
            )
    return diag


def _match_overlap_images(first: Image.Image, second: Image.Image, expected_shift: float | None = None, *,
                          unique_content: bool = False, dynamic_regions=None, media_regions=None,
                          media_space: str = "current") -> dict:
    """Core overlap verification operating directly on decoded RGB images."""
    if first.width != second.width:
        raise CaptureError("Adjacent frames have different widths")
    if expected_shift is not None and (not isfinite(expected_shift) or expected_shift < 0):
        raise CaptureError("Expected shift must be finite and nonnegative")
    if media_space not in {"current", "previous"}:
        raise CaptureError("Invalid media_space; expected 'current' or 'previous'")
    masked_boxes = _validate_dynamic_regions(dynamic_regions, second.width, second.height) if dynamic_regions else []
    media_height = first.height if media_space == "previous" else second.height
    media_boxes = _validate_media_regions(media_regions, second.width, media_height) if media_regions else []
    all_masked = [*masked_boxes, *media_boxes]
    minimum = max(24, round(min(first.height, second.height) * 0.06))
    maximum = min(first.height, second.height)
    if maximum < minimum or first.width < 24:
        raise CaptureError("Not enough viewport content to verify an overlap")
    overlaps = np.arange(minimum, maximum + 1)
    width = min(192, first.width)
    reduced = [np.asarray(image.convert("L").resize((width, image.height), Image.Resampling.BILINEAR), dtype=np.float64) / 255
               for image in (first, second)]
    base_bands = ((0.04, 0.32), (0.36, 0.64), (0.68, 0.96))
    bands = _static_column_bands(first.width, media_boxes, base_bands) if media_boxes else base_bands
    active = np.flatnonzero(np.minimum(reduced[0].var(axis=0), reduced[1].var(axis=0)) > .0004)
    narrow = (not media_boxes) and len(active) >= 12 and active[-1] - active[0] < width * .65
    if narrow:
        # Keep independent bands inside the actual medicine column. The blank
        # remainder is still checked at full RGB resolution before cropping.
        start, span = active[0] / width, (active[-1] - active[0] + 1) / width
        bands = tuple((start + left * span, start + right * span) for left, right in base_bands)

    def _score_bands(selected_bands):
        errs, infos = [], []
        for left, right in selected_bands:
            error, informative = _overlap_errors(
                reduced[0][:, round(width * left):round(width * right)],
                reduced[1][:, round(width * left):round(width * right)],
                overlaps,
            )
            errs.append(error)
            infos.append(informative)
        errs_arr, infos_arr = np.array(errs), np.array(infos)
        v = ((errs_arr <= 0.03) & infos_arr).sum(axis=0)
        el = (v >= 2) & (v > infos_arr.sum(axis=0) / 2)
        return errs_arr, infos_arr, v, el

    errors, information, votes, eligible = _score_bands(bands)
    if not eligible.any() and not narrow:
        # A 1-card medicine row sandwiched between wider multi-card rows keeps
        # whole-frame active width wide while the actual overlap lives in one
        # column; narrow the 3 bands to that overlap's active column only.
        single = (votes == 1) & (information.sum(axis=0) == 1)
        if single.any():
            single_err = np.min(np.where(information, errors, np.inf), axis=0)
            single_order = np.argsort(np.where(single, single_err, np.inf))
            tried = []
            for idx in single_order:
                if not single[idx]:
                    break
                cand_ov = int(overlaps[idx])
                if any(abs(cand_ov - prev_ov) <= 2 for prev_ov in tried):
                    continue
                tried.append(cand_ov)
                ov_active = np.flatnonzero(
                    np.minimum(reduced[0][-cand_ov:].var(axis=0), reduced[1][:cand_ov].var(axis=0)) > .0004
                )
                if len(ov_active) >= 12 and ov_active[-1] - ov_active[0] < width * .65:
                    start, span = ov_active[0] / width, (ov_active[-1] - ov_active[0] + 1) / width
                    narrow_bands = tuple((start + left * span, start + right * span) for left, right in base_bands)
                    n_errors, n_info, n_votes, n_eligible = _score_bands(narrow_bands)
                    if n_eligible.any():
                        bands, errors, information, votes, eligible = narrow_bands, n_errors, n_info, n_votes, n_eligible
                        break
                if len(tried) >= 3:
                    break
    if not eligible.any():
        diag = _diagnose_seam_failure(first, second, overlaps, errors, information, bands)
        raise SeamError("weak_bands", minimum_overlap=minimum, maximum_overlap=maximum, **diag)
    ranked = np.sort(np.where(information, errors, np.inf), axis=0)[:2].mean(axis=0)
    distance_hint = np.abs(first.height - overlaps - expected_shift) if expected_shift is not None else np.zeros_like(overlaps)
    order = np.lexsort((distance_hint, np.where(eligible, ranked, np.inf)))
    candidates = []
    for index in order:
        if not eligible[index]:
            break
        overlap = int(overlaps[index])
        if all(abs(overlap - value) > 2 for value in candidates):
            candidates.append(overlap)
        if len(candidates) == 12:
            break
    full = [np.asarray(image.convert("L"), dtype=np.float32) / 255 for image in (first, second)]
    verified = []
    for overlap in candidates:
        band_errors = []
        informative_count = 0
        for left, right in bands:
            # Pixel verification uses original resolution, preventing reduced
            # images from accepting unrelated fine patterns as the same text.
            a = full[0][-overlap:, round(first.width * left):round(first.width * right)]
            b = full[1][:overlap, round(first.width * left):round(first.width * right)]
            a_variance, b_variance = float(a.var()), float(b.var())
            if min(a_variance, b_variance) <= 0.0004:
                continue
            informative_count += 1
            error = float(np.square(a - b).mean()) / (a_variance + b_variance)
            if error <= 0.03:
                band_errors.append(error)
        if len(band_errors) >= 2 and len(band_errors) > informative_count / 2:
            # Bands locate the seam; every discarded pixel region must also
            # match. Callers must crop fixed controls out before matching.
            difference = np.abs(np.asarray(first, dtype=np.int16)[-overlap:] - np.asarray(second, dtype=np.int16)[:overlap])
            if all_masked:
                mask_flags = np.zeros((overlap, first.width), dtype=bool)
                for l, t, r, b in masked_boxes:
                    if t < overlap:
                        difference[t:min(b, overlap), l:r] = 0
                        mask_flags[t:min(b, overlap), l:r] = True
                cand_shift = first.height - overlap
                for l, t, r, b in media_boxes:
                    ot = max(0, t - cand_shift) if media_space == "previous" else t
                    ob = min(overlap, b - cand_shift) if media_space == "previous" else min(overlap, b)
                    if ot < ob:
                        difference[ot:ob, l:r] = 0
                        mask_flags[ot:ob, l:r] = True
                if media_boxes and float((~mask_flags).mean()) < 0.40:
                    continue
            if difference.max() > 18 or any(float(strip.mean()) > 2
                                          for strip in np.array_split(difference, 8, axis=0) if strip.size):
                continue
            verified.append((float(np.mean(sorted(band_errors)[:2])), overlap))
    if not verified:
        diag = _diagnose_seam_failure(first, second, overlaps, errors, information, bands)
        raise SeamError("pixel_mismatch", candidate_overlaps=candidates, **diag)
    verified.sort()
    best_error, best_overlap = verified[0]
    tolerance = max(3, round(minimum * 0.05))
    anchors = []
    if any(abs(overlap - best_overlap) > tolerance and error <= best_error + 0.005 for error, overlap in verified[1:]):
        resolved = []
        if unique_content:
            for error, overlap in verified:
                if error <= best_error + 0.005 and (evidence := _unique_content_anchors(first, second, overlap)):
                    resolved.append((error, overlap, evidence))
        if len(resolved) != 1:
            raise SeamError("ambiguous", candidate_overlaps=[overlap for _, overlap in verified])
        best_error, best_overlap, anchors = resolved[0]
    result = {"overlap": best_overlap, "shift": first.height - best_overlap, "score": max(0.0, 1.0 - best_error ** 0.5), "verified": True}
    if anchors:
        result["unique_content_anchors"] = anchors
    if masked_boxes:
        active_masked = [list(box) for box in masked_boxes if box[1] < best_overlap]
        if active_masked:
            result["dynamic_regions"] = active_masked
    if media_boxes:
        if media_space == "previous":
            best_shift = first.height - best_overlap
            active_media = [
                [l, max(0, t - best_shift), r, min(best_overlap, b - best_shift)]
                for (l, t, r, b) in media_boxes
                if max(0, t - best_shift) < min(best_overlap, b - best_shift)
            ]
        else:
            active_media = [[l, t, r, min(b, best_overlap)] for (l, t, r, b) in media_boxes if t < best_overlap]
        if active_media:
            result["media_regions"] = active_media
    return result


def match_overlap(previous: bytes, current: bytes, expected_shift: float | None = None, *,
                  unique_content: bool = False, dynamic_regions=None, media_regions=None,
                  media_space: str = "current") -> dict:
    """Return a verified suffix/prefix seam; score is confidence (1 is best).

    ``shift`` is previous-frame height minus overlap, including when the first
    frame was cropped. The requested gesture distance is only a search hint,
    never evidence that authorizes cropping. Ambiguous seams raise CaptureError.
    """
    return _match_overlap_images(
        _image(previous), _image(current), expected_shift,
        unique_content=unique_content, dynamic_regions=dynamic_regions,
        media_regions=media_regions, media_space=media_space,
    )


def match_product_overlap(previous: bytes, current: bytes, expected_shift: float | None = None) -> dict:
    """Verify medicine seams using unique pixels rather than common card footers."""
    return _match_product_overlap_images(_image(previous), _image(current), expected_shift)


def _match_product_overlap_images(first: Image.Image, second: Image.Image, expected_shift=None) -> dict:
    """Apply the same medicine evidence requirements on either scrolling axis."""
    result = _match_overlap_images(first, second, expected_shift, unique_content=True)
    if not result.get("unique_content_anchors"):
        anchors = _unique_content_anchors(first, second, result["overlap"])
        if not anchors:
            # A changed image may invalidate the long candidate and leave only
            # a repeated footer. A single remaining candidate is not proof.
            raise SeamError("medicine_anchors", candidate_overlaps=[result["overlap"]])
        result["unique_content_anchors"] = anchors
    return result


def compose_images(frames: list[bytes], overlaps: list[int], max_height: int = 16000) -> list[Image.Image]:
    if not frames or len(overlaps) != len(frames) - 1:
        raise CaptureError("Composition requires one fewer overlap than frames")
    if isinstance(max_height, bool) or not isinstance(max_height, int) or max_height <= 0:
        raise CaptureError("Maximum output height must be a positive integer")
    images = [_image(frame) for frame in frames]
    width = images[0].width
    if any(image.width != width for image in images):
        raise CaptureError("Cannot compose frames of different widths")
    for index, overlap in enumerate(overlaps):
        if isinstance(overlap, bool) or not isinstance(overlap, int) or not 0 <= overlap <= min(images[index].height, images[index + 1].height):
            raise CaptureError("Overlap is outside the adjacent frame bounds")
    result = []
    canvas = Image.new("RGB", (width, max_height))
    used = 0
    for image, start in zip(images, [0, *overlaps]):
        while start < image.height:
            amount = min(max_height - used, image.height - start)
            canvas.paste(image.crop((0, start, width, start + amount)), (0, used))
            start += amount
            used += amount
            if used == max_height:
                result.append(canvas)
                canvas = Image.new("RGB", (width, max_height))
                used = 0
    if used:
        result.append(canvas.crop((0, 0, width, used)))
    return result


def compose(frames: list[bytes], overlaps: list[int], max_height: int = 16000) -> list[bytes]:
    return [_png(image) for image in compose_images(frames, overlaps, max_height)]
