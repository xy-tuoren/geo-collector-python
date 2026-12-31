"""One-way answer capture; actions never submit or replace a question."""
from __future__ import annotations

from pathlib import Path
import re
import time
from uuid import uuid4

import numpy as np

from .capture_state import (
    CITATION_DETAIL_CUES,
    CITATION_DETAIL_ERROR,
    CITATION_DETAIL_LOADING,
    DRAWER_TITLE,
    GUIDE_HINT,
    ITEM,
    MONOGRAPH_ROW_PATTERN,
    MONOGRAPH_TAG_PATTERN,
    NON_MONOGRAPH_HEADER_ITEM,
    NUMBER,
    NUMBERED_CITATION_ROW,
    PRODUCT_ENTRY,
    PRODUCT_TITLE,
    SOURCE,
    TITLE,
    TITLE_HINT,
    _answer_content_visible,
    _bubble_ocr,
    _citation_body_visible,
    _citation_detail_error,
    _citation_detail_loading,
    _citation_detail_valid,
    _citation_sheet_state,
    _collapsed_reference_preview,
    _composer_bounds,
    _direct_scroll_button,
    _exact_question,
    _extract_citation_detail_title,
    _is_monograph_row,
    _label,
    _literature_count,
    _ocr,
    _parse_zh_number,
    _physical_labels,
    _probe_has_user_bubble,
    _product_header_arrows,
    _product_image_boxes,
    _product_images_ready,
    _reference_count,
    _visible_products_entry,
    answer_page_ready,
    answer_viewport,
    capture_viewport,
    citation_detail_rows,
    citation_scroll_bounds,
    citation_state,
    direct_question_bubble,
    direct_scroll_seam,
    drawer_state,
    guide_visible,
    latest_user_bubble,
    learned_dynamic_regions,
    network_error_visible,
    product_image_evidence,
    product_state,
    question_bubble,
    session_boundary,
)
from .capture_verify import verify_capture_images, verify_citation_end, verify_direct_capture_identity
from .carousels import ProductCarousels, product_carousels
from .device import DeviceError, physical_to_logical, validate_geometry
from .goals import role_labels, role_nodes
from .images import CaptureError, SeamError, _image, compose, crop, crop_image, image_size, match_overlap, match_product_overlap, stable, stable_with_jitter
from .seams import FailedPair
from .recovery import load_observation, save_observation
from .storage import read_json, write_json

__all__ = [
    "AnswerCapture",
    "CITATION_DETAIL_CUES",
    "CITATION_DETAIL_ERROR",
    "CITATION_DETAIL_LOADING",
    "GUIDE_HINT",
    "ITEM",
    "MONOGRAPH_ROW_PATTERN",
    "MONOGRAPH_TAG_PATTERN",
    "NON_MONOGRAPH_HEADER_ITEM",
    "NUMBER",
    "NUMBERED_CITATION_ROW",
    "PRODUCT_ENTRY",
    "PRODUCT_TITLE",
    "SOURCE",
    "TITLE",
    "TITLE_HINT",
    "answer_page_ready",
    "answer_viewport",
    "capture_viewport",
    "citation_detail_rows",
    "citation_state",
    "direct_question_bubble",
    "direct_scroll_seam",
    "drawer_state",
    "guide_visible",
    "latest_user_bubble",
    "network_error_visible",
    "product_image_evidence",
    "product_state",
    "question_bubble",
    "session_boundary",
    "verify_capture_images",
    "verify_direct_capture_identity",
]


class AnswerCapture:
    def __init__(self, device, engine, *, answer_page_check=None, answer_page_error=None):
        self.device, self.engine = device, engine
        self.answer_page_check = answer_page_check
        self.answer_page_error = answer_page_error
        self._clock, self._sleep = time.monotonic, time.sleep
        self.quiet_seconds = 5.0
        self.settle_seconds = 12.0
        self.generation_timeout_seconds = 90.0
        self.timeout_seconds = 180.0
        self._last = None

    def _platform(self):
        from .platforms import PLATFORMS, platform_for_observation, platform_for_package
        entry = self.engine.state.get("entry") if hasattr(self.engine, "state") else None
        if entry in PLATFORMS and getattr(PLATFORMS[entry], "PACKAGE", None) == self.package:
            return PLATFORMS[entry]
        if self._last is not None and getattr(self._last, "package", None) == self.package:
            return platform_for_observation(self._last)
        return platform_for_package(self.package)

    def _hook(self, name: str):
        from .platforms import platform_hook
        return platform_hook(self._platform(), name)

    def _dismiss_keyboard(self) -> bool:
        if self.engine.state.get("products_resume") or self.engine.state.get("inflight"):
            return False
        vis_fn = getattr(self.device, "keyboard_visible", None)
        hide_fn = getattr(self.device, "hide_keyboard", None)
        if not callable(vis_fn) or not callable(hide_fn):
            return False
        try:
            if not vis_fn():
                return False
        except Exception:
            return False
        self.engine.log("soft_keyboard_detected")
        dismissed = bool(hide_fn(self.package))
        self.engine.log("soft_keyboard_dismissed", dismissed=dismissed)
        return dismissed

    def _observe(self, ocr=False):
        observation = self.device.observe(ocr=ocr)
        if hasattr(self.engine, "decorate"):
            observation = self.engine.decorate(observation)
        self._last = observation
        if observation.package != self.package:
            # Read-only grace re-check for transient OS banners / IME flickers (never sends actions).
            first_pkg = observation.package
            for attempt in range(1, 3):
                self._sleep(.5)
                retry_obs = self.device.observe(ocr=ocr)
                if hasattr(self.engine, "decorate"):
                    retry_obs = self.engine.decorate(retry_obs)
                self._last = retry_obs
                if retry_obs.package == self.package:
                    observation = retry_obs
                    self.engine.log("foreground_transient_recovered", previous_package=first_pkg, attempt=attempt)
                    break
            else:
                raise CaptureError("采集期间前台应用发生变化，已停止操作")
        validate_geometry(observation.logical_size, observation.physical_size)
        if hasattr(self, "geometry") and (tuple(observation.logical_size), tuple(observation.physical_size)) != self.geometry:
            raise CaptureError("采集期间窗口尺寸改变，不能拼接不同坐标空间")
        if hasattr(self.engine, "review_capture"):
            observation = self.engine.review_capture(observation)
            self._last = observation
        platform = self._platform()
        check, message = self.answer_page_check, self.answer_page_error
        if check is None and platform is not None:
            check, message = platform.answer_ready, platform.ANSWER_PAGE_ERROR
        ready = check is None or check(observation)
        if not ready and not ocr:
            # Some mini-app headers are drawn without hierarchy text. Verify
            # their real screenshot before treating the page as a different app.
            self.device.recognize(observation)
            if hasattr(self.engine, "decorate"):
                observation = self.engine.decorate(observation)
            ready = check(observation)
        if not ready:
            if getattr(self, "_allow_citation_sheet", False) and getattr(platform, "HAS_CITATION_SHEET", False):
                if _citation_sheet_state(observation, require_ocr=False) is not None:
                    return observation
            if not getattr(self, "_retrying_keyboard", False) and self._dismiss_keyboard():
                self._retrying_keyboard = True
                try:
                    return self._observe(ocr=ocr)
                finally:
                    self._retrying_keyboard = False
            raise CaptureError(message or "当前页面不属于已确认的目标平台回答页，不能继续滚动")
        if guide_visible(observation):
            observation = self._dismiss_guide(observation)
        return observation

    def _dismiss_guide(self, observation, pending=False):
        if not pending and not guide_visible(observation):
            return observation
        self._last = observation
        self._save("guide-overlay", observation)
        self.engine.log("guide_overlay_detected", step="overlay.dismiss")
        pending_file = self.engine.state.get("pending_request")
        if pending_file:
            request = read_json(Path(pending_file))
            if (request.get("step") != "overlay.dismiss" or request.get("package") != self.package
                    or request.get("entry") != self.engine.state.get("entry") or request.get("question_index") != self.engine.state.get("index")):
                raise CaptureError("引导浮层与当前修复断点冲突，保留现场且不重放其他步骤")

        def restored(item):
            if item.package != self.package or guide_visible(item):
                return False
            try:
                viewport = answer_viewport(item)
            except CaptureError:
                return False
            lw, lh = item.logical_size
            input_seen = any(node.get("package") in ("", self.package) and node["bounds"][1] > lh * .6
                             and (node.get("class_name", "").endswith("EditText") or re.match(r"^(?:输入问题|按住说话|发送消息|输入消息)", _label(node)))
                             for node in item.nodes)
            body_seen = any(node.get("package") in ("", self.package) and node["bounds"][2] - node["bounds"][0] >= lw * .65
                            and node["bounds"][3] - node["bounds"][1] >= lh * .35
                            and abs(node["bounds"][1] * item.physical_size[1] / lh - viewport[1]) <= item.physical_size[1] * .025
                            for node in item.nodes)
            return input_seen and body_seen

        result, resolved_by = None, "verified_step"
        if not pending_file:
            deadline = self._clock() + 5
            for probe in range(1, 4):
                remaining = deadline - self._clock()
                if remaining <= 0:
                    break
                self._sleep(min(1.0, remaining))
                after = self.device.observe(ocr=False)
                if after.package != self.package:
                    raise CaptureError("等待引导消失期间前台应用改变，已停止操作")
                validate_geometry(after.logical_size, after.physical_size)
                if hasattr(self, "geometry") and (tuple(after.logical_size), tuple(after.physical_size)) != self.geometry:
                    raise CaptureError("等待引导消失期间窗口尺寸改变，停止采集")
                self._last = after
                self.engine.log("guide_overlay_wait", probe=probe, read_only=True)
                if restored(after):
                    result, resolved_by = after, "read_only_wait"
                    break
        if result is None:
            result = self.engine.perform("overlay.dismiss", "关闭“在这里查看历史对话”引导：点击安全空白区域或明确的知道了按钮，不打开历史会话、不聚焦输入、不发送", self.package,
                                         restored, defaults=(), hints=(GUIDE_HINT, r"^(?:知道了|我知道了|关闭引导)$"), risk="toggle")
        if not restored(result):
            raise CaptureError("引导关闭后真实输入栏及正文层级未恢复")
        validate_geometry(result.logical_size, result.physical_size)
        if hasattr(self, "geometry") and (tuple(result.logical_size), tuple(result.physical_size)) != self.geometry:
            raise CaptureError("关闭引导期间窗口尺寸改变，停止采集")
        self._last = result
        self._overlay_revision = getattr(self, "_overlay_revision", 0) + 1
        self.engine.log("guide_overlay_dismissed", underlying_layout_verified=True, method=resolved_by)
        return result

    def _save(self, label, observation):
        self.counter += 1
        directory = self.attempt / f"{self.counter:03d}-{label}"
        save_observation(directory, observation)
        return str(directory.resolve())

    def _region(self, observation):
        return crop(observation.png, self.viewport)

    def _retry_seam(self, scope, source, previous, frame, before_info, after_info, observation, distance,
                    regions=None, media_regions=None, media_space="current"):
        """Keep the exact inputs on the exception, even if a bounded backtrack follows."""
        try:
            matcher = match_product_overlap if scope == "products" else match_overlap
            options = {}
            if regions:
                options["dynamic_regions"] = regions
            if media_regions and scope != "products":
                options["media_regions"] = media_regions
                if media_space != "current":
                    options["media_space"] = media_space
            return matcher(previous, frame, expected_shift=distance, **options)
        except SeamError as error:
            error.pair = FailedPair(scope, Path(source), previous, frame, (before_info, after_info),
                                    distance, list(regions or []), observation.physical_size,
                                    observation.logical_size, observation.version,
                                    media_regions=list(media_regions or []) if media_space == "current" else [])
            raise

    def _answer_viewport(self, observation):
        def check(item):
            try:
                return answer_viewport(item)
            except CaptureError:
                return None
        return self.engine.layout("answer_container", observation, check, request=True)

    def _drawer_state(self, observation, *, request=False):
        return self.engine.layout("product_list", observation, drawer_state, request=request)

    def _ready_images(self, observation, *, request=False):
        def check(item):
            ready, boxes = _product_images_ready(item, self.viewport)
            return boxes if ready else None
        return self.engine.layout("product_images", observation, check, request=request)

    def _close_existing_drawer(self, observation):
        if not self._drawer_state(observation):
            self.engine.resolve_capture_request("capture.close_existing_products")
            return observation
        self.engine.log("existing_products_drawer_detected", body_started=False)

        def restored(item):
            if item.package != self.package or self._drawer_state(item):
                return False
            try:
                answer_viewport(item)
                return True
            except CaptureError:
                return False

        return self.engine.perform("capture.close_existing_products", "采集开始前关闭已打开的药品浮层，恢复原回答；点击抽屉关闭按钮，不使用可能退出小程序的系统返回", self.package,
                                   restored, defaults=(), hints=(r"^(?:关闭|close)$",), risk="toggle")

    def _stability_bounds(self, observation=None, *, navigation=False):
        fn = self._hook("stability_bounds")
        if fn is not None:
            ref = observation if observation is not None else self._last
            return fn(ref, self.viewport, navigation)
        return self.viewport

    def _dynamic_media_regions(self, observation, bounds):
        """Return platform-specific or generic SurfaceView/TextureView/VideoView media boxes."""
        media_hook = self._hook("dynamic_media_regions")
        if media_hook is not None:
            return list(media_hook(observation, bounds))
        from .platforms.common import detect_dynamic_media_regions
        return detect_dynamic_media_regions(observation, bounds, package=self.package)

    def _media_exclude_boxes(self, observation, bounds):
        """Return validated bounds-relative dynamic media rectangles (e.g. embedded live video players)."""
        if observation is None or not bounds or len(bounds) != 4:
            return None
        boxes = self._dynamic_media_regions(observation, bounds)
        raw_masks = getattr(self.engine, "state", {}).get("capture_media_masks")
        if isinstance(raw_masks, dict):
            if (raw_masks.get("entry") == self.engine.state.get("entry")
                    and raw_masks.get("index") == self.engine.state.get("index")
                    and raw_masks.get("space", "current") == "current"):
                extra = list(raw_masks.get("boxes") or [])
            else:
                extra = []
        else:
            extra = list(raw_masks or [])
        vl, vt, vr, vb = (int(v) for v in bounds)
        fw, fh = vr - vl, vb - vt
        for raw in extra:
            if not isinstance(raw, (list, tuple)) or len(raw) != 4:
                continue
            l, t, r, b = (int(v) for v in raw)
            if 0 <= l < r <= fw and 0 <= t < b <= fh:
                box = [l, t, r, b]
            else:
                cl, ct, cr, cb = max(0, l - vl), max(0, t - vt), min(fw, r - vl), min(fh, b - vt)
                if cl >= cr or ct >= cb:
                    continue
                box = [cl, ct, cr, cb]
            if box not in boxes and len(boxes) < 2:
                boxes.append(box)
        return boxes or None

    def _stable_with_pair_media(self, current, after, bounds, *, max_jitter: int = 0):
        """Check pixel stability across two frames, tolerating carousel player switches between frames.

        Every candidate exclude list stays strictly within the kernel's <=48% area & <=2 boxes budget.
        """
        after_boxes = self._media_exclude_boxes(after, bounds)
        current_boxes = self._media_exclude_boxes(current, bounds)
        candidates = [after_boxes]
        if current_boxes and current_boxes != after_boxes:
            candidates.append(current_boxes)
            if after_boxes:
                fw = int(bounds[2]) - int(bounds[0])
                fh = int(bounds[3]) - int(bounds[1])
                merged = []
                used = 0.0
                for box in (*current_boxes, *after_boxes):
                    if box in merged or len(merged) >= 2:
                        continue
                    area = float((box[2] - box[0]) * (box[3] - box[1]))
                    if used + area <= fw * fh * 0.48:
                        merged.append(box)
                        used += area
                if merged and merged not in candidates:
                    candidates.append(merged)
        for cand in candidates:
            if max_jitter > 0:
                ok = stable_with_jitter(current.png, after.png, max_jitter=max_jitter, bounds=bounds, exclude_boxes=cand)
            else:
                ok = stable(current.png, after.png, bounds=bounds, exclude_boxes=cand)
            if ok:
                return True, cand
        return False, after_boxes

    def _settled(self, initial=None, *, deadline=None, navigation=False, need_ocr=None, first_probe=None,
                 reuse_ocr_from=None, reuse_bounds=None):
        from .device import DeviceError
        started = self._clock()
        if need_ocr is None:
            need_ocr = bool(getattr(self._platform(), "NEEDS_BODY_OCR", True))
        probe_fn = getattr(self.device, "probe_image", None)
        fast_probe = callable(probe_fn)

        def next_probe():
            nonlocal fast_probe
            if fast_probe:
                try:
                    return probe_fn()
                except DeviceError:
                    raise
                except Exception:
                    fast_probe = False
            return self.device.screenshot()

        if initial is not None:
            # A just-observed transition is the first sample only. Every
            # successful settle still ends with a fresh guarded observation.
            initial = self._dismiss_guide(initial)
            current = initial.png
        elif first_probe is not None:
            # The seek already waited for deceleration and sampled this landing.
            current = first_probe
        else:
            if fast_probe:
                self._sleep(.08)
            current = next_probe()
        expires = deadline if deadline is not None else started + self.settle_seconds
        probes, observations = 1, 0
        extended = deadline is not None
        probe_bounds = self._stability_bounds(initial, navigation=navigation)
        probe_exclude = self._media_exclude_boxes(initial if initial is not None else self._last, probe_bounds)
        last_media_refresh = None
        while True:
            if probes >= 2 and self._clock() >= expires:
                # A long animation or a late image can outlast one window. Extend
                # once with the same stability rules before giving up.
                if extended:
                    break
                extended = True
                expires = self._clock() + self.settle_seconds
                self.engine.log("frame_settle_extended", seconds=round(self._clock() - started, 3), png_probes=probes)
            self._sleep(.08 if fast_probe else .25)
            probe = next_probe()
            probes += 1
            if not stable(current, probe, bounds=probe_bounds, exclude_boxes=probe_exclude):
                # Refresh dynamic media bounds periodically during streaming/scrolling:
                # a live card (e.g. Doubao livestream) often mounts mid- or late-generation,
                # long after probe #3, so a one-shot refresh misses it.
                now = self._clock()
                if (probes >= 3 and (self._hook("dynamic_media_regions") is not None or now - started >= 1.5)
                        and (last_media_refresh is None or now - last_media_refresh >= 2.0)):
                    last_media_refresh = now
                    try:
                        live_obs = self._observe()
                        observations += 1
                        probe_bounds = self._stability_bounds(live_obs, navigation=navigation)
                        probe_exclude = self._media_exclude_boxes(live_obs, probe_bounds)
                        if probe_exclude and stable(probe, live_obs.png, bounds=probe_bounds, exclude_boxes=probe_exclude):
                            current = live_obs.png
                            continue
                    except Exception:
                        pass
                current = probe
                continue
            # Fast probes (or ADB PNGs) confirm quiet pixels; final observation always
            # captures lossless ADB PNG + guarded hierarchy + geometry checks.
            after = self._observe()
            observations += 1
            check_bounds = self._stability_bounds(after, navigation=navigation)
            probe_bounds = check_bounds
            check_exclude = self._media_exclude_boxes(after, check_bounds)
            probe_exclude = check_exclude
            if fast_probe:
                if stable(probe, after.png, bounds=check_bounds, exclude_boxes=check_exclude):
                    pair_ok = True
                    next_current = probe
                elif isinstance(current, bytes):
                    # An earlier lossless frame disagreed with the new one.
                    # Settle again instead of trusting two lossy probes.
                    pair_ok = False
                    next_current = probe
                else:
                    confirm = next_probe()
                    probes += 1
                    pair_ok = type(probe) is type(confirm) and stable(probe, confirm, bounds=check_bounds, exclude_boxes=check_exclude)
                    next_current = confirm
                method = "fast_probe_lossless_observe"
            else:
                pair_ok = stable(probe, after.png, bounds=check_bounds, exclude_boxes=check_exclude)
                next_current = after.png
                method = "adb_png_hierarchy_png"
            if pair_ok:
                # A drawn MiniApp header may have required full OCR already
                # during the foreground/page check on this exact observation.
                if need_ocr and not after.texts:
                    rb = reuse_bounds if reuse_bounds is not None else getattr(self, "viewport", None)
                    jitter = int(getattr(self._platform(), "SCROLL_END_JITTER_PX", 0))
                    if (reuse_ocr_from is not None and getattr(reuse_ocr_from, "texts", None)
                            and rb is not None and after.physical_size == reuse_ocr_from.physical_size
                            and stable_with_jitter(reuse_ocr_from.png, after.png, max_jitter=jitter, bounds=rb)):
                        after.texts = [dict(item) for item in reuse_ocr_from.texts]
                    else:
                        self.device.recognize(after)
                if need_ocr and hasattr(self.engine, "decorate"):
                    after = self.engine.decorate(after)
                if not guide_visible(after):
                    self.engine.log("frame_settled", seconds=round(self._clock() - started, 3),
                                    png_probes=probes - int(initial is not None or first_probe is not None),
                                    reused_initial=initial is not None, reused_seek_probe=first_probe is not None,
                                    full_observations=observations,
                                    method=method, stable_pairs=2)
                    return after
                after = self._dismiss_guide(after)
                next_current = next_probe() if fast_probe else after.png
            current = next_current
        raise CaptureError("回答视口持续变化，无法取得稳定无损帧")

    def _swipe_in(self, bounds, direction, fraction=.43, alternate=False, *, duration=None):
        left, top, right, bottom = bounds
        height = bottom - top
        platform = self._platform()
        if duration is None:
            from .profiles import get_profile
            prof_dur = get_profile(self._last).get("swipe_duration")
            duration = float(prof_dur) if prof_dur is not None else float(getattr(platform, "DEFAULT_SWIPE_DURATION", .32))
        x_primary, x_alt = getattr(platform, "SWIPE_X_FRACTIONS", (.86, .90))
        # Stay in the right margin away from centered links/cards/long-press text,
        # while staying safely inside Android's edge back-gesture zone (<= 0.90).
        x = left + (right - left) * (x_alt if alternate else x_primary)
        distance = height * min(.70, max(.05, fraction))
        start_y = top + height * .82 if direction == "down" else top + height * .16
        end_y = start_y - distance if direction == "down" else start_y + distance
        lw, lh = self.geometry[0]
        pw, ph = self.geometry[1]
        self.device.swipe((x * lw / pw, start_y * lh / ph), (x * lw / pw, end_y * lh / ph), duration=duration, expected_package=self.package)
        return distance

    def _swipe(self, direction, fraction=.43, alternate=False, *, duration=None):
        return self._swipe_in(self.viewport, direction, fraction, alternate, duration=duration)

    def _stride(self, seams):
        recent = seams[-2:]
        height = self.viewport[3] - self.viewport[1]
        if len(recent) < 2 or any(not s.get("verified") or s["score"] < .95 or s["overlap"] < height * .35 for s in recent):
            return .43
        return min(.56, max(.43, min(s["shift"] for s in recent) / height + .08))

    def _product_stride(self, seams, *, direct):
        """Lengthen a drag only after two unambiguous, well-overlapped landings."""
        base = .48 if direct else .43
        height = self.viewport[3] - self.viewport[1]
        recent = seams[-2:]
        if len(recent) < 2 or any(
            not s.get("verified") or len(s.get("unique_content_anchors", ())) < 2
            or s["score"] < .99 or s["overlap"] < height * .40 for s in recent
        ):
            return base
        return min(.54, max(base, min(s["shift"] for s in recent) / height + .08))

    def _complete(self, current, question):
        from .device import DeviceError
        deadline = self._clock() + self.generation_timeout_seconds
        quiet_since, unchanged = self._clock(), 0
        content_seen = _answer_content_visible(current, self.viewport, question)
        direct = self.engine.state.get("entry") == "douyin-direct"
        platform = self._platform()
        use_nav = bool(getattr(platform, "USE_NAVIGATION_SETTLE", False))
        completion_fn = self._hook("completion_check")
        probe_fn = getattr(self.device, "probe_image", None)
        fast_seek = callable(probe_fn) and not direct
        fast_seek_done = False
        explicit_complete = False
        end_observations = [self._save("tail-initial", current)] if direct else []
        while self._clock() < deadline:
            check_started = self._clock()
            did_fast_seek = False
            landing = None
            if (fast_seek and not fast_seek_done and unchanged == 0 and not explicit_complete
                    and (deadline - self._clock()) > max(20.0, self.settle_seconds * 2)):
                fast_seek_done = True
                seek_started = self._clock()
                hops, stop_reason, before_probe = 0, None, None
                try:
                    t0 = self._clock()
                    cand = probe_fn()
                    if self._clock() - t0 > 2.5:
                        fast_seek = False
                        stop_reason = "slow_probe"
                    else:
                        before_probe = cand
                except DeviceError:
                    raise
                except Exception:
                    fast_seek = False
                    stop_reason = "probe_error"
                if before_probe is not None:
                    for hop in range(4):
                        if self._clock() >= deadline - max(18.0, self.settle_seconds * 1.5):
                            stop_reason = "deadline_guard"
                            break
                        landing = None
                        self._swipe("down", .68, hop % 2 == 1)
                        did_fast_seek = True
                        hops += 1
                        self._sleep(.18)
                        try:
                            t0 = self._clock()
                            after_probe = probe_fn()
                            probe_dt = self._clock() - t0
                        except DeviceError:
                            raise
                        except Exception:
                            fast_seek = False
                            stop_reason = "probe_error"
                            break
                        if probe_dt > 2.5:
                            fast_seek = False
                            stop_reason = "slow_probe"
                            break
                        if type(before_probe) is type(after_probe):
                            landing = after_probe
                        if landing is not None and stable(before_probe, after_probe, bounds=self.viewport):
                            stop_reason = "stable"
                            break
                        before_probe = after_probe
                    else:
                        stop_reason = "max_hops"
                if hops > 0 or stop_reason is not None:
                    self.engine.log("complete_fast_seek", hops=hops, stop_reason=stop_reason,
                                    seconds=round(self._clock() - seek_started, 3))
            if not did_fast_seek:
                self._swipe("down", .65, unchanged > 0)
            settle_deadline = deadline
            if (explicit_complete or unchanged >= 1) and deadline - self._clock() < self.settle_seconds:
                settle_deadline = self._clock() + self.settle_seconds
            after = self._settled(deadline=settle_deadline, navigation=use_nav, first_probe=landing)
            if network_error_visible(after):
                after = self._recover_network(after)
            from .profiles import profile_completion_visible, profile_loading_visible
            phys_labels = _physical_labels(after)
            loading = any(re.search(r"停止生成|停止回答|正在思考|思考中|生成中|正在生成|加载中|加载失败|重新加载|联网搜索中", _label(line)) for line in phys_labels)
            loading = loading or any(node.get("class_name", "").endswith("ProgressBar") for node in after.nodes)
            loading = loading or profile_loading_visible(after, phys_labels)
            platform_complete = True
            explicit_complete = False
            if callable(completion_fn):
                loading, platform_complete, explicit_complete = completion_fn(after, self.viewport, loading)
            if not loading and profile_completion_visible(after, self.viewport):
                platform_complete = True
                explicit_complete = True
            marker_used = False
            if not loading and not explicit_complete:
                for item in role_labels(after, "completion_marker"):
                    box = item["bounds"]
                    if self.viewport[1] <= box[1] < box[3] <= self.viewport[3]:
                        explicit_complete = True
                        marker_used = True
                        break
            content_seen = content_seen or _answer_content_visible(after, self.viewport, question)
            compare_bounds = self._stability_bounds(after, navigation=use_nav)
            is_quiet, _ = self._stable_with_pair_media(current, after, compare_bounds, max_jitter=0)
            if platform_complete and not loading and is_quiet:
                unchanged += 1
            else:
                unchanged, quiet_since = 0, self._clock()
            current = after
            if direct:
                end_observations.append(self._save("tail-probe", current))
            quiet_target = min(self.quiet_seconds, 2.5) if explicit_complete else self.quiet_seconds
            elapsed_quiet = self._clock() - quiet_since
            if content_seen and platform_complete and unchanged >= 2 and elapsed_quiet >= quiet_target:
                self.engine.log("answer_generation_complete", probes=unchanged, quiet_seconds=elapsed_quiet, answer_content_confirmed=True)
                self._latest_tail_evidence = self._save("generation-complete", current)
                self._marker_used = marker_used
                self._direct_tail_ready = self.engine.state.get("entry") == "douyin-direct"
                self._direct_end_observations = end_observations[-3:]
                return current
            if content_seen and unchanged:
                # Schedule the next real scroll near the end of the quiet
                # window. Allow for part of the last round trip, never for
                # extra seek hops. Only elapsed time above can certify it.
                now = self._clock()
                allowance = (now - check_started) / 2 if unchanged == 1 and not did_fast_seek else 0
                wait = min(deadline, quiet_since + quiet_target - allowance) - now
                if wait > 0:
                    self._sleep(wait)
            else:
                self._sleep(.2)
        raise CaptureError("未确认实际回答正文、仍在生成或未证明真实到底，拒绝提前采集")

    def _direct_identity_verified(self, question):
        from .platforms import douyin_direct
        return douyin_direct.capture_identity(self.engine, question)

    def _top(self, current, question):
        from .device import DeviceError
        deadline, unchanged = self._clock() + 180, 0
        top_observations = []
        direct = self.engine.state.get("entry") == "douyin-direct"
        use_nav = bool(getattr(self._platform(), "USE_NAVIGATION_SETTLE", False))
        if direct:
            if not self._direct_identity_verified(question) or not getattr(self, "_direct_tail_ready", False):
                raise CaptureError("直接入口缺少本次发送证据或最新回答末尾证据，不能查找历史同题")
            self._direct_tail_ready = False
            self._direct_backtrack = [{"observation": self._save("latest-tail-start", current)}]
        source = None if (direct or not getattr(self, "attempt", None)) else self._search_source(question)
        probe_fn = getattr(self.device, "probe_image", None)
        fast_seek = callable(probe_fn) and not direct
        # Search-entry single-answer pages (Douyin / Toutiao) have no prior chat history above;
        # chat apps use a controlled non-fling stride and stop as soon as any
        # user bubble band appears so older history is never overshot.
        seek_fraction = .65 if source else .48
        seek_duration = .32 if source else .38
        seek_sleep = .18 if source else .22
        seek_max_hops = 6 if source else 4
        expected_size = tuple(self.geometry[1]) if getattr(self, "geometry", None) else tuple(current.physical_size)
        while self._clock() < deadline:
            target = direct_question_bubble(current, question, self.viewport) if direct else question_bubble(current, question, self.viewport)
            if target:
                return current, target
            self.engine.log("question_top_not_confirmed", exact_question_found=False, unchanged=unchanged)
            if unchanged >= 2:
                source = source or self._search_source(question)
                if source and _answer_content_visible(current, self.viewport, question):
                    top_observations.append(self._save("answer-top", current))
                    return current, {"bounds": self.viewport, "method": "search_entry_and_verified_answer_top",
                                     "question_visible": False, "source_observation": str(source),
                                     "top_observations": top_observations[-3:]}
                raise CaptureError("已到历史会话顶部但未找到本题完整问题气泡")
            if getattr(self, "attempt", None) is not None:
                top_observations.append(self._save("top-search", current))
            fragment = latest_user_bubble(current, self.viewport) if direct else None
            direction = "down" if fragment and fragment["clipped_bottom"] else "up"
            did_swipe = False
            bubble_near = False
            landing = None
            if fast_seek and unchanged == 0:
                seek_started = self._clock()
                probe_bounds = self._stability_bounds(current, navigation=use_nav)
                before_probe = None
                stop_reason = None
                hops = 0
                try:
                    t0 = self._clock()
                    cand = probe_fn()
                    probe_dt = self._clock() - t0
                    if probe_dt > 2.5 or (isinstance(cand, np.ndarray) and (cand.shape[1], cand.shape[0]) != expected_size):
                        fast_seek = False
                        stop_reason = "slow_probe" if probe_dt > 2.5 else "probe_shape_mismatch"
                    else:
                        before_probe = cand
                except DeviceError:
                    raise
                except Exception:
                    fast_seek = False
                    stop_reason = "probe_error"
                if before_probe is not None and not source and _probe_has_user_bubble(before_probe, self.package, self.viewport):
                    bubble_near = True
                    stop_reason = "bubble_already_visible"
                    before_probe = None
                if before_probe is not None:
                    for hop in range(seek_max_hops):
                        if self._clock() >= deadline:
                            stop_reason = "deadline"
                            break
                        landing = None
                        self._swipe("up", seek_fraction, hop % 2 == 1, duration=seek_duration)
                        did_swipe = True
                        hops += 1
                        self._sleep(seek_sleep)
                        try:
                            t0 = self._clock()
                            after_probe = probe_fn()
                            probe_dt = self._clock() - t0
                        except DeviceError:
                            raise
                        except Exception:
                            fast_seek = False
                            stop_reason = "probe_error"
                            break
                        if probe_dt > 2.5:
                            fast_seek = False
                            stop_reason = "slow_probe"
                            break
                        if type(before_probe) is not type(after_probe) or (
                            isinstance(after_probe, np.ndarray) and (after_probe.shape[1], after_probe.shape[0]) != expected_size
                        ):
                            fast_seek = False
                            stop_reason = "probe_type_mismatch"
                            break
                        landing = after_probe
                        if stable(before_probe, after_probe, bounds=probe_bounds):
                            stop_reason = "stable"
                            break
                        if not source and _probe_has_user_bubble(after_probe, self.package, self.viewport):
                            stop_reason = "bubble_detected"
                            break
                        before_probe = after_probe
                    else:
                        stop_reason = "max_hops"
                if hops > 0 or stop_reason is not None:
                    self.engine.log("top_fast_seek", hops=hops, stop_reason=stop_reason,
                                    seconds=round(self._clock() - seek_started, 3),
                                    search_entry=bool(source))
            if not did_swipe:
                if bubble_near:
                    self._swipe("up", .40, unchanged > 0, duration=.38)
                elif direct:
                    stride = .12 if fragment else (.55 if unchanged == 0 else .43)
                    self._swipe(direction, stride, unchanged > 0, duration=.42)
                else:
                    stride = .12 if fragment else (.65 if source else .48)
                    self._swipe(direction, stride, unchanged > 0, duration=.38)
            after = self._settled(navigation=use_nav, first_probe=landing)
            if direct:
                path = self._save("latest-question-backtrack", after)
                seam = direct_scroll_seam(current, after, self.viewport, direction)
                self._direct_backtrack.append({"observation": path, "seam": seam})
            compare_bounds = self._stability_bounds(after, navigation=use_nav)
            is_quiet, _ = self._stable_with_pair_media(current, after, compare_bounds, max_jitter=0)
            unchanged = unchanged + 1 if is_quiet else 0
            current = after
        # Always check the final settled frame before declaring a timeout.
        target = direct_question_bubble(current, question, self.viewport) if direct else question_bubble(current, question, self.viewport)
        if target:
            return current, target
        raise CaptureError("180秒内未定位到本题完整问题气泡")

    def _search_source(self, question):
        from .platforms import PLATFORMS
        platform = PLATFORMS.get(self.engine.state.get("entry"))
        source = self.attempt.parent / "entry-source"
        if platform is None or not platform.REENTER_SUPPORTED or not (source / "observation.json").is_file():
            return None
        observation = load_observation(source)
        if (platform.PACKAGE == self.package and platform.results_loaded(observation, question)
                and (platform.brand_entry_defaults(observation) or platform.platform_entry_visible(observation))):
            return source
        return None

    def _question_start(self, current, question):
        step = "capture.question_top"
        if self.engine.state.get("entry") == "douyin-direct":
            if not self._direct_identity_verified(question):
                raise CaptureError("直接入口缺少已验证的本次发送证据，不能改用全局同题匹配")
            if not getattr(self, "_direct_tail_ready", False):
                current = self._complete(current, question)
            current, _ = self._top(current, question)
            return self._position(current, question)

        def ready(item):
            if (item.package != self.package or not answer_page_ready(item)
                    or (tuple(item.logical_size), tuple(item.physical_size)) != self.geometry
                    or (self.answer_page_check is not None and not self.answer_page_check(item))):
                return False
            target = question_bubble(item, question, self.viewport)
            return bool(target and (target["bounds"][1] - self.viewport[1]) / (self.viewport[3] - self.viewport[1]) <= .20)

        if self._search_source(question) or not hasattr(self.engine, "prefer_goal") or not self.engine.prefer_goal(step, current):
            try:
                current, target = self._top(current, question)
                if target.get("question_visible") is False:
                    self.engine.resolve_capture_request(step)
                    return current, target
                return self._position(current, question)
            except CaptureError:
                if not hasattr(self.engine, "prefer_goal"):
                    raise
        current = self.engine.perform(step, "取得包含本题完整原题的正文首屏；可选择回顶按钮、导航或页面角色；不新建会话、不输入、不发送，仍须完整原题位于首屏顶部", self.package, ready)
        self._question_method_used = True
        current = self._settled(current)
        if not ready(current):
            raise CaptureError("导航后首屏未保留完整原题，不能开始正式截图")
        return current, question_bubble(current, question, self.viewport)

    def _position(self, current, question, *, verified_top=None):
        direct = self.engine.state.get("entry") == "douyin-direct"
        if direct and not self._direct_identity_verified(question):
            raise CaptureError("直接入口原题定位缺少本次发送证据")
        if not question_bubble(current, question, self.viewport) and self._search_source(question):
            if verified_top is not None:
                saved_obs, saved_target = verified_top
                if (saved_target.get("question_visible") is False
                        and current.package == saved_obs.package
                        and (tuple(current.logical_size), tuple(current.physical_size)) == (tuple(saved_obs.logical_size), tuple(saved_obs.physical_size))
                        and stable(saved_obs.png, current.png, bounds=self.viewport)):
                    return current, saved_target
            current, target = self._top(current, question)
            if target.get("question_visible") is False:
                return current, target
        prev_obs = None
        prev_ratio = None
        last_fraction = 0.0
        last_direction = None
        saw_verified_target = False
        overshoot_count = 0
        missing_streak = 0
        retop_count = 0
        use_nav = bool(getattr(self._platform(), "USE_NAVIGATION_SETTLE", False))
        for attempt in range(12):
            target = direct_question_bubble(current, question, self.viewport) if direct else question_bubble(current, question, self.viewport)
            if not target:
                if direct and not (saw_verified_target and last_direction == "down"):
                    raise CaptureError("已核对的本次问题在首帧定位时丢失，不能继续扫描旧同题")
                if saw_verified_target and last_direction == "down":
                    overshoot_count += 1
                missing_streak += 1
                if (not direct and last_direction == "up" and prev_obs is not None
                        and stable(prev_obs.png, current.png, bounds=self._stability_bounds(current, navigation=use_nav))):
                    # Reached the very top ceiling with no bubble (e.g. tall welcome carousel pushed bubble below viewport).
                    self._swipe("down", .35, attempt > 0, duration=.48)
                    prev_obs, prev_ratio, last_direction = current, None, "down"
                    last_fraction = .35
                    missing_streak = 0
                    current = self._settled(navigation=use_nav)
                    continue
                if not direct and missing_streak >= 2 and retop_count < 2:
                    # Bubble moved far off-screen (WebView jump or fling overshoot); re-acquire with full controlled _top()
                    # instead of burning attempts on tiny fixed upward steps.
                    retop_count += 1
                    self.engine.log("question_top_reacquire", attempt=attempt, missing_streak=missing_streak, retop_count=retop_count)
                    current, _ = self._top(current, question)
                    overshoot_count = max(overshoot_count, 1)
                    missing_streak = 0
                    prev_obs, prev_ratio, last_direction = None, None, None
                    last_fraction = 0.0
                    continue
                step_back = min(.30, max(.08, last_fraction * .55)) if last_direction == "down" else .25
                self._swipe("up", step_back, attempt > 0, duration=.52 if overshoot_count else .38)
                prev_obs, prev_ratio, last_direction = current, None, "up"
                last_fraction = step_back
            else:
                saw_verified_target = True
                missing_streak = 0
                ratio = (target["bounds"][1] - self.viewport[1]) / (self.viewport[3] - self.viewport[1])
                if ratio <= .20:
                    return current, target
                if (last_direction == "down" and prev_obs is not None
                        and stable(prev_obs.png, current.png, bounds=self._stability_bounds(current, navigation=use_nav))
                        and ratio <= .82 and target["bounds"][3] <= self.viewport[3]
                        and _answer_content_visible(current, self.viewport, question)):
                    self.engine.log("question_top_at_scroll_end", ratio=round(ratio, 3), attempts=attempt)
                    return current, target
                if (overshoot_count >= 2 and ratio <= .35
                        and _answer_content_visible(current, self.viewport, question)):
                    self.engine.log("question_top_accepted_after_overshoot",
                                    ratio=round(ratio, 3), overshoots=overshoot_count, attempts=attempt)
                    return current, target
                needed = max(.05, ratio - .08)
                if prev_ratio is not None and last_direction == "down" and prev_ratio - ratio >= .02:
                    gain = min(1.8, max(.5, last_fraction / (prev_ratio - ratio)))
                    damp = .55 ** overshoot_count if overshoot_count else .90
                    fraction = min(.58, max(.05, needed * gain * damp))
                elif overshoot_count:
                    fraction = min(.30, max(.05, needed * (.55 ** overshoot_count)))
                else:
                    fraction = min(.58, max(.07, needed * .90))
                self._swipe("down", fraction, duration=.65 if overshoot_count else .45)
                prev_obs, prev_ratio, last_direction = current, ratio, "down"
                last_fraction = fraction
            current = self._settled(navigation=use_nav)
        raise CaptureError("无法将完整本题问题定位到正式首帧顶部")

    def _citations(self, current, pending=False):
        try:
            state = citation_state(current, self.viewport)
        except CaptureError:
            if not hasattr(self.engine, "perception"):
                raise
            current = self.engine.perception(current, "引用标题或展开列表发生变化，绑定citations_header及当前可见citations_rows")
            state = citation_state(current, self.viewport)
        if pending and not state["present"]:
            raise CaptureError("引用修复断点的原始标题已不可见，拒绝先滚动改变修复现场")
        if not state["present"] or state["expanded"] and not pending:
            return current, state
        canonical = state["header"]["canonical"]
        platform = self._platform()
        spec_fn = self._hook("citation_expand_spec")
        spec = spec_fn(state) if spec_fn is not None else None
        if spec is not None:
            defaults, hints = spec
        else:
            default = {"actions": [{"type": "tap", "target": {"kind": "ocr", "pattern": TITLE_HINT, "region": [0, self.viewport[1] / current.physical_size[1], 1, (self.viewport[1] + (self.viewport[3] - self.viewport[1]) * .58) / current.physical_size[1]], "offset": [.5, .5]}}]}
            if state.get("method"):
                default = {"actions": [{"type": "tap", "target": {"kind": "ocr", "pattern": "^" + re.escape(state["header"]["text"]) + "$"}}]}
            defaults = (default,)
            hints = (TITLE_HINT,)
        has_sheet = bool(getattr(platform, "HAS_CITATION_SHEET", False))
        self.engine.log("citation_expansion_requested", risk="toggle")
        extend_sheet = (lambda obs: _citation_sheet_state(obs, require_ocr=False) is not None) if has_sheet else None
        result = self.engine.perform("citation.expand", "保留当前回答展开后的真实引用资料；可逐步导航或重新识别，完成条件是同一引用标题及独立资料行", self.package,
                                     lambda observation: observation.package == self.package and citation_state(observation, self.viewport, canonical)["expanded"],
                                     defaults=defaults, hints=hints, risk="toggle", extend_if=extend_sheet)
        in_sheet = has_sheet and _citation_sheet_state(result, require_ocr=False) is not None
        sheet_needs_ocr = bool(getattr(platform, "CITATION_SHEET_NEEDS_OCR", False))
        use_nav = bool(getattr(platform, "USE_NAVIGATION_SETTLE", False))
        prev_allow = getattr(self, "_allow_citation_sheet", False)
        if in_sheet:
            self._allow_citation_sheet = True
        try:
            current = self._settled(
                result,
                navigation=use_nav,
                need_ocr=True if (in_sheet and sheet_needs_ocr) else None,
            )
        finally:
            self._allow_citation_sheet = prev_allow
        verified = citation_state(current, self.viewport, canonical)
        if not verified["expanded"]:
            raise CaptureError("引用点击后未能独立确认真实资料行，不能重放切换控件")
        self.engine.log("citations_expanded", independent_rows_verified=True, mode=verified.get("mode", "inline"))
        return current, verified

    def _close_citation_sheet(self, current):
        platform = self._platform()
        if not getattr(platform, "HAS_CITATION_SHEET", False) or _citation_sheet_state(current, require_ocr=False) is None:
            return current
        close_spec_fn = self._hook("citation_sheet_close_spec")
        if close_spec_fn is None:
            return current
        defaults, goal, hints, risk = close_spec_fn()

        def closed(obs):
            return obs.package == self.package and _citation_sheet_state(obs, require_ocr=False) is None and answer_page_ready(obs)

        result = self.engine.perform(
            "citation.close_sheet",
            goal,
            self.package,
            closed,
            defaults=defaults,
            hints=hints,
            risk=risk,
        )
        self._allow_citation_sheet = False
        return self._settled(result, navigation=True) if hasattr(self, "viewport") else result

    def _capture_citation_sheet(self, current, citations):
        platform = self._platform()
        if not getattr(platform, "HAS_CITATION_SHEET", False) or citations.get("mode") != "sheet":
            return current, None
        fixed_sheet_vp = bool(getattr(platform, "CITATION_SHEET_FIXED_VIEWPORT", False))
        prev_allow = getattr(self, "_allow_citation_sheet", False)
        self._allow_citation_sheet = True
        try:
            sheet = _citation_sheet_state(current, require_ocr=True)
            if sheet is not None and sheet.get("tab_switch_needed") and sheet.get("header_bounds"):
                hb = sheet["header_bounds"]
                lw, lh = self.geometry[0]
                pw, ph = self.geometry[1]
                tap_pt = (((hb[0] + hb[2]) / 2) * lw / pw, ((hb[1] + hb[3]) / 2) * lh / ph)
                self.device.tap(tap_pt, expected_package=self.package)
                self._sleep(.35)
                current = self._settled(navigation=True, need_ocr=True)
                sheet = _citation_sheet_state(current, require_ocr=True)
            if sheet is None or not sheet["rows"]:
                raise CaptureError("参考资料底栏不可用，无法采集引用列表")
            sheet_vp = tuple(sheet["viewport"])
            sheet_top_ref = sheet["sheet_bounds"][1]
            saved_vp = self.viewport
            self.viewport = sheet_vp
            try:
                frame1 = crop(current.png, sheet_vp)
                frame1_file = self.attempt / "citation-sheet-001.png"
                frame1_file.write_bytes(frame1)
                frames = [frame1]
                frame_files = [str(frame1_file)]
                seams = []
                frame_viewports = [{"viewport_physical": list(sheet_vp)}]
                self._save("citation-sheet-first", current)
                deadline, unchanged = self._clock() + self.timeout_seconds, 0
                conservative_sheet = False
                while unchanged < 2:
                    if self._clock() >= deadline:
                        raise CaptureError("参考资料底栏滚动采集超时且未证明到底")
                    stride = .30 if conservative_sheet else self._stride(seams)
                    swipe_dur = .48 if conservative_sheet else .34
                    distance = self._swipe_in(sheet_vp, "down", stride, alternate=unchanged > 0, duration=swipe_dur)
                    after = self._settled(navigation=True, need_ocr=False)
                    after_sheet = _citation_sheet_state(after, require_ocr=False)
                    if after_sheet is None:
                        raise CaptureError("参考资料底栏在滚动期间意外关闭")
                    after_vp = sheet_vp if (fixed_sheet_vp and abs(after_sheet["sheet_bounds"][1] - sheet_top_ref) <= after.physical_size[1] * .05) else tuple(after_sheet["viewport"])
                    # Half-expanded BottomSheetBehavior may expand to full height on the first upward drag.
                    if after_vp[1] < sheet_vp[1] - after.physical_size[1] * .05:
                        sheet_vp = after_vp
                        sheet_top_ref = after_sheet["sheet_bounds"][1]
                        self.viewport = sheet_vp
                        if len(frames) == 1 and 1 in after_sheet["row_indices"]:
                            frame1 = crop(after.png, sheet_vp)
                            frame1_file.write_bytes(frame1)
                            frames = [frame1]
                            frame_viewports = [{"viewport_physical": list(sheet_vp)}]
                            seams = []
                            current = after
                            unchanged = 0
                            self._save("citation-sheet-expanded", after)
                            continue
                    if after_vp == sheet_vp and stable(current.png, after.png, bounds=sheet_vp):
                        unchanged += 1
                        current = after
                        continue
                    unchanged = 0
                    frame = crop(after.png, after_vp)
                    try:
                        seam = match_overlap(frames[-1], frame, expected_shift=distance)
                    except CaptureError:
                        after = self._settled(after, navigation=True, need_ocr=False)
                        after_sheet = _citation_sheet_state(after, require_ocr=False)
                        if after_sheet is None:
                            raise CaptureError("参考资料底栏在重试接缝期间意外关闭")
                        after_vp = sheet_vp if (fixed_sheet_vp and abs(after_sheet["sheet_bounds"][1] - sheet_top_ref) <= after.physical_size[1] * .05) else tuple(after_sheet["viewport"])
                        frame = crop(after.png, after_vp)
                        try:
                            seam = self._retry_seam("citation_sheet", frame_files[-1], frames[-1], frame,
                                                    frame_viewports[-1], {"viewport_physical": after_vp}, after, distance)
                        except CaptureError as seam_err:
                            if not isinstance(seam_err, SeamError) or seam_err.code != "weak_bands":
                                raise
                            recovered = None
                            for back_step in range(1, 3):
                                self._swipe_in(sheet_vp, "up", .20, alternate=back_step % 2 == 1, duration=.48)
                                cand_obs = self._settled(navigation=True, need_ocr=False)
                                cand_sheet = _citation_sheet_state(cand_obs, require_ocr=False)
                                if cand_sheet is None:
                                    raise CaptureError("参考资料底栏在回撤接缝期间意外关闭") from seam_err
                                cand_vp = sheet_vp if (fixed_sheet_vp and abs(cand_sheet["sheet_bounds"][1] - sheet_top_ref) <= cand_obs.physical_size[1] * .05) else tuple(cand_sheet["viewport"])
                                cand_frame = crop(cand_obs.png, cand_vp)
                                if stable(frames[-1], cand_frame):
                                    break
                                try:
                                    cand_seam = match_overlap(frames[-1], cand_frame)
                                except CaptureError:
                                    continue
                                if cand_seam["verified"] and cand_seam["shift"] > 0 and image_size(cand_frame)[1] > cand_seam["overlap"]:
                                    recovered = (cand_obs, cand_vp, cand_frame, cand_seam, back_step)
                                    break
                            if recovered is None:
                                raise
                            after, after_vp, frame, seam, back_step = recovered
                            conservative_sheet = True
                            self.engine.log("citation_sheet_seam_backtrack_recovered", frame=len(frames) + 1,
                                            backtrack_steps=back_step, seam=seam)
                    if not seam["verified"] or seam["shift"] < 0 or image_size(frame)[1] <= seam["overlap"]:
                        raise CaptureError("参考资料底栏接缝未证明连续新增内容")
                    sheet_vp = after_vp
                    self.viewport = sheet_vp
                    frames.append(frame)
                    seams.append(seam)
                    frame_viewports.append({"viewport_physical": list(sheet_vp)})
                    f = self.attempt / f"citation-sheet-{len(frames):03d}.png"
                    f.write_bytes(frame)
                    frame_files.append(str(f))
                    self._save("citation-sheet-scroll", after)
                    self.engine.log("citation_sheet_frame_captured", frame=len(frames), seam=seam)
                    current = after
                # On scroll-end, if the platform exposed a taller fade-free bottom bound (e.g. Kimi removes
                # its bottom scroll-fade once at the end), extend the final verified frame to include the last row.
                end_sheet = _citation_sheet_state(current, require_ocr=False)
                full_bottom = int(end_sheet.get("full_bottom") or 0) if end_sheet else 0
                if full_bottom > sheet_vp[3] and full_bottom <= current.physical_size[1]:
                    end_vp = (sheet_vp[0], sheet_vp[1], sheet_vp[2], full_bottom)
                    full_frame = crop(current.png, end_vp)
                    if len(frames) == 1:
                        frames[0] = full_frame
                        Path(frame_files[0]).write_bytes(full_frame)
                        frame_viewports[0] = {"viewport_physical": list(end_vp)}
                    else:
                        try:
                            end_seam = match_overlap(frames[-2], full_frame)
                        except CaptureError:
                            end_seam = None
                        if end_seam and end_seam["verified"] and end_seam["shift"] >= 0 and image_size(full_frame)[1] > end_seam["overlap"]:
                            frames[-1] = full_frame
                            seams[-1] = end_seam
                            Path(frame_files[-1]).write_bytes(full_frame)
                            frame_viewports[-1] = {"viewport_physical": list(end_vp)}
            finally:
                self.viewport = saved_vp
            current = self._close_citation_sheet(current)
            self.engine.log("citation_sheet_captured", frames=len(frames), seams=len(seams))
            return current, {
                "present": True,
                "complete": True,
                "header": citations["header"]["canonical"],
                "method": citations.get("method", "reference_sheet"),
                "frame_count": len(frames),
                "frame_files": frame_files,
                "seams": seams,
                "frame_viewports": frame_viewports,
                "end_confirmed": True,
                "seams_verified": True,
            }
        finally:
            self._allow_citation_sheet = prev_allow

    def _safe_leave_citation_detail(self, detail_obs):
        try:
            return self._return_from_citation_detail(detail_obs)
        except Exception:
            return None

    def _citation_probe(self, observed_at, interval):
        # Space the samples from the observation, including time spent on OCR.
        remaining = interval - (self._clock() - observed_at)
        if remaining > 0:
            self._sleep(remaining)
        probe_fn = getattr(self.device, "probe_image", None)
        if callable(probe_fn):
            try:
                probe = probe_fn()
                if probe is not None:
                    return probe
            except DeviceError:
                raise
            except Exception:
                pass
        return self.device.screenshot()

    def _citation_tap_points(self, current, row):
        """Return ordered logical tap points across a citation title, avoiding lower-center floating overlays."""
        box = row["bounds"]
        pw, ph = current.physical_size
        bw = max(box[2] - box[0], 1)
        cy = (box[1] + box[3]) / 2
        lower_third = box[3] >= self.viewport[1] + (self.viewport[3] - self.viewport[1]) * .65
        avoid_lo, avoid_hi = pw * .44, pw * .56

        def _dodge_center(x):
            x = max(box[0] + min(bw * .12, 24), min(box[2] - min(bw * .08, 16), x))
            if lower_third and avoid_lo <= x <= avoid_hi:
                if box[0] + bw * .15 < avoid_lo:
                    return max(box[0] + bw * .15, avoid_lo - pw * .03)
                if box[2] > avoid_hi + pw * .04:
                    return min(box[2] - pw * .02, avoid_hi + pw * .04)
            return x

        raw_xs = [
            _dodge_center(box[0] + min(bw * .35, pw * .35)),
            _dodge_center(box[0] + min(bw * .68, pw * .72)),
            _dodge_center(box[0] + min(bw * .20, pw * .22)),
        ]
        px_points = []
        for x in raw_xs:
            if not any(abs(x - prev_x) < max(24.0, pw * .04) for prev_x, _ in px_points):
                px_points.append((x, cy))
        return [physical_to_logical(pt, current.physical_size, current.logical_size) for pt in px_points]

    def _wait_citation_detail(self, source_obs, row, tap_point, retry_points=None):
        timeout = self.settle_seconds if self.settle_seconds < 5.0 else max(self.settle_seconds, 18.0)
        started = self._clock()
        deadline = started + timeout
        retry_interval = min(2.8, timeout * .30)
        points = list(retry_points) if retry_points else [tap_point]
        retry_index = 0
        last_tap_at = started
        entered_detail = False
        last_obs = source_obs
        while self._clock() < deadline:
            obs = self.device.observe(ocr=False)
            observed_at = self._clock()
            self._last = obs
            last_obs = obs
            if obs.package != self.package:
                raise CaptureError(f"点击参考文献第{row['index']}篇后前台应用发生变化，已停止采集")
            validate_geometry(obs.logical_size, obs.physical_size)
            if (tuple(obs.logical_size), tuple(obs.physical_size)) != self.geometry:
                raise CaptureError(f"点击参考文献第{row['index']}篇后窗口尺寸变化，停止采集")
            still_chat = obs.activity == source_obs.activity and answer_page_ready(obs)
            if still_chat:
                if (retry_index < len(points)
                        and self._clock() - last_tap_at >= retry_interval
                        and stable(source_obs.png, obs.png, bounds=self.viewport)):
                    self.device.tap(points[retry_index], expected_package=self.package)
                    retry_index += 1
                    last_tap_at = self._clock()
                self._sleep(.3)
                continue
            entered_detail = True
            w, h = obs.physical_size
            content_bounds = (0, int(h * .06), w, int(h * .96))
            if ((_citation_detail_loading(obs) and not _citation_detail_error(obs))
                    or not _citation_body_visible(obs.png)):
                self._sleep(.3)
                continue
            self.device.recognize(obs)
            if hasattr(self.engine, "decorate"):
                obs = self.engine.decorate(obs)
            self._last = obs
            last_obs = obs
            if _citation_detail_error(obs):
                self._save(f"citation-detail-{row['index']:02d}-error", obs)
                self._safe_leave_citation_detail(obs)
                self._last = obs
                raise CaptureError(f"参考文献第{row['index']}篇详情页加载异常，拒绝交付异常截图")
            if _citation_detail_valid(obs, row["title"], self.package):
                probe = self._citation_probe(observed_at, .20)
                if stable(obs.png, probe, bounds=content_bounds):
                    return obs
                continue
            self._sleep(.3)
        self._save(f"citation-detail-{row['index']:02d}-timeout", last_obs)
        returned_obs = None
        if entered_detail:
            returned_obs = self._safe_leave_citation_detail(last_obs)
        self._last = returned_obs if returned_obs is not None else last_obs
        if not entered_detail:
            raise CaptureError(f"点击参考文献第{row['index']}篇后未能进入详情页")
        raise CaptureError(f"参考文献第{row['index']}篇详情页超时未完成加载或标题不匹配")

    def _detail_needs_bottom_scroll(self, detail_obs) -> bool:
        """Return False only when the detail WebView explicitly reports non-scrollable with nothing clipped."""
        pkg_nodes = [n for n in detail_obs.nodes if n.get("package") == self.package]
        page_wrap = next((n for n in pkg_nodes if n.get("resource_id") == "pageWrap"), None)
        any_scrollable = any(n.get("scrollable") for n in pkg_nodes)
        if page_wrap is not None and not page_wrap.get("scrollable") and not any_scrollable:
            lh = detail_obs.logical_size[1]
            btn = next((n for n in pkg_nodes if str(n.get("text") or "").strip() == "查看资料原文"), None)
            bar_top = btn["bounds"][1] if btn else lh * .84
            has_clipped = any(
                n.get("class_name") == "android.widget.TextView"
                and str(n.get("text") or "").strip() not in ("", "以上资料由相关企业上传")
                and n["bounds"][3] > bar_top + 4
                for n in pkg_nodes
            )
            if not has_clipped:
                return False
        return True

    def _scroll_citation_detail_to_bottom(self, source_obs, detail_obs, row):
        """Return the bottom frame and the independent scroll that confirmed it."""
        if not self._detail_needs_bottom_scroll(detail_obs):
            return None, None
        lw, lh = detail_obs.logical_size
        check_bounds = citation_scroll_bounds(detail_obs)
        swipe_x = lw * .50
        start_y, end_y = lh * .74, lh * .20
        previous = detail_obs
        label = f"参考文献第{row['index']}篇详情页"
        for _ in range(8):
            self.device.swipe((swipe_x, start_y), (swipe_x, end_y), duration=.25, expected_package=self.package)
            self._sleep(.30)
            for _ in range(5):
                current = self.device.observe(ocr=False)
                observed_at = self._clock()
                self._last = current
                if current.package != self.package:
                    raise CaptureError(f"滚动{label}期间前台应用发生变化，已停止采集")
                validate_geometry(current.logical_size, current.physical_size)
                if ((tuple(current.logical_size), tuple(current.physical_size)) != self.geometry
                        or current.activity != detail_obs.activity
                        or current.activity == source_obs.activity and answer_page_ready(current)):
                    raise CaptureError(f"滚动{label}期间窗口变化，未确认到底")
                if _citation_detail_error(current):
                    raise CaptureError(f"{label}出现加载异常")
                if _citation_detail_loading(current) or not _citation_body_visible(current.png):
                    self._sleep(.18)
                    continue
                # Only an actual subsequent scroll with no displacement proves
                # the end. A read-only probe just checks the animation stopped.
                at_end = stable(previous.png, current.png, bounds=check_bounds)
                if at_end or stable(current.png, self._citation_probe(observed_at, .18), bounds=check_bounds):
                    break
            else:
                raise CaptureError(f"{label}未稳定或仍在加载，未确认到底")
            if at_end:
                break
            previous = current
        else:
            raise CaptureError(f"{label}仍在滚动，未确认到底")
        if previous is detail_obs:
            return None, current
        if stable(detail_obs.png, previous.png, bounds=check_bounds):
            raise CaptureError(f"{label}滚动后回到原位，未确认到底")
        self.device.recognize(previous)
        if hasattr(self.engine, "decorate"):
            previous = self.engine.decorate(previous)
        self._last = previous
        if _citation_detail_error(previous) or _citation_detail_loading(previous):
            raise CaptureError(f"{label}滚到底部后出现加载异常")
        return previous, current


    def _detail_back_button_point(self, obs):
        lw, lh = obs.logical_size
        back_re = re.compile(r"^(?:返回|关闭|back|close)$", re.I)
        for node in obs.nodes:
            if node.get("package") not in ("", self.package):
                continue
            if not node.get("clickable"):
                continue
            b = node.get("bounds")
            if not isinstance(b, (list, tuple)) or len(b) != 4:
                continue
            if b[0] < 0 or b[1] < 0 or b[2] > lw * .25 or b[3] > lh * .14 or b[2] <= b[0] or b[3] <= b[1]:
                continue
            label = str(node.get("description") or node.get("text") or "").strip()
            if label and back_re.fullmatch(label):
                return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        return None

    def _return_from_citation_detail(self, detail_obs):
        timeout = max(self.settle_seconds, 1.0)
        started = self._clock()
        deadline = started + timeout
        retry_after = min(3.0, timeout * .35)
        self.device.press("back", expected_package=self.package)
        retry_count = 0
        last_back_at = started
        first_poll = True
        while self._clock() < deadline:
            self._sleep(.45 if first_poll else .3)
            first_poll = False
            obs = self.device.observe(ocr=False)
            observed_at = self._clock()
            self._last = obs
            if obs.package != self.package:
                raise CaptureError("从参考文献详情返回后前台应用发生变化")
            validate_geometry(obs.logical_size, obs.physical_size)
            if (tuple(obs.logical_size), tuple(obs.physical_size)) != self.geometry:
                raise CaptureError("从参考文献详情返回后窗口尺寸发生变化")
            if obs.activity == detail_obs.activity and stable(detail_obs.png, obs.png, bounds=self.viewport):
                if retry_count < 2 and self._clock() - last_back_at >= retry_after:
                    back_btn = self._detail_back_button_point(obs) if retry_count == 0 else None
                    if back_btn is not None:
                        self.device.tap(back_btn, expected_package=self.package)
                    else:
                        self.device.press("back", expected_package=self.package)
                    retry_count += 1
                    last_back_at = self._clock()
                continue
            self.device.recognize(obs)
            if hasattr(self.engine, "decorate"):
                obs = self.engine.decorate(obs)
            self._last = obs
            back_in_answer = answer_page_ready(obs) and (self.answer_page_check is None or self.answer_page_check(obs))
            if back_in_answer:
                probe_fn = getattr(self.device, "probe_image", None)
                if callable(probe_fn) and not guide_visible(obs):
                    try:
                        probe = self._citation_probe(observed_at, .18)
                        if stable(obs.png, probe, bounds=self._stability_bounds(obs)):
                            return obs
                    except DeviceError:
                        raise
                    except Exception:
                        pass
                return self._settled(obs)
            if retry_count < 2 and self._clock() - last_back_at >= retry_after:
                self.device.press("back", expected_package=self.package)
                retry_count += 1
                last_back_at = self._clock()
        raise CaptureError("查看参考文献详情后未能返回原回答页")

    def _capture_citation_details(self, current, question, citations):
        if self.engine.state.get("entry") != "douyin-direct":
            return current, None
        if not citations.get("present") or not citations.get("header"):
            return current, {"required": False, "present": False, "complete": True, "header": None,
                             "expected_count": 0, "skipped_monographs": 0, "items": [], "image_paths": []}
        canonical = citations["header"]["canonical"]
        expected_lit = _literature_count(canonical)
        total_refs = _reference_count(canonical)
        debug_root = self.attempt.parent
        identity = [question, self.package, self.engine.state.get("entry"), self.engine.state.get("index")]

        # Reuse valid detail observations already captured for this question before a pause.
        captured_by_index = {}
        prepared = self.engine.state.get("capture_preparation") or {}
        saved_cd = prepared.get("citation_details") if prepared.get("identity") == identity else None
        if isinstance(saved_cd, dict) and saved_cd.get("header") == canonical:
            for item in saved_cd.get("items", []):
                try:
                    obs_path = Path(item["observation"]).resolve()
                    if not obs_path.is_relative_to(debug_root):
                        continue
                    saved_obs = load_observation(obs_path)
                    if not _citation_detail_valid(saved_obs, item.get("list_title", ""), self.package):
                        continue
                    b_obs = None
                    if item.get("bottom_observation"):
                        b_path = Path(item["bottom_observation"]).resolve()
                        if not b_path.is_relative_to(debug_root):
                            continue
                        b_obs = load_observation(b_path)
                    verify_citation_end(item, saved_obs, b_obs)
                    captured_by_index[int(item["index"])] = dict(item)
                except (OSError, KeyError, TypeError, ValueError):
                    continue

        def persist_progress():
            ordered = [captured_by_index[idx] for idx in sorted(captured_by_index)]
            prep = self.engine.state.get("capture_preparation")
            if not isinstance(prep, dict) or prep.get("identity") != identity:
                prep = {"identity": identity, "stage": "citations"}
            prep["citation_details"] = {"header": canonical, "expected_count": expected_lit, "items": ordered}
            self.engine.state["capture_preparation"] = prep
            self.engine.save()

        self.engine.state["capture_objective"] = "citation.details"
        parsed = citation_detail_rows(current, self.viewport, citations["header"], max_total=total_refs or None)
        if expected_lit == 0 and not parsed["literature"]:
            return current, {"required": False, "present": False, "complete": True, "header": canonical,
                             "expected_count": 0, "skipped_monographs": len(parsed["monographs"]),
                             "items": [], "image_paths": []}

        seen_monographs = {row["index"] for row in parsed["monographs"]}
        max_seen_index = parsed["max_index"]
        scrolled = False
        scroll_steps = 0
        max_scrolls = min(20, max(10, (total_refs or expected_lit or 6) + 4))

        for _ in range(max_scrolls):
            while True:
                live_citations = citation_state(current, self.viewport, canonical)
                header = live_citations["header"] if live_citations.get("present") else None
                parsed = citation_detail_rows(
                    current, self.viewport, header,
                    min_index=max(1, max_seen_index - 1) if header is None else 1,
                    max_total=total_refs or None,
                )
                seen_monographs.update(row["index"] for row in parsed["monographs"])
                max_seen_index = max(max_seen_index, parsed["max_index"])
                pending_rows = [row for row in parsed["literature"] if row["index"] not in captured_by_index]
                if not pending_rows or not pending_rows[0]["safe"]:
                    break
                row = pending_rows[0]
                tap_points = self._citation_tap_points(current, row)
                tap_logical = tap_points[0]
                retry_points = tap_points[1:] or [tap_logical]
                detail_obs = None
                for open_attempt in range(2):
                    self.engine.log("citation_detail_open", index=row["index"], title=row["title"],
                                    attempt=open_attempt + 1)
                    self.device.tap(tap_logical, expected_package=self.package)
                    try:
                        detail_obs = self._wait_citation_detail(current, row, tap_logical, retry_points=retry_points)
                        break
                    except CaptureError as open_err:
                        # Transient WebView/Bullet spinner hang: if _safe_leave_citation_detail
                        # cleanly returned to the chat page, retry opening this citation once.
                        if (open_attempt == 0
                                and "详情页超时未完成加载" in str(open_err)
                                and self._last is not None
                                and self._last.package == self.package
                                and self._last.activity == current.activity
                                and answer_page_ready(self._last)):
                            current = self._refresh_answer_viewport(self._last)
                            self.engine.log("citation_detail_retry_after_timeout", index=row["index"], title=row["title"])
                            continue
                        raise
                obs_dir = self._save(f"citation-detail-{row['index']:02d}", detail_obs)
                bottom_obs, end_obs = self._scroll_citation_detail_to_bottom(current, detail_obs, row)
                bottom_obs_dir = (
                    self._save(f"citation-detail-{row['index']:02d}-bottom", bottom_obs)
                    if bottom_obs is not None else None
                )
                item = {
                    "index": row["index"],
                    "list_title": row["title"],
                    "detail_title": _extract_citation_detail_title(detail_obs, row["title"]),
                    "observation": obs_dir,
                    **({"bottom_observation": bottom_obs_dir} if bottom_obs_dir is not None else {}),
                    **({"end_observation": self._save(f"citation-end-{row['index']:02d}", end_obs)}
                       if end_obs is not None else {}),
                    "scrolled_to_bottom": True,
                    "activity": detail_obs.activity,
                }
                captured_by_index[row["index"]] = item
                persist_progress()
                self.engine.log("citation_detail_captured", index=row["index"], title=row["title"],
                                detail_title=item["detail_title"], activity=detail_obs.activity,
                                observation=obs_dir, bottom_observation=bottom_obs_dir)
                current = self._return_from_citation_detail(bottom_obs if bottom_obs is not None else detail_obs)
                current = self._refresh_answer_viewport(current)

            if expected_lit is not None and len(captured_by_index) >= expected_lit:
                break
            if expected_lit is None and seen_monographs and all(row["index"] in captured_by_index for row in parsed["literature"]):
                break
            if total_refs > 0 and max_seen_index >= total_refs and all(row["index"] in captured_by_index for row in parsed["literature"]):
                break
            self._swipe("down", .32)
            after = self._settled()
            if stable(current.png, after.png, bounds=self.viewport):
                break
            current = after
            scrolled = True
            scroll_steps += 1

        items = [captured_by_index[idx] for idx in sorted(captured_by_index)]
        if expected_lit is not None and expected_lit > 0 and len(items) < expected_lit:
            raise CaptureError(f"展开的医学文献应采集{expected_lit}篇详情截图，实际仅完成{len(items)}篇")
        if expected_lit is None and not items and not seen_monographs:
            raise CaptureError("已展开引用但未能识别或采集文献详情截图")

        if scrolled:
            for step in range(max(10, scroll_steps + 4)):
                if direct_question_bubble(current, question, self.viewport):
                    break
                self._swipe("up", .35, step > 0)
                current = self._settled()
            current, _ = self._position(current, question)
            current = self._refresh_answer_viewport(current)

        details = {
            "required": bool(items),
            "present": bool(items),
            "complete": True,
            "header": canonical,
            "expected_count": expected_lit if expected_lit is not None else len(items),
            "skipped_monographs": len(seen_monographs),
            "items": items,
            "image_paths": [],
        }
        return current, details

    def _checkpoint_products(self, checkpoint):
        checkpoint["counter"] = self.counter
        self.engine.state["products_resume"] = checkpoint
        self.engine.save()

    def _drawer_ready(self, current):
        deadline = self._clock() + 20
        blank_deadline = None
        while self._clock() < deadline:
            state = self._drawer_state(current, request=True)
            if not state or not state["expanded"] or tuple(state["viewport"]) != tuple(self.viewport):
                raise CaptureError("药品抽屉全屏列表视口改变，停止采集")
            boxes = self._ready_images(current)
            if boxes:
                self.engine.resolve_capture_request("products.images_wait")
                self.engine.log("product_images_ready", regions=len(boxes))
                return current, boxes
            self.engine.log("product_images_wait", regions=0)
            # No detected photo is a layout failure unless the drawer body itself is
            # transiently blank while paginating/rendering; wait briefly for blank loads.
            if not _product_image_boxes(current, self.viewport, canvas_cards=True):
                has_viewport_text = any(
                    self.viewport[1] <= line["bounds"][1] < line["bounds"][3] <= self.viewport[3]
                    for line in _ocr(current)
                )
                if has_viewport_text:
                    boxes = self._ready_images(current, request=True)
                    return current, boxes
                if blank_deadline is None:
                    blank_deadline = min(deadline, self._clock() + 8.0)
                if self._clock() >= blank_deadline:
                    boxes = self._ready_images(current, request=True)
                    return current, boxes
            self._sleep(.5)
            current = self._settled()
        self.engine._request("products.images_wait", "等待当前药品图片加载；保留原位置，不点击购买、不滚动，不改变图片就绪条件", current, (),
                             "药品图片未加载，等待超时，仅允许原位置检查后 resume", uncertain_action=True)

    def _products_entry_source(self, body):
        """Find the real entry in an observation that reproduces a saved body frame."""
        files, bounds = body.get("frame_files", []), body.get("frame_viewports", [])
        if len(files) != len(bounds):
            raise CaptureError("药品入口回溯缺少原始正文帧和视口")
        frames = []
        for file, frame in zip(files, bounds):
            path = Path(file).resolve()
            if path.parent != self.attempt:
                raise CaptureError("药品入口的正文帧不属于当前采集")
            frames.append((_image(path.read_bytes()), frame["viewport_physical"]))
        originals = sorted([*self.attempt.glob("*-scroll/observation.json"),
                            *self.attempt.glob("*-first-frame/observation.json"),
                            *self.attempt.glob("*-seam-recapture/observation.json")], reverse=True)
        for file in originals:
            original = load_observation(file.parent)
            if (original.package != self.package or (tuple(original.logical_size), tuple(original.physical_size)) != self.geometry
                    or tuple(answer_viewport(original)) != tuple(self.viewport)):
                continue
            entry = _visible_products_entry(original, self.viewport)
            if not entry:
                continue
            for frame, viewport in frames:
                candidate = crop_image(original.png, viewport)
                if candidate.size == frame.size and candidate.tobytes() == frame.tobytes():
                    return {"observation": str(file.parent), "label": _label(entry), "bounds": list(entry["bounds"])}
        return None

    def _restore_products_entry(self, current, body, checkpoint):
        """Revisit a captured MiniApp entry before the terminal medicine scan."""
        if self.engine.state.get("entry") != "douyin-direct":
            return current
        if _visible_products_entry(current, self.viewport) and not checkpoint.get("entry_relocation"):
            return current
        # Never move an uncertain click's scene; perform() must first read-check it.
        if self.engine.state.get("inflight") or self.engine.state.get("exploration", {}).get("dispatched"):
            return current
        pending = self.engine.state.get("pending_request")
        request = read_json(Path(pending)) if pending else None
        if request and (request.get("step") != "products.open" or request.get("uncertain_action")
                        or request.get("uncertain_send")):
            return current
        navigation = checkpoint.get("entry_relocation")
        if navigation is None:
            source = self._products_entry_source(body)
            if source is None:
                return current
            saved_body = self.engine.state.get("body_resume", {})
            last_path = saved_body.get("last_observation")
            if (saved_body.get("attempt") != str(self.attempt) or not last_path
                    or Path(last_path).resolve().parent != self.attempt):
                raise CaptureError("药品入口回溯缺少本题已采末帧")
            last = load_observation(last_path)
            if not stable(last.png, current.png, bounds=self.viewport):
                raise CaptureError("当前现场与已采正文末帧不一致，不能寻找药品入口")
            navigation = {"source": source, "trace": [{"observation": self._save("products-entry-origin", current)}],
                          "swipe_pending": False, "complete": False}
            checkpoint["entry_relocation"] = navigation
            self._checkpoint_products(checkpoint)
            self.engine.log("products_entry_relocation_started", original_entry=source,
                            body_frames=len(body["frame_files"]), body_rescan=False)
        if tuple(answer_viewport(current)) != tuple(self.viewport):
            raise CaptureError("药品入口回溯的正文视口发生变化")
        prior = load_observation(navigation["trace"][-1]["observation"])
        if not stable(prior.png, current.png, bounds=self.viewport):
            if not navigation.get("swipe_pending"):
                raise CaptureError("药品入口回溯现场变化且没有本次滚动记录")
            seam = direct_scroll_seam(prior, current, self.viewport, "up")
            navigation["trace"].append({"observation": self._save("products-entry-backtrack", current), "seam": seam})
        navigation["swipe_pending"] = False
        self._checkpoint_products(checkpoint)
        while not _visible_products_entry(current, self.viewport):
            if len(navigation["trace"]) > len(body["frame_files"]) + 2:
                raise CaptureError("已采范围内未重新找到真实全部药品入口")
            navigation["swipe_pending"] = True
            self._checkpoint_products(checkpoint)
            self._swipe("up", .43)
            after = self._settled()
            if tuple(answer_viewport(after)) != tuple(self.viewport):
                raise CaptureError("药品入口回溯的正文视口发生变化")
            seam = direct_scroll_seam(current, after, self.viewport, "up")
            if seam["shift"] <= 0:
                raise CaptureError("尚未找到药品入口且正文没有继续回溯")
            navigation["trace"].append({"observation": self._save("products-entry-backtrack", after), "seam": seam})
            navigation["swipe_pending"] = False
            self._checkpoint_products(checkpoint)
            current = after
        entry = _visible_products_entry(current, self.viewport)
        # The real label plus continuous original pixels bind this target to the
        # already captured answer; medicine titles and shopping controls cannot qualify.
        canonical = lambda text: re.sub(r"[\s>›〉》»→⟩]+$", "", text)
        if canonical(_label(entry)) != canonical(navigation["source"]["label"]):
            raise CaptureError("回溯到的药品入口与原始正文记录不一致")
        navigation.update(complete=True, current_entry={"label": _label(entry), "bounds": list(entry["bounds"])})
        self._checkpoint_products(checkpoint)
        if pending and hasattr(self.engine, "_close_request"):
            self.engine._close_request(Path(pending), "superseded_by_verified_entry_relocation")
        self.engine.log("products_entry_relocated", original_entry=navigation["source"]["observation"],
                        scrolls=len(navigation["trace"]) - 1, body_frames=len(body["frame_files"]),
                        body_frames_unchanged=True, submission_replayed=False)
        return current

    def _drawer(self, current, body, checkpoint=None):
        checkpoint = checkpoint or {"question": body["question"], "package": self.package,
                                    "entry": self.engine.state.get("entry"), "index": self.engine.state.get("index"),
                                    "attempt": str(self.attempt), "body": body, "phase": "open",
                                    "frame_files": [], "seams": []}
        self._checkpoint_products(checkpoint)
        first_settled = False
        if checkpoint["phase"] == "open":
            if self._drawer_state(current) is None:
                current = self._restore_products_entry(current, body, checkpoint)
            if self._drawer_state(current) is None and self.engine.state.get("entry") == "xiaohe":
                # Follow-up question widgets below 参考药品 can push the header/arrow above viewport top.
                ph = current.physical_size[1]
                clipped = [
                    line for line in _physical_labels(current)
                    if re.fullmatch(PRODUCT_TITLE, _label(line))
                    and line["bounds"][1] <= self.viewport[1] + ph * .015
                ]
                unclipped = [
                    line for line in _physical_labels(current)
                    if re.fullmatch(PRODUCT_TITLE, _label(line))
                    and self.viewport[1] + ph * .015 < line["bounds"][1] < self.viewport[3]
                ]
                if clipped and not unclipped and not self.engine.state.get("inflight"):
                    self._swipe("up", .28, duration=.45)
                    current = self._settled()
            self.engine.log("products_entry_found", terminal_sequence=True)
            target = {"kind": "ocr", "pattern": PRODUCT_ENTRY}
            title = {"kind": "ocr", "pattern": PRODUCT_TITLE}
            opening = [False]
            pending_layout = self.engine.state.get("pending_request")
            pending_layout = bool(pending_layout and read_json(Path(pending_layout)).get("step") == "layout.product_list")

            def opened_check(item):
                heading = any(re.fullmatch(PRODUCT_TITLE, _label(line)) and line["bounds"][1] < item.physical_size[1] * .70 for line in _physical_labels(item))
                heading = heading or bool(role_nodes(item, "products_header"))
                return item.package == self.package and self._drawer_state(item, request=heading and (opening[0] or pending_layout)) is not None

            def open_defaults(obs):
                recipes = [{"actions": [{"type": "tap", "target": target}]}]
                lw, lh = obs.logical_size
                for line in _physical_labels(obs):
                    if not re.fullmatch(PRODUCT_TITLE, _label(line)):
                        continue
                    arrows = _product_header_arrows(obs, line["bounds"])
                    if len(arrows) == 1:
                        ab = arrows[0]["bounds"]
                        recipes.append({"actions": [{"type": "tap", "target": {
                            "kind": "node",
                            "attr": "class_name",
                            "value": arrows[0]["class_name"],
                            "region": [
                                round(max(0.0, ab[0] / lw - .015), 3),
                                round(max(0.0, ab[1] / lh - .015), 3),
                                round(min(1.0, ab[2] / lw + .015), 3),
                                round(min(1.0, ab[3] / lh + .015), 3),
                            ],
                        }}]})
                        break
                recipes.append({"actions": [{"type": "tap", "target": title}]})
                return tuple(recipes)

            current = self.engine.perform("products.open", "打开回答尾部的完整参考药品列表，不点击药品购买或详情", self.package,
                                          opened_check,
                                          defaults=open_defaults,
                                          hints=(PRODUCT_ENTRY, PRODUCT_TITLE), risk="toggle", before_action=lambda: opening.__setitem__(0, True))
            current = self._settled(current)
            opened = self._drawer_state(current)
            load_deadline = self._clock() + 8.0
            while opened and not opened["first_item"] and self._clock() < load_deadline:
                self._sleep(.5)
                current = self._settled(deadline=load_deadline)
                opened = self._drawer_state(current)
            if not opened or not opened["first_item"]:
                raise CaptureError("药品抽屉已打开但不能确认初始首项，禁止滚动或反滑恢复")
            checkpoint.update(phase="expand", first_item=opened["first_item"])
            self._checkpoint_products(checkpoint)
            self.engine.log("products_drawer_opened", first_item_confirmed=True)
        if checkpoint["phase"] == "expand":
            def expanded_state(item):
                state = self._drawer_state(item) if item.package == self.package else None
                return state if state and state["expanded"] and state["first_item"] == checkpoint["first_item"] else None
            current = self.engine.perform("products.expand", "仅从药品标题或拖拽柄向上展开到全屏；不能拖动药品内容，必须保留打开时的首项", self.package,
                                          lambda item: bool(expanded_state(item)),
                                          defaults=(
                                              {"actions": [{"type": "swipe", "direction": "down", "distance_fraction": .65,
                                                            "target": {"kind": "ocr", "pattern": DRAWER_TITLE, "region": [.25, .20, .75, .75]}}]},
                                              {"actions": [{"type": "swipe", "direction": "down", "distance_fraction": .65,
                                                            "target": {"kind": "ocr", "pattern": DRAWER_TITLE}}]},
                                          ),
                                          hints=(DRAWER_TITLE,))
            # Use the postcondition's list bounds for the independent settle.
            # A moving panel gets another check in its final position.
            opened = expanded_state(current)
            if opened:
                self.viewport = tuple(opened["viewport"])
            current = self._settled(current)
            state = expanded_state(current)
            if not state:
                raise CaptureError("药品抽屉未全屏或展开丢失首项，不能从中途采集")
            if not opened or tuple(state["viewport"]) != self.viewport:
                self.viewport = tuple(state["viewport"])
                current = self._settled(current)
            current, boxes = self._drawer_ready(current)
            state = self._drawer_state(current)
            first_settled = True
            if state["first_item"] != checkpoint["first_item"] or boxes[0][1] > state["first_item_bounds"][3] + current.physical_size[1] * .04:
                raise CaptureError("全屏药品列表首项图文未完整确认")
            first = crop(current.png, (self.viewport[0], state["header"]["bounds"][1], self.viewport[2], self.viewport[3]))
            path = self.attempt / "product-frame-001.png"
            path.write_bytes(first)
            checkpoint["last_frame_observation"] = self._save("products-fullscreen-first", current)
            checkpoint.update(phase="list", viewport=list(self.viewport), frame_files=[str(path)],
                              image_regions_checked=len(boxes), moved=False, end_probes=0)
            self._checkpoint_products(checkpoint)
            self.engine.log("products_drawer_expanded", viewport=list(self.viewport), first_item_confirmed=True)
        self.viewport = tuple(checkpoint["viewport"])
        frames = [Path(path).read_bytes() for path in checkpoint["frame_files"]]
        seams = checkpoint["seams"]
        if not first_settled:
            current, boxes = self._drawer_ready(self._settled(current))
        carousels = ProductCarousels(self, checkpoint)
        # A horizontal swipe may have completed before its checkpoint was saved.
        # Finish/restore that row before comparing vertical list pixels.
        current = carousels.capture_visible(current)

        def append(observation, distance=None, started=None, observed_at=None):
            frame = self._region(observation)
            try:
                seam = match_product_overlap(frames[-1], frame, expected_shift=distance)
            except CaptureError:
                self.engine.log("product_seam_retry", frame=len(frames) + 1)
                checkpoint["short_scroll"] = True
                observation, _ = self._drawer_ready(self._settled(observation))
                observed_at = self._save("product-seam-recapture", observation)
                frame = self._region(observation)
                left, _, right, bottom = self.viewport
                # The first image includes the header above the scrolling viewport.
                prev = (left, bottom - image_size(frames[-1])[1], right, bottom)
                seam = self._retry_seam("products", checkpoint["frame_files"][-1], frames[-1], frame,
                                        {"viewport_physical": prev}, {"viewport_physical": self.viewport},
                                        observation, distance)
            if not seam["verified"] or seam["shift"] <= 0:
                raise CaptureError("药品接缝未证明连续新增内容，不能跳过或堆叠视口")
            frames.append(frame)
            seams.append(seam)
            path = self.attempt / f"product-frame-{len(frames):03d}.png"
            path.write_bytes(frame)
            checkpoint["frame_files"].append(str(path))
            checkpoint["last_frame_observation"] = observed_at or self._save("products-resume", observation)
            checkpoint.update(moved=True, end_probes=0)
            self._checkpoint_products(checkpoint)
            self.engine.log("product_frame_captured", frame=len(frames), seam=seam,
                            seconds=round(self._clock() - started, 3) if started is not None else None)
            return observation

        # A resumed list may have completed its last swipe before checkpointing.
        # Verify that displacement before issuing another gesture.
        width, height = image_size(frames[-1])
        previous_list = crop_image(frames[-1], (0, height - (self.viewport[3] - self.viewport[1]), width, height))
        if not stable(previous_list, crop_image(current.png, self.viewport)):
            current = append(current)
        unchanged = 0
        end_observations = []
        direct = self.engine.state.get("entry") == "douyin-direct"
        fresh_start = len(seams)
        while unchanged < (2 if checkpoint["moved"] else 3):
            started = self._clock()
            if checkpoint.get("short_scroll") or product_carousels(current, self.viewport):
                # Tall horizontal cards must enter a viewport in full.
                distance = self._swipe("down", .35, alternate=unchanged > 0, duration=.9)
                fresh_start = len(seams)
            else:
                recent = seams[fresh_start:] if not unchanged else ()
                fraction = self._product_stride(recent, direct=direct)
                # Keep the established non-fling velocity even on longer drags.
                duration = .55 * max(1, fraction / (.48 if direct else .45))
                distance = self._swipe("down", fraction, alternate=unchanged > 0, duration=duration)
            after, boxes = self._drawer_ready(self._settled(reuse_ocr_from=current, reuse_bounds=self.viewport))
            observed_at = self._save("products-scroll", after)
            checkpoint["image_regions_checked"] += len(boxes)
            if stable(current.png, after.png, bounds=self.viewport):
                unchanged += 1
                end_observations.append({"observation": observed_at, "distance": distance})
                checkpoint["end_probes"] = unchanged
                self._checkpoint_products(checkpoint)
                self.engine.log("products_end_probe", unchanged=unchanged, moved=checkpoint["moved"])
                current = after
                continue
            unchanged = 0
            end_observations.clear()
            current = append(after, distance, started, observed_at)
            current = carousels.capture_visible(current)
        current = carousels.capture_visible(current, final=True)
        self.engine.log("products_capture_complete", frames=len(frames), end_probes=unchanged, terminal_sequence=True)
        return frames, {"present": True, "mode": "drawer", "complete": True, "first_item_confirmed": True,
                        "first_item_confirmation_method": "header_expansion_preserved_initial_item", "end_confirmed": True,
                        "images_ready": True, "image_regions_checked": checkpoint["image_regions_checked"],
                        "seams_verified": True, "seams": seams, "frame_files": checkpoint["frame_files"],
                        "frame_count": len(frames), "end_probes": unchanged, "terminal_sequence": True,
                        "end_observations": end_observations,
                        "last_frame_observation": checkpoint.get("last_frame_observation"),
                        "restore_required": False, "post_scan_swipes": 0, "viewport_physical": list(self.viewport),
                        "panel_top_physical": self._drawer_state(current)["panel_top"],
                        "horizontal": checkpoint["horizontal"],
                        "vertical_scroll_mode": "short_slow" if checkpoint.get("short_scroll") else "adaptive"}

    def _body(self, current, question, checkpoint=None, *, pre_captured_citation_sheet=None):
        resumed = checkpoint is not None
        supports_products = bool(getattr(self._platform(), "SUPPORTS_PRODUCTS", True))
        has_bottom_sheet = bool(getattr(self._platform(), "HAS_BOTTOM_CITATION_SHEET", False))
        if not resumed:
            if (getattr(self._platform(), "HAS_CITATION_SHEET", False)
                    and not (hasattr(self.engine, "goal_pending") and self.engine.goal_pending("citation.expand"))
                    and _citation_sheet_state(current, require_ocr=False) is not None):
                current = self._close_citation_sheet(current)
                current = self._refresh_answer_viewport(current)
            prepared = self.engine.state.get("capture_preparation")
            identity = [question, self.package, self.engine.state.get("entry"), self.engine.state.get("index")]
            reuse = False
            if prepared and prepared["identity"] == identity:
                prior = load_observation(prepared["observation"])
                current_question = (direct_question_bubble(current, question, self.viewport)
                                    if self.engine.state.get("entry") == "douyin-direct"
                                    else question_bubble(current, question, self.viewport))
                reuse = (prepared.get("stage", "citations") == "citations"
                         and prior.logical_size == current.logical_size and prior.physical_size == current.physical_size
                         and stable(prior.png, current.png, bounds=self.viewport) and current_question is not None)
            top_verified = None
            if reuse:
                self.engine.log("capture_preparation_resumed", generation_rescan=False, top_rescan=False)
            else:
                pending = self.engine.state.get("pending_request")
                question_pending = bool(pending and read_json(Path(pending)).get("step") == "capture.question_top")
                question_pending = question_pending or self.engine.state.get("exploration", {}).get("step") == "capture.question_top"
                reused_direct = False
                if question_pending:
                    if (not prepared or prepared.get("stage") != "question" or prepared["identity"] != identity
                            or (tuple(prior.logical_size), tuple(prior.physical_size)) != self.geometry):
                        raise CaptureError("原题首屏恢复缺少本题生成确认断点，不能跳过完成检查")
                    self.engine.log("question_goal_resumed", generation_rescan=False)
                else:
                    if self.engine.state.get("entry") == "douyin-direct":
                        from .platforms import douyin_direct
                        task = next((item for item in self.engine.state.get("tasks", [])
                                     if (item.get("entry"), item.get("index"), item.get("text"))
                                     == ("douyin-direct", self.engine.state.get("index"), question)), None)
                        proof = douyin_direct.submission_evidence(task, self.engine.run_dir) if task else None
                        if proof and proof.get("question_observation") and proof.get("latest_tail"):
                            try:
                                confirmed_q = load_observation(proof["question_observation"])
                                if (confirmed_q.package == current.package
                                        and (tuple(confirmed_q.logical_size), tuple(confirmed_q.physical_size)) == self.geometry
                                        and stable(confirmed_q.png, current.png, bounds=self.viewport)
                                        and direct_question_bubble(current, question, self.viewport) is not None):
                                    self.engine.log("direct_submission_preparation_reused",
                                                    generation_rescan=False, top_rescan=False,
                                                    latest_tail=proof["latest_tail"])
                                    current, _ = self._position(current, question)
                                    reused_direct = True
                            except (OSError, KeyError, TypeError, ValueError):
                                reused_direct = False
                    if not reused_direct:
                        self.engine.state["capture_objective"] = "capture.generation"
                        current = self._complete(current, question)
                        current = self._refresh_answer_viewport(current)
                        self.engine.state["capture_preparation"] = {
                            "identity": identity, "stage": "question", "observation": self._save("generation-confirmed", current),
                            "viewport_physical": list(self.viewport)}
                        self.engine.save()
                top_verified = None
                if not reused_direct:
                    self.engine.state["capture_objective"] = "capture.question_top"
                    self._question_method_used = False
                    current, top_target = self._question_start(current, question)
                    top_verified = (current, top_target)
                    if self._question_method_used and not self.engine.state["capture_preparation"].get("question_confirmed"):
                        # A route may have left a different answer. Its old generation
                        # evidence cannot certify the answer whose exact question we just found.
                        self.engine.state["capture_preparation"] = {
                            "identity": identity, "stage": "generation", "observation": self._save("question-verified", current)}
                        self.engine.state["capture_objective"] = "capture.generation"
                        self.engine.save()
                        current = self._complete(current, question)
                        current = self._refresh_answer_viewport(current)
                        self.engine.state["capture_preparation"] = {
                            "identity": identity, "stage": "question", "question_confirmed": True,
                            "observation": self._save("generation-confirmed", current), "viewport_physical": list(self.viewport)}
                        self.engine.state["capture_objective"] = "capture.question_top"
                        self.engine.save()
                        current, top_target = self._question_start(current, question)
                        top_verified = (current, top_target)
            saved_cd = prepared.get("citation_details") if isinstance(prepared, dict) and prepared.get("identity") == identity else None
            saved_cs = pre_captured_citation_sheet or (
                prepared.get("citation_sheet") if isinstance(prepared, dict) and prepared.get("identity") == identity else None
            )
            self.engine.state["capture_preparation"] = {
                "identity": identity, "stage": "citations", "observation": self._save("prepared-top", current),
                **({"citation_details": saved_cd} if saved_cd else {}),
                **({"citation_sheet": saved_cs} if saved_cs else {}),
            }
            self.engine.save()
            teaching = getattr(self.engine, "teach", set()) & {"page.perception", "page.perception." + self.engine.state.get("entry", "")}
            if teaching:
                current = self.engine.perception(current, "首次学习：查看整屏并绑定当前可见的真实页面角色，采集目标保持不变")
                self.engine.teach.difference_update(teaching)
                self.engine.save()
            self.engine.state["capture_objective"] = "citation.expand"
            if isinstance(saved_cs, dict) and saved_cs.get("complete") is True and saved_cs.get("frame_files"):
                citations = {
                    "present": True, "expanded": True, "mode": "sheet",
                    "header": {"canonical": saved_cs.get("header", "参考资料")},
                    "method": saved_cs.get("method") or "reference_sheet",
                }
                citation_sheet = saved_cs
            elif has_bottom_sheet:
                citations = {"present": False, "expanded": False, "header": None}
                citation_sheet = None
            else:
                current, citations = self._citations(current)
                if citations.get("mode") == "sheet":
                    current, citation_sheet = self._capture_citation_sheet(current, citations)
                else:
                    citation_sheet = None
            current = self._refresh_answer_viewport(current)
            current, target = self._position(current, question, verified_top=top_verified)
            if citations["present"] and citations.get("mode") != "sheet" and not citation_state(current, self.viewport, citations["header"]["canonical"])["expanded"]:
                raise CaptureError("首帧位置调整后不能确认引用仍完整展开")
            self.engine.state["capture_preparation"] = {
                "identity": identity, "stage": "citations",
                "observation": self._save("citations-expanded", current),
                **({"citation_details": saved_cd} if saved_cd else {}),
                **({"citation_sheet": citation_sheet} if citation_sheet else {}),
            }
            self.engine.save()
            current, citation_details = self._capture_citation_details(current, question, citations)
            if citation_details and citation_details.get("present"):
                current, target = self._position(current, question)
                if citations["present"] and citations.get("mode") != "sheet" and not citation_state(current, self.viewport, citations["header"]["canonical"])["expanded"]:
                    raise CaptureError("采集参考文献详情返回后不能确认引用仍完整展开")
            first_viewport, first_info = capture_viewport(current, self.viewport)
            first_bounds = (first_viewport[0], max(first_viewport[1], target["bounds"][1] - current.physical_size[1] * .006), first_viewport[2], first_viewport[3])
            frame_file = self.attempt / "frame-001.png"
            frame_file.write_bytes(crop(current.png, first_bounds))
            first_products = (
                {"present": False, "mode": "none", "complete": True, "first_item_confirmed": True,
                 "end_confirmed": True, "images_ready": True, "seams_verified": True}
                if not supports_products else product_state(current, self.viewport)
            )
            checkpoint = {"question": question, "package": self.package, "entry": self.engine.state.get("entry"), "index": self.engine.state.get("index"),
                          "attempt": str(self.attempt), "frame_files": [str(frame_file)], "seams": [], "citations": citations,
                          "citation_details": citation_details, "citation_sheet": citation_sheet, "target": target,
                          "frame_viewports": [{**first_info, "viewport_physical": list(first_bounds)}], "products": first_products,
                          "geometry": {"logical_size": list(self.geometry[0]), "physical_size": list(self.geometry[1]), "viewport_physical": list(self.viewport)},
                          "last_observation": self._save("first-frame", current), "counter": self.counter}
            checkpoint["frame_observations"] = [checkpoint["last_observation"]]
            checkpoint["completion_marker_used"] = getattr(self, "_marker_used", False)
            self.engine.state["body_resume"] = checkpoint
            self.engine.state.pop("capture_preparation", None)
            self.engine.save()
        frames = [Path(path).read_bytes() for path in checkpoint["frame_files"]]
        self.engine.state["capture_objective"] = "capture.body"
        frame_files, seams, frame_viewports = checkpoint["frame_files"], checkpoint["seams"], checkpoint["frame_viewports"]
        citations, target, products = checkpoint["citations"], checkpoint["target"], checkpoint["products"]
        citation_details = checkpoint.get("citation_details")
        citation_sheet = checkpoint.get("citation_sheet")
        skip_body_scroll = bool(resumed and has_bottom_sheet and checkpoint.get("body_scroll_complete"))
        end_observations = checkpoint.get("end_observations", []) if skip_body_scroll else []
        resume_after = self._settled(current) if (resumed and not skip_body_scroll) else None
        if resumed and not skip_body_scroll:
            current = load_observation(checkpoint["last_observation"])
            self.engine.log("answer_body_resumed", verified_frames=len(frames), top_rescan=False, generation_rescan=False)
        deadline, unchanged = self._clock() + self.timeout_seconds, (2 if skip_body_scroll else 0)
        cs_hint = self.engine.state.get("conservative_scroll")
        conservative_body = bool(
            isinstance(cs_hint, dict)
            and cs_hint.get("entry") == self.engine.state.get("entry")
            and cs_hint.get("index") == self.engine.state.get("index")
        )

        def inspect_products(observation):
            nonlocal products
            if not supports_products:
                return
            candidate = product_state(observation, self.viewport, pending=products.get("pending", False), image_evidence=products.get("image_regions_checked", 0) > 0,
                                      text_only_evidence=products.get("text_only", False))
            if candidate["present"]:
                if not candidate.get("images_ready", True):
                    raise CaptureError("内联参考药品图片尚未确认加载，已保留当前位置且不继续滚动")
                candidate["image_regions_checked"] = candidate.get("image_regions_checked", 0) + products.get("image_regions_checked", 0)
                products = candidate
                checkpoint["products"] = products
                self.engine.save()

        while unchanged < 2:
            started = self._clock()
            if self._clock() >= deadline:
                raise CaptureError("正文采集超时且未证明到底，已保留已有帧")
            inspect_products(current)
            if resume_after is not None:
                after, resume_after, distance = resume_after, None, None
            elif conservative_body:
                distance = self._swipe("down", .30, alternate=unchanged > 0, duration=.45)
                after = self._settled(reuse_ocr_from=current, reuse_bounds=self.viewport)
            else:
                distance = self._swipe("down", self._stride(seams), alternate=unchanged > 0)
                after = self._settled(reuse_ocr_from=current, reuse_bounds=self.viewport)
            observed_at = self._save("scroll", after)
            current_bounds, _ = capture_viewport(current, self.viewport)
            after_bounds, frame_info = capture_viewport(after, self.viewport)
            jitter = int(getattr(self._platform(), "SCROLL_END_JITTER_PX", 0))
            end_ok, end_media = (
                self._stable_with_pair_media(current, after, after_bounds, max_jitter=jitter)
                if current_bounds == after_bounds
                else (False, None)
            )
            if end_ok:
                # A read-only resume comparison is not an end-of-scroll probe.
                unchanged += int(distance is not None)
                if distance is not None:
                    entry_rec = {"observation": observed_at, "distance": distance}
                    if end_media:
                        entry_rec["media_regions"] = [list(b) for b in end_media]
                    end_observations.append(entry_rec)
                current = after
                continue
            unchanged = 0
            end_observations.clear()
            frame = crop(after.png, after_bounds)
            timer_hook = self._hook("dynamic_timer_regions")
            media_hook = self._hook("dynamic_media_regions")
            raw_media_masks = self.engine.state.get("capture_media_masks")
            media_space = "current"
            if isinstance(raw_media_masks, dict):
                if (raw_media_masks.get("entry") == self.engine.state.get("entry")
                        and raw_media_masks.get("index") == self.engine.state.get("index")):
                    extra_media_masks = list(raw_media_masks.get("boxes") or [])
                    media_space = str(raw_media_masks.get("space") or "current")
                else:
                    extra_media_masks = []
            else:
                extra_media_masks = list(raw_media_masks or [])

            def _dyn_regions(obs, bounds):
                boxes = list(timer_hook(obs, bounds)) if timer_hook is not None else []
                for box in learned_dynamic_regions(obs, bounds):
                    if box not in boxes and len(boxes) < 2:
                        boxes.append(box)
                return boxes

            def _med_regions(obs, bounds):
                if extra_media_masks and media_space == "previous":
                    # Boxes are anchored in frames[-1] coordinates; project dynamically by shift inside match_overlap.
                    return [tuple(int(v) for v in raw) for raw in extra_media_masks if isinstance(raw, (list, tuple)) and len(raw) == 4][:2]
                boxes = self._dynamic_media_regions(obs, bounds)
                vl, vt, vr, vb = map(int, bounds)
                fw, fh = vr - vl, vb - vt
                for raw in extra_media_masks:
                    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
                        continue
                    l, t, r, b = (int(v) for v in raw)
                    # Accept either frame-relative boxes [0..fw, 0..fh] or full-screen physical boxes.
                    if r <= fw and b <= fh and 0 <= l < r and 0 <= t < b:
                        box = (l, t, r, b)
                    else:
                        cl, ct, cr, cb = max(0, l - vl), max(0, t - vt), min(fw, r - vl), min(fh, b - vt)
                        if cl >= cr or ct >= cb:
                            continue
                        box = (cl, ct, cr, cb)
                    if box not in boxes and len(boxes) < 2:
                        boxes.append(box)
                return boxes

            def _match_body(prev_frame, cur_frame, *, exp_shift=None, dyn=None, med=None):
                kw = {}
                if dyn:
                    kw["dynamic_regions"] = dyn
                if med:
                    kw["media_regions"] = med
                    kw["media_space"] = media_space if extra_media_masks else "current"
                return match_overlap(prev_frame, cur_frame, expected_shift=exp_shift, **kw)

            dyn_regions = _dyn_regions(after, after_bounds)
            med_regions = _med_regions(after, after_bounds)
            try:
                seam = _match_body(frames[-1], frame, exp_shift=distance, dyn=dyn_regions, med=med_regions)
            except CaptureError:
                after = self._settled(after)
                observed_at = self._save("seam-recapture", after)
                after_bounds, frame_info = capture_viewport(after, self.viewport)
                frame = crop(after.png, after_bounds)
                dyn_regions = _dyn_regions(after, after_bounds)
                med_regions = _med_regions(after, after_bounds)
                try:
                    seam = self._retry_seam("body", frame_files[-1], frames[-1], frame, frame_viewports[-1],
                                            frame_info, after, distance, dyn_regions, media_regions=med_regions,
                                            media_space=media_space if extra_media_masks else "current")
                except CaptureError as seam_err:
                    # 0-token reuse of previously accepted dynamic-media column masks when deterministic
                    # diagnosis confirms localized dynamic media (outside_diff_mean <= 0.5).
                    auto_media_seam = None
                    if (isinstance(seam_err, SeamError)
                            and seam_err.code in ("weak_bands", "pixel_mismatch")
                            and seam_err.details.get("suspected_dynamic_media")
                            and seam_err.details.get("diff_bbox")
                            and hasattr(self.engine, "store")):
                        from .playbook import PlaybookStore
                        fw_cur, fh_cur = image_size(frame)
                        diff_bbox = [int(v) for v in seam_err.details["diff_bbox"]]
                        entry_name = str(self.engine.state.get("entry") or "")
                        pb_store = PlaybookStore(self.engine.store.root)
                        matched_mask = pb_store.match_media_mask(
                            self.package, entry_name, diff_bbox, (fw_cur, fh_cur), after
                        )
                        if matched_mask is not None:
                            try:
                                cand_seam = match_overlap(
                                    frames[-1],
                                    frame,
                                    expected_shift=distance,
                                    dynamic_regions=dyn_regions or None,
                                    media_regions=[diff_bbox],
                                )
                            except CaptureError as mask_err:
                                pb_store.record_media_mask_outcome(
                                    self.package, entry_name, matched_mask["id"], after,
                                    success=False, reason=str(mask_err),
                                )
                            else:
                                if cand_seam.get("verified") and cand_seam.get("shift", -1) >= 0 and fh_cur > cand_seam.get("overlap", fh_cur):
                                    auto_media_seam = cand_seam
                                    raw_media_masks = {
                                        "entry": entry_name,
                                        "index": self.engine.state.get("index"),
                                        "boxes": [diff_bbox],
                                        "frame_size": [fw_cur, fh_cur],
                                        "space": "current",
                                        "source": "playbook_media_mask",
                                        "mask_id": matched_mask["id"],
                                    }
                                    extra_media_masks = [diff_bbox]
                                    self.engine.state["capture_media_masks"] = raw_media_masks
                                    self.engine.state.setdefault("media_mask_uses", {})[
                                        f"{self.package}:{entry_name}:{matched_mask['id']}"
                                    ] = {
                                        "package": self.package,
                                        "entry": entry_name,
                                        "mask_id": matched_mask["id"],
                                        "context": self.engine._context(after),
                                    }
                                    self.engine.log(
                                        "learned_media_mask_reused",
                                        mask_id=matched_mask["id"],
                                        media_regions=[diff_bbox],
                                        seam=cand_seam,
                                    )
                    if auto_media_seam is not None:
                        seam = auto_media_seam
                    elif (distance is None or not isinstance(seam_err, SeamError)
                            or seam_err.code != "weak_bands"
                            or seam_err.details.get("suspected_dynamic_media")):
                        raise
                    else:
                        # Swipe inertia overshoot or landing on a low-texture margin: gently backtrack
                        # into the overlap zone and verify strict original-pixel seam before giving up.
                        recovered = None
                        returned_to_prev = False
                        for back_step in range(1, 3):
                            self._swipe("up", .20, alternate=back_step % 2 == 1, duration=.48)
                            cand_obs = self._settled()
                            cand_bounds, cand_info = capture_viewport(cand_obs, self.viewport)
                            cand_frame = crop(cand_obs.png, cand_bounds)
                            if stable(frames[-1], cand_frame):
                                returned_to_prev = True
                                break
                            cand_dyn = _dyn_regions(cand_obs, cand_bounds)
                            cand_med = _med_regions(cand_obs, cand_bounds)
                            try:
                                cand_seam = _match_body(frames[-1], cand_frame, dyn=cand_dyn, med=cand_med)
                            except CaptureError:
                                continue
                            if cand_seam["verified"] and cand_seam["shift"] > 0 and image_size(cand_frame)[1] > cand_seam["overlap"]:
                                recovered = (cand_obs, cand_bounds, cand_info, cand_frame, cand_seam, back_step)
                                break
                        if recovered is None and returned_to_prev:
                            # Re-step gently downward with conservative stride to avoid repeating overshoot.
                            self._swipe("down", .26, alternate=True, duration=.50)
                            cand_obs = self._settled()
                            cand_bounds, cand_info = capture_viewport(cand_obs, self.viewport)
                            cand_frame = crop(cand_obs.png, cand_bounds)
                            cand_dyn = _dyn_regions(cand_obs, cand_bounds)
                            cand_med = _med_regions(cand_obs, cand_bounds)
                            try:
                                cand_seam = _match_body(frames[-1], cand_frame, dyn=cand_dyn, med=cand_med)
                            except CaptureError:
                                cand_seam = None
                            if cand_seam and cand_seam["verified"] and cand_seam["shift"] > 0 and image_size(cand_frame)[1] > cand_seam["overlap"]:
                                recovered = (cand_obs, cand_bounds, cand_info, cand_frame, cand_seam, 3)
                        if recovered is None:
                            raise
                        after, after_bounds, frame_info, frame, seam, back_step = recovered
                        observed_at = self._save("seam-backtrack", after)
                        conservative_body = True
                        self.engine.log("body_seam_backtrack_recovered", frame=len(frames) + 1,
                                        backtrack_steps=back_step, seam=seam, conservative_scroll=True)
            if not seam["verified"] or seam["shift"] < 0 or image_size(frame)[1] <= seam["overlap"]:
                raise CaptureError("正文接缝未证明连续新增内容")
            frames.append(frame)
            frame_viewports.append(frame_info)
            seams.append(seam)
            frame_file = self.attempt / f"frame-{len(frames):03d}.png"
            frame_file.write_bytes(frame)
            frame_files.append(str(frame_file))
            if "frame_observations" in checkpoint:
                checkpoint["frame_observations"].append(observed_at)
            if isinstance(raw_media_masks, dict) and extra_media_masks:
                if seam.get("media_regions"):
                    # Advance mask anchor to the newly accepted frame so subsequent scrolls track the card cleanly.
                    # If the card touched the bottom of the overlap, extend conservatively within the 48% area cap
                    # so tall portrait video cards clipped by the first frame stay masked on the next scroll.
                    fw_next, fh_next = image_size(frame)
                    next_boxes = []
                    max_area = int(fw_next * fh_next * 0.46)
                    used_area = 0
                    for box in seam["media_regions"]:
                        bl, bt, br, bb = (int(v) for v in box)
                        if bb >= seam["overlap"] - 2:
                            bw = max(1, br - bl)
                            cap_b = min(fh_next, bb + int(fh_next * 0.30), bt + max(1, (max_area - used_area) // bw))
                            bb = max(bb, cap_b)
                        used_area += max(0, br - bl) * max(0, bb - bt)
                        next_boxes.append([bl, bt, br, bb])
                    self.engine.state["capture_media_masks"] = {
                        **raw_media_masks,
                        "boxes": next_boxes,
                        "space": "previous",
                    }
                elif media_space == "previous":
                    # The dynamic media card has scrolled completely past the top of the viewport; auto-expire mask.
                    self.engine.state.pop("capture_media_masks", None)
            checkpoint.update(last_observation=observed_at, counter=self.counter)
            self.engine.save()
            self.engine.log("answer_frame_captured", frame=len(frames), seam=seam, seconds=round(self._clock() - started, 3), **frame_info)
            current = after
        if has_bottom_sheet and not (
            isinstance(citation_sheet, dict) and citation_sheet.get("complete") is True and citation_sheet.get("frame_files")
        ):
            checkpoint.update(body_scroll_complete=True, end_observations=end_observations, counter=self.counter)
            self.engine.save()
            self.engine.state["capture_objective"] = "citation.expand"
            pending_cit = bool(hasattr(self.engine, "goal_pending") and self.engine.goal_pending("citation.expand"))
            bottom_state = citation_state(current, self.viewport)
            if bottom_state.get("present") or pending_cit:
                current, citations = self._citations(current, pending=pending_cit)
                if citations.get("mode") == "sheet":
                    current, citation_sheet = self._capture_citation_sheet(current, citations)
                checkpoint["citations"] = citations
                checkpoint["citation_sheet"] = citation_sheet
                self.engine.save()
        inspect_products(current)
        if products["mode"] != "drawer":
            if products["present"] and not products["complete"]:
                raise CaptureError("末屏存在未完整采集或未确认首项的参考药品卡片")
            products.update(end_confirmed=True, seams_verified=True)
        return current, {"question": question, "question_confirmed": True, "question_confirmation_method": target["method"],
                         "question_visible": target.get("question_visible", True), "answer_start": target,
                         "citation_confirmation_method": citations.get("method", "builtin"),
                         "citations_checked": True, "citations_found": citations["present"], "citations_expanded": citations["expanded"],
                         **({"citation_details": citation_details} if citation_details is not None else {}),
                         **({"citation_sheet": citation_sheet} if citation_sheet is not None else {}),
                         "completion_confirmed": True, "answer_content_confirmed": True, "end_confirmed": True, "frame_count": len(frames), "seams": seams,
                         "completion_marker_used": checkpoint.get("completion_marker_used", False),
                         "occlusion_checked": True, "frame_viewports": frame_viewports,
                         **({"frame_observations": checkpoint["frame_observations"],
                             "end_observations": end_observations} if "frame_observations" in checkpoint else {}),
                         "frame_files": frame_files, "products": products,
                         "geometry": {"logical_size": list(self.geometry[0]), "physical_size": list(self.geometry[1]), "viewport_physical": list(self.viewport)},
                         "diagnostics": str(self.attempt)}

    def _refresh_answer_viewport(self, observation):
        observation = self._recover_network(observation)
        observation = self._dismiss_guide(observation)
        viewport = self._answer_viewport(observation)
        if tuple(viewport) != tuple(self.viewport):
            self.engine.log("answer_viewport_refreshed", before=list(self.viewport), after=list(viewport))
            self.viewport = viewport
        return observation

    def _recover_network(self, observation):
        pending = getattr(self.engine, "state", {}).get("pending_request")
        retry_pending = bool(pending and read_json(Path(pending)).get("step") == "network.retry")
        if not network_error_visible(observation) and not retry_pending:
            return observation
        self._save("network-error", observation)

        def loaded(item):
            if item.package != self.package or network_error_visible(item):
                return False
            try:
                answer_viewport(item)
                return _answer_content_visible(item, answer_viewport(item), getattr(self, "question", ""))
            except CaptureError:
                return False

        current = self.engine.perform("network.retry", "重试加载当前已发送问题的回答，不输入或重发问题", self.package,
                                      loaded, defaults=({"actions": [{"type": "tap", "target": {"kind": "ocr", "pattern": r"^重试$"}}]},),
                                      hints=(r"^重试$",), risk="toggle")
        self.engine.log("network_retry_complete", answer_viewport_verified=True)
        return current

    def run(self, question: str, package: str, delivery: Path, debug: Path) -> dict:
        self.package, self.question, self.counter, self._last = package, question, 0, None
        if hasattr(self, "geometry"):
            del self.geometry
        checkpoint = self.engine.state.get("products_resume")
        body_checkpoint = self.engine.state.get("body_resume") if not checkpoint else None
        self.attempt = Path(debug).resolve() / ("capture-" + uuid4().hex[:12])
        existing = checkpoint or body_checkpoint
        if existing:
            identity = (question, package, self.engine.state.get("entry"), self.engine.state.get("index"))
            if identity != tuple(existing.get(key) for key in ("question", "package", "entry", "index")):
                label = "药品" if checkpoint else "正文"
                raise CaptureError(f"{label}恢复断点不属于当前题目或入口，已停止")
            self.attempt = Path(existing["attempt"]).resolve()
            if not self.attempt.is_relative_to(Path(debug).resolve()):
                label = "药品" if checkpoint else "正文"
                raise CaptureError(f"{label}断点不属于当前调试目录")
            self.counter = existing["counter"]
            geometry = checkpoint["body"]["geometry"] if checkpoint else body_checkpoint["geometry"]
            self.geometry = tuple(geometry["logical_size"]), tuple(geometry["physical_size"])
        self.attempt.mkdir(parents=True, exist_ok=True)
        try:
            direct_proof = None
            if self.engine.state.get("entry") == "douyin-direct":
                from .platforms import douyin_direct
                task = next((item for item in self.engine.state.get("tasks", [])
                             if (item.get("entry"), item.get("index"), item.get("text"))
                             == ("douyin-direct", self.engine.state.get("index"), question)), None)
                direct_proof = douyin_direct.submission_evidence(task, self.engine.run_dir) if task else None
                expected_debug = Path(self.engine.run_dir).resolve() / "调试产物" / "douyin-direct" / f"{self.engine.state['index']:03d}"
                if (direct_proof is None or package != douyin_direct.PACKAGE
                        or Path(debug).resolve() != expected_debug):
                    raise CaptureError("直接入口缺少本题原始发送身份证据，不能开始或恢复采集")
            platform = self._platform()
            has_sheet = bool(getattr(platform, "HAS_CITATION_SHEET", False))
            needs_body_ocr = bool(getattr(platform, "NEEDS_BODY_OCR", True))
            sheet_needs_ocr = bool(getattr(platform, "CITATION_SHEET_NEEDS_OCR", False))
            self.engine.state["capture_objective"] = "capture.answer_page"
            question_pending = hasattr(self.engine, "goal_pending") and self.engine.goal_pending("capture.question_top")
            if question_pending and not existing:
                prepared = self.engine.state.get("capture_preparation", {})
                identity = [question, package, self.engine.state.get("entry"), self.engine.state.get("index")]
                if prepared.get("identity") != identity or prepared.get("stage") != "question":
                    raise CaptureError("原题导航恢复缺少本题采集准备证据")
                prior = load_observation(prepared["observation"])
                current = self.engine.observe()
                validate_geometry(current.logical_size, current.physical_size)
                self.geometry = tuple(prior.logical_size), tuple(prior.physical_size)
                if current.package != package or prior.package != package or (tuple(current.logical_size), tuple(current.physical_size)) != self.geometry:
                    raise CaptureError("原题导航恢复的应用或窗口尺寸不一致")
                self.viewport = tuple(prepared["viewport_physical"])
                self._last = current
            else:
                if not existing:
                    self._dismiss_keyboard()
                if has_sheet and (not existing or getattr(platform, "HAS_BOTTOM_CITATION_SHEET", False)):
                    self._allow_citation_sheet = True
                try:
                    current = self._observe(ocr=needs_body_ocr)
                finally:
                    self._allow_citation_sheet = False
            if not hasattr(self.engine, "review_capture"):
                self.engine.resolve_capture_request("capture.review")
            if checkpoint:
                metadata = checkpoint["body"]
                self.viewport = tuple(metadata["geometry"]["viewport_physical"])
                self.engine.log("products_terminal_resumed", phase=checkpoint["phase"], body_rescan=False)
            elif body_checkpoint:
                self.viewport = tuple(body_checkpoint["geometry"]["viewport_physical"])
                current, metadata = self._body(current, question, body_checkpoint)
            elif question_pending:
                current, metadata = self._body(current, question)
            else:
                pre_captured_sheet = None
                if has_sheet:
                    open_sheet = _citation_sheet_state(current, require_ocr=False)
                    if open_sheet is not None:
                        pending_file = self.engine.state.get("pending_request")
                        request = read_json(Path(pending_file)) if pending_file else None
                        if request and request.get("step") == "citation.expand":
                            if (request.get("package") != package or request.get("entry") != self.engine.state.get("entry")
                                    or request.get("question_index") != self.engine.state.get("index")):
                                raise CaptureError("修复断点不属于当前题目或入口")
                            if sheet_needs_ocr and not current.texts:
                                self.device.recognize(current)
                                open_sheet = _citation_sheet_state(current, require_ocr=True) or open_sheet
                            self.geometry = tuple(current.logical_size), tuple(current.physical_size)
                            self.viewport = tuple(open_sheet["viewport"])
                            current, verified_sheet = self._citations(current, pending=True)
                            current, pre_captured_sheet = self._capture_citation_sheet(current, verified_sheet)
                        else:
                            current = self._close_citation_sheet(current)
                current = self._close_existing_drawer(current)
                if answer_page_ready(current):
                    if hasattr(self.engine, "resolve_capture_request"):
                        self.engine.resolve_capture_request("capture.answer_page")
                else:
                    current = self.engine.perform("capture.answer_page", "恢复当前已有回答的完整页面，关闭侧栏或中间页；不切换题目、不聚焦输入、不新建会话", self.package,
                                                  answer_page_ready, defaults=())
                current = self._recover_network(current)
                self.geometry = tuple(current.logical_size), tuple(current.physical_size)
                self.viewport = self._answer_viewport(current)
                self._save("initial", current)
                pending_file = self.engine.state.get("pending_request")
                if pending_file:
                    request = read_json(Path(pending_file))
                    if request.get("step") == "page.perception":
                        current = self.engine.perception(current, request["reason"])
                        self.engine.teach.discard("page.perception")
                        self.engine.teach.discard("page.perception." + self.engine.state.get("entry", ""))
                        self.engine.save()
                    if request.get("step") in ("citation.expand", "overlay.dismiss"):
                        if (request.get("package") != package or request.get("entry") != self.engine.state.get("entry")
                                or request.get("question_index") != self.engine.state.get("index")):
                            raise CaptureError("修复断点不属于当前题目或入口")
                        if request["step"] == "overlay.dismiss":
                            current = self._dismiss_guide(current, pending=True)
                        else:
                            current, verified_cit = self._citations(current, pending=True)
                            if verified_cit.get("mode") == "sheet":
                                current, pre_captured_sheet = self._capture_citation_sheet(current, verified_cit)
                current, metadata = self._body(current, question, pre_captured_citation_sheet=pre_captured_sheet)
            if direct_proof is not None:
                metadata["direct_submission"] = direct_proof
                first_frame = Path(metadata["frame_files"][0]).resolve()
                first_scenes = list(first_frame.parent.glob("*-first-frame/observation.json"))
                if len(first_scenes) != 1:
                    raise CaptureError("直接入口缺少唯一原始首帧观察，不能绑定本题身份")
                metadata["direct_first_frame"] = str(first_scenes[0].parent.resolve())
                verify_direct_capture_identity(metadata, debug)
            products_frames = []
            if metadata["products"]["mode"] == "drawer":
                self.engine.state["capture_objective"] = "capture.products"
                products_frames, metadata["products"] = self._drawer(current, metadata, checkpoint)
            self.engine.state["capture_objective"] = "capture.delivery"
            frames = [Path(path).read_bytes() for path in metadata["frame_files"]]
            output = [("回答", compose(frames, [item["overlap"] for item in metadata["seams"]]))]
            citation_sheet = metadata.get("citation_sheet")
            if isinstance(citation_sheet, dict) and citation_sheet.get("present") and citation_sheet.get("frame_files"):
                cs_frames = [Path(path).read_bytes() for path in citation_sheet["frame_files"]]
                output.append(("回答_参考资料", compose(cs_frames, [item["overlap"] for item in citation_sheet["seams"]])))
            if products_frames:
                output.append(("回答_参考药品", compose(products_frames, [item["overlap"] for item in metadata["products"]["seams"]])))
                horizontal_files = [file for row in metadata["products"]["horizontal"]["rows"]
                                    if len(row["frame_files"]) > 1 for file in row["frame_files"]]
                if horizontal_files:
                    output.append(("回答_参考药品_横向", [Path(file).read_bytes() for file in horizontal_files]))
            delivery = Path(delivery).resolve()
            delivery.mkdir(parents=True, exist_ok=True)
            paths, product_paths, horizontal_paths, citation_sheet_paths = [], [], [], []
            for prefix, parts in output:
                for index, part in enumerate(parts, 1):
                    destination = delivery / f"{prefix}_{index:03d}.png"
                    destination.write_bytes(part)
                    paths.append(str(destination))
                    if prefix == "回答_参考药品":
                        product_paths.append(str(destination))
                    elif prefix == "回答_参考药品_横向":
                        horizontal_paths.append(str(destination))
                    elif prefix == "回答_参考资料":
                        citation_sheet_paths.append(str(destination))
            metadata["image_paths"] = paths
            if citation_sheet_paths:
                citation_sheet["image_paths"] = citation_sheet_paths
            citation_details = metadata.get("citation_details")
            if isinstance(citation_details, dict) and citation_details.get("items"):
                citation_detail_paths = []
                for seq, item in enumerate(citation_details["items"], 1):
                    destination = delivery / f"回答_参考文献_{seq:03d}.png"
                    destination.write_bytes((Path(item["observation"]) / "screen.png").read_bytes())
                    item["image_path"] = str(destination)
                    citation_detail_paths.append(str(destination))
                    paths.append(str(destination))
                    if item.get("bottom_observation"):
                        bottom_dest = delivery / f"回答_参考文献_{seq:03d}_底部.png"
                        bottom_dest.write_bytes((Path(item["bottom_observation"]) / "screen.png").read_bytes())
                        item["bottom_image_path"] = str(bottom_dest)
                        citation_detail_paths.append(str(bottom_dest))
                        paths.append(str(bottom_dest))
                citation_details["image_paths"] = citation_detail_paths
            source = self._search_source(question)
            if source:
                destination = delivery / "搜索结果.png"
                destination.write_bytes((source / "screen.png").read_bytes())
                paths.append(str(destination))
                metadata["search_result"] = {"observation": str(source), "image_path": str(destination)}
            if product_paths:
                metadata["products"]["image_paths"] = product_paths
                metadata["products"]["horizontal"]["image_paths"] = horizontal_paths
            if "batch_id" in self.engine.state:
                # The batch verifies these files together with the dispatch
                # evidence before saving the result or retiring checkpoints.
                return metadata
            verify_capture_images(
                metadata,
                debug,
                delivery,
                match_overlap_fn=match_overlap,
                match_product_overlap_fn=match_product_overlap,
            )
            self.record_verified(metadata)
            self.engine.state.pop("products_resume", None)
            self.engine.state.pop("body_resume", None)
            self.engine.state.pop("capture_objective", None)
            self.engine.state.pop("conservative_scroll", None)
            self.engine.commit_layouts()
            self.engine.save()
            return metadata
        except Exception as error:
            self.review_failure(error)
            raise

    def record_verified(self, metadata):
        write_json(self.attempt / "capture.json", metadata)
        self.engine.log("answer_capture_complete", frames=metadata["frame_count"],
                        seams=len(metadata["seams"]), images=metadata["image_paths"])

    def review_failure(self, error):
        """Retain the same last observation for capture and delivery failures."""
        diagnostic = None
        try:
            if self._last is not None:
                self._save("failure", self._last)
            if isinstance(error, SeamError) and getattr(error, "pair", None):
                diagnostic = error.pair.save(error, self.attempt, self.engine.state)
            write_json(self.attempt / "failure.json", {"error": str(error), "type": type(error).__name__,
                                                      **({"seam": diagnostic} if diagnostic else {})})
        except Exception as diagnostic_error:
            self.engine.log("capture_diagnostic_failed", error=str(diagnostic_error))
        self.engine.log("answer_capture_failed", error=str(error), diagnostics=str(self.attempt))
        if isinstance(error, CaptureError) and self._last is not None:
            uncertain = bool(self.engine.state.get("inflight") or self.engine.state.get("exploration", {}).get("dispatched"))
            self.engine._request("capture.review", "根据缺失证据恢复本题采集；可重新识别页面角色、等待后resume或使用有记录的recover，完整性证据仍须通过原检查", self._last, (),
                                 str(error), uncertain_action=uncertain, seam=diagnostic)
