"""Independent offline verification of delivered capture images and identity."""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image

from .capture_state import (
    _citation_body_visible, _citation_detail_error, _citation_detail_loading, _citation_detail_valid,
    answer_viewport, citation_scroll_bounds, direct_question_bubble,
)
from .carousels import verify_carousels
from .images import (
    CaptureError, _image, compose_images, crop_image, image_size, match_overlap,
    match_product_overlap, same_pixels, stable, stable_with_jitter,
)
from .recovery import load_observation
from .storage import read_json


def verify_direct_capture_identity(result, debug):
    """Independently bind direct-entry pixels to this run's original send proof."""
    from .platforms import douyin_direct
    debug = Path(debug).resolve()
    if debug.parent.name != douyin_direct.ID and result.get("entry") != douyin_direct.ID:
        return
    if debug.parent.name != douyin_direct.ID or debug.parent.parent.name != "调试产物":
        raise CaptureError("直接入口的原始证据目录不属于本题")
    try:
        index = int(debug.name)
        run_dir = debug.parents[2]
        state = read_json(run_dir / "调试产物" / "run.json")
        task = next((item for item in state.get("tasks", [])
                     if (item.get("entry"), item.get("index"), item.get("text"))
                     == (douyin_direct.ID, index, result.get("question"))), None)
        proof = douyin_direct.submission_evidence(task, run_dir) if task else None
        if proof is None or result.get("direct_submission") != proof:
            raise CaptureError("直接入口的交付身份与本题原始发送证据不一致")
        scene = Path(result["direct_first_frame"]).resolve()
        first_file = Path(result["frame_files"][0]).resolve()
        if (not scene.is_relative_to(debug) or not scene.name.endswith("-first-frame")
                or scene.parent != first_file.parent or not first_file.is_relative_to(debug)):
            raise CaptureError("直接入口首帧证据路径不属于本题")
        first = load_observation(scene)
        question = load_observation(proof["question_observation"])
        if (first.package != douyin_direct.PACKAGE or first.activity != question.activity
                or first.logical_size != question.logical_size or first.physical_size != question.physical_size
                or not douyin_direct.answer_ready(first)):
            raise CaptureError("直接入口首帧的应用或窗口与发送身份证据不一致")
        target = direct_question_bubble(first, result["question"], answer_viewport(first))
        original = direct_question_bubble(question, result["question"], answer_viewport(question))
        if not target or not original or not stable(crop_image(first.png, target["bounds"]), crop_image(question.png, original["bounds"])):
            raise CaptureError("直接入口首帧没有保留已验证的最新用户原题")
        bounds = result["frame_viewports"][0]["viewport_physical"]
        if (not bounds[0] <= target["bounds"][0] < target["bounds"][2] <= bounds[2]
                or not bounds[1] <= target["bounds"][1] < target["bounds"][3] <= bounds[3]
                or not same_pixels(crop_image(first.png, bounds), _image(first_file.read_bytes()))):
            raise CaptureError("直接入口首帧 PNG 与原始问题观察不一致")
    except (OSError, KeyError, TypeError, IndexError, StopIteration) as error:
        raise CaptureError("直接入口的发送或首帧原始证据缺失，不能只凭确认标志验收") from error


def _sequence(directory):
    number, _, label = directory.name.partition("-")
    if not number.isdecimal() or not label:
        raise CaptureError("观察序号无效")
    return int(number)


def verify_citation_end(item, top, bottom):
    """Recheck the saved landing without swiping the phone on resume or verify."""
    bounds = citation_scroll_bounds(top)

    def valid(scene):
        return (scene.package == top.package and scene.activity == top.activity
                and scene.logical_size == top.logical_size and scene.physical_size == top.physical_size
                and image_size(scene.png) == top.physical_size and _citation_body_visible(scene.png)
                and not _citation_detail_error(scene) and not _citation_detail_loading(scene))

    if bottom is not None and (not valid(bottom) or stable(top.png, bottom.png, bounds=bounds)):
        raise CaptureError("参考文献详情底部原始观察未通过有效内容检查")
    if "end_observation" not in item:
        return  # Non-scrollable details and earlier captures lack a separate probe.
    original = Path(item["observation"]).resolve()
    prior = Path(item.get("bottom_observation") or original).resolve()
    end = Path(item["end_observation"]).resolve()
    if (end.parent != original.parent or prior.parent != original.parent
            or not end.name.endswith(f"-citation-end-{item['index']:02d}") or _sequence(end) <= _sequence(prior)):
        raise CaptureError("参考文献详情末端观察不属于本次滚动")
    observed = load_observation(end)
    if not valid(observed) or not stable((bottom or top).png, observed.png, bounds=bounds):
        raise CaptureError("参考文献详情末端仍在变化或未完成加载")


def _verify_end_probes(metadata, attempt, previous, viewport, *, last_frame, jitter=0, products=False):
    probes = metadata.get("end_observations", [])
    required = 3 if products and metadata.get("frame_count") == 1 else 2
    if not isinstance(probes, list) or len(probes) != required:
        raise CaptureError("末端缺少连续的实际滚动证据")
    number, origin = 0, None
    if last_frame:
        source = Path(last_frame).resolve()
        if source.parent != attempt:
            raise CaptureError("末帧观察不属于本次采集")
        number, origin = _sequence(source), load_observation(source)
        if products and not same_pixels(crop_image(origin.png, viewport), previous):
            raise CaptureError("药品末帧与原始视口不符")
    for probe in probes:
        if not isinstance(probe, dict) or not isinstance(probe.get("observation"), str):
            raise CaptureError("末端观察格式错误")
        directory = Path(probe["observation"]).resolve()
        distance = probe.get("distance")
        if (directory.parent != attempt or _sequence(directory) <= number
                or type(distance) not in (int, float) or not math.isfinite(distance) or distance <= 0
                or not directory.name.endswith("-products-scroll" if products else "-scroll")):
            raise CaptureError("末端观察重复或脱离本次滚动")
        number = _sequence(directory)
        observed = load_observation(directory)
        if (image_size(observed.png) != observed.physical_size
                or origin and (origin.package != observed.package or origin.logical_size != observed.logical_size
                               or origin.physical_size != observed.physical_size)):
            raise CaptureError("末端观察的应用或窗口发生变化")
        current = crop_image(observed.png, viewport)
        probe_media = probe.get("media_regions") if not products else None
        if not stable_with_jitter(previous, current, max_jitter=jitter, exclude_boxes=probe_media):
            raise CaptureError("末端仍有滚动位移，不能证明到底")
        previous = current


def _verify_body_observations(result, debug):
    """Bind each crop to its original observation, not just to other derived PNGs."""
    from .capture_state import capture_viewport, question_bubble
    from .platforms import platform_for_observation

    files, observations = result["frame_files"], result["frame_observations"]
    views, geometry = result["frame_viewports"], result["geometry"]
    viewport = tuple(geometry["viewport_physical"])
    if not files or not len(files) == len(observations) == len(views) or len(set(observations)) != len(files):
        raise CaptureError("原始观察与正文帧未一一对应")
    attempt = Path(files[0]).resolve().parent
    if attempt.parent != debug or not attempt.name.startswith("capture-"):
        raise CaptureError("正文观察不属于本题采集尝试")
    from .platforms import PACKAGES
    package, number = PACKAGES.get(result.get("entry")), 0
    for index, (path, scene, view) in enumerate(zip(files, observations, views), 1):
        directory, frame = Path(scene).resolve(), Path(path).resolve()
        if (directory.parent != attempt or _sequence(directory) <= number or frame != attempt / f"frame-{index:03d}.png"
                or index == 1 and not directory.name.endswith("-first-frame")):
            raise CaptureError("原始观察与正文帧不属于同一次采集")
        number = _sequence(directory)
        observed = load_observation(directory)
        if (observed.logical_size != tuple(geometry["logical_size"]) or observed.physical_size != tuple(geometry["physical_size"])
                or image_size(observed.png) != observed.physical_size or package and observed.package != package):
            raise CaptureError("正文观察的应用或窗口发生变化")
        package = observed.package
        expected, _ = capture_viewport(observed, viewport)
        if index == 1 and result.get("question_visible", True):
            locate = direct_question_bubble if result.get("direct_submission") else question_bubble
            target = locate(observed, result["question"], viewport)
            if not target:
                raise CaptureError("原始首帧无法复验完整原题")
            left, top, right, bottom = expected
            expected = (left, max(top, target["bounds"][1] - observed.physical_size[1] * .006), right, bottom)
        if (tuple(view["viewport_physical"]) != tuple(expected)
                or not same_pixels(crop_image(observed.png, expected), _image(frame.read_bytes()))):
            raise CaptureError("正文帧与原始观察的有效视口不符")
    platform = platform_for_observation(observed, result.get("entry"))
    jitter = int(getattr(platform, "SCROLL_END_JITTER_PX", 0))
    last_viewport, _ = capture_viewport(observed, viewport)
    _verify_end_probes(result, attempt, crop_image(observed.png, last_viewport), last_viewport,
                       last_frame=observations[-1], jitter=jitter)


def verify_capture_images(result, debug, delivery, *, match_overlap_fn=None, match_product_overlap_fn=None):
    """Rebuild delivery pixels from this question's saved frames and seams."""
    _match_overlap = match_overlap_fn or match_overlap
    _match_product_overlap = match_product_overlap_fn or match_product_overlap
    debug, delivery = Path(debug).resolve(), Path(delivery).resolve()
    verify_direct_capture_identity(result, debug)
    if "frame_observations" in result or "end_observations" in result:
        try:
            _verify_body_observations(result, debug)
        except (KeyError, TypeError, IndexError, AttributeError, OSError) as error:
            raise CaptureError("原始正文观察缺失或格式错误") from error
    paths = result.get("image_paths")
    if (not isinstance(paths, list) or not paths or any(not isinstance(path, str) for path in paths)
            or len(set(paths)) != len(paths)):
        raise CaptureError("正式图片路径缺失或重复")
    files_on_disk = {path.resolve() for path in delivery.rglob("*") if path.is_file() and path.name != ".DS_Store"}
    if files_on_disk != {Path(path).resolve() for path in paths}:
        raise CaptureError("交付目录文件与本题图片清单不一致")
    products = result.get("products", {})
    if not isinstance(products, dict):
        raise CaptureError("药品记录格式无效")
    drawer = products.get("present") and products.get("mode") == "drawer"
    product_paths = products.get("image_paths", []) if drawer else []
    if (not isinstance(product_paths, list) or any(not isinstance(path, str) for path in product_paths)
            or len(set(product_paths)) != len(product_paths) or not set(product_paths).issubset(paths)):
        raise CaptureError("药品交付图片路径无效")
    horizontal = products.get("horizontal")
    horizontal_paths = []
    if horizontal is not None:
        if not drawer or not isinstance(horizontal, dict):
            raise CaptureError("横向药品记录格式无效")
        verify_carousels(horizontal, debug, delivery)
        horizontal_paths = horizontal.get("image_paths", [])
        if not set(horizontal_paths).issubset(paths) or set(horizontal_paths) & set(product_paths):
            raise CaptureError("横向药品图片清单不属于本题或与纵向重复")
    source = result.get("search_result")
    source_paths = []
    if source:
        from .platforms import PLATFORMS
        directory = Path(source["observation"]).resolve()
        output = Path(source["image_path"]).resolve()
        if directory != debug / "entry-source" or output != delivery / "搜索结果.png" or str(output) not in paths:
            raise CaptureError("搜索入口证据路径无效")
        observation = load_observation(directory)
        platform = next((p for p in PLATFORMS.values() if p.PACKAGE == observation.package and p.REENTER_SUPPORTED), None)
        if (platform is None or not platform.results_loaded(observation, result["question"])
                or not (platform.brand_entry_defaults(observation) or platform.platform_entry_visible(observation))
                or output.read_bytes() != observation.png):
            raise CaptureError("搜索原题、入口或交付截图与原始观察不符")
        source_paths.append(str(output))
    citation_details = result.get("citation_details")
    citation_detail_paths = []
    if (debug.parent.name == "douyin-direct" or result.get("entry") == "douyin-direct") and result.get("citations_found"):
        if not isinstance(citation_details, dict) or citation_details.get("complete") is not True:
            raise CaptureError("抖音小程序入口缺少参考文献详情验证证据")
    if citation_details is not None:
        if not isinstance(citation_details, dict) or not isinstance(citation_details.get("present"), bool) or citation_details.get("complete") is not True:
            raise CaptureError("参考文献详情记录格式无效或未完成")
        if citation_details.get("present"):
            items = citation_details.get("items")
            cd_paths = citation_details.get("image_paths")
            if (not isinstance(items, list) or not items or not isinstance(cd_paths, list)
                    or len(cd_paths) < len(items) or len(set(cd_paths)) != len(cd_paths)):
                raise CaptureError("参考文献详情图片清单不完整或重复")
            expected_count = citation_details.get("expected_count", 0)
            if type(expected_count) is not int or (expected_count > 0 and len(items) < expected_count):
                raise CaptureError("参考文献详情数量少于引用标题声明篇数")
            if not set(cd_paths).issubset(paths) or set(cd_paths) & set(product_paths + horizontal_paths + source_paths):
                raise CaptureError("参考文献详情图片清单不属于本题或与其他图片重复")
            from .platforms import douyin_direct
            expected_pkg = douyin_direct.PACKAGE if (debug.parent.name == "douyin-direct" or result.get("entry") == "douyin-direct") else None
            expected_cd_paths = []
            for seq, item in enumerate(items, 1):
                if not isinstance(item, dict) or not isinstance(item.get("observation"), str):
                    raise CaptureError("参考文献详情观察路径缺失")
                obs_dir = Path(item["observation"]).resolve()
                output = delivery / f"回答_参考文献_{seq:03d}.png"
                if not obs_dir.is_relative_to(debug) or item.get("image_path") != str(output):
                    raise CaptureError("参考文献详情证据或交付路径无效")
                detail_obs = load_observation(obs_dir)
                if not output.is_file() or output.read_bytes() != detail_obs.png:
                    raise CaptureError("参考文献详情交付截图与原始观察不一致")
                if not _citation_detail_valid(detail_obs, item.get("list_title", ""), expected_pkg or detail_obs.package):
                    raise CaptureError("参考文献详情原始观察未通过有效内容检查")
                expected_cd_paths.append(str(output))
                bottom_obs = None
                if item.get("bottom_observation") is not None:
                    if not isinstance(item["bottom_observation"], str):
                        raise CaptureError("参考文献详情底部观察路径无效")
                    bottom_dir = Path(item["bottom_observation"]).resolve()
                    bottom_out = delivery / f"回答_参考文献_{seq:03d}_底部.png"
                    if not bottom_dir.is_relative_to(debug) or item.get("bottom_image_path") != str(bottom_out):
                        raise CaptureError("参考文献详情底部证据或交付路径无效")
                    bottom_obs = load_observation(bottom_dir)
                    if not bottom_out.is_file() or bottom_out.read_bytes() != bottom_obs.png:
                        raise CaptureError("参考文献详情底部交付截图与原始观察不一致")
                    expected_cd_paths.append(str(bottom_out))
                verify_citation_end(item, detail_obs, bottom_obs)
            if cd_paths != expected_cd_paths:
                raise CaptureError("参考文献详情图片清单与已验证条目不匹配")
            citation_detail_paths = list(cd_paths)
    if result.get("question_visible") is False:
        target = result.get("answer_start", {})
        evidence = target.get("top_observations", [])
        if (not source or target.get("method") != "search_entry_and_verified_answer_top"
                or target.get("source_observation") != source["observation"] or len(evidence) != 3):
            raise CaptureError("原题不可见时缺少搜索对应及回答顶部证据")
        observations = []
        for path in evidence:
            if not Path(path).resolve().is_relative_to(debug):
                raise CaptureError("回答顶部证据不属于本题")
            item = load_observation(path)
            if item.package != observation.package:
                raise CaptureError("回答顶部与搜索入口应用不符")
            observations.append(item)
        viewport = result["geometry"]["viewport_physical"]
        if any(not stable(a.png, b.png, bounds=viewport) for a, b in zip(observations, observations[1:])):
            raise CaptureError("回答顶部尚未稳定")
        first = crop_image(observations[-1].png, result["frame_viewports"][0]["viewport_physical"])
        if not same_pixels(first, _image(Path(result["frame_files"][0]).read_bytes())):
            raise CaptureError("首帧不对应已验证的回答顶部")
    citation_sheet = result.get("citation_sheet")
    citation_sheet_paths = []
    if citation_sheet is not None:
        if (not isinstance(citation_sheet, dict) or citation_sheet.get("present") is not True
                or citation_sheet.get("complete") is not True or citation_sheet.get("end_confirmed") is not True):
            raise CaptureError("参考资料底栏记录格式无效或未完成")
        cs_paths = citation_sheet.get("image_paths")
        if (not isinstance(cs_paths, list) or not cs_paths or any(not isinstance(path, str) for path in cs_paths)
                or len(set(cs_paths)) != len(cs_paths) or not set(cs_paths).issubset(paths)
                or set(cs_paths) & set(product_paths + horizontal_paths + source_paths + citation_detail_paths)):
            raise CaptureError("参考资料底栏图片清单无效或与其他图片重复")
        for seq, out_path in enumerate(cs_paths, 1):
            if Path(out_path).resolve() != delivery / f"回答_参考资料_{seq:03d}.png":
                raise CaptureError("参考资料底栏交付路径无效")
        citation_sheet_paths = list(cs_paths)
    groups = [(result, [path for path in paths if path not in product_paths + horizontal_paths + source_paths + citation_detail_paths + citation_sheet_paths])]
    if citation_sheet_paths:
        groups.append((citation_sheet, citation_sheet_paths))
    if drawer:
        groups.append((products, product_paths))
    for metadata, outputs in groups:
        files, seams = metadata.get("frame_files"), metadata.get("seams")
        if (not isinstance(files, list) or not files or any(not isinstance(path, str) for path in files)
                or len(set(files)) != len(files) or type(metadata.get("frame_count")) is not int
                or len(files) != metadata["frame_count"] or not isinstance(seams, list) or len(seams) != len(files) - 1):
            raise CaptureError("原始帧文件或接缝记录不完整")
        frames = []
        attempt = Path(files[0]).resolve().parent
        for file in files:
            path = Path(file).resolve()
            if not path.is_relative_to(debug) or path.parent != attempt or path.suffix != ".png":
                raise CaptureError("原始帧不属于本题调试目录")
            frames.append(path.read_bytes())
        if metadata is products and "end_observations" in products:
            left, top, right, bottom = products["viewport_physical"]
            if attempt != Path(result["frame_files"][0]).resolve().parent:
                raise CaptureError("药品与正文不属于同一次采集")
            # The first product frame may include the fixed drawer title.
            previous = _image(frames[-1])
            if previous.width != right - left or previous.height < bottom - top:
                raise CaptureError("药品末帧视口不完整")
            prior = crop_image(frames[-1], (0, previous.height - (bottom - top), previous.width, previous.height))
            _verify_end_probes(products, attempt, prior, (left, top, right, bottom),
                               last_frame=products.get("last_frame_observation"), products=True)
        overlaps = []
        for index, seam in enumerate(seams):
            if not isinstance(seam, dict) or seam.get("verified") is not True or type(seam.get("overlap")) is not int:
                raise CaptureError("原始接缝记录无效")
            matcher = _match_product_overlap if metadata is products else _match_overlap
            dyn_regions = seam.get("dynamic_regions") if metadata is not products else None
            med_regions = seam.get("media_regions") if metadata is not products else None
            if metadata is products:
                measured = matcher(frames[index], frames[index + 1])
            else:
                kwargs = {}
                if dyn_regions:
                    kwargs["dynamic_regions"] = dyn_regions
                if med_regions:
                    kwargs["media_regions"] = med_regions
                measured = matcher(frames[index], frames[index + 1], **kwargs)
            if measured["overlap"] != seam["overlap"] or image_size(frames[index + 1])[1] <= measured["overlap"]:
                raise CaptureError("记录的接缝与原始帧不一致")
            overlaps.append(measured["overlap"])
        expected = compose_images(frames, overlaps)
        if len(expected) != len(outputs):
            raise CaptureError("交付图片数量与原始帧拼接结果不一致")
        for file, rebuilt in zip(outputs, expected):
            path = Path(file).resolve()
            if not path.is_relative_to(delivery) or path.suffix != ".png":
                raise CaptureError("正式图片不属于本题交付目录")
            with Image.open(path) as actual:
                if (actual.format != "PNG" or actual.size != rebuilt.size
                        or actual.convert("RGBA").tobytes() != rebuilt.convert("RGBA").tobytes()):
                    raise CaptureError("正式图片像素与原始帧拼接结果不一致")
