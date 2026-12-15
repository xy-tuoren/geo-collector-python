"""Independent offline verification of delivered capture images and identity."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from .capture_state import _citation_detail_error, _citation_detail_loading, _citation_detail_valid, answer_viewport, direct_question_bubble
from .carousels import verify_carousels
from .images import CaptureError, _image, compose_images, crop, image_size, match_overlap, match_product_overlap, stable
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
        if not target or not original or not stable(crop(first.png, target["bounds"]), crop(question.png, original["bounds"])):
            raise CaptureError("直接入口首帧没有保留已验证的最新用户原题")
        bounds = result["frame_viewports"][0]["viewport_physical"]
        if (not bounds[0] <= target["bounds"][0] < target["bounds"][2] <= bounds[2]
                or not bounds[1] <= target["bounds"][1] < target["bounds"][3] <= bounds[3]
                or _image(crop(first.png, bounds)).tobytes() != _image(first_file.read_bytes()).tobytes()
                or image_size(crop(first.png, bounds)) != image_size(first_file.read_bytes())):
            raise CaptureError("直接入口首帧 PNG 与原始问题观察不一致")
    except (OSError, KeyError, TypeError, IndexError, StopIteration) as error:
        raise CaptureError("直接入口的发送或首帧原始证据缺失，不能只凭确认标志验收") from error


def verify_capture_images(result, debug, delivery, *, match_overlap_fn=None, match_product_overlap_fn=None):
    """Rebuild delivery pixels from this question's saved frames and seams."""
    _match_overlap = match_overlap_fn or match_overlap
    _match_product_overlap = match_product_overlap_fn or match_product_overlap
    debug, delivery = Path(debug).resolve(), Path(delivery).resolve()
    verify_direct_capture_identity(result, debug)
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
                    if (bottom_obs.package != (expected_pkg or detail_obs.package)
                            or _citation_detail_error(bottom_obs) or _citation_detail_loading(bottom_obs)):
                        raise CaptureError("参考文献详情底部原始观察未通过有效内容检查")
                    expected_cd_paths.append(str(bottom_out))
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
        first = crop(observations[-1].png, result["frame_viewports"][0]["viewport_physical"])
        if _image(first).tobytes() != _image(Path(result["frame_files"][0]).read_bytes()).tobytes():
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
        for file in files:
            path = Path(file).resolve()
            if not path.is_relative_to(debug) or path.suffix != ".png":
                raise CaptureError("原始帧不属于本题调试目录")
            frames.append(path.read_bytes())
        overlaps = []
        for index, seam in enumerate(seams):
            if not isinstance(seam, dict) or seam.get("verified") is not True or type(seam.get("overlap")) is not int:
                raise CaptureError("原始接缝记录无效")
            matcher = _match_product_overlap if metadata is products else _match_overlap
            dyn_regions = seam.get("dynamic_regions") if metadata is not products else None
            measured = (matcher(frames[index], frames[index + 1], dynamic_regions=dyn_regions)
                        if dyn_regions else matcher(frames[index], frames[index + 1]))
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
