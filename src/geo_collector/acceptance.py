"""One task's evidence gates both online learning and offline delivery."""
from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image

from .capture_verify import verify_capture_images
from .platforms import PLATFORMS
from .storage import read_json
from .tasks import task_identity


def verify_dispatch(debug, task):
    """The app's send acknowledgement and the final answer are independent evidence."""
    from .device import validate_geometry
    from .evidence import original_answer
    from .images import image_size
    from .platforms.common import edit
    from .recovery import load_observation

    receipt = task["submission"]
    platform = PLATFORMS[task["entry"]]
    if "legacy_phase" in receipt and any(k in receipt for k in ("intent_at", "attempt_id", "draft_record", "draft_sha256")):
        raise ValueError("本题已有原始发送凭据，不能按旧记录跳过复验")
    if receipt.get("legacy_phase") in {"submitted", "capture", "publishing", "done"}:
        return  # The original client did not save acknowledgement frames.
    if "legacy_phase" not in receipt and (
            not receipt.get("attempt_id") or not receipt.get("intent_at") or not receipt.get("confirmed_at")):
        raise ValueError("原题发送意图或确认时间缺失")
    for name, key in (("draft", "draft_sha256"), ("confirmation", "evidence_sha256")):
        if name == "draft" and receipt.get("legacy_phase") == "submitting":
            continue
        path = debug / "submission" / name
        if (path.resolve() != path or hashlib.sha256((path / "observation.json").read_bytes()).hexdigest()
                != receipt.get(name + "_record")):
            raise ValueError("原始发送观察或题目目录已改变")
        scene = load_observation(path)
        validate_geometry(scene.logical_size, scene.physical_size)
        if (scene.package != platform.PACKAGE or hashlib.sha256(scene.png).hexdigest() != receipt.get(key)
                or image_size(scene.png) != scene.physical_size
                or scene.xml != (path / "screen.xml").read_bytes().decode("utf-8")):
            raise ValueError("原始发送画面、层级或窗口不符")
        if name == "draft":
            if task["entry"] == "douyin-direct":
                editor = (platform.chat_state(scene) or {}).get("input")
            else:
                editor = edit(scene, task["entry"], focused=True) or edit(scene, task["entry"])
            if not editor or editor.get("text") != task["text"]:
                raise ValueError("原始草稿无法精确回读本题")
            if callable(check := getattr(platform, "validate_draft", None)) and not check(scene, task):
                raise ValueError("新会话发送前的原始证据未通过复验")
        elif receipt.get("read_only_confirmation"):
            if not original_answer(scene, task):
                raise ValueError("只读恢复的回执不能独立证明完整原题")
        elif not platform.sent(scene, task):
            raise ValueError("应用回执未满足原入口的发送确认条件")


def verify_task(directory, task, *, state=None, result=None):
    """Check the original files, even if the caller already validated an in-memory frame."""
    directory = Path(directory).resolve()
    delivery = directory / "交付图片"
    problems = []
    prefix = f"{task['entry']}/{task['index']:03d}"
    if state is not None and not state.get("batch_id") and ("identity" in task or "submission" in task):
        problems.append(f"{prefix} 原始批次身份缺失")
    if state and state.get("batch_id"):
        if task.get("identity") != task_identity(state, task):
            problems.append(f"{prefix} 任务身份与原始派发记录不匹配")
        expected = "forbidden" if state.get("mode") == "current" else "confirmed"
        if task.get("status") == "complete" and task.get("submission", {}).get("status") != expected:
            problems.append(f"{prefix} 缺少本题的发送确认或采集权限记录")
    if task.get("status") != "complete":
        problems.append(f"{prefix} 未完成")
        return problems
    outcome = task.get("outcome", "captured")
    if state and state.get("batch_id"):
        debug = directory / "调试产物" / prefix
        if state.get("mode") != "current":
            try:
                verify_dispatch(debug, task)
            except (OSError, KeyError, TypeError, ValueError, RuntimeError, IndexError) as error:
                problems.append(f"{prefix} 发送凭据验收失败：{error}")
        if result is None and task.get("acceptance_sha256"):
            recorded = debug / ("entry-not-found.json" if outcome == "entry_not_found" else "answer.json")
            if not recorded.is_file() or hashlib.sha256(recorded.read_bytes()).hexdigest() != task["acceptance_sha256"]:
                problems.append(f"{prefix} 原始验收记录已经改变")
    if outcome == "entry_not_found":
        from .device import parse_nodes
        from .recovery import load_observation

        platform = PLATFORMS.get(task.get("entry"))
        if platform is None or not platform.REENTER_SUPPORTED:
            problems.append(f"{prefix} 当前平台不支持无入口终态")
            return problems
        result_file = directory / "调试产物" / prefix / "entry-not-found.json"
        if result is None and not result_file.is_file():
            problems.append(f"{prefix} 缺少entry-not-found.json")
            return problems
        result = read_json(result_file) if result is None else result
        recorded_result = task.get("result")
        if not isinstance(recorded_result, str) or Path(recorded_result).resolve() != result_file.resolve():
            problems.append(f"{prefix} 无入口结果路径不匹配")
        if (result.get("entry"), result.get("index"), result.get("question")) != (task["entry"], task["index"], task["text"]):
            problems.append(f"{prefix} 无入口元数据题目身份不匹配")
        if (result.get("status"), result.get("outcome")) != ("complete", "entry_not_found"):
            problems.append(f"{prefix} 无入口结果不是正常终态")
        for key in ("search_query_confirmed", "search_results_confirmed", "scan_complete"):
            if result.get(key) is not True:
                problems.append(f"{prefix} {key} 未验证")
        if result.get("platform_entry_found") is not False:
            problems.append(f"{prefix} 无入口结果与入口证据冲突")
        scope = result.get("scan_scope", {})
        if not isinstance(scope, dict):
            problems.append(f"{prefix} 入口扫描范围格式错误")
            scope = {}
        maximum, checked = scope.get("max_viewports"), scope.get("viewports_checked")
        first_screen = scope.get("type") == "first_screen"
        if not first_screen and task["entry"] != "douyin":
            problems.append(f"{prefix} 当前平台仅接受首屏入口检查")
            return problems
        expected_maximum = 1 if first_screen else 5
        paths = result.get("observation_paths", [])
        if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
            problems.append(f"{prefix} 入口扫描观察路径格式错误")
            paths = []
        if (type(maximum) is not int or maximum != expected_maximum or type(checked) is not int
                or not 1 <= checked <= expected_maximum
                or not 1 <= len(paths) <= expected_maximum * 2 - 1):
            problems.append(f"{prefix} 入口扫描范围证据不完整")
        scan_root = result_file.parent / "entry-scan"
        loaded = []
        for ordinal, path in enumerate(paths, 1):
            observation = Path(path).resolve()
            if (observation != (scan_root / f"{ordinal:03d}").resolve()
                    or not all((observation / name).is_file() for name in ("screen.png", "screen.xml", "observation.json"))):
                problems.append(f"{prefix} 入口扫描观察文件缺失或路径非法")
                continue
            try:
                item = load_observation(observation)
                if (observation / "screen.xml").read_bytes().decode("utf-8") != item.xml:
                    raise ValueError("层级文件与观察记录不一致")
                recorded_nodes = item.nodes
                item.nodes = parse_nodes(item.xml)
                for recorded in recorded_nodes:
                    role = recorded.get("collector_role")
                    matches = [node for node in item.nodes if role
                               and tuple(node.get("bounds", ())) == tuple(recorded.get("bounds", ()))
                               and all(node.get(key) == recorded.get(key)
                                       for key in ("text", "description", "resource_id", "class_name", "package"))]
                    if len(matches) == 1:
                        matches[0]["collector_role"] = role
                with Image.open(observation / "screen.png") as picture:
                    if picture.format != "PNG":
                        raise ValueError("现场截图并非PNG")
                    picture.verify()
                if not platform.search_results_ready(item, task["text"]):
                    raise ValueError("现场不是当前完整原题的搜索结果")
                if first_screen and not platform.results_loaded(item, task["text"]):
                    raise ValueError("首屏结果尚未加载完成，不能确认无入口")
                if platform.brand_entry_defaults(item) or platform.platform_entry_visible(item):
                    raise ValueError("现场仍包含小荷入口证据")
                loaded.append(item)
            except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
                problems.append(f"{prefix} 入口扫描观察无效：{error}")
        if len(loaded) == len(paths) and loaded:
            try:
                progress = platform.scan_progress(loaded, maximum=expected_maximum)
                if (checked != progress["viewports_checked"]
                        or scope.get("limit_reached") is not progress["limit_reached"]
                        or scope.get("end_confirmed") is not progress["end_confirmed"]
                        or not (progress["limit_reached"] or progress["end_confirmed"])):
                    problems.append(f"{prefix} 入口扫描范围与原始画面不一致")
            except ValueError as error:
                problems.append(f"{prefix} 入口扫描顺序无效：{error}")
        task_delivery = delivery / prefix
        if task.get("answer") or (task_delivery.exists() and any(
                file.is_file() and file.name != ".DS_Store" for file in task_delivery.rglob("*"))):
            problems.append(f"{prefix} 无入口任务不应包含正式回答图片")
        return problems
    if outcome != "captured":
        problems.append(f"{prefix} 未知业务结果 {outcome}")
        return problems
    result_file = directory / "调试产物" / prefix / "answer.json"
    if task.get("answer") and Path(task["answer"]).resolve() != result_file:
        problems.append(f"{prefix} 回答记录不属于本题")
    if result is None and not result_file.is_file():
        problems.append(f"{prefix} 缺少answer.json")
        return problems
    result = read_json(result_file) if result is None else result
    if (result.get("entry"), result.get("index"), result.get("question")) != (task["entry"], task["index"], task["text"]):
        problems.append(f"{prefix} 回答元数据题目身份不匹配")
    if result.get("outcome", "captured") != "captured" or result.get("status", "complete") != "complete":
        problems.append(f"{prefix} 回答元数据未完成")
    if task["entry"] == "douyin-direct":
        from .platforms import douyin_direct
        proof = douyin_direct.submission_evidence(task, directory)
        if proof is None or result.get("direct_submission") != proof:
            problems.append(f"{prefix} 缺少与本题一致的原始发送身份证据")
    for key in ("question_confirmed", "citations_checked", "completion_confirmed", "end_confirmed", "occlusion_checked"):
        if result.get(key) is not True:
            problems.append(f"{prefix} {key} 未验证")
    for seam in result.get("seams", []):
        if seam.get("verified") is not True:
            problems.append(f"{prefix} 有未验证接缝")
    frame_count = result.get("frame_count", 0)
    if type(frame_count) is not int or frame_count < 1 or len(result.get("seams", [])) != frame_count - 1:
        problems.append(f"{prefix} 原始帧或接缝记录不完整")
    if not isinstance(result.get("citations_found"), bool) or (result.get("citations_found") and result.get("citations_expanded") is not True):
        problems.append(f"{prefix} 引用资料未证明展开")
    citation_details = result.get("citation_details")
    if task["entry"] == "douyin-direct" and result.get("citations_found"):
        if not isinstance(citation_details, dict) or citation_details.get("complete") is not True:
            problems.append(f"{prefix} 抖音小程序参考文献详情未完整采集")
    if isinstance(citation_details, dict) and citation_details.get("present"):
        cd_paths = citation_details.get("image_paths", [])
        if not cd_paths or not set(cd_paths).issubset(result.get("image_paths", [])):
            problems.append(f"{prefix} 参考文献详情交付图片缺失")
    citation_sheet = result.get("citation_sheet")
    if citation_sheet is not None:
        if not isinstance(citation_sheet, dict) or citation_sheet.get("complete") is not True or citation_sheet.get("end_confirmed") is not True:
            problems.append(f"{prefix} 参考资料底栏采集不完整")
        else:
            cs_count = citation_sheet.get("frame_count", 0)
            cs_seams = citation_sheet.get("seams", [])
            if type(cs_count) is not int or cs_count < 1 or len(cs_seams) != cs_count - 1 or any(s.get("verified") is not True for s in cs_seams):
                problems.append(f"{prefix} 参考资料底栏原始帧或接缝记录不完整")
            if not citation_sheet.get("image_paths") or not set(citation_sheet["image_paths"]).issubset(result.get("image_paths", [])):
                problems.append(f"{prefix} 参考资料底栏交付图片缺失")
    products = result.get("products", {})
    if products.get("horizontal", {}).get("complete") is False:
        problems.append(f"{prefix} 参考药品横向规格尚未完整采集")
    if not isinstance(products.get("present"), bool) or products.get("complete") is not True:
        problems.append(f"{prefix} 参考药品检查不完整")
    if products.get("present"):
        for key in ("first_item_confirmed", "end_confirmed", "images_ready", "seams_verified"):
            if products.get(key) is not True:
                problems.append(f"{prefix} 参考药品 {key} 未验证")
    paths = result.get("image_paths", [])
    if products.get("present") and products.get("mode") == "drawer":
        count = products.get("frame_count", 0)
        product_seams = products.get("seams", [])
        if type(count) is not int or count < 1 or len(product_seams) != count - 1 or any(item.get("verified") is not True for item in product_seams):
            problems.append(f"{prefix} 药品原始帧或接缝记录不完整")
        if not products.get("image_paths") or not set(products["image_paths"]).issubset(paths):
            problems.append(f"{prefix} 药品交付图片缺失")
    if not paths:
        problems.append(f"{prefix} 没有交付图片")
    for path in paths:
        image_path = Path(path).resolve()
        if not image_path.is_relative_to(delivery / prefix) or image_path.suffix != ".png":
            problems.append(f"{prefix} 正式图片路径不合法")
            continue
        try:
            with Image.open(image_path) as picture:
                if picture.format != "PNG":
                    raise ValueError("文件并非PNG")
                picture.verify()
        except (OSError, ValueError):
            problems.append(f"{prefix} PNG不可读")
    try:
        verify_capture_images(result, result_file.parent, delivery / prefix)
    except (OSError, TypeError, ValueError, KeyError, AttributeError, IndexError) as error:
        problems.append(f"{prefix} 原始帧与交付图片验收失败：{error}")
    return problems
