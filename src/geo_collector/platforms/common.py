"""Small selector helpers shared by explicit platform flows."""
from __future__ import annotations

import re
import time
import unicodedata
from pathlib import Path

from ..device import DeviceError, map_bounds
from ..goals import role_nodes
from ..recovery import StepSatisfied, load_observation, save_observation
from ..storage import read_json, write_json


def exact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text)))


def nodes(observation):
    return [node for node in observation.nodes
            if node.get("package") in (None, "", observation.package) and node.get("enabled", True)]


def labels(observation):
    values = [str(node.get("text") or node.get("description") or "") for node in nodes(observation)]
    values.extend(str(line["text"]) for line in observation.texts if line.get("confidence", 0) >= .78)
    return {exact(value) for value in values if value}


def ocr_pattern_visible(observation, pattern, *, y_min: float = 0.0, y_max: float = 1.0, min_confidence: float = 0.78) -> bool:
    """Shared OCR readiness fallback for canvas-rendered pages that omit accessibility text nodes."""
    _, ph = getattr(observation, "physical_size", (0, 0))
    if ph <= 0:
        return False
    compiled = re.compile(pattern) if isinstance(pattern, str) else pattern
    for line in getattr(observation, "texts", ()) or ():
        if float(line.get("confidence", 0)) < min_confidence:
            continue
        txt = str(line.get("text") or "").strip()
        b = line.get("bounds") or ()
        if txt and len(b) == 4 and ph * y_min <= b[1] <= ph * y_max and compiled.search(txt):
            return True
    return False


_SEARCH_CLEAR_LABELS = frozenset({"清除", "清空", "清除搜索内容", "清空搜索框", "清除输入"})


def clear_search_input(engine, observation, editor, *, package: str, entry: str, extra_rids=(), log_event: str | None = None):
    """Tap a search bar's native clear button before replacing a prior query."""
    if observation.package != package or not str(editor.get("text") or "").strip():
        return observation
    lw, lh = observation.logical_size
    eb = editor["bounds"]
    extra = set(extra_rids or ())
    clear_btn = None
    for node in nodes(observation):
        if not node.get("clickable"):
            continue
        desc = str(node.get("description") or "").strip()
        txt = str(node.get("text") or "").strip()
        rid = str(node.get("resource_id") or "")
        b = node["bounds"]
        if (
            (desc in _SEARCH_CLEAR_LABELS or txt in _SEARCH_CLEAR_LABELS or (extra and rid in extra))
            and b[0] >= eb[2] - lw * 0.08
            and b[2] <= lw * 0.96
            and 0 <= b[1] < b[3] <= lh * 0.18
        ):
            clear_btn = node
            break
    if clear_btn is None:
        return observation
    cb = clear_btn["bounds"]
    engine.device.tap(((cb[0] + cb[2]) / 2, (cb[1] + cb[3]) / 2), expected_package=package)
    time.sleep(0.15)
    fresh = engine.observe()
    if fresh.package == package and edit(fresh, entry, focused=True) is None:
        refocus = edit(fresh, entry)
        if refocus is not None:
            rb = refocus["bounds"]
            engine.device.tap(((rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2), expected_package=package)
            time.sleep(0.15)
            fresh = engine.observe()
    engine.log(log_event or "search_input_cleared", previous_length=len(str(editor.get("text") or "")))
    return fresh


_MEDIA_ID_RE = re.compile(r"(?:video|player|play_cover|media_card|media_cover|live_card)", re.I)
_MEDIA_CTRL_RE = re.compile(r"(?:video|player|play_btn|mute|unmute)", re.I)
_MEDIA_CTRL_DESCS = frozenset({"播放", "暂停", "静音", "取消静音", "播放视频", "视频"})


def detect_dynamic_media_regions(observation, frame_bounds, *, package: str | None = None, container_bounds=None) -> list[list[int]]:
    """Shared detector for embedded auto-play video/livestream surfaces inside an answer viewport.

    Returns frame-relative physical ``[x1, y1, x2, y2]`` boxes constrained to the kernel's
    static-column budget (15%..65% width, 8%..85% height, <= 48% total area, max 2 boxes).
    """
    if observation is None or not frame_bounds:
        return []
    if package is not None and observation.package != package:
        return []
    fb = tuple(int(v) for v in frame_bounds)
    fw, fh = fb[2] - fb[0], fb[3] - fb[1]
    if fw <= 0 or fh <= 0:
        return []
    vis = nodes(observation)
    raw_boxes: list[tuple[int, int, int, int]] = []

    def _inside_v(outer, inner) -> bool:
        return inner[1] >= outer[1] - 4 and inner[3] <= outer[3] + 4

    def _box_contains(outer, inner) -> bool:
        return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]

    def _short_rid(node) -> str:
        rid = str(node.get("resource_id") or "")
        return rid.rsplit("/", 1)[-1] if "/" in rid else rid

    def _to_frame_box(logical_bounds) -> tuple[int, int, int, int] | None:
        try:
            phys = map_bounds(logical_bounds, observation.logical_size, observation.physical_size)
        except Exception:
            return None
        x1 = max(0, max(fb[0], phys[0]) - fb[0] - 4)
        y1 = max(0, max(fb[1], phys[1]) - fb[1] - 4)
        x2 = min(fw, min(fb[2], phys[2]) - fb[0] + 4)
        y2 = min(fh, min(fb[3], phys[3]) - fb[1] + 4)
        if x2 <= x1 or y2 <= y1:
            return None
        bw, bh = x2 - x1, y2 - y1
        if bw < fw * 0.15 or bw > fw * 0.65 or bh < fh * 0.08 or bh > fh * 0.85:
            return None
        return (int(x1), int(y1), int(x2), int(y2))

    ctrl_nodes = [
        n for n in vis
        if (container_bounds is None or _inside_v(container_bounds, n["bounds"]))
        and (str(n.get("description") or "").strip() in _MEDIA_CTRL_DESCS or bool(_MEDIA_CTRL_RE.search(_short_rid(n))))
    ]
    for node in vis:
        if container_bounds is not None and not _inside_v(container_bounds, node["bounds"]):
            continue
        cls = str(node.get("class_name") or "")
        sid = _short_rid(node)
        is_surface = cls.endswith(("SurfaceView", "TextureView", "VideoView"))
        is_media_id = bool(sid and _MEDIA_ID_RE.search(sid)) and not cls.endswith(("TextView", "EditText"))
        if is_surface or is_media_id:
            box = _to_frame_box(node["bounds"])
            if box is not None:
                raw_boxes.append(box)
            continue
        if ctrl_nodes and not cls.endswith(("TextView", "EditText", "RecyclerView")):
            box = _to_frame_box(node["bounds"])
            if box is None:
                continue
            bw, bh = box[2] - box[0], box[3] - box[1]
            if bw < fw * 0.20 or bh < fh * 0.12:
                continue
            if not any(_box_contains(node["bounds"], c["bounds"]) for c in ctrl_nodes):
                continue
            has_long_text = any(
                n.get("class_name", "").endswith("TextView")
                and _box_contains(node["bounds"], n["bounds"])
                and len(str(n.get("text") or "").strip()) > 40
                for n in vis
            )
            if not has_long_text:
                raw_boxes.append(box)

    if not raw_boxes:
        return []
    selected: list[list[int]] = []
    total_area = 0.0
    frame_area = float(fw * fh)
    for box in sorted(set(raw_boxes), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        if any(s[0] <= box[0] and s[1] <= box[1] and box[2] <= s[2] and box[3] <= s[3] for s in selected):
            continue
        area = float((box[2] - box[0]) * (box[3] - box[1]))
        if total_area + area > frame_area * 0.48:
            continue
        selected.append([box[0], box[1], box[2], box[3]])
        total_area += area
        if len(selected) >= 2:
            break
    return selected


def edits(observation, entry):
    learned = role_nodes(observation, "input")
    if learned:
        fields = [node for node in learned if node.get("class_name", "").endswith("EditText")]
        if entry in {"douyin", "toutiao"}:
            width, height = observation.logical_size
            fields = [node for node in fields if 0 <= node["bounds"][1] < node["bounds"][3] <= height * .16
                      and node["bounds"][2] - node["bounds"][0] >= width * .35]
        return fields
    if entry == "toutiao":
        width, height = observation.logical_size
        fields = [node for node in nodes(observation)
                  if 0 <= node["bounds"][1] < node["bounds"][3] <= height * .16
                  and node["bounds"][2] - node["bounds"][0] >= width * .35
                  and (node.get("resource_id", "").endswith((":id/cx", ":id/d0"))
                       or node.get("class_name", "").endswith("EditText")
                       or (node.get("clickable") and re.match(r"^搜索框[，,]", node.get("text", ""))))]
        return [{**node, "_raw_text": node.get("text", ""), "text": re.sub(r"^搜索框[，,]\s*", "", node.get("text", ""))}
                if not node.get("class_name", "").endswith("EditText") else node for node in fields]
    if entry == "douyin":
        exact_id = [node for node in nodes(observation) if node.get("resource_id", "").endswith(":id/et_search_kw")]
        if exact_id:
            return exact_id
        width, height = observation.logical_size
        return [node for node in nodes(observation)
                if node.get("class_name", "").endswith("EditText")
                and 0 <= node["bounds"][1] < node["bounds"][3] <= height * .16
                and node["bounds"][2] - node["bounds"][0] >= width * .35]
    if entry == "doubao":
        exact_id = [node for node in nodes(observation) if node.get("resource_id") == "com.larus.nova:id/input_text"]
        if exact_id:
            return exact_id
    if entry in {"baidu-wenxin", "baidu-health"}:
        return [
            node for node in nodes(observation)
            if node.get("package") == "com.baidu.searchbox" and node.get("class_name", "").endswith("EditText")
        ]
    if entry == "kimi":
        return [
            node for node in nodes(observation)
            if node.get("package") in ("", "com.moonshot.kimichat")
            and node.get("class_name", "").endswith("EditText")
        ]
    if entry == "yuanbao":
        return [
            node for node in nodes(observation)
            if node.get("package") in ("", "com.tencent.hunyuan.app.chat")
            and node.get("class_name", "").endswith("EditText")
        ]
    if entry == "wenxin":
        return [
            node for node in nodes(observation)
            if node.get("package") in ("", "com.baidu.newapp")
            and node.get("class_name", "").endswith("EditText")
        ]
    return [node for node in nodes(observation) if node.get("class_name", "").endswith("EditText")]


def _toutiao_semantic_input(node):
    if not node.get("clickable") or node.get("class_name"):
        return False
    raw = node.get("_raw_text", node.get("text", ""))
    return bool(node.get("resource_id", "").endswith((":id/cx", ":id/d0")) or re.match(r"^搜索框[，,]", raw))


def edit(observation, entry, *, focused=False):
    fields = edits(observation, entry)
    if focused:
        def _editable(node):
            return bool(node.get("class_name", "").endswith("EditText")
                        or (entry == "toutiao" and _toutiao_semantic_input(node)))
        fields = [node for node in fields if node.get("focused") and _editable(node)]
        all_focused = [node for node in nodes(observation) if node.get("focused") and _editable(node)]
        if len(all_focused) != 1:
            return None
    if len(fields) != 1:
        return None
    if entry == "toutiao" and "_raw_text" in fields[0]:
        result = dict(fields[0])
        result.pop("_raw_text", None)
        return result
    return fields[0]


def tap(attr, value, region=None):
    target = {"kind": "node", "attr": attr, "value": value}
    if region:
        target["region"] = region
    return {"actions": [{"type": "tap", "target": target}]}


def label_taps(values, region=None):
    return [tap(attr, label, region) for label in values for attr in ("description", "text")]


def exact_question_visible(observation, question):
    """A matching editor is never proof that a question was submitted."""
    from ..capture import answer_viewport, question_bubble
    from ..images import CaptureError
    try:
        return question_bubble(observation, question, answer_viewport(observation)) is not None
    except CaptureError:
        return False


def confirm_chat_submission(engine, task, observation, entry, *, x=.78, top=.25, duration=.35,
                            scroll_points=None, max_scrolls=4):
    """Bounded, read-only search for a question displaced by a long answer."""
    from . import PLATFORMS
    from ..device import validate_geometry
    from ..evidence import Missing, Proven, submission_bubble
    from ..tasks import require_confirmation
    from ..triage import personal_screen

    require_confirmation(engine.state, task)
    platform = PLATFORMS[entry]
    current = observation
    for scrolls in range(max_scrolls + 1):
        if (task["entry"] != entry or current.package != platform.PACKAGE or personal_screen(current)
                or current.version != observation.version or current.activity != observation.activity
                or current.logical_size != observation.logical_size or current.physical_size != observation.physical_size):
            break
        validate_geometry(current.logical_size, current.physical_size)
        if not platform.answer_ready(current):
            break
        verdict = submission_bubble(current, task)
        if isinstance(verdict, Proven) and scrolls:
            engine.log(entry.replace("-", "_") + "_submission_confirmed_by_scroll", scrolls=scrolls, replayed=False)
        if (not isinstance(verdict, Missing) or scrolls == max_scrolls
                or not platform.auto_scrolled_after_send(current, task)):
            break
        width, height = current.logical_size
        points = (scroll_points(current, scrolls) if scroll_points else
                  ((width * x, height * top), (width * x, height * .72)))
        engine.device.swipe(*points, duration=duration, expected_package=platform.PACKAGE)
        previous, current = current, engine.observe()
        if previous.png == current.png:
            break
    return current


def _open_search_entry(engine, task, observation, platform):
    def before_entry():
        current = engine.observe()
        if (not platform.search_results_ready(current, task["text"])
                or not (platform.brand_entry_defaults(current) or platform.platform_entry_visible(current))):
            raise DeviceError("入口点击前无法确认当前原题及小荷品牌卡片，未点击。")
        save_observation(engine.run_dir / "调试产物" / task["entry"] / f"{task['index']:03d}" / "entry-source", current)

    return engine.perform(platform.ENTRY_STEP, "打开当前搜索结果中属于小荷AI医生的回答或咨询入口",
                          platform.PACKAGE, platform.answer_ready, defaults=platform.brand_entry_defaults,
                          hints=platform.ENTRY_HINTS, before_action=before_entry)


def enter_search_answer(engine, task, evidence_dir=None):
    """Shared first-screen evidence loop; each platform owns its page checks."""
    from . import PLATFORMS
    platform = PLATFORMS[task["entry"]]
    entry, package = platform.ID, platform.PACKAGE
    ready_step = entry + ".results_ready"
    evidence_dir = Path(evidence_dir or engine.run_dir / "调试产物" / entry / f"{task['index']:03d}") / "entry-scan"
    identity = {"question": task["text"], "package": package, "entry": entry, "index": task["index"]}
    checkpoint = engine.state.get("entry_scan_resume")
    if checkpoint:
        if (any(checkpoint.get(key) != value for key, value in identity.items())
                or checkpoint.get("max_viewports") not in ({1, 5} if entry == "douyin" else {1})):
            raise DeviceError("入口扫描断点不属于当前题目、平台或扫描范围，已停止。")
    else:
        checkpoint = {**identity, "max_viewports": 1, "observation_paths": []}
        engine.state["entry_scan_resume"] = checkpoint
        engine.save()
    observations = checkpoint["observation_paths"]
    if not isinstance(observations, list) or any(not isinstance(path, str) for path in observations):
        raise DeviceError("入口扫描断点中的观察路径无效。")
    if len(observations) > checkpoint["max_viewports"] * 2 - 1:
        raise DeviceError("入口扫描断点超过规定范围。")
    if observations:
        # Historical Douyin checkpoints reuse only their original first screen.
        directory = Path(observations[0]).resolve()
        try:
            if directory != (evidence_dir / "001").resolve() or not (directory / "screen.xml").is_file():
                raise ValueError("首屏观察路径或层级文件无效")
            observation = load_observation(directory)
            if (not platform.results_loaded(observation, task["text"])
                    or platform.brand_entry_defaults(observation) or platform.platform_entry_visible(observation)):
                raise ValueError("保存的首屏不能证明结果已加载且无小荷入口")
        except (OSError, ValueError) as error:
            raise DeviceError(f"首屏断点无效：{error}") from error
        observations[:] = observations[:1]
    else:
        observation = engine.observe()
        if platform.answer_ready(observation):
            engine.resolve_capture_request(platform.ENTRY_STEP)
            engine.state.pop("entry_scan_resume", None)
            engine.save()
            return None
        if engine.state.get("exploration", {}).get("step") == platform.ENTRY_STEP:
            engine.state.pop("entry_scan_resume", None)
            engine.save()
            _open_search_entry(engine, task, observation, platform)
            return None
        deadline = time.monotonic() + platform.RESULT_READY_TIMEOUT
        while True:
            if not platform.search_results_ready(observation, task["text"]):
                raise DeviceError("当前搜索结果不属于完整原题，未打开小程序。")
            if platform.results_loaded(observation, task["text"]):
                break
            if time.monotonic() >= deadline:
                try:
                    engine._request(ready_step, "等待当前原题首屏搜索结果加载完成；不滚动、不重新搜索，不把加载或网络异常当作无入口", observation, (),
                                    "首屏结果仍为空、加载中或网络异常", postcondition=lambda item: platform.results_loaded(item, task["text"]))
                except StepSatisfied as done:
                    observation = done.observation
                    continue
            time.sleep(.5)
            observation = engine.observe()
        engine.resolve_capture_request(ready_step)
        if platform.platform_entry_visible(observation) and not platform.brand_entry_defaults(observation):
            # Branded AI summary header may appear 1-3s before its "查看全文" button finishes rendering.
            entry_deadline = time.monotonic() + 8.0
            while not platform.brand_entry_defaults(observation) and time.monotonic() < entry_deadline:
                time.sleep(.4)
                observation = engine.observe()
                if not platform.search_results_ready(observation, task["text"]):
                    break
        if platform.brand_entry_defaults(observation) or platform.platform_entry_visible(observation):
            engine.state.pop("entry_scan_resume", None)
            engine.save()
            engine.log(entry + "_entry_found", viewport=1)
            _open_search_entry(engine, task, observation, platform)
            return None
        directory = evidence_dir / "001"
        save_observation(directory, observation)
        observations.append(str(directory.resolve()))

    checkpoint.update(max_viewports=1, scan_complete=True)
    checkpoint.pop("swipe_inflight", None)
    engine.save()
    result = {"outcome": "entry_not_found", "search_query_confirmed": True, "search_results_confirmed": True,
              "platform_entry_found": False, "scan_complete": True,
              "scan_scope": {"type": "first_screen", "max_viewports": 1, **platform.scan_progress([observation])},
              "observation_paths": list(observations)}
    pending = engine.state.get("pending_request")
    if pending:
        file = Path(pending)
        request = read_json(file)
        if (request.get("step"), request.get("entry"), request.get("question_index")) != (platform.ENTRY_STEP, entry, task["index"]):
            raise DeviceError("无入口结果与当前修复断点不属于同一步骤，已停止。")
        request.update(status="resolved_by_entry_not_found", finished_at=time.time())
        write_json(file, request)
        engine.state.pop("pending_request", None)
    engine.save()
    return result


def reenter_search_answer(engine, task, observation):
    from . import PLATFORMS
    platform = PLATFORMS[task["entry"]]
    if platform.answer_ready(observation):
        engine.perform(platform.ID + ".close_miniapp", "关闭当前加载失败的小荷页面，回到原题搜索结果", platform.PACKAGE,
                       lambda current: platform.search_results_ready(current, task["text"]),
                       defaults=[{"actions": [{"type": "back"}]}])
    if not platform.search_results_ready(engine.observe(), task["text"]):
        raise DeviceError("原题搜索结果未保留；停止恢复，没有重新搜索或发送")
