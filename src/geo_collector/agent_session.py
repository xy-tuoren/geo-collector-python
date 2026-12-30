"""Minimalist 7-tool Agent Takeover Session (Two-Wall Architecture).

Exposes 7 intuitive, hardware-safe actions for host Agents and MCP clients:

  1. observe()         - Fresh guarded screenshot + compact controls/OCR + seam/lock state
  2. tap(...)          - Tap by physical point, node selector, or OCR (auto-compiles semantic/template target)
  3. type_text(...)    - Input the exact task question with live readback verification (locked to unattempted sends)
  4. swipe(...)        - Semantic or point-to-point guarded swipe
  5. press(...)        - System `back` or `launch` (brings target app back to foreground)
  6. dispatch_send(...) - THE ONLY irreversible send tool; hardware-locked (`unattempted -> uncertain -> confirmed`)
  7. capture_scroll(...) - Delegate scrolling/stitching/dynamic-media mask verification to the deterministic kernel

All navigation actions record into the durable `exploration` trace with before/after page guards
and compile into a Fast-Path Playbook (`playbooks.json`) upon full task acceptance.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from .actions import controlled
from .device import map_bounds, physical_to_logical
from .goals import RESTORE_ANSWER
from .handoff import _target as handoff_target
from .images import CaptureError, SeamError, _validate_media_regions, image_size, match_overlap
from .platforms import PACKAGES, PLATFORMS
from .platforms.common import edit as find_edit
from .playbook import compile_playbook
from .recovery import StepEngine, save_observation
from .recovery_policy import pending_view, readonly_step
from .restore import require_restore_record
from .rules import LocateError, infer_target, locate, validate_recipe
from .seams import review_pair
from .som import resolve_ref, save_som_artifacts
from .storage import read_json, write_json
from .tasks import active_task, intervention, require_unclaimed
from .teach import goal_check, parse_target, summarize
from .triage import classify_failure, personal_screen


def _normalize_media_boxes(raw_boxes, width: int, height: int, viewport=None) -> list[list[int]]:
    """Normalize frame-relative or full-screen physical boxes into validated frame-relative boxes."""
    if not isinstance(raw_boxes, (list, tuple)) or not raw_boxes:
        raise ValueError("media_boxes 必须是非空矩形列表，格式 [[x1, y1, x2, y2], ...]")
    vl, vt = (int(viewport[0]), int(viewport[1])) if viewport and len(viewport) == 4 else (0, 0)
    normalized: list[list[int]] = []
    for raw in raw_boxes:
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            raise ValueError(f"media_box 格式无效：{raw}")
        l, t, r, b = (int(round(float(v))) for v in raw)
        if 0 <= l < r <= width and 0 <= t < b <= height:
            box = [l, t, r, b]
        elif viewport and len(viewport) == 4:
            cl, ct, cr, cb = max(0, l - vl), max(0, t - vt), min(width, r - vl), min(height, b - vt)
            if cl >= cr or ct >= cb:
                raise ValueError(f"media_box {raw} 与当前视口 {list(viewport)} 无交集")
            box = [cl, ct, cr, cb]
        else:
            raise ValueError(f"media_box {raw} 超出有效帧范围 {width}x{height}")
        normalized.append(box)
    validated = _validate_media_regions(normalized, width, height)
    return [list(box) for box in validated]


def _resolve_tap_target(
    observation,
    assets: Path,
    *,
    run_dir: Path | None = None,
    ref: str | None = None,
    point=None,
    node=None,
    ocr=None,
    region=None,
    offset=None,
    hints=(),
):
    """Resolve a tap into a validated semantic selector or bounded SHA256 template — NEVER raw coords."""
    if ref is not None:
        if any(v is not None for v in (point, node, ocr, region, offset)):
            raise ValueError("ref 不能与 point/node/ocr/region/offset 同时指定")
        if run_dir is None:
            raise ValueError("解析 ref 需要有效的批次目录")
        item = resolve_ref(run_dir, ref, expected_package=observation.package)
        saved_target = item.get("target")
        if isinstance(saved_target, dict) and saved_target.get("kind") in {"node", "ocr"}:
            try:
                validate_recipe({"actions": [{"type": "tap", "target": saved_target}]})
                locate(saved_target, observation, assets)
                return saved_target
            except (ValueError, LocateError):
                pass
        if item.get("point") is not None:
            return _resolve_tap_target(observation, assets, point=item["point"], hints=hints)
        raise ValueError(f"句柄 {ref!r} 无法在当前页面重新定位，请先重新 observe")
    if point is not None:
        if node or ocr or region or offset:
            raise ValueError("point 不能与 node/ocr/region/offset 同时指定")
        px, py = float(point[0]), float(point[1])
        pw, ph = observation.physical_size
        lw, lh = observation.logical_size
        if not (0 <= px < pw and 0 <= py < ph):
            raise ValueError(f"点击坐标 ({px}, {py}) 超出当前截图尺寸 {pw}x{ph}")
        # 1) Try standard infer_target first (prefers unique resource_id, UI_LABELS, OCR hints, or SHA256 template).
        try:
            target = infer_target(observation, (px, py), assets, hints, save_assets=True)
            locate(target, observation, assets)
            return target
        except (ValueError, LocateError):
            pass
        # 2) Fallback: find the smallest enabled node covering the point and synthesize a generalized selector.
        lx, ly = px * lw / pw, py * lh / ph
        covering = sorted(
            (
                n for n in observation.nodes
                if n.get("package", "") in ("", observation.package)
                and n.get("enabled", True)
                and n["bounds"][0] <= lx <= n["bounds"][2]
                and n["bounds"][1] <= ly <= n["bounds"][3]
                and (n["bounds"][2] - n["bounds"][0]) * (n["bounds"][3] - n["bounds"][1]) < lw * lh * 0.30
            ),
            key=lambda n: (
                0 if n.get("clickable") else 1,
                (n["bounds"][2] - n["bounds"][0]) * (n["bounds"][3] - n["bounds"][1]),
            ),
        )
        for cand in covering:
            target = handoff_target(cand, (lw, lh), observation)
            if not target:
                continue
            b = cand["bounds"]
            ox = max(0.05, min(0.95, (lx - b[0]) / max(1.0, b[2] - b[0])))
            oy = max(0.05, min(0.95, (ly - b[1]) / max(1.0, b[3] - b[1])))
            target = {**target, "offset": [round(ox, 4), round(oy, 4)]}
            try:
                validate_recipe({"actions": [{"type": "tap", "target": target}]})
                locate(target, observation, assets)
                return target
            except (ValueError, LocateError):
                continue
        # 3) Last resort: raise clear error (refuse unguarded raw coordinates).
        raise ValueError(f"无法为位置 ({px:.0f}, {py:.0f}) 提取可复用的语义选择器或视觉模板，请改用 node/ocr 或点击具体按钮中心")
    return parse_target(node=node, ocr=ocr, region=region, offset=offset)


def _compact_controls(observation, limit: int = 36) -> list[dict]:
    """Summarize visible interactive controls with physical center points for fast VLM/Agent targeting."""
    summary = summarize(observation, limit=limit)
    lw, lh = observation.logical_size
    pw, ph = observation.physical_size
    sx = (pw / lw) if lw else 1.0
    sy = (ph / lh) if lh else 1.0
    controls = []
    for row in summary["controls"]:
        b = row["bounds"]
        cx = round(((b[0] + b[2]) / 2.0) * sx, 1)
        cy = round(((b[1] + b[3]) / 2.0) * sy, 1)
        controls.append({
            **{k: row[k] for k in ("text", "description", "resource_id", "class", "clickable", "focused") if row.get(k)},
            "point": [cx, cy],
            "bounds_physical": [round(b[0] * sx), round(b[1] * sy), round(b[2] * sx), round(b[3] * sy)],
        })
    return controls


class AgentTakeoverSession:
    """Unified 7-tool takeover session backed by StepEngine, send_lock, and Fast-Path Playbooks."""

    def __init__(self, device, store, run_dir: Path, state: dict, *, source: str = "agent_session"):
        self.device = device
        self.store = store
        self.run_dir = Path(run_dir).resolve()
        self.state = state
        self.source = source
        self.engine = StepEngine(device, store, self.run_dir, state, teach=state.get("teach", []))
        self.task = active_task(state) if state.get("tasks") else None
        if self.task is not None:
            state.setdefault("entry", self.task["entry"])
            state.setdefault("index", self.task["index"])
        self.package = PACKAGES.get(self.task["entry"]) if self.task else None

    # -- internal helpers -------------------------------------------------------------
    def _request(self):
        pending = self.state.get("pending_request")
        if not pending or not Path(pending).exists():
            return None, None
        return Path(pending), pending_view(read_json(Path(pending)), pending, self.state)

    def _step(self) -> str | None:
        _, req = self._request()
        if req:
            return req.get("step")
        trace = self.state.get("exploration")
        if trace:
            return trace.get("step")
        if self.task and self.task.get("phase") == "input":
            return f"{self.task['entry']}.send" if self.task.get("draft_ready") else f"{self.task['entry']}.focus_input"
        return None

    def _send_lock_info(self) -> dict:
        submission = (self.task or {}).get("submission") or {"status": "unattempted"}
        status = str(submission.get("status") or "unattempted")
        phase = (self.task or {}).get("phase") or "start"
        uncertain = bool(
            status == "uncertain"
            or phase == "submitting"
            or self.state.get("inflight")
            or self.state.get("exploration", {}).get("dispatched")
        )
        can_mutate = (
            self.state.get("mode") != "current"
            and status == "unattempted"
            and phase in {"open", "input"}
            and not uncertain
        )
        return {
            "status": "uncertain" if uncertain and status != "confirmed" else status,
            "phase": phase,
            "can_type": can_mutate,
            "can_send": can_mutate,
        }

    def _save_scene(self, label: str, observation) -> tuple[str, str]:
        directory = self.run_dir / "调试产物" / "agent"
        directory.mkdir(parents=True, exist_ok=True)
        ordinal = len([p for p in directory.iterdir() if p.is_dir()]) + 1
        target = directory / f"{ordinal:03d}-{label}"
        save_observation(target, observation)
        return str(target), str(target / "screen.png")

    def _observe_in_package(self):
        obs = self.engine.observe()
        if self.package and obs.package != self.package:
            raise RuntimeError(f"前台应用是 {obs.package}，当前任务需要 {self.package}；先调用 press(key='launch') 拉回目标应用")
        return obs

    def _guard_navigation_allowed(self, request, *, allow_controlled: bool = False):
        require_unclaimed(self.state)
        if (self.state.get("inflight") or self.state.get("exploration", {}).get("dispatched")
                or (request and (request.get("uncertain_send") or request.get("uncertain_action")))):
            raise ValueError("上一个动作结果不确定：禁止继续操作或重放，请先只读 observe/resume 核实")
        if request is None:
            if not self.state.get("exploration") and not allow_controlled:
                raise ValueError("当前没有待接管断点或进行中的探索")
            return
        step = str(request.get("step") or "")
        if request.get("readonly") or readonly_step(step):
            raise ValueError(
                "当前断点是只读完整性复查（如 capture.review）：禁止直接点击/滑动页面；"
                "若是视频卡导致接缝失败请调用 capture_scroll(media_boxes=...)，否则请 resume/recover"
            )
        if not allow_controlled and (controlled(step) or step == "page.perception"):
            if step.endswith(".send"):
                raise ValueError("发送步骤请使用专用的 dispatch_send 工具（受发送锁保护），普通 tap 禁止触发发送")
            raise ValueError(f"步骤 {step} 不允许自由探索点击")
        if request.get("progress", {}).get("blocked"):
            raise ValueError("当前探索已停滞或触发步数上限，请先只读 observe/resume 复核")

    def _evaluate_goal(self, step: str | None, observation):
        if not step:
            return None
        check = goal_check(step, self.task, self.run_dir)
        if check is None:
            return "unavailable"
        try:
            return bool(check(observation))
        except Exception as exc:  # noqa: BLE001
            return f"error: {exc}"

    def _mark_trace_source(self, intent: str = ""):
        trace = self.state.get("exploration")
        if isinstance(trace, dict):
            trace["playbook_source"] = self.source
            if intent and trace.get("route"):
                trace["route"][-1]["intent"] = str(intent)[:120]
            self.engine.save()

    # -- Tool 1: observe --------------------------------------------------------------
    def observe(self, *, ocr: bool = True) -> dict:
        """Observe live phone screen and return compact state, controls, send_lock, and seam info."""
        file, request = self._request()
        trace = self.state.get("exploration") or {}
        obs = self.engine.observe()
        if ocr and not obs.texts and callable(getattr(self.device, "recognize", None)):
            try:
                self.device.recognize(obs)
            except Exception:
                pass
        expected = self.package or trace.get("context", {}).get("package") or (request or {}).get("package")
        foreign = bool(expected and obs.package != expected)
        personal = personal_screen(obs)
        if request:
            request = pending_view(
                {**request, "personal_screen": personal or request.get("personal_screen")},
                file,
                self.state,
                package=obs.package,
            )
        step = self._step()
        result: dict = {
            "run_directory": str(self.run_dir),
            "status": self.state.get("status"),
            "revision": self.state.get("revision", 0),
            "step": step,
            "task": {k: self.task.get(k) for k in ("entry", "index", "text", "phase", "status")} if self.task else None,
            "send_lock": self._send_lock_info(),
            "recorded_steps": len(trace.get("route", [])),
            "goal": (request or {}).get("goal"),
            "missing_evidence": (request or {}).get("missing_evidence", []),
            "allowed_resolutions": (request or {}).get("allowed_resolutions", []),
        }
        if request and request.get("step") == "capture.review" and request.get("seam"):
            result["seam"] = review_pair(request)
        if foreign or personal:
            result["goal_reached"] = False
            if foreign:
                result["foreground_mismatch"] = f"前台应用是 {obs.package}，需要 {expected}"
                result["next"] = "调用 press(key='launch') 拉回目标应用，或请求用户协助"
            else:
                result["personal_screen"] = True
                result["next"] = "检测到登录/验证/隐私页面，禁止自动化操作，请通知用户处理后 resume"
            return result
        scene_dir, screenshot = self._save_scene("observe", obs)
        som_path, som_controls = save_som_artifacts(Path(scene_dir), obs, request=request, limit=36)
        goal_ok = self._evaluate_goal(step, obs)
        triage_info = None
        if request:
            obs_dict = {
                "package": obs.package,
                "activity": obs.activity,
                "logical_size": list(obs.logical_size),
                "physical_size": list(obs.physical_size),
                "nodes": obs.nodes,
                "texts": obs.texts,
            }
            uncertain = bool(
                self.state.get("inflight")
                or self.state.get("exploration", {}).get("dispatched")
                or request.get("uncertain_send")
                or request.get("uncertain_action")
            )
            triage_info = classify_failure({**request, "package": expected}, obs_dict, uncertain=uncertain)
        prior_lessons = []
        if self.store.root.is_dir():
            from .lessons import LessonStore
            scene_texts = [str(c.get("label") or "") for c in som_controls if c.get("label")] + [
                str(l.get("text") or "") for l in obs.texts if l.get("confidence", 0) >= 0.78
            ]
            reason_text = " ".join(str(x) for x in (request or {}).get("missing_evidence", [(request or {}).get("reason")]) if x)
            prior_lessons = LessonStore(self.store.root).recall(
                entry=str((self.task or {}).get("entry") or ""),
                package=str(obs.package or ""),
                step=str(step or ""),
                activity=str(obs.activity or ""),
                texts=scene_texts,
                reason=reason_text,
                limit=3,
            )
        result.update(
            scene=scene_dir,
            screenshot=screenshot,
            **({"annotated_screenshot": som_path} if som_path else {}),
            sha256=hashlib.sha256(obs.png).hexdigest(),
            goal_reached=goal_ok,
            **({"triage": triage_info} if triage_info else {}),
            **({"prior_lessons": prior_lessons} if prior_lessons else {}),
            page={
                "package": obs.package,
                "activity": obs.activity,
                "version": obs.version,
                "logical_size": list(obs.logical_size),
                "physical_size": list(obs.physical_size),
                "controls": som_controls or _compact_controls(obs),
                "ocr": [
                    {"text": l["text"][:80], "bounds": list(l["bounds"])}
                    for l in obs.texts
                    if l.get("confidence", 0) >= 0.78
                ][:36],
            },
        )
        if goal_ok is True:
            result["next"] = "目标已达成！请调用 finish() 或执行 geo-collect resume 验收并保存快路径 Playbook"
        elif result.get("seam", {}).get("suspected_dynamic_media"):
            result["next"] = (
                f"检测到疑似动态视频/媒体卡片 {result['seam'].get('diff_bbox')} 干扰接缝，"
                "核对原图确认为动态媒体后调用 capture_scroll(media_boxes=[...]) 通过静态列 3-band 校验"
            )
        else:
            result["next"] = "根据截图与控件执行下一步 tap/swipe/type_text/press/dispatch_send"
        return result

    # -- Tool 2: tap ------------------------------------------------------------------
    def tap(
        self,
        *,
        ref: str | None = None,
        point=None,
        node: str | None = None,
        ocr: str | None = None,
        region=None,
        offset=None,
        intent: str = "",
        transient: bool = False,
    ) -> dict:
        """Guarded tap that auto-compiles refs or raw points into semantic selectors or bounded templates."""
        file, request = self._request()
        self._guard_navigation_allowed(request)
        step = request["step"] if request else self.state["exploration"]["step"]
        if step == RESTORE_ANSWER:
            require_restore_record(self.run_dir, self.state, self.task)
            transient = True
        package = request["package"] if request else self.state["exploration"]["context"]["package"]
        obs = self._observe_in_package()
        if obs.package != package:
            raise RuntimeError(f"前台应用 {obs.package} 与目标 {package} 不一致")
        hints = (request or {}).get("hints", ())
        target = _resolve_tap_target(
            obs,
            self.store.assets,
            run_dir=self.run_dir,
            ref=ref,
            point=point,
            node=node,
            ocr=ocr,
            region=region,
            offset=offset,
            hints=hints,
        )
        action = {"type": "tap", "target": target}
        validate_recipe({"actions": [action], **({"transient": True} if transient else {"explore": True})})
        after, count = self.engine.navigate_hop(step, package, action, obs, file, transient=transient)
        goal_ok = self._evaluate_goal(step, after)
        if not transient:
            self._mark_trace_source(intent)
        elif goal_ok is not True and not self.state.get("exploration") and not self.state.get("pending_request"):
            # Keep the active exploration target open after a transient popup dismissal so the Agent can continue immediately.
            self.state["exploration"] = {
                "step": step,
                "context": self.engine._context(after),
                "route": [],
                "playbook_source": self.source,
            }
            self.engine.save()
        scene_dir, screenshot = self._save_scene("tap-after", after)
        som_path, som_controls = save_som_artifacts(Path(scene_dir), after, request=request, limit=24)
        self.engine.log("agent_session_tap", step=step, target_kind=target.get("kind"),
                        intent=intent[:80], transient=transient, goal_reached=goal_ok, steps=count)
        return {
            "tool": "tap",
            "step": step,
            "resolved_target": target,
            "intent": intent,
            "transient": transient,
            "recorded_steps": count,
            "goal_reached": goal_ok,
            "personal_screen": personal_screen(after),
            "scene": scene_dir,
            "screenshot": screenshot,
            **({"annotated_screenshot": som_path} if som_path else {}),
            "revision": self.state.get("revision", 0),
            "page": {
                "package": after.package,
                "activity": after.activity,
                "controls": som_controls or _compact_controls(after, limit=24),
            },
            "next": (
                "目标已达成！运行 finish() 或 geo-collect resume 验收并晋升 Playbook"
                if goal_ok is True
                else "继续观察新页面并执行下一步"
            ),
        }

    # -- Tool 3: type_text ------------------------------------------------------------
    def type_text(
        self,
        text: str | None = None,
        *,
        clear: bool = True,
        ref: str | None = None,
        point=None,
        node: str | None = None,
    ) -> dict:
        """Type the exact task question into the editor with mandatory readback verification."""
        lock = self._send_lock_info()
        if not lock["can_type"]:
            raise ValueError(f"当前发送锁状态不允许输入（status={lock['status']}, phase={lock['phase']}）")
        expected = str((self.task or {}).get("text") or "")
        if not expected:
            raise ValueError("当前任务没有待输入问题文本")
        actual_text = expected if text is None else str(text)
        if actual_text != expected:
            raise ValueError("禁止篡改原题：type_text 必须输入与任务完全一致的原题文本")
        require_unclaimed(self.state)
        obs = self._observe_in_package()
        if ref is not None or point is not None or node is not None:
            target = _resolve_tap_target(obs, self.store.assets, run_dir=self.run_dir, ref=ref, point=point, node=node)
            logical_pt = locate(target, obs, self.store.assets)
            self.device.tap(logical_pt, expected_package=self.package)
            time.sleep(0.35)
            obs = self._observe_in_package()
        entry = self.task["entry"]
        platform = PLATFORMS[entry]
        prefer_a11y = bool(getattr(platform, "PREFER_ACCESSIBILITY_INPUT", False))
        self.device.input_text(actual_text, expected_package=self.package, clear=bool(clear), prefer_accessibility=prefer_a11y)
        intervention(self.state)
        time.sleep(0.3)
        after = self._observe_in_package()
        editor = find_edit(after, entry, focused=True) or find_edit(after, entry, focused=False)
        readback = str(editor.get("text") or "") if editor is not None else ""
        matched = readback == expected
        goal_ok = self._evaluate_goal(self._step(), after)
        scene_dir, screenshot = self._save_scene("type-after", after)
        som_path, som_controls = save_som_artifacts(Path(scene_dir), after, limit=24)
        self.engine.log("agent_session_type", characters=len(expected), readback_matched=matched, goal_reached=goal_ok)
        self.engine.save()
        return {
            "tool": "type_text",
            "typed": True,
            "expected": expected,
            "actual": readback,
            "readback_matches_question": matched,
            "goal_reached": goal_ok,
            "send_lock": self._send_lock_info(),
            "scene": scene_dir,
            "screenshot": screenshot,
            **({"annotated_screenshot": som_path} if som_path else {}),
            "page": {"package": after.package, "activity": after.activity, "controls": som_controls},
            "revision": self.state.get("revision", 0),
        }

    # -- Tool 4: swipe ----------------------------------------------------------------
    def swipe(
        self,
        *,
        direction: str | None = None,
        distance: float | None = None,
        start_point=None,
        end_point=None,
        ref: str | None = None,
        node: str | None = None,
        ocr: str | None = None,
        region=None,
        offset=None,
        intent: str = "",
        transient: bool = False,
    ) -> dict:
        """Guarded swipe (semantic direction/distance or physical start->end auto-normalized)."""
        file, request = self._request()
        self._guard_navigation_allowed(request)
        step = request["step"] if request else self.state["exploration"]["step"]
        if step == RESTORE_ANSWER:
            require_restore_record(self.run_dir, self.state, self.task)
            transient = True
        package = request["package"] if request else self.state["exploration"]["context"]["package"]
        obs = self._observe_in_package()
        if obs.package != package:
            raise RuntimeError(f"前台应用 {obs.package} 与目标 {package} 不一致")
        if start_point is not None and end_point is not None:
            pw, ph = obs.physical_size
            dy = float(end_point[1]) - float(start_point[1])
            if abs(dy) < ph * 0.05:
                raise ValueError("滑动纵向位移过小（需 >= 屏幕高度 5%）")
            resolved_dir = "up" if dy > 0 else "down"
            resolved_dist = round(max(0.05, min(0.80, abs(dy) / ph)), 3)
        else:
            if direction not in {"up", "down"}:
                raise ValueError("swipe 需要 direction='up'|'down' 或 start_point + end_point")
            resolved_dir = direction
            resolved_dist = float(distance) if distance is not None else 0.37
        action: dict = {"type": "swipe", "direction": resolved_dir, "distance_fraction": resolved_dist}
        if ref is not None:
            action["target"] = _resolve_tap_target(obs, self.store.assets, run_dir=self.run_dir, ref=ref)
        elif node or ocr:
            action["target"] = parse_target(node=node, ocr=ocr, region=region, offset=offset)
        validate_recipe({"actions": [action], **({"transient": True} if transient else {"explore": True})})
        after, count = self.engine.navigate_hop(step, package, action, obs, file, transient=transient)
        goal_ok = self._evaluate_goal(step, after)
        if not transient:
            self._mark_trace_source(intent)
        elif goal_ok is not True and not self.state.get("exploration") and not self.state.get("pending_request"):
            self.state["exploration"] = {
                "step": step,
                "context": self.engine._context(after),
                "route": [],
                "playbook_source": self.source,
            }
            self.engine.save()
        scene_dir, screenshot = self._save_scene("swipe-after", after)
        som_path, som_controls = save_som_artifacts(Path(scene_dir), after, request=request, limit=24)
        self.engine.log("agent_session_swipe", step=step, direction=resolved_dir,
                        distance=resolved_dist, transient=transient, goal_reached=goal_ok, steps=count)
        return {
            "tool": "swipe",
            "step": step,
            "action": action,
            "transient": transient,
            "recorded_steps": count,
            "goal_reached": goal_ok,
            "scene": scene_dir,
            "screenshot": screenshot,
            **({"annotated_screenshot": som_path} if som_path else {}),
            "page": {"package": after.package, "activity": after.activity, "controls": som_controls},
            "revision": self.state.get("revision", 0),
        }

    # -- Tool 5: press ----------------------------------------------------------------
    def press(self, key: str = "back", *, intent: str = "", transient: bool = False) -> dict:
        """Press system `back` (guarded & recorded) or `launch` (bring target app back to foreground)."""
        if key == "launch":
            if self.package is None:
                raise ValueError("没有当前任务，无法确定目标应用")
            if self.state.get("mode") == "current" or self.state.get("products_resume"):
                raise ValueError("当前回答模式和药品终止阶段不允许切换应用")
            require_unclaimed(self.state)
            self.device.launch(self.package, restart=False)
            intervention(self.state)
            self.engine.save()
            obs = self.engine.observe()
            scene_dir, screenshot = self._save_scene("launch", obs)
            self.engine.log("agent_session_launch", package=self.package)
            return {
                "tool": "press",
                "key": "launch",
                "package": obs.package,
                "scene": scene_dir,
                "screenshot": screenshot,
                "revision": self.state.get("revision", 0),
            }
        if key != "back":
            raise ValueError("press 仅支持 'back' 或 'launch'")
        file, request = self._request()
        self._guard_navigation_allowed(request)
        step = request["step"] if request else self.state["exploration"]["step"]
        if step == RESTORE_ANSWER:
            require_restore_record(self.run_dir, self.state, self.task)
            transient = True
        package = request["package"] if request else self.state["exploration"]["context"]["package"]
        obs = self._observe_in_package()
        action = {"type": "back"}
        validate_recipe({"actions": [action], **({"transient": True} if transient else {"explore": True})})
        after, count = self.engine.navigate_hop(step, package, action, obs, file, transient=transient)
        goal_ok = self._evaluate_goal(step, after)
        if not transient:
            self._mark_trace_source(intent)
        elif goal_ok is not True and not self.state.get("exploration") and not self.state.get("pending_request"):
            self.state["exploration"] = {
                "step": step,
                "context": self.engine._context(after),
                "route": [],
                "playbook_source": self.source,
            }
            self.engine.save()
        scene_dir, screenshot = self._save_scene("back-after", after)
        som_path, som_controls = save_som_artifacts(Path(scene_dir), after, request=request, limit=24)
        self.engine.log("agent_session_press", step=step, key="back", transient=transient, goal_reached=goal_ok, steps=count)
        return {
            "tool": "press",
            "key": "back",
            "step": step,
            "transient": transient,
            "recorded_steps": count,
            "goal_reached": goal_ok,
            "scene": scene_dir,
            "screenshot": screenshot,
            **({"annotated_screenshot": som_path} if som_path else {}),
            "page": {"package": after.package, "activity": after.activity, "controls": som_controls},
            "revision": self.state.get("revision", 0),
        }

    # -- Tool 6: dispatch_send (Hardware Send-Lock Protected) -------------------------
    def dispatch_send(
        self,
        *,
        ref: str | None = None,
        point=None,
        node: str | None = None,
        ocr: str | None = None,
        region=None,
        offset=None,
    ) -> dict:
        """THE ONLY irreversible send tool. Enforces send_lock + exact EditText readback before tap."""
        require_unclaimed(self.state)
        lock = self._send_lock_info()
        if not lock["can_send"]:
            raise ValueError(
                f"发送锁已拒绝：status={lock['status']} phase={lock['phase']}；"
                "绝不允许重复派发已尝试或结果不确定的发送，请先只读 resume 确认"
            )
        if self.task is None or self.package is None:
            raise ValueError("没有活跃任务，无法派发发送")
        entry = self.task["entry"]
        expected = self.task["text"]
        platform = PLATFORMS[entry]
        obs = self._observe_in_package()
        if personal_screen(obs):
            raise ValueError("当前为登录/验证页面，禁止派发发送")
        editor = find_edit(obs, entry, focused=True) or find_edit(obs, entry, focused=False)
        if editor is None or str(editor.get("text") or "") != expected:
            actual = str(editor.get("text") or "") if editor is not None else "<未检测到输入框>"
            raise ValueError(f"发送前完整回读不匹配（期望 {expected!r}，实际 {actual!r}），已拒绝发送")
        file, request = self._request()
        hints = (request or {}).get("hints", getattr(platform, "SEND_HINTS", ()))
        target = _resolve_tap_target(
            obs,
            self.store.assets,
            run_dir=self.run_dir,
            ref=ref,
            point=point,
            node=node,
            ocr=ocr,
            region=region,
            offset=offset,
            hints=hints,
        )
        logical_pt = locate(target, obs, self.store.assets)
        intervention(self.state)
        # Hardware-locked atomic transition: persists phase="submitting" + submission="uncertain" BEFORE tapping!
        self.engine.dispatch_question(self.task, obs, logical_pt)
        self.engine.log("agent_session_send_dispatched", step=f"{entry}.send", target_kind=target.get("kind"))

        # Read-only post-send confirmation polling (never re-taps!).
        confirmed_obs = None
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            time.sleep(0.35)
            after = self.engine.observe()
            if after.package != self.package:
                break
            if platform.sent(after, self.task):
                confirmed_obs = after
                break
        if confirmed_obs is None and callable(confirm_fn := getattr(platform, "confirm_submission", None)):
            after = self.engine.observe()
            if after.package == self.package:
                probed = confirm_fn(self.engine, self.task, after)
                if probed.package == self.package and platform.sent(probed, self.task):
                    confirmed_obs = probed

        if confirmed_obs is not None:
            self.engine.confirm_question(self.task, confirmed_obs)
            self.task["phase"] = "submitted"
            self.state["phase"] = "submitted"
            step = f"{entry}.send"
            self.state.setdefault("flow_candidates", {})[step] = {
                "recipe": {"actions": [{"type": "tap", "target": target}]},
                "context": self.engine._context(obs),
                "request": str(file) if file else None,
            }
            if file is not None:
                self.engine._close_request(file, "candidate")
            else:
                self.engine.save()
            scene_dir, screenshot = self._save_scene("send-confirmed", confirmed_obs)
            self.engine.log("agent_session_send_confirmed", step=step)
            return {
                "tool": "dispatch_send",
                "dispatched": True,
                "confirmed": True,
                "send_lock": self._send_lock_info(),
                "resolved_target": target,
                "scene": scene_dir,
                "screenshot": screenshot,
                "revision": self.state.get("revision", 0),
                "next": "问题已确认发送！请执行 geo-collect resume 进入回答采集与验收",
            }
        # Unconfirmed: lock stays `uncertain` — NEVER allow re-send!
        latest = self.engine.observe()
        scene_dir, screenshot = self._save_scene("send-uncertain", latest)
        return {
            "tool": "dispatch_send",
            "dispatched": True,
            "confirmed": False,
            "send_lock": self._send_lock_info(),
            "resolved_target": target,
            "scene": scene_dir,
            "screenshot": screenshot,
            "revision": self.state.get("revision", 0),
            "next": "发送已派发但尚未回读到已发气泡；发送锁已锁定，请执行只读 resume 确认，禁止重发",
        }

    # -- Tool 7: capture_scroll (Deterministic Kernel Bridge) -------------------------
    def capture_scroll(self, *, kind: str = "answer", media_boxes=None) -> dict:
        """Validate dynamic media masks against the deterministic kernel & stage for capture."""
        if kind not in {"answer", "citations", "products"}:
            raise ValueError("capture_scroll 的 kind 仅支持 answer/citations/products")
        if kind == "products" and media_boxes:
            raise ValueError("参考药品列表不允许使用动态媒体遮罩，必须保留完整原始像素")
        require_unclaimed(self.state)
        file, request = self._request()

        # Case A: Pending `capture.review` seam diagnostic -> deterministically verify media_boxes on the real saved pair!
        if request and request.get("step") == "capture.review" and request.get("seam"):
            diagnostic = request["seam"]
            if not media_boxes:
                review = review_pair(request)
                return {
                    "tool": "capture_scroll",
                    "kind": kind,
                    "status": "seam_failed",
                    "seam": review,
                    "next": (
                        "若原图确认 diff_bbox 是动态播放的视频/动画卡片（非回答文字），"
                        "请传入 media_boxes=[diff_bbox] 重新调用 capture_scroll 以执行静态列 3-band 校验"
                    ),
                }
            frames_meta = diagnostic.get("frames") or []
            if len(frames_meta) != 2:
                raise ValueError("接缝诊断缺少原始双帧证据")
            prev_bytes = Path(frames_meta[0]["path"]).read_bytes()
            curr_bytes = Path(frames_meta[1]["path"]).read_bytes()
            fw, fh = image_size(curr_bytes)
            vp = frames_meta[1].get("viewport_physical")
            normalized = _normalize_media_boxes(media_boxes, fw, fh, viewport=vp)
            try:
                seam = match_overlap(
                    prev_bytes,
                    curr_bytes,
                    expected_shift=diagnostic.get("expected_shift"),
                    dynamic_regions=diagnostic.get("dynamic_regions") or None,
                    media_regions=normalized,
                )
            except SeamError as err:
                return {
                    "tool": "capture_scroll",
                    "kind": kind,
                    "status": "seam_failed",
                    "code": err.code,
                    "error": str(err),
                    "details": err.details,
                    "attempted_media_boxes": normalized,
                    "next": "传入的 media_boxes 未通过静态列 3-band 或遮罩外逐像素核验，请检查原图是否发生正文变动或坐标偏差",
                }
            except CaptureError as err:
                return {
                    "tool": "capture_scroll",
                    "kind": kind,
                    "status": "seam_failed",
                    "error": str(err),
                    "attempted_media_boxes": normalized,
                }
            # Mathematically verified by deterministic kernel! Stage scoped media mask & close review pause.
            entry = str((self.task or {}).get("entry") or self.state.get("entry") or "")
            index = int((self.task or {}).get("index") or self.state.get("index") or 0)
            self.state["capture_media_masks"] = {
                "entry": entry,
                "index": index,
                "boxes": normalized,
                "frame_size": [fw, fh],
                "source": self.source,
                "verified_at": time.time(),
            }
            pkg = self.package or str(request.get("package") or "")
            if pkg:
                self.state.setdefault("media_mask_candidates", {})[f"{pkg}:{entry}"] = {
                    "package": pkg,
                    "entry": entry,
                    "boxes": normalized,
                    "frame_size": [fw, fh],
                    "context": {
                        "package": pkg,
                        "version": str(diagnostic.get("app_version") or ""),
                        "logical_size": list(diagnostic.get("logical_size") or []),
                    },
                    "source": self.source,
                }
            intervention(self.state)
            if file is not None:
                req_data = read_json(file)
                req_data.update(status="media_mask_verified", media_regions=normalized, finished_at=time.time())
                write_json(file, req_data)
                self.state.pop("pending_request", None)
                self.state["status"] = "running"
            self.engine.save()
            self.engine.log("agent_session_media_mask_verified", entry_id=entry, media_regions=normalized, seam=seam)
            return {
                "tool": "capture_scroll",
                "kind": kind,
                "status": "verified",
                "pair_verified": True,
                "media_boxes": normalized,
                "seam": seam,
                "revision": self.state.get("revision", 0),
                "next": "静态列 3-band + 遮罩外全宽零差异复验已通过！请执行 geo-collect resume 继续完成采集与离线验收",
            }

        # Case B: Registering media_boxes proactively before/during body capture.
        if media_boxes:
            obs = self._observe_in_package()
            pw, ph = obs.physical_size
            normalized = _normalize_media_boxes(media_boxes, pw, ph)
            entry = str((self.task or {}).get("entry") or self.state.get("entry") or "")
            index = int((self.task or {}).get("index") or self.state.get("index") or 0)
            self.state["capture_media_masks"] = {
                "entry": entry,
                "index": index,
                "boxes": normalized,
                "source": self.source,
                "verified_at": time.time(),
            }
            intervention(self.state)
            self.engine.save()
            self.engine.log("agent_session_media_mask_registered", entry_id=entry, media_regions=normalized)
            return {
                "tool": "capture_scroll",
                "kind": kind,
                "status": "registered",
                "media_boxes": normalized,
                "revision": self.state.get("revision", 0),
                "next": "动态媒体遮罩已登记，请执行 geo-collect resume 由确定性采集内核完成滚动拼接与校验",
            }
        return {
            "tool": "capture_scroll",
            "kind": kind,
            "status": "ready",
            "next": "请执行 geo-collect resume 由确定性采集内核执行滚动与像素接缝验收",
        }

    # -- Helper: finish ---------------------------------------------------------------
    def finish(self) -> dict:
        """Check whether the current paused goal is reached and preview the compiled Fast-Path Playbook."""
        step = self._step()
        obs = self.engine.observe()
        goal_ok = self._evaluate_goal(step, obs)
        trace = self.state.get("exploration") or {}
        preview_playbook = None
        if (trace.get("route") and step and not controlled(step)
                and not trace.get("dispatched") and not trace.get("incomplete_guard")):
            try:
                preview_playbook = compile_playbook(
                    trace["context"]["package"],
                    step,
                    trace["route"],
                    trace["context"],
                    entry=self.state.get("entry"),
                    source=self.source,
                )
            except ValueError:
                preview_playbook = None
        return {
            "tool": "finish",
            "step": step,
            "goal_reached": goal_ok,
            "recorded_steps": len(trace.get("route", [])),
            "playbook_ready": preview_playbook is not None,
            "playbook_id": preview_playbook["id"] if preview_playbook else None,
            "playbook_steps": len(preview_playbook["steps"]) if preview_playbook else 0,
            "revision": self.state.get("revision", 0),
            "next": (
                f"目标已满足，运行 `geo-collect resume {self.run_dir}` 完成验收并将快路径 Playbook 写入规则库"
                if goal_ok is True
                else "目标尚未满足，请继续 observe/tap/swipe/press，或运行 resume 查看缺失证据"
            ),
        }
