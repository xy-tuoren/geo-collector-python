from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from . import progress
from .actions import CONFIRM_SESSION, NAME_SEARCH, SPECIAL, controlled, guard_dispatch, guard_navigation
from .images import crop, stable
from .rules import UI_LABELS, LocateError, apply_layout, infer_target, locate, present, validate_recipe
from .goals import CONTRACT, RESTORE_ANSWER, bind_roles, guard_matches, page_guard, prune_route, repair_context
from .recovery_policy import pending_view, readonly_step, restrict_request
from .route_continuation import remember_tail, stable_button, verified_tail
from .storage import event, file_lock, read_json, write_json
from .triage import navigation_loading, personal_screen
from .tasks import (
    active_task, begin_submission, bind_tasks, confirm_submission, intervention, pending_action,
    request_owner, require_confirmation, require_submission, save_run,
)


class NeedsRepair(RuntimeError):
    def __init__(self, request):
        self.request = str(request)
        super().__init__(f"需要 Agent 修复：{request}")


class StepSatisfied(Exception):
    def __init__(self, observation):
        self.observation = observation


def save_observation(directory, observation):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "screen.png").write_bytes(observation.png)
    (directory / "screen.xml").write_text(observation.xml, encoding="utf-8")
    value = asdict(observation)
    value.pop("png")
    write_json(directory / "observation.json", value, fsync=False)


def load_observation(directory):
    from .device import Observation
    directory = Path(directory)
    value = read_json(directory / "observation.json")
    value["png"] = (directory / "screen.png").read_bytes()
    value["logical_size"] = tuple(value["logical_size"])
    value["physical_size"] = tuple(value["physical_size"])
    return Observation(**value)


def unchanged_control(original, current, recipe, assets):
    """A playing video may change while a named navigation control stays put.

    Only the first action is dispatched against the original scene; later
    actions are located again on the page they produce, so only that control
    (or, for a system back, the page's structural anchors) has to be unchanged.
    """
    actions = recipe.get("actions", [])
    if not actions or original.activity != current.activity:
        return False
    action = actions[0]
    if action["type"] == "back":
        return guard_matches(page_guard(original), current) and guard_matches(page_guard(current), original)
    if "target" not in action:
        return False
    target = action["target"]
    kind = target["kind"]
    approved_ocr = kind == "ocr" and sum(bool(re.fullmatch(target["pattern"], label)) for label in UI_LABELS) == 1
    if ((kind == "node" and target["attr"] == "class_name") or (kind != "node" and not approved_ocr)
            or not all(0 <= n <= 1 for n in target.get("offset", [.5, .5]))):
        return False
    try:
        points = [locate(target, item, assets) for item in (original, current)]
    except LocateError:
        return False
    size = original.logical_size
    if any(abs(a - b) > size[i] * .01 for i, (a, b) in enumerate(zip(*points))):
        return False
    routes = []
    for item, (x, y) in zip((original, current), points):
        nodes = [n for n in item.nodes if n["bounds"][0] <= x < n["bounds"][2] and n["bounds"][1] <= y < n["bounds"][3]]
        local = [n for n in nodes if n.get("enabled", True)
                 and (n["bounds"][2] - n["bounds"][0]) * (n["bounds"][3] - n["bounds"][1]) < size[0] * size[1] * .15]
        # A whitelisted label or a stable resource id names a control; free text may be content.
        named = any((n.get("text") or n.get("description")) in UI_LABELS
                    or (target.get("attr") == "resource_id" and n.get("resource_id") == target.get("value"))
                    for n in local)
        if not local or (kind == "node" and not named):
            return False
        routes.append(nodes if kind == "ocr" else [n for n in nodes if n.get("clickable")
                      or (n.get("text") or n.get("description")) in UI_LABELS
                      or n.get(target["attr"]) == target["value"]])
    if len(routes[0]) != len(routes[1]):
        return False
    attrs = ("package", "class_name", "resource_id", "text", "description", "enabled", "clickable")
    return all(all(a.get(key) == b.get(key) for key in attrs)
               and all(abs(x - y) <= size[i % 2] * .01 for i, (x, y) in enumerate(zip(a["bounds"], b["bounds"])))
               for a, b in zip(*routes))


def _repair_scene(request_file, sha256, *, archived=False):
    state = None
    request = read_json(request_file)
    if not archived and request.get("status") != "pending":
        raise ValueError("该请求已经结束，不能提交旧修复")
    observation = load_observation(request_file.parent)
    if sha256 != request["sha256"] or hashlib.sha256(observation.png).hexdigest() != sha256:
        raise ValueError("修复必须关联刚刚查看的原始截图 SHA256")
    if request.get("candidates_sha256"):
        from .handoff import frozen_table
        if Path(request["observation"]).resolve().parent != request_file.parent:
            raise ValueError("现场目录与请求不符")
        frozen_table(request, request_file.parent)
    if request.get("status") == "pending" and request.get("run_directory"):
        run_file = Path(request["run_directory"]) / "调试产物" / "run.json"
        if request.get("owner") or run_file.is_file():
            state = read_json(run_file)
            if not state.get("pending_request") or Path(state["pending_request"]).resolve() != request_file:
                raise ValueError("该请求不是当前暂停断点")
            if state.get("tasks"):
                if request.get("owner"):
                    bind_tasks(state, state.get("serial"))
                active_task(state)
            if pending_action(state) and not (request.get("uncertain_action") or request.get("uncertain_send")):
                raise ValueError("上次派发后结果不确定，请先只读 resume")
    return restrict_request(request, state, package=observation.package), observation


def _is_review_layout(request, plan) -> bool:
    return (
        isinstance(plan, dict)
        and isinstance(plan.get("layout"), dict)
        and plan["layout"].get("role") == "exclude_band"
        and request.get("step") == "capture.review"
    )


def _is_profile_plan(request, plan) -> bool:
    return (
        isinstance(plan, dict)
        and set(plan) == {"profile"}
        and request.get("step") in {"capture.review", "capture.generation", "capture.question_top", "citation.expand", "page.perception"}
    )


def validate_repair_plan(request, observation, plan, *, skip_locate=False):
    request = restrict_request(request, package=observation.package)
    validate_recipe(plan)
    if request.get("step") == RESTORE_ANSWER and not plan.get("transient"):
        raise ValueError("找回对话只接受单次临时动作，不能保存历史记录选择器")
    if "interrupt" in plan:
        raise ValueError("中断规则需要 teach interrupt 验证实际关闭效果")
    if "actions" in plan and request.get("progress", {}).get("blocked"):
        raise ValueError("探索无进展、页面循环或已达预算，请先只读检查")
    if request.get("package") and observation.package != request["package"]:
        raise ValueError("原始现场前台应用与请求不匹配")
    review_layout = _is_review_layout(request, plan)
    profile_plan = _is_profile_plan(request, plan)
    if "profile" in plan and not profile_plan:
        raise ValueError("profile 平台画像修复仅支持 capture.review / generation / question_top / citation.expand")
    if request.get("readonly") and not request.get("uncertain_send") and not request.get("uncertain_action") and (
            "actions" in plan or request.get("step", "").endswith(".results_ready")):
        raise ValueError("完整性复查仅接受页面角色、排除条带布局或平台画像覆盖；等待后resume或使用请求列出的recover命令，不能直接移动已采集位置")
    if "route" in plan:
        raise ValueError("完整路径只能由实际逐步探索生成，不能直接提交未执行的路线")
    if "perception" in plan:
        from .evidence import check_session_roles
        if request.get("uncertain_send"):
            raise ValueError("操作结果不确定，必须先只读确认")
        check_session_roles(request.get("entry"), request.get("step"), plan["perception"])
        bind_roles(plan, observation, require=True)
    elif request.get("step") == "page.perception" and not profile_plan:
        raise ValueError("页面识别请求需要perception角色方案")
    if profile_plan:
        if request.get("uncertain_send"):
            raise ValueError("操作结果不确定，必须先只读确认")
        prof_entry = plan["profile"].get("entry")
        if prof_entry and request.get("entry") and prof_entry != request["entry"]:
            raise ValueError("profile.entry 与当前请求入口不一致")
    if review_layout:
        if request.get("uncertain_send") or request.get("uncertain_action"):
            raise ValueError("操作结果不确定，必须先只读确认")
        apply_layout(plan, observation)
    elif ("layout" in plan) != request.get("step", "").startswith("layout."):
        raise ValueError("布局方案只能用于布局请求，操作请求必须使用动作方案")
    if request.get("uncertain_send") or (request.get("uncertain_action") and not ("perception" in plan or profile_plan)):
        raise ValueError("操作结果不确定，不能用修复动作重放；先只读检查当前状态")
    if (plan.get("explore") or plan.get("transient")) and (controlled(request.get("step", "")) or request.get("readonly")):
        raise ValueError("发送和只读完整性检查不允许探索动作")
    if "actions" in plan and controlled(request.get("step", "")) and (
            len(plan["actions"]) != 1 or plan["actions"][0]["type"] != "tap"):
        raise ValueError("发送、搜索或确认只接受一个可验证的点击目标")
    if "actions" in plan and request.get("owner") and len(plan["actions"]) != 1:
        raise ValueError("当前请求仅允许一次一个已观察到的动作")
    if "allowed_resolutions" in request:
        kind = next((k for k in ("layout", "profile", "perception") if k in plan), None)
        if not kind:
            kind = "selector" if controlled(request["step"]) else "explore"
        if "repair." + kind not in request["allowed_resolutions"]:
            raise ValueError(f"当前请求不允许 repair.{kind}，请查看 allowed_resolutions")
    if not skip_locate and "actions" in plan and "target" in plan["actions"][0]:
        # Later actions may target a page that only exists after the first action.
        try:
            locate(plan["actions"][0]["target"], observation, Path(request["rule_assets"]))
        except LocateError as error:
            raise ValueError(f"修复首步在原始现场无法定位：{error}；请修正定位条件后重新提交同一请求") from error


def submit_repair(request_file, *, point=None, plan=None, sha256=None, candidate=None, role=None, preview=False):
    from .repair_preview import candidate_plan, preview_plan
    request_file = Path(request_file).resolve()
    request, observation = _repair_scene(request_file, sha256, archived=preview)
    if preview:
        request = pending_view(request, request_file)
    if role is not None and candidate is None:
        raise ValueError("--role 需要 --candidate")
    if sum(x is not None for x in (point, plan, candidate)) > 1:
        raise ValueError("point 和 plan 只能提供一个，或使用 candidate")
    point_override = None
    if candidate is not None:
        try:
            plan = candidate_plan(request, observation, candidate, role, save_assets=False)
            if (isinstance(plan, dict) and "actions" in plan
                    and plan["actions"][0].get("target", {}).get("kind") == "template"):
                from .handoff import scene_candidates
                inv = {k: getattr(observation, k) for k in ("package", "logical_size", "physical_size", "nodes", "texts")}
                tmap, _, _ = scene_candidates(request, inv, limit=48, png_bytes=observation.png)
                raw = tmap.get(candidate) or {}
                if raw.get("kind") == "icon_point":
                    px, py = raw["point"]
                    point_override = (px * observation.logical_size[0] / observation.physical_size[0],
                                      py * observation.logical_size[1] / observation.physical_size[1])
        except ValueError as error:
            if not preview:
                raise
            result = preview_plan(request, observation)
            return {**result, "scene_check": "rejected", "missing_evidence": [str(error)],
                    "next": "resume" if result["allowed_resolutions"] == ["resume"] else "revise_or_inspect"}
    if point is not None:
        try:
            target = infer_target(observation, point, Path(request["rule_assets"]), request.get("hints", ()), save_assets=False)
            plan = {"actions": [{"type": "tap", "target": target}]}
            if target.get("kind") == "template":
                point_override = (point[0] * observation.logical_size[0] / observation.physical_size[0],
                                  point[1] * observation.logical_size[1] / observation.physical_size[1])
        except (ValueError, LocateError) as error:
            if not preview:
                raise
            result = preview_plan(request, observation)
            return {**result, "scene_check": "rejected", "missing_evidence": [str(error)],
                    "next": "resume" if result["allowed_resolutions"] == ["resume"] else "revise_or_inspect"}
    result = preview_plan(request, observation, plan, point_override=point_override)
    if preview:
        if request.get("status") != "pending":
            result["next"] = "archived_request"
        return result
    if plan is None:
        raise ValueError("提交修复需要 --plan、--candidate 或 --point")
    if result["scene_check"] not in {"passed", "requires_resume"} or result["next"] != "submit_then_resume":
        raise ValueError("现场检查未通过：" + "；".join(map(str, result["missing_evidence"])))
    with file_lock(request_file.parent / ".response.lock"):
        latest, _ = _repair_scene(request_file, sha256)
        if latest != request:
            raise ValueError("现场请求已变化，请重新检查")
        if (request_file.parent / "response.json").exists():
            raise FileExistsError("已提交修复响应，不能覆盖")
        if point_override is not None:
            if candidate:
                plan = candidate_plan(request, observation, candidate, role, save_assets=True)
            else:
                plan["actions"][0]["target"] = infer_target(observation, point, Path(request["rule_assets"]), request.get("hints", ()))
        validate_repair_plan(request, observation, plan)
        return _write_response(request_file, request, plan)


def _write_response(request_file, request, plan):
    response = {"request_id": request["request_id"], "sha256": request["sha256"], "recipe": plan,
                "owner": request.get("owner"), "candidates_sha256": request.get("candidates_sha256")}
    destination = request_file.parent / "response.json"
    # A repair response is written once; the engine promotes it only after verification.
    temporary = destination.with_name(f".response-{uuid.uuid4().hex}.json")
    try:
        write_json(temporary, response)
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return response


class StepEngine:
    def __init__(self, device, store, run_dir, state, *, wait=0, teach=()):
        self.device, self.store = device, store
        self.run_dir, self.state = Path(run_dir), state
        self.wait = wait
        self.teach = set(teach)
        self.layout_used = set()
        self.perception_used = set()
        self.profile_used = set()
        self.saved_rules_used = {}
        self.log_file = self.run_dir / "调试产物" / "events.jsonl"

    def save(self):
        self.state["teach"] = sorted(self.teach)
        save_run(self.run_dir, self.state)

    def log(self, name, **details):
        event(self.log_file, name, entry=self.state.get("entry"), question_index=self.state.get("index"), **details)

    def observe(self):
        obs = self.device.observe(ocr="lazy") if hasattr(self.device, "_observe_once") else self.device.observe(ocr=True)
        return self.decorate(obs)

    def _saved(self, step, observation, catalog=None):
        return self.store.candidates(observation.package, step, observation,
                                     entry=self.state.get("entry"), catalog=catalog)

    def _playbooks(self):
        from .playbook import PlaybookStore
        return PlaybookStore(self.store.root)

    def _saved_playbooks(self, step, observation):
        if controlled(step) or step.endswith(".send"):
            return []
        try:
            return self._playbooks().candidates(observation.package, step, observation, entry=self.state.get("entry"))
        except Exception:
            return []

    def _used_playbook(self, step, playbook_id, observation):
        if "batch_id" in self.state:
            key = f"{observation.package}:{step}:{playbook_id}"
            self.state.setdefault("playbook_uses", {})[key] = {
                "step": step,
                "playbook_id": playbook_id,
                "context": self._context(observation),
            }
        else:
            self._playbooks().record_success(observation.package, step, playbook_id, observation)

    def goal_pending(self, step):
        pending = self.state.get("pending_request")
        return bool((pending and read_json(Path(pending)).get("step") == step)
                    or self.state.get("exploration", {}).get("step") == step or pending_action(self.state) == step)

    def prefer_goal(self, step, observation):
        """Use applicable Agent methods or Fast-Path Playbooks before the default navigation strategy."""
        if step in self.teach or self.goal_pending(step):
            return True
        pending = self.state.get("flow_candidates", {}).get(step)
        pending_pb = self.state.get("playbook_candidates", {}).get(step)
        candidates = (
            ([pending_pb] if pending_pb and pending_pb["context"] == self._context(observation) else [])
            + self._saved_playbooks(step, observation)
            + ([pending] if pending and pending["context"] == self._context(observation) else [])
            + self._saved(step, observation)
        )
        for item in candidates:
            recipe = item["recipe"]
            try:
                if "route" in recipe:
                    if not guard_matches(recipe["route"][0]["before"], observation):
                        continue
                    action = recipe["route"][0]["action"]
                else:
                    action = recipe["actions"][0]
                if "target" in action:
                    locate(action["target"], observation, self.store.assets)
                return True
            except (LocateError, ValueError, OSError):
                pass
        return False

    def review_capture(self, observation):
        pending = self.state.get("pending_request")
        if not pending or read_json(Path(pending)).get("step") != "capture.review":
            return observation
        file = Path(pending)
        request = read_json(file)
        if (file.parent / "response.json").exists():
            recipe, current, file = self._request("capture.review", request["goal"], observation, (), request["reason"])
            if "perception" in recipe:
                return self._accept_perception(recipe, current, file)
            if _is_review_layout(request, recipe):
                return self._accept_exclude_band(recipe, current, file)
            if _is_profile_plan(request, recipe):
                return self._accept_profile(recipe, current, file)
            raise ValueError("采集复查只能重新识别页面角色、提交 exclude_band 排除条带或 profile 平台画像，不能替代完整性验收")
        self.resolve_capture_request("capture.review")
        return observation

    def _accept_exclude_band(self, recipe, observation, file):
        try:
            apply_layout(recipe, observation)
        except (ValueError, LocateError) as error:
            self._reject_binding(file, observation, error)
        edge = recipe["layout"]["edge"]
        step_key = f"layout.exclude_band.{edge}"
        self.state.setdefault("layout_candidates", {})[step_key] = {
            "recipe": recipe, "context": self._context(observation), "request": str(file), "used": True,
        }
        self.layout_used.add(step_key)
        self._close_request(file, "candidate")
        self.log("layout_exclude_band_learned", step=step_key, edge=edge, margin_fraction=recipe["layout"]["margin_fraction"])
        return self.decorate(observation)

    def _accept_profile(self, recipe, observation, file):
        from .profiles import validate_profile
        try:
            entry = recipe["profile"].get("entry") or self.state.get("entry")
            cleaned = validate_profile({**recipe["profile"], **({"entry": entry} if entry else {})})
        except ValueError as error:
            self._reject_binding(file, observation, error)
        step_key = f"profile.{entry}" if entry else "profile.default"
        self.state.setdefault("profile_candidates", {})[step_key] = {
            "recipe": {"profile": cleaned},
            "context": self._context(observation),
            "request": str(file),
            "used": True,
        }
        self.profile_used.add(step_key)
        self._close_request(file, "candidate")
        self.log("platform_profile_learned", step=step_key, keys=sorted(set(cleaned) - {"entry"}), reusable=False)
        return self.decorate(observation)

    def decorate(self, observation):
        from .goals import ROLES
        if self.state.get('entry') == 'douyin-direct' and self.state.get('phase') in {'open', 'input', 'submitting'}:
            task = next((t for t in self.state.get('tasks', []) if (t['entry'], t['index']) == ('douyin-direct', self.state.get('index'))), {})
            if signature := task.get('direct_open', {}).get('reset_welcome'):
                observation = replace(observation, reset_welcome=signature)
        def _ensure_ocr_for(target):
            if target.get("kind") == "ocr" and not observation.texts and callable(getattr(self.device, "recognize", None)):
                try:
                    self.device.recognize(observation)
                except Exception:
                    pass

        from .platforms import PLATFORMS
        adapter = PLATFORMS.get(self.state.get("entry"))
        session_roles = getattr(adapter, "SESSION_ROLES", {})
        # Every role, exclusion band and profile must see the same local snapshot.
        catalog = self.store.all()
        for role in sorted(ROLES):
            if role in {"session_welcome", "session_divider"} and not any(role in roles for roles in session_roles.values()):
                continue
            key = "perception." + role
            pending = self.state.get("flow_candidates", {}).get(key)
            candidates = ([pending] if pending and pending["context"] == self._context(observation) else []) + self._saved(key, observation, catalog)
            for item in candidates:
                try:
                    for target in item["recipe"].get("perception", {}).values():
                        _ensure_ocr_for(target)
                    result = bind_roles(item["recipe"], observation)
                    if any(n.get("collector_role") == role for n in result.nodes):
                        observation = result
                        if item is pending:
                            self.perception_used.add(key)
                            item["used"] = True
                        elif item.get("revision") is not None:
                            self._used(key, item["revision"], observation)
                        break
                except (ValueError, RuntimeError):
                    continue
        for edge in ("top", "bottom"):
            step_key = f"layout.exclude_band.{edge}"
            pending = self.state.get("layout_candidates", {}).get(step_key)
            candidates = ([pending] if pending and pending["context"] == self._context(observation) else []) + self._saved(step_key, observation, catalog)
            for item in candidates:
                try:
                    _ensure_ocr_for(item["recipe"].get("layout", {}).get("target", {}))
                    result = apply_layout(item["recipe"], observation)
                    observation = result
                    if item is pending:
                        self.layout_used.add(step_key)
                        item["used"] = True
                    elif item.get("revision") is not None:
                        self._used(step_key, item["revision"], observation)
                    break
                except (ValueError, RuntimeError):
                    continue
        from .profiles import attach_profile, merge_profiles, profile_needs_ocr
        entry_id = self.state.get("entry")
        prof_steps = ["profile.default", *([f"profile.{entry_id}"] if entry_id else [])]
        merged_prof = {}
        for pkey in prof_steps:
            pending_prof = self.state.get("profile_candidates", {}).get(pkey)
            saved_profs = self._saved(pkey, observation, catalog)
            for item in ([pending_prof] if pending_prof and pending_prof["context"] == self._context(observation) else []) + saved_profs:
                prof_dict = item.get("recipe", {}).get("profile")
                if isinstance(prof_dict, dict):
                    merged_prof = merge_profiles(merged_prof, prof_dict)
                    if item is pending_prof:
                        self.profile_used.add(pkey)
                        item["used"] = True
                    elif item.get("revision") is not None:
                        self._used(pkey, item["revision"], observation)
                    break
        if merged_prof:
            if profile_needs_ocr(merged_prof) and not observation.texts and callable(getattr(self.device, "recognize", None)):
                try:
                    self.device.recognize(observation)
                except Exception:
                    pass
            observation = attach_profile(observation, merged_prof)
        return observation

    def _reject_binding(self, file, observation, error):
        """A read-only hypothesis failed on resume. Preserve it and hand back a fresh scene."""
        previous = read_json(file)
        previous.update(status="rejected", error=str(error), finished_at=time.time())
        write_json(file, previous)
        self.state.pop("pending_request", None)
        self.save()
        self.log("binding_rejected", step=previous["step"], reason=str(error))
        self._request(previous["step"], previous["goal"], observation, previous.get("hints", []),
                      f"上次识别方案未通过现场复验：{error}。可在新现场预演其他方案", hand_back=True)

    def _accept_perception(self, recipe, observation, file):
        try:
            from .evidence import bind_verified
            request = read_json(file)
            task = {"entry": request.get("entry"), "index": request.get("question_index"), "text": request.get("question")}
            bind_verified(recipe, observation, task, request["step"], self.run_dir)
        except (ValueError, LocateError) as error:
            self._reject_binding(file, observation, error)
        for role, target in recipe["perception"].items():
            key = "perception." + role
            self.state.setdefault("flow_candidates", {})[key] = {
                "recipe": {"perception": {role: target}}, "context": self._context(observation), "request": str(file)}
        self._close_request(file, "candidate")
        self.log("page_roles_learned", roles=list(recipe["perception"]), reusable=False)
        return self.decorate(observation)

    def perception(self, observation, reason):
        recipe, current, file = self._request("page.perception", "根据原图绑定问题、引用、药品或输入区域；保留原始文字，由原有完整性检查验收", observation, (), reason)
        if "perception" not in recipe:
            raise ValueError("页面识别请求必须提供perception")
        return self._accept_perception(recipe, current, file)

    def _close_request(self, file, status):
        if file:
            value = read_json(Path(file))
            value.update(status=status, finished_at=time.time())
            write_json(Path(file), value)
        self.state.pop("pending_request", None)
        self.state["status"] = "running"
        self.save()

    def _publication(self, step):
        if "batch_id" not in self.state:
            return {}
        task = active_task(self.state)
        if task.get("phase") != "publishing" or not task.get("acceptance_sha256"):
            raise ValueError("本题未通过整题验收，不能发布规则")
        token = hashlib.sha256(f"{task['attempt_id']}/{step}".encode()).hexdigest()
        return {"adoption_id": token, "entry": task["entry"]}

    def _used(self, step, revision, observation):
        if "batch_id" in self.state:
            key = f"{observation.package}:{step}:{revision}"
            self.state.setdefault("rule_uses", {})[key] = {
                "step": step, "revision": revision, "context": self._context(observation)}
        elif step.startswith(("perception.", "profile.", "layout.")):
            self.saved_rules_used[(observation.package, step, revision)] = observation
        else:
            self.store.record_success(observation.package, step, revision, observation)

    def _supported_by_result(self, step, result):
        if result is None:
            return True
        if result.get("outcome") == "entry_not_found":
            return not (step.startswith(("capture.", "products.", "citation.", "layout.", "perception."))
                        or step.endswith(".open_xiaohe"))
        if step == "perception.session_welcome":
            if self.state.get("entry") == "doubao":
                task = active_task(self.state)
                return "learned_welcome" in (task.get("session_evidence"), task.get("draft_evidence"))
            return result.get("direct_submission", {}).get("session_evidence") == "welcome"
        if step == "perception.session_divider":
            return result.get("direct_submission", {}).get("draft_evidence") == "aligned_divider"
        if step == "perception.question":
            return result.get("question_confirmation_method") == "learned_question_role_and_exact_ocr"
        if step in {"perception.citations_header", "perception.citations_rows"}:
            return result.get("citation_confirmation_method") == "learned_roles_with_visible_reference_text"
        if step == "perception.products_header":
            return bool((result.get("products") or {}).get("present"))
        if step == "perception.products_entry":
            return (result.get("products") or {}).get("mode") == "drawer"
        if step == "perception.completion_marker":
            return result.get("completion_marker_used") is True
        if step.startswith("perception.") and "batch_id" in self.state:
            from .evidence import frame_role_applied
            if step == "perception.input" and active_task(self.state).get("input_role_used"):
                return True
            return frame_role_applied(step.removeprefix("perception."), result)
        return True

    def commit_flows(self, result=None):
        from types import SimpleNamespace
        self._publication("flows")
        outcome = (result or {}).get("outcome")
        for step, item in self.state.pop("flow_candidates", {}).items():
            if (step.startswith("perception.") and not item.get("used")) or not self._supported_by_result(step, result):
                if item.get("request"):
                    file = Path(item["request"])
                    value = read_json(file)
                    if value.get("status") == "candidate":
                        value.update(status="unused", finished_at=time.time())
                        write_json(file, value)
                continue
            context = SimpleNamespace(**item["context"])
            self.store.promote(context.package, step, item["recipe"], context, "agent", **self._publication(step))
            if item.get("request"):
                value = read_json(Path(item["request"]))
                value.update(status="verified", finished_at=time.time())
                write_json(Path(item["request"]), value)
            self.log("flow_rule_promoted", step=step, capture_complete=outcome != "entry_not_found")
        pending_playbooks = self.state.pop("playbook_candidates", {})
        if pending_playbooks:
            pb_store = self._playbooks()
            for step, item in pending_playbooks.items():
                if not self._supported_by_result(step, result):
                    continue
                ctx = item["context"]
                pub = self._publication("playbook/" + step)
                saved_pb = pb_store.promote(
                    ctx["package"],
                    step,
                    item["steps"],
                    ctx,
                    entry=pub.get("entry") or self.state.get("entry"),
                    source=item.get("source", "agent_session"),
                    adoption_id=pub.get("adoption_id"),
                )
                self.log("playbook_promoted", step=step, playbook_id=saved_pb["id"],
                         steps=len(saved_pb["steps"]), source=saved_pb.get("source"))
        pending_media_masks = self.state.pop("media_mask_candidates", {})
        if pending_media_masks and any(s.get("media_regions") for s in (result or {}).get("seams", [])):
            pb_store = self._playbooks()
            for mask_key, item in pending_media_masks.items():
                pub = self._publication("media_mask/" + mask_key)
                saved_mask = pb_store.promote_media_masks(
                    item["package"],
                    item.get("entry") or self.state.get("entry") or "",
                    item["boxes"],
                    item["frame_size"],
                    item.get("context") or {},
                    source=item.get("source", "agent_session"),
                    adoption_id=pub.get("adoption_id"),
                )
                self.log("media_mask_promoted", mask_id=saved_mask["id"], entry_id=saved_mask.get("entry"),
                         x_bands=saved_mask.get("x_bands"))
        pending_lessons = self.state.pop("lesson_candidates", [])
        self.state.pop("recalled_lessons", None)  # Display is not a successful application.
        if pending_lessons:
            from .lessons import LessonStore
            lesson_store = LessonStore(self.store.root)
            for spec in pending_lessons:
                saved = lesson_store.add(spec, adoption_id=self._publication("lesson").get("adoption_id"))
                self.log("lesson_promoted", lesson_id=saved["id"], strategy=saved["strategy"])
        if "batch_id" in self.state:
            used = []
            for name, record in self.state.pop("rule_uses", {}).items():
                step = record["step"]
                if not self._supported_by_result(step, result):
                    continue
                context = SimpleNamespace(**record["context"])
                receipt = self._publication("reuse/" + name)["adoption_id"]
                self.store.record_success(context.package, step, record["revision"], context, adoption_id=receipt)
                used.append({"step": step, "revision": record["revision"]})
                self.log("rule_reuse_verified", step=step, revision=record["revision"], source="saved")
            pb_store = self._playbooks()
            for name, record in self.state.pop("playbook_uses", {}).items():
                step = record["step"]
                if not self._supported_by_result(step, result):
                    continue
                context = SimpleNamespace(**record["context"])
                receipt = self._publication("playbook_reuse/" + name)["adoption_id"]
                pb_store.record_success(context.package, step, record["playbook_id"], context, adoption_id=receipt)
                used.append({"step": step, "playbook_id": record["playbook_id"], "source": "playbook"})
                self.log("playbook_reuse_verified", step=step, playbook_id=record["playbook_id"], source="playbook")
            for name, record in self.state.pop("media_mask_uses", {}).items():
                if not any(s.get("media_regions") for s in (result or {}).get("seams", [])):
                    continue
                context = SimpleNamespace(**record["context"])
                receipt = self._publication("media_mask_reuse/" + name)["adoption_id"]
                pb_store.record_media_mask_outcome(
                    record["package"], record.get("entry"), record["mask_id"], context,
                    success=True, adoption_id=receipt,
                )
                used.append({"step": "capture.media_masks", "mask_id": record["mask_id"], "source": "playbook_media_mask"})
                self.log("media_mask_reuse_verified", mask_id=record["mask_id"], entry_id=record.get("entry"))
            active_task(self.state)["verified_reuses"] = used
        for (pkg, step, rev), obs in list(self.saved_rules_used.items()):
            if step.startswith("perception."):
                self.store.record_success(pkg, step, rev, obs)
                self.saved_rules_used.pop((pkg, step, rev), None)
        if "batch_id" not in self.state:
            self.save()

    def resolve_capture_request(self, step):
        pending = self.state.get("pending_request")
        if pending:
            file = Path(pending)
            value = read_json(file)
            if (value.get("step"), value.get("entry"), value.get("question_index")) == (step, self.state.get("entry"), self.state.get("index")):
                value.update(status="rechecking" if step == "capture.review" else "satisfied_without_replay", finished_at=time.time())
                write_json(file, value)
                self.state.pop("pending_request", None)
                self.save()

    def layout(self, role, observation, check, *, request=False):
        """Try guarded local hints; candidates only become reusable after capture."""
        step = "layout." + role
        package = observation.package
        pending = self.state.get("layout_candidates", {}).get(step)
        saved = self._saved(step, observation)
        candidates = ([pending] if pending and pending["context"] == self._context(observation) else []) + saved
        for candidate in candidates:
            try:
                result = check(apply_layout(candidate["recipe"], observation))
                if result:
                    if candidate is pending:
                        self.layout_used.add(step)
                        candidate["used"] = True
                    elif candidate.get("revision") is not None:
                        self._used(step, candidate["revision"], observation)
                    self.log("layout_rule_used", step=step, candidate=candidate is pending,
                             source="candidate" if candidate is pending else "saved")
                    return result
            except (ValueError, RuntimeError):
                pass
        native = check(observation)
        if native or not request:
            if native:
                self.resolve_capture_request(step)
            return native
        recipe, current, file = self._request(step, "识别真实内容容器或药品照片；不能缩小完整性要求，不能操作手机", observation, (),
                                               "现有布局无法验证；提供有节点锚点的 layout 方案")
        try:
            if recipe.get("layout", {}).get("role") != role:
                raise ValueError("布局方案角色与当前失败阶段不符")
            result = check(apply_layout(recipe, current))
            if not result:
                raise ValueError("布局修复未通过原始检查")
        except (ValueError, RuntimeError) as error:
            self._reject_binding(file, current, error)
        self.state.setdefault("layout_candidates", {})[step] = {"recipe": recipe, "context": self._context(current), "request": str(file), "used": True}
        self.layout_used.add(step)
        value = read_json(file)
        value.update(status="candidate", finished_at=time.time())
        write_json(file, value)
        self.state.pop("pending_request", None)
        self.state["status"] = "running"
        self.save()
        return result

    @staticmethod
    def _context(observation):
        return {"package": observation.package, "version": observation.version, "activity": observation.activity,
                "logical_size": list(observation.logical_size)}

    def commit_layouts(self):
        self._publication("layouts")
        from types import SimpleNamespace
        for step, item in self.state.pop("layout_candidates", {}).items():
            context = SimpleNamespace(**item["context"])
            value = read_json(Path(item["request"]))
            used = item.get("used") or step in self.layout_used
            if used:
                self.store.promote(context.package, step, item["recipe"], context, "agent", **self._publication(step))
                self.log("layout_rule_promoted", step=step, capture_complete=True)
            value.update(status="verified" if used else "unused", finished_at=time.time())
            write_json(Path(item["request"]), value)
        for step, item in self.state.pop("profile_candidates", {}).items():
            context = SimpleNamespace(**item["context"])
            value = read_json(Path(item["request"]))
            used = item.get("used") or step in self.profile_used
            if used:
                self.store.promote(context.package, step, item["recipe"], context, "agent", **self._publication(step))
                self.log("profile_rule_promoted", step=step, capture_complete=True)
            value.update(status="verified" if used else "unused", finished_at=time.time())
            write_json(Path(item["request"]), value)
        for (pkg, step, rev), obs in list(self.saved_rules_used.items()):
            if step.startswith(("layout.", "profile.")):
                self.store.record_success(pkg, step, rev, obs)
                self.saved_rules_used.pop((pkg, step, rev), None)
        if "batch_id" not in self.state:
            self.save()

    def _request(self, step, goal, observation, hints, reason, *, uncertain_send=False, uncertain_action=False,
                 stale_count=0, postcondition=None, hand_back=False, seam=None):
        old = self.state.get("pending_request")
        request_file = Path(old) if old else None
        outstanding = pending_action(self.state)
        if outstanding and outstanding != step:
            raise RuntimeError("另一目标的动作结果未确认，不能切换或清除断点")
        if outstanding:
            uncertain_send |= self.state.get("inflight", {}).get("risk") == "send"
            uncertain_action |= not uncertain_send
        if request_file and (uncertain_send or uncertain_action) and request_file.is_file():
            previous = read_json(request_file)
            if previous["step"] == step and not (previous.get("uncertain_send") or previous.get("uncertain_action")):
                # A crash can leave the old proposal on disk after dispatch. It is spent.
                previous.update(status="dispatched", finished_at=time.time())
                write_json(request_file, previous)
                self.state.pop("pending_request", None)
                request_file = None
        if request_file and request_file.exists():
            request = read_json(request_file)
            if request["step"] != step or request["question_index"] != self.state["index"] or request["entry"] != self.state["entry"]:
                raise RuntimeError("断点的步骤或题目身份不匹配")
            response_exists = (request_file.parent / "response.json").exists()
            if not response_exists:
                request["resume_repeats"] = int(request.get("resume_repeats", 0)) + 1
                write_json(request_file, request)
                self.state["last_pause"] = {
                    "key": [self.state["entry"], self.state["index"], step, request.get("sha256")],
                    "repeats": request["resume_repeats"],
                }
                self.save()
        else:
            if not observation.texts and callable(getattr(self.device, "recognize", None)):
                try:
                    self.device.recognize(observation)
                except Exception:
                    pass
            directory = self.run_dir / "调试产物" / "repairs" / uuid.uuid4().hex
            save_observation(directory, observation)
            request_file = directory / "request.json"
            digest = hashlib.sha256(observation.png).hexdigest()
            pause_key = [self.state["entry"], self.state["index"], step, digest]
            last_pause = self.state.get("last_pause") or {}
            repeats = int(last_pause.get("repeats", 0)) + 1 if last_pause.get("key") == pause_key else 0
            request = {"version": 1, "request_id": directory.name, "status": "pending", "step": step, "goal": goal,
                       "reason": str(reason), "entry": self.state["entry"], "question_index": self.state["index"],
                       "package": observation.package, "hints": list(hints), "uncertain_send": uncertain_send,
                       "uncertain_action": uncertain_action, "resume_repeats": repeats,
                       "sha256": digest, "screenshot": str(directory / "screen.png"),
                       "observation": str(directory / "observation.json"), "run_directory": str(self.run_dir),
                       "rule_assets": str(self.store.assets), "coordinate_space": "physical_pixels",
                       "contract": CONTRACT, "phase": self.state.get("phase"), "mode": self.state.get("mode"),
                       "explored_steps": len(self.state.get("exploration", {}).get("route", [])),
                       "instructions": "先核对交接里的目标、缺失证据和 allowed_resolutions。需要时用 handoff --query 补查。每次只教一个已观察动作。带方案时先 repair --preview --strict，再 repair 并 resume。只读复查不得移动位置，发送不确定仅允许 resume。",
                       "teach": f"geo-collect teach {self.run_dir} status",
                       **repair_context(self.state, step, reason)}
            if seam:
                request["seam"] = seam
                request["missing_evidence"].insert(0, "相邻两帧的原图连续性未通过，先核对离线双帧复验结果")
            if personal_screen(observation):
                request["personal_screen"] = True
            if step in self.state.get("progress", {}):
                request["progress"] = progress.report(self.state, step)
                if request["progress"]["blocked"]:
                    request["missing_evidence"].insert(0, "探索未取得新证据或已达上限，请只读复核或重绑页面角色")
            request = restrict_request(request, self.state)
            if "batch_id" in self.state:
                task = active_task(self.state)
                task["revision"] += 1
                request["owner"] = request_owner(self.state, task)
            from .handoff import freeze_scene
            freeze_scene(directory, request)
            write_json(request_file, request)
            self.state.update(status="needs_repair", pending_request=str(request_file),
                              last_pause={"key": pause_key, "repeats": repeats})
            self.state["agent_requests"] = self.state.get("agent_requests", 0) + 1
            for item in self.state.get("tasks", []):
                if (item.get("entry"), item.get("index")) == (self.state.get("entry"), self.state.get("index")):
                    item["repair_requests"] = int(item.get("repair_requests", 0)) + 1
                    break
            self.save()
            self.log("repair_requested", request=str(request_file), step=step, reason=str(reason), repeat_count=repeats + 1)
        if hand_back:
            raise NeedsRepair(request_file)
        response_file = request_file.parent / "response.json"
        deadline = time.monotonic() + self.wait
        while not response_file.exists() and time.monotonic() < deadline:
            if postcondition:
                current = self.observe()
                if current.package == observation.package and postcondition(current):
                    raise StepSatisfied(current)
            time.sleep(.2)
        if not response_file.exists():
            raise NeedsRepair(request_file)
        response = read_json(response_file)
        if any(response.get(k) != request.get(k) for k in ("request_id", "sha256", "owner", "candidates_sha256")):
            raise ValueError("修复响应属于另一份现场，已拒绝")
        recipe = validate_recipe(response["recipe"])
        if uncertain_send or request.get("uncertain_send"):
            raise NeedsRepair(request_file)
        if (uncertain_action or request.get("uncertain_action")) and not ("perception" in recipe or _is_profile_plan(request, recipe)):
            raise NeedsRepair(request_file)
        request = restrict_request(request, self.state)
        if request["readonly"] and ("actions" in recipe or step.endswith(".results_ready")):
            raise ValueError("只读完整性复查不能执行动作")
        _, original = _repair_scene(request_file.resolve(), request["sha256"])
        from .repair_preview import preview_plan
        check = preview_plan(request, original, recipe)
        if check["scene_check"] in {"failed", "rejected"}:
            raise ValueError("修复方案与原始现场不匹配：" + "；".join(check["missing_evidence"]))
        intervention(self.state, request_id=request["request_id"])
        current = self.observe()
        if postcondition and current.package == original.package and postcondition(current):
            raise StepSatisfied(current)
        pw, ph = original.physical_size
        region = [0, ph * .10, pw, ph * .88]
        same_window = (current.package == original.package and current.activity == original.activity and current.version == original.version
                       and current.logical_size == original.logical_size and current.physical_size == original.physical_size)
        pixels_unchanged = same_window and stable(crop(original.png, region), crop(current.png, region))
        # Page roles and layouts are bound on the current observation, so a changed
        # background cannot make them act on the wrong control.
        control_unchanged = same_window and ("perception" in recipe or "layout" in recipe
                                             or (postcondition is not None and unchanged_control(original, current, recipe, self.store.assets)))
        if not (pixels_unchanged or control_unchanged):
            request.update(status="stale", finished_at=time.time())
            write_json(request_file, request)
            self.state.pop("pending_request", None)
            self.save()
            if stale_count >= 2:
                raise RuntimeError("修复期间页面持续变化，暂停等待页面稳定")
            return self._request(step, goal, current, hints, "恢复前页面发生变化，请根据新现场定位", stale_count=stale_count + 1, postcondition=postcondition)
        if not pixels_unchanged:
            self.log("repair_control_revalidated", step=step, background_changed=True)
        self.state.update(status="running")
        self.save()
        return recipe, current, request_file

    def clear_interrupts(self, observation, package, *, parent_step, limit=2):
        """Dismiss learned dialogs/overlays before a step, without touching sends.

        Each interrupt rule pairs a detect target with 1–3 dismiss actions. It is
        applied only while its target is visible, verified by the target
        disappearing, and counted like any other rule when it fails.
        """
        if not hasattr(self.store, "interrupts"):
            return observation
        for _ in range(limit):
            matched = None
            for step, rule in self.store.interrupts(package, observation, entry=self.state.get("entry")):
                if present(rule["recipe"]["interrupt"]["detect"], observation):
                    matched = (step, rule)
                    break
            if matched is None:
                return observation
            step, rule = matched
            detail = rule["recipe"]["interrupt"]
            self.log("interrupt_detected", step=step, revision=rule.get("revision"))
            before = observation

            def dispatching():
                self.state["inflight"] = {"step": parent_step, "risk": "interrupt", "interrupt": step,
                                          "detect": detail["detect"], "before": time.time()}
                self.save()

            try:
                for index, action in enumerate(detail["actions"]):
                    if index:
                        observation = self.observe()
                        if observation.package != package:
                            raise LocateError("关闭中断期间前台应用改变")
                    self._act(action, observation, package, exploration=True, before_dispatch=dispatching)
                    time.sleep(.35)
                observation = self.observe()
                if observation.package != package or present(detail["detect"], observation):
                    raise LocateError("中断关闭后目标仍然可见")
            except (LocateError, RuntimeError, OSError) as error:
                self.store.invalidate(package, step, str(error), rule["revision"], before.version)
                self.log("interrupt_dismiss_failed", step=step, error=str(error))
                return self.observe() if pending_action(self.state) else observation
            self._clear_inflight()
            self._used(step, rule["revision"], before)
            self.save()
            self.log("interrupt_dismissed", step=step)
        return observation

    def _check_interrupt(self, step, goal, hints, observation):
        """A dismissal owns its parent goal until the original overlay disappears."""
        action = self.state.get("inflight", {})
        if action.get("risk") != "interrupt" or action["step"] != step:
            return
        if present(action["detect"], observation):
            self._request(step, goal, observation, hints, "上次关闭弹层的结果未确认，仅允许只读核实",
                          uncertain_action=True, hand_back=True)
        self._clear_inflight()
        if pending := self.state.get("pending_request"):
            self._close_request(Path(pending), "interrupt_cleared")
        else:
            self.save()

    def _clear_inflight(self):
        inflight = self.state.pop("inflight", None)
        if isinstance(inflight, dict) and inflight.get("before_snapshot"):
            try:
                Path(inflight["before_snapshot"]).unlink(missing_ok=True)
            except OSError:
                pass
        return inflight

    def _save_toggle_before_snapshot(self, observation) -> str | None:
        try:
            path = self.run_dir / "调试产物" / "inflight-before.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(observation.png)
            return str(path.resolve())
        except OSError:
            return None

    def _confirmed_session_menu(self, step, current):
        """Prove just the opener of a legacy two-tap rule, before any new proposal."""
        from .platforms import doubao

        state = self.state
        intent = state.get("inflight") or {}
        if (step != "doubao.new_session" or state.get("entry") != doubao.ID
                or state.get("mode") != "batch" or state.get("phase") != "open"
                or intent.get("step") != step or intent.get("risk") != "tap"
                or state.get("exploration") or not state.get("pending_request")):
            return False
        try:
            task = active_task(state)
            file = Path(state["pending_request"])
            if (task["submission"] != {"status": "unattempted"} or not current.version
                    or file.parent.parent != self.run_dir / "调试产物" / "repairs"
                    or (file.parent / "response.json").exists()):
                return False
            request, paused = _repair_scene(file, read_json(file)["sha256"])
            if (request.get("owner") != request_owner(state, task) or request.get("step") != step
                    or request.get("package") != doubao.PACKAGE or not request.get("candidates_sha256")
                    or not request.get("uncertain_action") or request.get("uncertain_send")
                    or self._context(current) != self._context(paused)
                    or current.physical_size != paused.physical_size):
                return False
            menu = doubao.new_session_menu(paused)
            if not menu:
                return False
            if not doubao.chat_with_new_session_button(current) and (
                    menu != doubao.new_session_menu(current) or not stable(paused.png, current.png, bounds=menu)):
                return False
            # Old checkpoints predate per-action cursors. Bind the original
            # request to the exact saved revision and its pre-dispatch failure.
            started = failed = None
            with self.log_file.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if (row.get("entry"), row.get("question_index"), row.get("step")) != (
                            task["entry"], task["index"], step):
                        continue
                    if row["event"] == "step_started":
                        started, failed = row, None
                    elif row["event"] == "step_failed":
                        failed = row
                    elif row["event"] == "repair_requested" and row.get("request") == str(file):
                        break
                else:
                    return False
            if (not started or not failed or started.get("source") != "saved" or failed.get("source") != "saved"
                    or not started["time"] <= intent["before"] <= failed["time"] <= row["time"]):
                return False
            rule = self.store.get(current.package, step, entry=doubao.ID)
            actions = [doubao.tap("resource_id", doubao.PACKAGE + ":id/" + name)["actions"][0]
                       for name in ("back_icon", "side_bar_create_conversation")]
            if not rule or rule["revision"] != started["revision"] or rule["recipe"] != {"actions": actions}:
                return False
            try:
                locate(actions[1]["target"], paused, self.store.assets)
            except LocateError as error:
                return failed["error"] == str(error)
        except (OSError, KeyError, TypeError, IndexError, ValueError, RuntimeError):
            return False
        return False

    def _intercepted_opener(self, step, current):
        """Read-only proof of an Android banner intercepting a first navigation hop.

        A package switch or an unchanged answer alone is inconclusive. Require the
        system click receipt and both original, accepted end probes. Never infer
        success, repeat a route, or cover a submit or confirmation with this proof.
        """
        from .acceptance import verify_task
        from .platforms import xiaohe

        state = self.state
        trace, intent = state.get("exploration") or {}, state.get("inflight") or {}
        dispatched = trace.get("dispatched") or {}
        opener = {"type": "tap", "target": {"kind": "node", "attr": "description", "value": "开启新会话"}}
        if (step != "xiaohe.new_session" or current.package != xiaohe.PACKAGE
                or state.get("mode") != "batch" or state.get("phase") != "open"
                or intent.get("risk") != "route" or intent.get("step") != step
                or trace.get("step") != step or trace.get("route") != [] or dispatched.get("action") != opener
                or trace.get("context") != self._context(current) or not state.get("pending_request")
                or not state.get("cursor") or not callable(getattr(self.device, "notification_intercepted", None))):
            return False
        try:
            task = active_task(state)
            previous = state["tasks"][state["cursor"] - 1]
            if (task["entry"] != xiaohe.ID or task["submission"] != {"status": "unattempted"}
                    or previous["entry"] != task["entry"] or previous["status"] != "complete"
                    or previous.get("outcome") != "captured" or not previous.get("acceptance_sha256")
                    or not guard_matches(dispatched["before"], current)):
                return False
            file = Path(state["pending_request"])
            if file.parent.parent != self.run_dir / "调试产物" / "repairs" or (file.parent / "response.json").exists():
                return False
            request, paused = _repair_scene(file, read_json(file)["sha256"])
            if (request.get("owner") != request_owner(state, task) or request["step"] != step
                    or not request.get("candidates_sha256") or not request.get("uncertain_action")
                    or request.get("uncertain_send") or request.get("package") != paused.package
                    or paused.package == current.package or Path(request["run_directory"]) != self.run_dir):
                return False
            answer = self.run_dir / "调试产物" / task["entry"] / f'{previous["index"]:03d}' / "answer.json"
            if (not 0 <= intent["before"] - answer.stat().st_mtime <= 30
                    or not 0 <= (file.parent / "screen.png").stat().st_mtime - intent["before"] <= 30
                    or not self.device.notification_intercepted(intent["before"], current.package, paused.package)
                    or verify_task(self.run_dir, previous, state=state)):
                return False
            result = read_json(answer)
            if not result["end_confirmed"] or len(result["end_observations"]) != 2 or result["products"]["present"]:
                return False
            w, h = current.physical_size
            region = (0, int(h * .05), w, int(h * .98))
            pixels = crop(current.png, region)
            def app_nodes(scene):
                return [{**n, "bounds": tuple(n["bounds"])} for n in scene.nodes if n.get("package") == scene.package]

            nodes = app_nodes(current)
            if not nodes or any(n.get("text") and n.get("class_name", "").endswith("EditText") for n in nodes):
                return False
            for probe in result["end_observations"]:
                old = load_observation(Path(probe["observation"]))
                if (self._context(old) != self._context(current) or old.physical_size != current.physical_size
                        or app_nodes(old) != nodes
                        or crop(old.png, region) != pixels):
                    return False
        except (OSError, ValueError, KeyError, IndexError, RuntimeError, TypeError):
            return False
        return True

    def _legacy_reset_unchanged(self, snapshot, current):
        """Older direct runs stored the last preflight separately from the loading snapshot."""
        from .platforms import douyin_direct as direct

        state = self.state
        pending = state.get("pending_request")
        if not pending or state.get("entry") != direct.ID or state.get("phase") != "open":
            return False
        task = active_task(state)
        progress = task.get("direct_open", {})
        if (task["submission"]["status"] != "unattempted" or progress.get("stage") != "session_request"
                or progress.get("confirmation_dispatched") or progress.get("session_confirmed")):
            return False
        debug = self.run_dir / "调试产物"
        origin = debug / direct.ID / f'{task["index"]:03d}' / "before-reset"
        file = Path(pending)
        if (snapshot != debug / "inflight-before.png" or file.parent.parent != debug / "repairs"
                or (file.parent / "response.json").exists() or not (origin / "observation.json").is_file()):
            return False
        req, paused = _repair_scene(file, read_json(file)["sha256"])
        if (req.get("step") != direct.ID + ".new_session" or req.get("owner") != request_owner(state, task)
                or not req.get("candidates_sha256") or not req.get("uncertain_action") or req.get("uncertain_send")
                or req.get("question") != task["text"] or Path(req["run_directory"]) != self.run_dir):
            return False
        # No digest was recorded for the older preflight. Require ordering inside
        # this action and an exact match to the independently frozen failure page.
        start, end = snapshot.stat().st_mtime_ns, (file.parent / "screen.png").stat().st_mtime_ns
        if (abs(start / 1e9 - state["inflight"]["before"]) > 1
                or any(p.resolve() != p or not start <= p.stat().st_mtime_ns <= end
                       for p in (origin / name for name in ("screen.png", "screen.xml", "observation.json")))):
            return False
        before = load_observation(origin)
        return (before.xml == (origin / "screen.xml").read_bytes().decode("utf-8")
                and direct.unchanged_reset_page(before, paused, current))

    def _toggle_reverted_to_before(self, step, observation) -> bool:
        inflight = self.state.get("inflight")
        if (not isinstance(inflight, dict) or inflight.get("step") != step or inflight.get("risk") != "toggle"
                or step in SPECIAL or step.endswith(".send")):
            return False
        snapshot = inflight.get("before_snapshot")
        if not snapshot or inflight.get("package") != observation.package:
            return False
        if list(observation.physical_size) != list(inflight.get("physical_size") or ()):
            return False
        path = Path(snapshot)
        if not path.is_file():
            return False
        try:
            before_png = path.read_bytes()
            if "before_sha256" in inflight and (
                    hashlib.sha256(before_png).hexdigest() != inflight["before_sha256"]
                    or inflight.get("activity") != observation.activity or inflight.get("version") != observation.version
                    or inflight.get("logical_size") != list(observation.logical_size)):
                return False
            w, h = observation.physical_size
            region = [0, h * .10, w, h * .88]
            reverted = stable(crop(before_png, region), crop(observation.png, region))
            if not reverted and step == "douyin-direct.new_session" and "before_sha256" not in inflight:
                reverted = self._legacy_reset_unchanged(path, observation)
                if reverted:
                    # Ask for a new verified target. Never dispatch the missed recipe on resume.
                    self.teach.add(step)
                    self.log("toggle_preflight_recovered", step=step, replayed=False)
        except (OSError, ValueError, KeyError, RuntimeError, TypeError):
            return False
        if not reverted:
            return False
        self._clear_inflight()
        pending = self.state.get("pending_request")
        if pending and Path(pending).is_file():
            try:
                req = read_json(Path(pending))
                if (req.get("step") == step and req.get("uncertain_action")
                        and req.get("entry") == self.state.get("entry")
                        and req.get("question_index") == self.state.get("index")):
                    req.update(status="reverted_to_before", finished_at=time.time())
                    write_json(Path(pending), req)
                    self.state.pop("pending_request", None)
            except (OSError, ValueError, KeyError):
                pass
        self.save()
        self.log("toggle_reverted_to_before_confirmed", step=step)
        return True

    def _already_satisfied(self, step, observation):
        progress.completed(self.state, step)
        self._clear_inflight()
        pending = self.state.get("pending_request")
        if pending:
            request = read_json(Path(pending))
            if request["step"] == step:
                request.update(status="satisfied_without_replay", finished_at=time.time())
                write_json(Path(pending), request)
                self.state.pop("pending_request", None)
        self.state["status"] = "running"
        self.save()
        self.log("step_already_satisfied", step=step)
        return observation

    def send_question(self, task, before_send):
        """Use the adapter's draft and response checks, including the actual scrolled proof."""
        from .platforms import PLATFORMS
        platform = PLATFORMS[task["entry"]]
        started, tried = None, False
        confirm = getattr(platform, "confirm_submission", None)
        scrolled = getattr(platform, "auto_scrolled_after_send", None)

        def check(current):
            nonlocal started, tried
            if platform.sent(current, task):
                return current
            if not tried and task["phase"] == "submitting" and confirm and scrolled and scrolled(current, task):
                if started is None:
                    started = time.monotonic()
                if time.monotonic() - started >= 1.2:
                    tried = True
                    observed = confirm(self, task, current)
                    if observed.package == platform.PACKAGE and platform.sent(observed, task):
                        return observed
            return None

        return self.perform(task["entry"] + ".send", "提交已经完整回读的问题，并确认该完整问题已出现",
                            platform.PACKAGE, check, defaults=platform.send_defaults(), hints=platform.SEND_HINTS,
                            risk="send", force=True, before_action=before_send)

    def _submission_record(self, task, name, observation):
        root = self.run_dir / "调试产物" / task["entry"] / f"{task['index']:03d}" / "submission" / name
        save_observation(root, observation)
        return hashlib.sha256((root / "observation.json").read_bytes()).hexdigest()

    def confirm_question(self, task, observation, *, resumed=False):
        require_confirmation(self.state, task)
        record = self._submission_record(task, "confirmation", observation)
        confirm_submission(self.state, task, observation)
        task["submission"]["confirmation_record"] = record
        if resumed:
            task["submission"]["read_only_confirmation"] = True

    def dispatch_question(self, task, observation, point):
        from .device import validate_geometry
        from .platforms import PACKAGES
        require_submission(self.state, task)
        package = PACKAGES[task["entry"]]
        validate_geometry(observation.logical_size, observation.physical_size)
        if observation.package != package or self.state.get("serial") != self.device.serial:
            raise ValueError("原题派发前设备或应用已变化")
        guard_dispatch(task["entry"] + ".send", point, observation, self.state, self.store.assets)
        record = self._submission_record(task, "draft", observation)
        begin_submission(self.state, task, observation)
        task["submission"]["draft_record"] = record
        self.save()
        self.device.tap(point, expected_package=package)

    def _act(self, action, observation, package, *, exploration=False, before_dispatch=None):
        """One action dispatcher for normal rules, exploration and recorded replay."""
        point = locate(action["target"], observation, self.store.assets) if "target" in action else None
        if observation.package != package:
            raise LocateError("动作前前台应用改变")
        guard_navigation(action, point, observation, self.state, exploration=exploration)
        if before_dispatch:
            before_dispatch()
        if action["type"] == "tap":
            self.device.tap(point, expected_package=package)
        elif action["type"] == "back":
            self.device.press("back", expected_package=package)
        else:
            w, h = observation.logical_size
            start, end = ((w * .5, h * .72), (w * .5, h * .35))
            if action["direction"] == "up":
                start, end = end, start
            if point:
                start = point
                delta = h * action.get("distance_fraction", .37) * (1 if action["direction"] == "up" else -1)
                end = (start[0], max(h * .035, min(h * .94, start[1] + delta)))
            self.device.swipe(start, end, expected_package=package)

    def _after_navigation(self, step, package, before, *, expected=None):
        """Probe an in-progress transition without ever reissuing the action."""
        time.sleep(.35)
        for attempt in range(4):
            scene = self.observe()
            if scene.package != package:
                # Keep the dispatch marker. Even an unrelated Android notification
                # can take the tap while the target app is still in the foreground.
                self._request(step, "只读核对原导航目标", scene, (), "导航后前台应用改变，禁止重放",
                              uncertain_action=True, hand_back=True)
            loading = navigation_loading(scene, before=before if self.state.get("phase") == "open" else None)
            if personal_screen(scene):
                break
            if not loading and (expected is None or guard_matches(expected, scene)):
                break
            if attempt < 3:
                time.sleep(.25)
        if attempt:
            self.log("navigation_rechecked", step=step, extra_reads=attempt, loading=loading)
        return scene

    def navigate_hop(self, step, package, action, observation, file, *, transient=False, before_action=None, taught=True,
                     replay_after=None):
        """Use one durable dispatch boundary for teaching, transient probes and route replay."""
        trace = self.state.get("exploration") or {"step": step, "context": self._context(observation), "route": []}
        if trace["step"] != step:
            raise ValueError("探索断点与当前目标不一致")
        if trace.get("dispatched") or self.state.get("inflight"):
            raise ValueError("探索动作结果不确定，先观察并使用只读resume确认目标；不能重放")
        if len(trace["route"]) >= progress.MAX_ACTIONS:
            raise ValueError("单目标探索已达32步，保留证据，不能无限点击")
        hop = {"action": action, "before": page_guard(observation)}
        ticket = None

        def dispatching():
            nonlocal ticket
            try:
                ticket = progress.begin(self.state, step, observation)
            except ValueError as error:
                if replay_after:
                    raise LocateError(str(error)) from error
                raise
            if taught:
                intervention(self.state)
            if before_action and not trace["route"]:
                before_action()
            if transient or replay_after:
                trace.pop("continuation", None)
            if replay_after:
                self.state["inflight"] = {"step": step, "risk": "route", "before": time.time()}
            self.state["exploration"] = trace
            trace["dispatched"] = hop
            self.save()

        try:
            self._act(action, observation, package, exploration=True, before_dispatch=dispatching)
        except (ValueError, LocateError):
            if ticket is None:
                progress.reject(self.state, step)
                self.save()
            raise
        after = self._after_navigation(step, package, observation, expected=replay_after)
        progress.finish(self.state, step, ticket, after)
        trace.pop("dispatched")
        if transient:
            if not trace["route"]:
                self.state.pop("exploration", None)
            self.state["transient_recovery_steps"] = self.state.get("transient_recovery_steps", 0) + 1
        else:
            hop["after"] = page_guard(after)
            trace["route"].append(hop)
            if personal_screen(after) or navigation_loading(after):
                trace["incomplete_guard"] = True
            if not replay_after:
                self.state["goal_exploration_steps"] = self.state.get("goal_exploration_steps", 0) + 1
        if file:
            self._close_request(Path(file), "transient" if transient else "explored")
        elif not replay_after:
            self.state["status"] = "running"
            self.save()
        return after, len(trace["route"])

    def _replay_hop(self, step, package, hop, observation, postcondition, *, before_action=None, resumed=False):
        if self.state.get("phase") == "open" and navigation_loading(observation):
            raise LocateError("入口仍在加载，暂停回放")
        after, ordinal = self.navigate_hop(step, package, hop["action"], observation, None, taught=False,
                                           before_action=before_action, replay_after=hop["after"])
        verified = guard_matches(hop["after"], after) or postcondition(after)
        self.state.pop("inflight", None)
        if verified:
            self.state["goal_route_replay_steps"] = self.state.get("goal_route_replay_steps", 0) + 1
            self.log("goal_route_replayed", step=step, ordinal=ordinal, resumed=resumed)
        self.save()
        return after, verified

    def _continue_route(self, step, package, observation, postcondition):
        """A taught detour can return to the next known menu. Never replay its prefix."""
        trace = self.state.get("exploration") or {}
        ref = trace.get("continuation")
        if not ref or step in self.teach or controlled(step):
            return observation
        for hop in verified_tail(self.store, self.state, step, observation):
            if postcondition(observation) or progress.report(self.state, step)["blocked"]:
                break
            button = stable_button(hop, observation, trace["context"], ref)
            if not button:
                break
            observation = self.observe()
            if button != stable_button(hop, observation, trace["context"], ref) or postcondition(observation):
                break
            try:
                observation, verified = self._replay_hop(step, package, hop, observation, postcondition, resumed=True)
            except LocateError:
                if trace.get("dispatched"):
                    raise
                break
            if not verified:
                break
        return observation

    def _explore(self, step, goal, package, postcondition, recipe, observation, file, *, before_action=None,
                 after_hop=None):
        transient = bool(recipe.get("transient"))
        after, count = self.navigate_hop(step, package, recipe["actions"][0], observation, file,
                                         transient=transient, before_action=before_action, taught=False)
        satisfied = postcondition(after)
        if not satisfied:
            observed = after
            if after_hop:
                after = after_hop(after)
            elif not transient:
                after = self._continue_route(step, package, after, postcondition)
            if after is not observed:
                satisfied = postcondition(after)
        self.log("transient_recovery_step" if transient else "goal_exploration_step", step=step,
                 ordinal=count, goal_satisfied=bool(satisfied))
        if satisfied:
            return self._finish_exploration(step, after)
        # Observe the resulting page before asking for another action. No 12s
        # final-goal timeout and no replay of the route prefix on resume.
        try:
            self._request(step, goal, after, (), "尚未达到目标，请查看新页面，提交下一步或页面角色；已执行步骤不会重放", postcondition=postcondition)
        except StepSatisfied as done:
            return self._finish_exploration(step, done.observation)
        return self.perform(step, goal, package, postcondition, after_hop=after_hop)

    def _finish_exploration(self, step, observation):
        trace = self.state.get("exploration")
        if trace and trace["step"] != step:
            return observation
        self.state.pop("exploration", None)
        if trace and not trace.get("dispatched") and not trace.get("incomplete_guard") and trace["route"]:
            raw_route = [{"action": h["action"], "before": h["before"], "after": h["after"]} for h in trace["route"]]
            pb_source = trace.get("playbook_source")
            if pb_source and not controlled(step) and not step.endswith(".send"):
                from .playbook import compile_playbook
                try:
                    compiled = compile_playbook(
                        trace["context"]["package"],
                        step,
                        trace["route"],
                        trace["context"],
                        entry=self.state.get("entry"),
                        source=pb_source,
                    )
                    self.state.setdefault("playbook_candidates", {})[step] = {
                        "id": compiled["id"],
                        "recipe": compiled["recipe"],
                        "steps": compiled["steps"],
                        "context": trace["context"],
                        "source": pb_source,
                    }
                    self.log("playbook_candidate_staged", step=step, playbook_id=compiled["id"],
                             steps=len(compiled["steps"]), source=pb_source, reusable=False)
                except ValueError:
                    pruned = prune_route(raw_route)
                    if pruned:
                        self.state.setdefault("flow_candidates", {})[step] = {"recipe": {"route": pruned}, "context": trace["context"]}
                        self.log("goal_route_learned", step=step, steps=len(pruned), reusable=False)
            else:
                pruned = prune_route(raw_route)
                if pruned:
                    self.state.setdefault("flow_candidates", {})[step] = {"recipe": {"route": pruned}, "context": trace["context"]}
                    self.log("goal_route_learned", step=step, steps=len(pruned), reusable=False)
        self.teach.discard(step)
        return self._already_satisfied(step, observation)

    def _replay_route(self, step, package, recipe, observation, postcondition, before_action, *, saved=None):
        trace = {"step": step, "context": self._context(observation), "route": []}
        self.state["exploration"] = trace
        try:
            for hop in recipe["route"]:
                if postcondition(observation):
                    self.state.pop("exploration", None)
                    return observation
                if observation.package != package or not guard_matches(hop["before"], observation):
                    raise LocateError("已保存路径的中间页面变化")
                observation, verified = self._replay_hop(step, package, hop, observation, postcondition,
                                                         before_action=before_action)
                if not verified:
                    remember_tail(trace, self.state, saved, observation)
                    raise LocateError("路径动作后的页面证据变化，停止剩余动作")
            deadline = time.monotonic() + 12
            while not postcondition(observation):
                if time.monotonic() >= deadline:
                    raise LocateError("路径结束后原目标未达成")
                time.sleep(.25)
                observation = self.observe()
                if observation.package != package:
                    raise LocateError("路径结束后离开目标应用")
            self.state.pop("exploration", None)
            return observation
        finally:
            if not trace.get("dispatched"):
                self.state.pop("inflight", None)
                if not trace["route"] and self.state.get("exploration") is trace:
                    self.state.pop("exploration", None)
                    self.save()

    def _refresh_waiting_scene(self, step, observation):
        """An unclaimed menu can change while paused. Never replace uncertain evidence."""
        pending = self.state.get("pending_request")
        if not pending or pending_action(self.state) or self.state.get("phase") == "submitting":
            return
        file = Path(pending)
        request = read_json(file)
        if (request["step"] != step or request.get("status") != "pending"
                or request.get("uncertain_send") or request.get("uncertain_action")
                or request.get("progress", {}).get("blocked") or progress.report(self.state, step)["blocked"]
                or (request.get("entry"), request.get("question_index")) != (self.state.get("entry"), self.state.get("index"))
                or not request.get("observation") or not request.get("candidates_sha256")):
            return
        personal = personal_screen(observation)
        if (not personal and not request.get("personal_screen")
                and (readonly_step(step) or controlled(step)
                     or request.get("readonly") and request.get("package") == observation.package)):
            return
        if (file.parent / "response.json").exists() and not personal:
            return  # A staged proposal has its own live preflight.
        old = load_observation(file.parent)
        if (bool(request.get("personal_screen")) == personal and old.package == observation.package
                and old.version == observation.version and old.logical_size == observation.logical_size
                and old.physical_size == observation.physical_size and page_guard(old) == page_guard(observation)):
            return
        with file_lock(file.parent / ".response.lock"):
            if (file.parent / "response.json").exists() and not personal:
                return
            _repair_scene(file.resolve(), request["sha256"])
            self.state.pop("last_pause", None)
            self._close_request(file, "screen_changed")
            self.log("waiting_scene_changed", step=step, personal_screen=personal)

    def _supersede_prior_step_request(self, current_step: str) -> None:
        old = self.state.get("pending_request")
        if not old:
            return
        req_path = Path(old)
        if not req_path.is_file():
            return
        prev = read_json(req_path)
        if prev.get("status") != "pending":
            return
        if (prev.get("entry"), prev.get("question_index")) != (self.state.get("entry"), self.state.get("index")):
            return
        prev_step = str(prev.get("step") or "")
        if not prev_step or prev_step == current_step:
            return
        if (prev.get("uncertain_send") or prev.get("uncertain_action") or prev_step.endswith(".send")
                or pending_action(self.state) or self.state.get("exploration")):
            return
        prev.update(status="superseded_by_progress", finished_at=time.time())
        write_json(req_path, prev)
        self.state.pop("pending_request", None)
        self.save()
        self.log("stale_step_request_superseded", previous_step=prev_step, current_step=current_step)

    def perform(self, step, goal, package, postcondition, *, defaults=(), hints=(), force=False, risk="tap",
                before_action=None, extend_if=None, after_hop=None):
        question_send = risk == "send" and step == str(self.state.get("entry")) + ".send" and "batch_id" in self.state
        original_check = postcondition
        def postcondition(current):
            if current.package != package or personal_screen(current):
                return False
            try:
                return original_check(current)
            except (ValueError, LocateError):
                return False
        self._supersede_prior_step_request(step)
        observation = self.observe()
        if observation.package != package:
            raise RuntimeError(f"步骤 {step} 要求前台 {package}，实际 {observation.package}")
        self._check_interrupt(step, goal, hints, observation)
        unconfirmed = pending_action(self.state)
        if unconfirmed and unconfirmed != step:
            # An adapter may check an earlier, already satisfied prerequisite.
            if not force and postcondition(observation):
                return observation
            raise RuntimeError("另一目标的动作结果未确认，不能切换或清除断点")
        self._refresh_waiting_scene(step, observation)
        if personal_screen(observation):
            self._request(step, goal, observation, hints, "当前为登录或验证页面，待恢复后只读核实原任务",
                          hand_back=True)
        if not force and postcondition(observation):
            return self._finish_exploration(step, observation)
        uncertain = unconfirmed == step
        if step in SPECIAL:
            flag = "search_dispatched" if step == NAME_SEARCH else "confirmation_dispatched"
            uncertain = uncertain or bool(active_task(self.state).get("direct_open", {}).get(flag))
        if uncertain and risk == "toggle" and step != CONFIRM_SESSION and self._toggle_reverted_to_before(step, observation):
            uncertain = False
        if uncertain and risk == "tap" and self._confirmed_session_menu(step, observation):
            self.teach.add(step)
            self._clear_inflight()
            self._close_request(self.state["pending_request"], "menu_opened")
            self.log("navigation_menu_confirmed", step=step, replayed=False)
            uncertain = False
        if uncertain and risk == "tap" and self._intercepted_opener(step, observation):
            # Retire only the intercepted hop. A fresh observation and a new
            # proposal are required before any action can be dispatched.
            self.teach.add(step)
            self._clear_inflight()
            self.state.pop("exploration")
            self._close_request(self.state["pending_request"], "notification_intercepted")
            self.log("notification_intercepted", step=step, replayed=False)
            uncertain = False
        readonly = readonly_step(step)
        if progress.report(self.state, step)["blocked"]:
            if progress.refresh(self.state, step, observation):
                if pending := self.state.get("pending_request"):
                    if read_json(Path(pending)).get("progress", {}).get("blocked"):
                        self._close_request(Path(pending), "progress_changed")
            else:
                readonly = True
        if not (readonly or uncertain or controlled(step) or step == RESTORE_ANSWER or self.state.get("pending_request")):
            cleared = self.clear_interrupts(observation, package, parent_step=step)
            if cleared.package != package:
                raise RuntimeError(f"步骤 {step} 要求前台 {package}，实际 {cleared.package}")
            self._check_interrupt(step, goal, hints, cleared)
            if cleared is not observation:
                observation = cleared
                if not force and postcondition(observation):
                    return self._finish_exploration(step, observation)
            if not force and risk == "tap" and self.state.get("exploration", {}).get("continuation"):
                observation = self._continue_route(step, package, observation, postcondition)
                if postcondition(observation):
                    return self._finish_exploration(step, observation)
        tried: set[tuple[str, int]] = set()

        def pick_candidate(current_obs):
            if readonly or self.state.get("pending_request") or self.state.get("exploration") or step in self.teach or uncertain:
                return None, "builtin", None, None
            pending_pb = self.state.get("playbook_candidates", {}).get(step)
            saved_pbs = self._saved_playbooks(step, current_obs) if risk != "send" else []
            pending = self.state.get("flow_candidates", {}).get(step)
            records = (
                ([{"_kind": "playbook_candidate", **pending_pb}]
                 if pending_pb and risk != "send" and pending_pb["context"] == self._context(current_obs) else [])
                + [{"_kind": "playbook", **pb} for pb in saved_pbs]
                + ([pending] if pending and pending["context"] == self._context(current_obs) else [])
                + self._saved(step, current_obs)
            )
            resolved_defaults = defaults(current_obs) if callable(defaults) else defaults
            for idx, record in enumerate([*records, *({"recipe": r} for r in resolved_defaults)]):
                if record.get("_kind") == "playbook":
                    candidate_source = "playbook"
                    token = ("playbook", record["id"])
                elif record.get("_kind") == "playbook_candidate":
                    candidate_source = "candidate"
                    token = ("playbook_candidate", record["id"])
                else:
                    candidate_source = "saved" if "revision" in record else "candidate" if record is pending else "builtin"
                    token = (candidate_source, record["revision"] if candidate_source == "saved" else idx)
                if token in tried:
                    continue
                tried.add(token)
                candidate = record["recipe"]
                try:
                    validate_recipe(candidate)
                    if "route" in candidate:
                        if risk == "send" or step in SPECIAL or not guard_matches(candidate["route"][0]["before"], current_obs):
                            continue
                        first_hop = candidate["route"][0]["action"]
                        if first_hop["type"] == "tap" or "target" in first_hop:
                            locate(first_hop["target"], current_obs, self.store.assets)
                        return candidate, candidate_source, (record if candidate_source in {"saved", "playbook"} else None), None
                    first = candidate["actions"][0]
                    if first["type"] == "tap" or "target" in first:
                        locate(first["target"], current_obs, self.store.assets)
                    return (candidate, candidate_source,
                            record if candidate_source == "saved" else None,
                            record.get("request") if candidate_source == "candidate" else None)
                except (LocateError, ValueError, OSError):
                    if candidate_source == "saved":
                        self.store.invalidate(package, step, "缓存规则不能唯一定位", record["revision"], current_obs.version)
                    elif candidate_source == "playbook":
                        self._playbooks().invalidate(package, step, "快路径 Playbook 不能唯一定位", record["id"], current_obs.version)
                    continue
            return None, "builtin", None, None

        recipe, source, learned, request_file = pick_candidate(observation)
        max_auto_attempts = 3
        auto_attempts, agent_attempts = 0, 0
        while True:
            action_before = None
            action_dispatched = False
            verified_timeout = False
            ticket = None
            if recipe is None:
                if agent_attempts >= 3:
                    break
                uncertain_reason = (
                    "上次发送结果不确定，仅允许只读确认，不重放"
                    if uncertain and risk == "send"
                    else "上次动作结果不确定，仅允许只读确认，不自动重放"
                    if uncertain
                    else "当前规则不能唯一定位或后置检查失败"
                )
                try:
                    recipe, observation, request_file = self._request(
                        step, goal, observation, hints, uncertain_reason,
                        uncertain_send=uncertain and risk == "send",
                        uncertain_action=uncertain and risk != "send",
                        postcondition=None if force else postcondition,
                    )
                except StepSatisfied as done:
                    return self._finish_exploration(step, done.observation)
                source = "agent"
                agent_attempts += 1
            else:
                auto_attempts += 1
            if "perception" in recipe:
                self._accept_perception(recipe, observation, request_file)
                return self.perform(step, goal, package, postcondition, defaults=defaults, hints=hints, force=force, risk=risk, before_action=before_action, extend_if=extend_if)
            if "profile" in recipe:
                self._accept_profile(recipe, observation, request_file)
                return self.perform(step, goal, package, postcondition, defaults=defaults, hints=hints, force=force, risk=risk, before_action=before_action, extend_if=extend_if)
            if recipe.get("explore") or recipe.get("transient") or (self.state.get("exploration") and "actions" in recipe):
                if risk == "send" or step in SPECIAL:
                    raise LocateError("发送步骤不允许探索")
                if len(recipe["actions"]) != 1:
                    raise LocateError("逐步探索需要一次一个动作")
                return self._explore(step, goal, package, postcondition, recipe, observation, request_file,
                                     before_action=before_action, after_hop=after_hop)
            self.log("step_started", step=step, source=source, revision=(learned or {}).get("revision"))
            rule_context = observation
            try:
                if "route" in recipe:
                    observation = self._replay_route(step, package, recipe, observation, postcondition, before_action,
                                                     saved=learned if source == "saved" and risk == "tap" and not force else None)
                    if source == "saved" and learned:
                        self._used(step, learned["revision"], rule_context)
                    elif source == "playbook" and learned:
                        self._used_playbook(step, learned["id"], rule_context)
                        self.log("playbook_reused", step=step, playbook_id=learned["id"])
                    return self._already_satisfied(step, observation)
                if risk in {"send", "toggle"} and (len(recipe["actions"]) != 1 or recipe["actions"][0]["type"] != "tap"):
                    raise LocateError("发送/切换步骤仅接受一次点击，不允许复合动作")
                for action_index, action in enumerate(recipe["actions"]):
                    if action_index:
                        observation = self.observe()
                    if observation.package != package:
                        raise LocateError("修复动作前前台应用改变")
                    if action["type"] == "tap" or "target" in action:
                        point = locate(action["target"], observation, self.store.assets)
                    action_before = observation
                    inflight_info = {"step": step, "risk": risk, "before": time.time()}
                    if question_send or step in SPECIAL:
                        current = before_action()
                        if (current.package != package or current.activity != observation.activity
                                or current.logical_size != observation.logical_size
                                or current.physical_size != observation.physical_size
                                or locate(action["target"], current, self.store.assets) != point):
                            raise LocateError("发送控件或窗口已变化")
                        if step in SPECIAL:
                            guard_dispatch(step, point, current, self.state, self.store.assets)
                            direct_open = active_task(self.state)["direct_open"]
                            if direct_open.get(flag) or self.state.get("mode") == "current":
                                raise ValueError("搜索或新会话确认不能重复派发")
                            direct_open[flag] = True
                            self.state["inflight"] = {**inflight_info, "purpose": step}
                            self.save()
                            action_dispatched = True
                            self.device.tap(point, expected_package=package)
                        else:
                            action_dispatched = True
                            self.dispatch_question(active_task(self.state), current, point)
                    else:
                        def dispatching():
                            nonlocal action_dispatched, action_before, ticket
                            if before_action is not None and action_index == 0:
                                current = before_action()
                                if risk == "toggle" and current is not None:
                                    # The body can finish loading between selection and preflight.
                                    # Recheck the same control, then persist the frame we will act on.
                                    relocated = locate(action["target"], current, self.store.assets)
                                    ocr_jitter_ok = (
                                        action.get("target", {}).get("kind") == "ocr"
                                        and abs(relocated[0] - point[0]) <= 6.0
                                        and abs(relocated[1] - point[1]) <= 6.0
                                    )
                                    if (self._context(current) != self._context(observation)
                                            or current.physical_size != observation.physical_size
                                            or (relocated != point and not ocr_jitter_ok)):
                                        raise LocateError("点击前控件或窗口已变化")
                                    guard_navigation(action, relocated, current, self.state, exploration=source != "builtin")
                                    action_before = current
                            if risk == "toggle":
                                inflight_info.update(before=time.time(), activity=action_before.activity,
                                                     version=action_before.version, logical_size=list(action_before.logical_size))
                                snap = self._save_toggle_before_snapshot(action_before)
                                if snap:
                                    inflight_info.update(before_snapshot=snap, package=action_before.package,
                                                         physical_size=list(action_before.physical_size),
                                                         before_sha256=hashlib.sha256(action_before.png).hexdigest())
                            if source == "agent" and risk == "tap":
                                ticket = progress.begin(self.state, step, observation)
                            self.state["inflight"] = inflight_info
                            self.save()
                            action_dispatched = True

                        self._act(action, observation, package, exploration=source != "builtin" and risk != "send",
                                  before_dispatch=dispatching)
                    time.sleep(.35)
                deadline = time.monotonic() + 12
                deadline_extended = False
                while True:
                    observation = self.observe()
                    if observation.package == package and (verified := postcondition(observation)):
                        if question_send and verified is not True:
                            observation = verified
                        break
                    if time.monotonic() >= deadline:
                        if not deadline_extended and callable(extend_if) and observation.package == package:
                            try:
                                should_extend = bool(extend_if(observation))
                            except Exception:
                                should_extend = False
                            if should_extend:
                                deadline_extended = True
                                deadline = time.monotonic() + 12
                                self.log("step_wait_extended", step=step)
                                time.sleep(.25)
                                continue
                        verified_timeout = observation.package == package
                        raise LocateError("动作后目标页面/状态未通过验证")
                    time.sleep(.25)
                if question_send:
                    self.confirm_question(active_task(self.state), observation)
                if ticket:
                    progress.finish(self.state, step, ticket, observation)
                progress.completed(self.state, step)
                deferred = source not in {"saved", "builtin"} and ("tasks" in self.state or step.startswith("capture."))
                if deferred:
                    self.state.setdefault("flow_candidates", {})[step] = {
                        "recipe": recipe, "context": self._context(rule_context), "request": str(request_file) if request_file else None}
                    self.log("capture_method_candidate" if step.startswith("capture.") else "flow_rule_candidate",
                             step=step, reusable=False)
                elif source not in {"saved", "builtin"}:
                    self.store.promote(package, step, recipe, rule_context, source)
                    self.log("rule_promoted", step=step, source=source)
                elif learned:
                    self._used(step, learned["revision"], rule_context)
                if request_file:
                    request = read_json(request_file)
                    request.update(status="candidate" if deferred else "verified", finished_at=time.time())
                    write_json(request_file, request)
                self._clear_inflight()
                self.state.pop("pending_request", None)
                if source == "candidate" and not deferred:
                    self.state.get("flow_candidates", {}).pop(step, None)
                self.teach.discard(step)
                self.state["status"] = "running"
                self.save()
                self.log("step_verified", step=step, source=source)
                return observation
            except NeedsRepair:
                raise
            except (LocateError, RuntimeError, OSError) as error:
                if ticket and verified_timeout:
                    progress.finish(self.state, step, ticket, observation)
                if (not action_dispatched and not self.state.get("exploration", {}).get("dispatched")
                        or risk == "tap" and verified_timeout):
                    self._clear_inflight()
                self.log("step_failed", step=step, source=source, error=str(error))
                if source == "saved":
                    self.store.invalidate(package, step, str(error), learned["revision"], rule_context.version)
                elif source == "playbook" and learned:
                    self._playbooks().invalidate(package, step, str(error), learned["id"], rule_context.version)
                if request_file:
                    request = read_json(request_file)
                    request.update(status="rejected", error=str(error))
                    write_json(request_file, request)
                self.state.pop("pending_request", None)
                self.save()
                observation = self.observe()
                if risk == "toggle" and verified_timeout and action_before is not None and step != CONFIRM_SESSION:
                    w, h = action_before.physical_size
                    region = [0, h * .10, w, h * .88]
                    same_frame = (
                        observation.package == action_before.package
                        and observation.physical_size == action_before.physical_size
                    )
                    inert = same_frame and stable(crop(action_before.png, region), crop(observation.png, region))
                    if not inert and same_frame and callable(getattr(self.device, "_observe_once", None)):
                        # Allow transient tap ripples / toasts to settle before locking uncertain_action.
                        time.sleep(.35)
                        observation = self.observe()
                        same_frame = (
                            observation.package == action_before.package
                            and observation.physical_size == action_before.physical_size
                        )
                        inert = same_frame and stable(crop(action_before.png, region), crop(observation.png, region))
                    if inert:
                        # A full verification timeout with an unchanged panel proves this target was inert.
                        self._clear_inflight()
                        self.save()
                        self.log("toggle_no_effect_confirmed", step=step)
                if pending_action(self.state) == step:
                    self._request(step, goal, observation, hints, "动作可能已执行，仅允许只读确认，不重放",
                                  uncertain_send=risk == "send", uncertain_action=risk != "send")
                if (source in {"saved", "playbook", "candidate", "builtin"} and auto_attempts < max_auto_attempts
                        and risk != "send" and observation.package == package
                        and not self.state.get("inflight") and not self.state.get("exploration")):
                    if not action_dispatched and source == "builtin" and "控件或窗口已变化" in str(error):
                        tried = {tok for tok in tried if tok[0] != "builtin"}
                    recipe, source, learned, request_file = pick_candidate(observation)
                else:
                    recipe = None
        raise RuntimeError(f"步骤 {step} 的恢复次数已耗尽")
