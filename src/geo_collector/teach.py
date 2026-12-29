"""Agent-driven teaching: one observed device action per CLI call, no request ping-pong.

`run`/`resume` still stop with exit code 20 and a request.json when no rule fits.
Instead of answering that request with a single-action plan and resuming for
every step, the Agent drives the phone with `geo-collect teach <run> tap|swipe|back`
while the CLI records each hop with page evidence into the same `exploration`
checkpoint that `resume` already understands. When the goal is reached, `resume`
verifies it, keeps the route as a candidate and commits it once the question
passes acceptance. Sends, purchases and deletions stay forbidden here.
"""
from __future__ import annotations

from pathlib import Path
import re
import time

from . import progress
from .actions import controlled
from .evidence import Proven, assess, bind_verified
from .goals import RESTORE_ANSWER, ROLES
from .platforms import PACKAGES, PLATFORMS
from .platforms.common import edit
from .recovery import StepEngine, save_observation
from .recovery_policy import pending_view, readonly_step
from .restore import require_restore_record, restored_answer
from .rules import UI_LABELS, LocateError, infer_target, present, validate_recipe
from .storage import file_lock, read_json
from .tasks import active_task, intervention, require_unclaimed, save_run
from .triage import personal_screen


NODE_ATTRS = {"text", "description", "resource_id", "class_name"}


def parse_target(node=None, ocr=None, region=None, offset=None):
    if bool(node) == bool(ocr):
        raise ValueError("定位需要 --node attr=value 或 --ocr pattern 之一")
    if node:
        attr, separator, value = node.partition("=")
        if not separator or attr not in NODE_ATTRS or not value:
            raise ValueError("--node 格式为 attr=value，attr 取 text/description/resource_id/class_name")
        target = {"kind": "node", "attr": attr, "value": value}
    else:
        target = {"kind": "ocr", "pattern": ocr}
    if region:
        target["region"] = [float(v) for v in region]
    if offset:
        target["offset"] = [float(v) for v in offset]
    validate_recipe({"actions": [{"type": "tap", "target": target}]})
    return target


def summarize(observation, limit=60):
    """Compact page inventory for the Agent; the PNG/XML remain the full record."""
    rows = []
    lw, lh = observation.logical_size
    screen_area = max(1, lw * lh)
    for node in observation.nodes:
        if node.get("package", "") not in ("", observation.package):
            continue
        label = node.get("text") or node.get("description") or ""
        if not (label or node.get("resource_id")):
            continue
        bounds = node["bounds"]
        compact = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) < screen_area * .25
        semantic_control = compact and (label in UI_LABELS or bool(node.get("description") and len(label) <= 32))
        if not (node.get("clickable") or node.get("scrollable") or node.get("focused")
                or node.get("class_name", "").endswith(("EditText", "Button")) or semantic_control):
            continue
        rows.append({"text": node.get("text", "")[:60], "description": node.get("description", "")[:60],
                     "resource_id": node.get("resource_id", ""), "class": node.get("class_name", "").rsplit(".", 1)[-1],
                     "bounds": list(bounds), "clickable": bool(node.get("clickable")), "focused": bool(node.get("focused"))})
    texts = [{"text": line["text"][:80], "bounds": list(line["bounds"])} for line in observation.texts if line.get("confidence", 0) >= .78]
    return {"package": observation.package, "activity": observation.activity, "version": observation.version,
            "logical_size": list(observation.logical_size), "physical_size": list(observation.physical_size),
            "controls": rows[:limit], "controls_total": len(rows), "ocr": texts[:limit], "ocr_total": len(texts)}


def goal_check(step, task, run_directory=None):
    """Best-effort postcondition for a teaching status; `resume` is the real acceptance."""
    from . import capture
    entry = task["entry"] if task else None
    platform = PLATFORMS.get(entry)
    question = task["text"] if task else ""
    if step == RESTORE_ANSWER and task and platform:
        return lambda o: restored_answer(o, task)
    if step in getattr(platform, "SESSION_ROLES", {}):
        return lambda o: isinstance(assess(step, o, task, run_directory=run_directory), Proven)
    if platform is not None and callable(check_goal := getattr(platform, "goal_check", None)):
        check = check_goal(step, task)
        if check is not None:
            return check

    def viewport_of(observation):
        try:
            return capture.answer_viewport(observation)
        except capture.CaptureError:
            return None

    checks = {
        "xiaohe.new_session": lambda o: PLATFORMS["xiaohe"].clean_session(o),
        "products.close": lambda o: capture.drawer_state(o) is None,
        "capture.answer_page": capture.answer_page_ready,
        "capture.close_existing_products": lambda o: capture.drawer_state(o) is None and viewport_of(o) is not None,
        "network.retry": lambda o: not capture.network_error_visible(o),
        "overlay.dismiss": lambda o: not capture.guide_visible(o) and viewport_of(o) is not None,
        "capture.question_top": lambda o: (lambda v: bool(v and (b := capture.question_bubble(o, question, v))
                                                          and (b["bounds"][1] - v[1]) / (v[3] - v[1]) <= .20))(viewport_of(o)),
        "citation.expand": lambda o: (lambda v: bool(v and capture.citation_state(o, v)["expanded"]))(viewport_of(o)),
        "products.open": lambda o: capture.drawer_state(o) is not None,
        "products.expand": lambda o: bool((capture.drawer_state(o) or {}).get("expanded")),
    }
    if step and step.endswith(".focus_input") and entry:
        return lambda o: edit(o, entry, focused=True) is not None
    if step and step.endswith(".input_question") and entry and platform is not None:
        def _input_matched(o):
            if o.package != PACKAGES.get(entry):
                return False
            field = edit(o, entry, focused=True)
            if field is None and getattr(platform, "ALLOW_UNFOCUSED_SEND_READBACK", False):
                field = edit(o, entry, focused=False)
            return bool(field is not None and str(field.get("text", "")) == question)

        return _input_matched
    if platform is not None and platform.REENTER_SUPPORTED:
        if step == entry + ".open_search":
            return lambda o: edit(o, entry) is not None
        if step == entry + ".close_miniapp":
            return lambda o: platform.search_results_ready(o, question)
    if step in checks:
        return checks[step]
    if platform is not None and step == platform.ENTRY_STEP:
        return platform.answer_ready
    return None


class TeachSession:
    def __init__(self, device, store, run_dir, state):
        self.device, self.store = device, store
        self.run_dir, self.state = Path(run_dir).resolve(), state
        self.engine = StepEngine(device, store, self.run_dir, state, teach=state.get("teach", []))
        self.task = active_task(state) if state.get("tasks") else None
        if self.task is not None:
            state.setdefault("entry", self.task["entry"])
            state.setdefault("index", self.task["index"])
        self.package = PACKAGES.get(self.task["entry"]) if self.task else None

    # -- request / checkpoint helpers -------------------------------------------------
    def request(self):
        pending = self.state.get("pending_request")
        if not pending or not Path(pending).exists():
            return None, None
        return Path(pending), pending_view(read_json(Path(pending)), pending, self.state)

    def _scene(self, label, observation):
        directory = self.run_dir / "调试产物" / "teach"
        directory.mkdir(parents=True, exist_ok=True)
        ordinal = len([p for p in directory.iterdir() if p.is_dir()]) + 1
        target = directory / f"{ordinal:03d}-{label}"
        save_observation(target, observation)
        return str(target)

    def _observe(self):
        observation = self.engine.observe()
        if self.package and observation.package != self.package:
            raise RuntimeError(f"前台应用是 {observation.package}，本题需要 {self.package}；可用 `teach launch` 拉回前台")
        return observation

    def _step(self):
        _, request = self.request()
        if request:
            return request["step"]
        trace = self.state.get("exploration")
        if trace:
            return trace["step"]
        if self.task and self.task.get("phase") == "input" and self.task.get("draft_ready"):
            return self.task["entry"] + ".before_send"
        return None

    def _guard_actions(self, request, *, require_goal=True):
        require_unclaimed(self.state)
        if (self.state.get("inflight") or self.state.get("exploration", {}).get("dispatched")
                or (request and (request.get("uncertain_send") or request.get("uncertain_action")))):
            raise ValueError("上一个动作结果不确定：先 resume 做只读确认，不能继续操作")
        if request is None:
            if require_goal and not self.state.get("exploration"):
                raise ValueError("没有待修复请求或进行中的探索；先运行 run/resume 直到退出码 20，或使用 teach interrupt/perception")
            return
        step = request["step"]
        if request.get("readonly") or readonly_step(step):
            raise ValueError("该请求是只读完整性复查：只能 teach perception、resume 或 recover，不能移动页面")
        if controlled(step) or step == "page.perception":
            raise ValueError("发送步骤和页面识别请求不接受探索动作")
        if request.get("progress", {}).get("blocked"):
            raise ValueError("探索无进展或页面循环，请先 resume 重新检查")
        if "allowed_resolutions" in request and "teach.explore" not in request["allowed_resolutions"]:
            raise ValueError("当前请求不允许探索")

    def status(self, *, observe=True):
        file, request = self.request()
        trace = self.state.get("exploration") or {}
        observation = self.engine.observe() if observe else None
        expected = self.package or trace.get("context", {}).get("package") or (request or {}).get("package")
        foreign = observation and expected and observation.package != expected
        personal = observation and personal_screen(observation)
        if request:
            if observation:
                request = pending_view({**request, "personal_screen": personal or request.get("personal_screen")},
                                       file, self.state, package=observation.package)
            if foreign or personal or (expected and request.get("package") != expected) or request.get("personal_screen"):
                request = {**request, "screenshot": None, "observation": None}
        result = {"run_directory": str(self.run_dir), "status": self.state.get("status"),
                  "revision": self.state.get("revision", 0),
                  "task": {k: self.task.get(k) for k in ("entry", "index", "text", "phase", "status")} if self.task else None,
                  "request": {k: request.get(k) for k in ("request_id", "step", "goal", "reason", "objective", "missing_evidence",
                                                          "allowed_resolutions", "checkpoint", "readonly", "uncertain_send",
                                                          "uncertain_action", "screenshot", "observation")} if request else None,
                  "exploration": {"step": trace.get("step"), "steps": len(trace.get("route", [])),
                                  "dispatched": bool(trace.get("dispatched"))} if trace else None}
        if foreign or personal:
            result["goal_check"] = False
            result["next"] = "恢复原应用后用 resume 复核原目标，禁止在无关页面操作"
            if foreign:
                result["foreground_mismatch"] = f"前台应用是 {observation.package}，本题需要 {expected}"
            else:
                result["personal_screen"] = True
            return result
        if observation:
            result["scene"] = self._scene("status", observation)
            result["page"] = summarize(observation)
            step = self._step()
            check = goal_check(step, self.task, self.run_dir) if step else None
            if check is None:
                result["goal_check"] = "unavailable" if step else None
            else:
                try:
                    result["goal_check"] = bool(check(observation))
                except Exception as error:  # noqa: BLE001 - diagnostics only
                    result["goal_check"] = f"error: {error}"
        if request and request.get("response_pending"):
            result["next"] = "修复方案已提交，请 resume 核验"
        elif (self.state.get("inflight") or trace.get("dispatched")
                or request and (request.get("uncertain_send") or request.get("uncertain_action"))):
            result["next"] = "动作结果待核实，请只读 resume，禁止重放"
            if result.get("request") and not request.get("uncertain_action"):
                result["request"].update(readonly=True, allowed_resolutions=["resume"])
        elif result.get("goal_check") is True:
            result["next"] = "目标已满足，请 resume 验收"
        elif request and (request.get("readonly") or controlled(request["step"])):
            result["next"] = "仅按 allowed_resolutions 提交识别或定位方案，或 resume 复核"
        else:
            result["next"] = "根据新现场和当前权限逐步探索或绑定页面角色"
        return result


    # -- exploration actions ----------------------------------------------------------
    def act(self, action, *, validate_observation=None, transient=False):
        file, request = self.request()
        self._guard_actions(request)
        step = request["step"] if request else self.state["exploration"]["step"]
        if step == RESTORE_ANSWER:
            require_restore_record(self.run_dir, self.state, self.task)
            transient = True
        validate_recipe({"actions": [action], **({"transient": True} if transient else {"explore": True})})
        package = request["package"] if request else self.state["exploration"]["context"]["package"]
        observation = self._observe()
        if validate_observation is not None:
            validate_observation(observation)
        if observation.package != package:
            raise RuntimeError("前台应用与请求不一致")
        try:
            after, count = self.engine.navigate_hop(step, package, action, observation, file, transient=transient)
        except Exception as error:
            if self.state.get("exploration", {}).get("dispatched"):
                self.engine.log("teach_action_failed", step=step, error=str(error))
            raise
        result = {"action": action, "before": self._scene("before", observation),
                  "revision": self.state.get("revision", 0),
                  "progress": progress.report(self.state, step)}
        if personal_screen(after):
            self.engine.log("teach_personal_screen", step=step)
            return {**result, "personal_screen": True, "recorded": False, "goal_check": False,
                    "route_steps": count, "transient": transient,
                    "next": "当前为登录或验证页面，暂停教学，恢复后用 resume 核验原任务"}
        check = goal_check(step, self.task, self.run_dir)
        satisfied = None
        if check is not None:
            try:
                satisfied = bool(check(after))
            except Exception:  # noqa: BLE001
                satisfied = None
        if transient:
            self.engine.log("teach_transient_action", step=step, goal_satisfied=satisfied)
        else:
            self.engine.log("teach_action", step=step, ordinal=count, goal_satisfied=satisfied)
        result.update(after=self._scene("after", after), recorded=not transient, transient=transient,
                      route_steps=count, page=summarize(after),
                      goal_check=satisfied if check is not None else "unavailable",
                      next=("goal reached: run `geo-collect resume` to verify and record the route" if satisfied
                            else "inspect the new scene and submit the next single action, or `resume` to let the run re-check"))
        if result["progress"]["blocked"] and not satisfied:
            result["next"] = "探索停滞或达到上限，请 resume 只读验收，查看缺失证据"
        return result

    def launch(self):
        if self.package is None:
            raise ValueError("没有当前题目，无法确定目标应用")
        current = self.device.foreground()[0]
        if current == self.package:
            return {"launched": False, "package": self.package}
        self._guard_actions(self.request()[1], require_goal=False)
        if self.state.get("mode") == "current" or self.state.get("products_resume"):
            raise ValueError("当前回答模式和药品终止阶段不允许切换应用")
        self.device.launch(self.package, restart=False)
        intervention(self.state)
        self.engine.save()
        self.engine.log("teach_launch", package=self.package, restart=False)
        observed = self.engine.observe()
        if observed.package != self.package or personal_screen(observed):
            return {"launched": True, "package": self.package, "next": "前台尚未就绪，先用 teach status 核验"}
        return {"launched": True, "package": self.package, "page": summarize(observed)}

    # -- perception and interrupts ----------------------------------------------------
    def perception(self, role, target, *, validate_observation=None):
        require_unclaimed(self.state)
        if role not in ROLES:
            raise ValueError(f"未知页面角色 {role}；可选：{sorted(ROLES)}")
        plan = {"perception": {role: target}}
        file, request = self.request()
        if "batch_id" in self.state and not self._step():
            raise ValueError("没有待确认的目标，不能绑定页面角色")
        if self.state.get("inflight") or self.state.get("exploration", {}).get("dispatched"):
            raise ValueError("操作结果不确定，必须先只读确认")
        if request and (request.get("uncertain_send") or request.get("uncertain_action")):
            raise ValueError("操作结果不确定，必须先只读确认")
        if request and request["step"].endswith(".results_ready"):
            raise ValueError("首屏加载检查只允许 resume 只读确认，不能修改页面角色")
        observation = self._observe()
        if validate_observation is not None:
            validate_observation(observation)
        if request and "allowed_resolutions" in request and "repair.perception" not in request["allowed_resolutions"]:
            raise ValueError("当前请求不允许修改页面角色")
        bind_verified(plan, observation, self.task or {}, self._step(), self.run_dir)
        key = "perception." + role
        self.state.setdefault("flow_candidates", {})[key] = {
            "recipe": plan, "context": self.engine._context(observation), "request": str(file) if file else None}
        intervention(self.state)
        if file and request.get("status") == "pending" and ("batch_id" in self.state
                                                             or request["step"] == "page.perception" or readonly_step(request["step"])
                                                             or request["step"].startswith("perception.")):
            self.engine._close_request(file, "candidate")
        self.engine.teach.discard("page.perception")
        if self.task:
            self.engine.teach.discard("page.perception." + self.task["entry"])
        self.engine.save()
        self.engine.log("page_roles_learned", roles=[role], reusable=False)
        return {"role": role, "target": target, "bound": True, "scene": self._scene("perception", observation),
                "revision": self.state.get("revision", 0),
                "next": "run `geo-collect resume`; the role is committed only after the whole question passes"}

    def interrupt(self, name, detect, actions, package=None, *, validate_observation=None):
        file, request = self.request()
        staged = "batch_id" in self.state
        self._guard_actions(request, require_goal=staged)
        if self._step() == RESTORE_ANSWER:
            raise ValueError("找回对话只允许单次临时动作，不能保存历史记录规则")
        if not re.fullmatch(r"[a-z0-9_]{2,40}", name):
            raise ValueError("中断名称仅允许小写字母、数字和下划线")
        package = package or self.package
        if self.package and package != self.package:
            raise ValueError("中断规则不能切换当前任务的入口")
        if package is None:
            raise ValueError("请通过 --entry 指定目标应用")
        recipe = validate_recipe({"interrupt": {"detect": detect, "actions": actions}})
        observation = self.engine.observe()
        if validate_observation is not None:
            validate_observation(observation)
        if observation.package != package:
            raise RuntimeError(f"前台应用是 {observation.package}，中断规则属于 {package}")
        if not present(detect, observation):
            raise LocateError("当前页面看不到该中断的检测目标，不能凭空保存")
        before = observation
        if staged and len(actions) != 1:
            raise ValueError("中断教学每次只接受一个已观察到的动作")
        for index, action in enumerate(actions):
            if staged:
                after, _ = self.engine.navigate_hop(self._step(), package, action, observation, None, transient=True)
                break
            if index:
                observation = self.engine.observe()
                if observation.package != package:
                    raise RuntimeError("关闭中断期间前台应用改变")
            self.engine._act(action, observation, package, exploration=True)
            time.sleep(.35)
        if not staged:
            after = self.engine.observe()
        if after.package != package or personal_screen(after) or present(detect, after):
            raise LocateError("动作后中断目标仍然可见，未保存规则")
        step = "interrupt." + name
        if staged:
            self.state.setdefault("flow_candidates", {})[step] = {
                "recipe": recipe, "context": self.engine._context(before), "request": str(file) if file else None}
            if file:
                self.engine._close_request(file, "candidate")
        else:
            self.store.promote(package, step, recipe, before, "agent")
        self.engine.log("interrupt_rule_candidate" if staged else "interrupt_rule_promoted", step=step)
        self.engine.save()
        return {"step": step, "promoted": not staged, "before": self._scene("interrupt-before", before),
                "after": self._scene("interrupt-after", after)}

    def lesson(self, *, note, strategy="note", match_texts=(), role=None, immediate=False, source="user"):
        return record_run_lesson(
            self.run_dir,
            store=self.store,
            state=self.state,
            note=note,
            strategy=strategy,
            match_texts=match_texts,
            role=role,
            immediate=immediate,
            source=source,
        )


def record_run_lesson(run_dir, *, store=None, state=None, note, strategy="note", match_texts=(), role=None,
                      immediate=False, source="user", revision=None):
    """Stage or promote a troubleshooting lesson bound to a paused run's scene (offline)."""
    from .lessons import LessonStore, lesson_id, validate_lesson
    from .storage import event

    run_dir = Path(run_dir).resolve()
    if state is None:
        with file_lock(run_dir / "调试产物" / "batch.lock"):
            state = read_json(run_dir / "调试产物" / "run.json")
            return record_run_lesson(run_dir, store=store, state=state, note=note, strategy=strategy,
                                     match_texts=match_texts, role=role, immediate=immediate, source=source,
                                     revision=revision)
    if revision is not None and state.get("revision", 0) != revision:
        raise ValueError("断点修订已变化，不能记录其他现场的经验")
    rule_root = Path(store.root) if store is not None else Path(state.get("rule_root") or ".geo-collector").resolve()
    pending = state.get("pending_request")
    request = read_json(Path(pending)) if pending and Path(pending).exists() else {}
    task = active_task(state)
    if not request and not state.get("exploration"):
        raise ValueError("需要当前题目暂停或探索的现场才能记录经验")
    entry = str(request.get("entry") or (task or {}).get("entry") or state.get("entry") or "")
    package = str(request.get("package") or PACKAGES.get(entry, ""))
    step = str(request.get("step") or state.get("exploration", {}).get("step") or "")
    activity = ""
    obs_path = request.get("observation")
    if obs_path and Path(obs_path).is_file():
        obs = read_json(Path(obs_path))
        activity = str(obs.get("activity") or "")
        package = package or str(obs.get("package") or "")
    elif state.get("exploration", {}).get("context"):
        ctx = state["exploration"]["context"]
        activity = str(ctx.get("activity") or "")
        package = package or str(ctx.get("package") or "")
    spec = validate_lesson({
        "entry": entry,
        "package": package,
        "step": step,
        "activity": activity,
        "match_texts": list(match_texts),
        "strategy": strategy,
        "role": role,
        "note": note,
        "source": source,
    })
    log_file = run_dir / "调试产物" / "events.jsonl"
    if immediate or spec["strategy"] == "ask_user":
        saved = LessonStore(rule_root).add(spec)
        event(log_file, "lesson_promoted", entry=entry, question_index=state.get("index"),
              lesson_id=saved["id"], strategy=saved["strategy"], immediate=True)
        return {"lesson": saved, "staged": False, "promoted": True}
    ident = lesson_id(spec)
    candidates = state.setdefault("lesson_candidates", [])
    candidates[:] = [item for item in candidates if lesson_id(item) != ident]
    candidates.append(spec)
    intervention(state)
    save_run(run_dir, state)
    event(log_file, "lesson_staged", entry=entry, question_index=state.get("index"),
          lesson_id=ident, strategy=spec["strategy"])
    return {"lesson": {"id": ident, **spec}, "staged": True, "promoted": False,
            "next": "run `geo-collect resume`; the lesson is promoted once the question passes acceptance"}


def list_cases(run_dir):
    """Everything an Agent needs to pick up a stopped run, in one listing."""
    run_dir = Path(run_dir).resolve()
    state = read_json(run_dir / "调试产物" / "run.json")
    pending = state.get("pending_request")
    requests = []
    for file in sorted((run_dir / "调试产物" / "repairs").glob("*/request.json")):
        request = read_json(file)
        requests.append({"request": str(file), "step": request.get("step"), "status": request.get("status"),
                         "entry": request.get("entry"), "question_index": request.get("question_index"),
                         "reason": request.get("reason"), "objective": (request.get("objective") or {}).get("id"),
                         "allowed_resolutions": request.get("allowed_resolutions"), "pending": str(file) == pending})
    failures = []
    for file in sorted((run_dir / "调试产物").glob("*/*/failure.json")):
        failure = read_json(file)
        failures.append({"failure": str(file), "entry": failure.get("entry"), "index": failure.get("index"),
                         "phase": failure.get("phase"), "type": failure.get("type"), "error": failure.get("error")})
    tasks = [{k: task.get(k) for k in ("entry", "index", "status", "phase", "outcome")} for task in state.get("tasks", [])]
    trace = state.get("exploration") or {}
    return {"run_directory": str(run_dir), "status": state.get("status"), "tasks": tasks,
            "pending_request": pending, "exploration": {"step": trace.get("step"), "steps": len(trace.get("route", []))} if trace else None,
            "requests": requests, "failures": failures,
            "agent_requests": state.get("agent_requests", 0), "recovery_actions": len(state.get("recovery_actions", []))}


def teach(device, store, run_dir, args, *, state=None):
    run_dir = Path(run_dir).resolve()
    if state is None:
        state = read_json(run_dir / "调试产物" / "run.json")
    if state.get("serial") and state["serial"] != device.serial:
        raise ValueError("不能在另一台手机上教学当前批次")
    session = TeachSession(device, store, run_dir, state)
    action = args.teach_action
    transient = bool(getattr(args, "transient", False))
    if action == "status" or action == "observe":
        return session.status()
    if action == "launch":
        return session.launch()
    if action == "tap":
        point = getattr(args, "point", None)
        if point is not None:
            if args.node or args.ocr or args.region or args.offset:
                raise ValueError("--point 不能与 --node/--ocr/--region/--offset 同时使用")
            obs = session._observe()
            _, req = session.request()
            target = infer_target(obs, point, store.assets, (req or {}).get("hints", ()))
        else:
            target = parse_target(args.node, args.ocr, args.region, args.offset)
        return session.act({"type": "tap", "target": target}, transient=transient)
    if action == "back":
        return session.act({"type": "back"}, transient=transient)
    if action == "swipe":
        step = {"type": "swipe", "direction": args.direction}
        if args.distance is not None:
            step["distance_fraction"] = args.distance
        if args.node or args.ocr:
            step["target"] = parse_target(args.node, args.ocr, args.region, args.offset)
        return session.act(step, transient=transient)
    if action == "perception":
        return session.perception(args.role, parse_target(args.node, args.ocr, args.region, None))
    if action == "interrupt":
        detect = parse_target(args.detect_node, args.detect_ocr, None, None)
        dismiss = [{"type": "back"}] if args.back else [{"type": "tap", "target": parse_target(args.node, args.ocr, args.region, args.offset)}]
        package = PACKAGES[args.entry] if getattr(args, "entry", None) else None
        return session.interrupt(args.name, detect, dismiss, package)
    raise ValueError(f"未知教学动作 {action}")
