"""The same limits apply to a paused task, its offline proposals and its live actions.

The saved request is an upper bound. New evidence can retire that request,
but cannot give an old proposal permission to do more.
"""
from __future__ import annotations

from pathlib import Path

from . import progress
from .actions import controlled
from .goals import BEFORE_SEND, RESTORE_ANSWER


_NAVIGATE = ("teach.explore", "repair.explore")
_READ_ONLY = {"capture.review", "products.images_wait", BEFORE_SEND, "doubao.before_send"}


def readonly_step(step):
    return step in _READ_ONLY or step.startswith("layout.") or step.endswith(".results_ready")


def goal_resolutions(state, step, task):
    """Operations supported by the goal, before applying the live checkpoint limits."""
    from .platforms import PLATFORMS

    choices = ["resume"]
    if step.endswith(".results_ready"):
        return choices
    if step == "capture.review":
        choices.extend(["repair.perception", "repair.layout", "repair.profile"])
    elif step.startswith("layout."):
        choices.append("repair.layout")
    elif step not in {"products.images_wait", RESTORE_ANSWER}:
        choices.append("repair.perception")
    if controlled(step):
        choices.append("repair.selector")
    elif not readonly_step(step) and step != "page.perception":
        choices.extend(_NAVIGATE)
    if step in {"capture.generation", "capture.question_top", "citation.expand", "page.perception"}:
        choices.append("repair.profile")

    if (state.get("phase") in {"submitted", "capture"} and step != RESTORE_ANSWER
            and step.startswith(("capture.", "citation.", "layout.", "network.", "products.images_wait"))):
        choices.append("recover.retry-current")
        if not state.get("products_resume"):
            if state.get("body_resume") and (state.get("entry") != "douyin-direct" or task and task.get("direct_submission")):
                choices.append("recover.recapture-body")
            if getattr(PLATFORMS.get(state.get("entry")), "REENTER_SUPPORTED", False):
                choices.append("recover.reenter-answer")
            if state.get("mode") != "current":
                choices.append("recover.restart-app")
    if (state.get("mode") != "current" and len(state.get("tasks", [])) > 1 and task is not None
            and task.get("phase") != "submitting" and not step.endswith(".send")):
        choices.append("recover.skip-current")
    return choices


def restrict_request(request, state=None, *, package=None):
    """Return a view only. Never mutate the frozen request or infer new permissions."""
    from .platforms import PACKAGES

    state = state or {}
    step = request.get("step") or ""
    entry = state.get("entry") or request.get("entry")
    expected = (PACKAGES.get(entry) or state.get("exploration", {}).get("context", {}).get("package")
                or request.get("package"))
    foreign = expected and any(value and value != expected for value in (package, request.get("package")))
    inflight = state.get("inflight") or {}
    dispatched = (state.get("exploration") or {}).get("dispatched")
    sending = (request.get("uncertain_send") or inflight.get("risk") == "send"
               or state.get("phase", request.get("phase")) == "submitting")
    uncertain = bool(inflight or dispatched or request.get("uncertain_action"))
    blocked = (request.get("progress", {}).get("blocked") or progress.report(state, step)["blocked"])
    readonly = bool(request.get("readonly") or readonly_step(step) or foreign or sending or uncertain)

    # Pre-contract requests did not list options. Resolve them from the bound task.
    choices = request.get("allowed_resolutions")
    if choices is None:
        task = next((t for t in state.get("tasks", []) if (t["entry"], t["index"]) ==
                     (entry, state.get("index", request.get("question_index")))), None)
        choices = goal_resolutions(state, step, task) if step else ["resume"]
    if sending or dispatched or step.endswith(".results_ready") or request.get("personal_screen"):
        readonly = True
        choices = [c for c in choices if c == "resume"]
    elif uncertain:
        perception = (request.get("uncertain_action") and not controlled(step)
                      and inflight.get("risk") in (None, "toggle"))
        choices = [c for c in choices if c == "resume" or (perception and c == "repair.perception")]
    if foreign:
        choices = [c for c in choices if c in {"resume", "recover.retry-current"}]
    if readonly or blocked:
        choices = [c for c in choices if c not in (*_NAVIGATE, "repair.selector")]
    if state.get("products_resume") or request.get("checkpoint", {}).get("products_phase"):
        choices = [c for c in choices if c not in {"recover.restart-app", "recover.recapture-body", "recover.reenter-answer"}]
    if state.get("mode", request.get("mode")) == "current":
        choices = [c for c in choices if c not in {"recover.restart-app", "recover.skip-current"}]
    return {**request, "readonly": readonly, "allowed_resolutions": choices}


def pending_view(request, path, state=None, *, package=None):
    """User-facing view. Only the executor may still consume a staged proposal."""
    view = restrict_request(request, state, package=package)
    if path and request.get("status") == "pending" and Path(path).with_name("response.json").is_file():
        view.update(response_pending=True, readonly=True,
                    allowed_resolutions=[c for c in view["allowed_resolutions"] if c == "resume"])
    return view
