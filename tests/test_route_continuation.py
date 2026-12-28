"""A new intermediate menu must not require reteaching the verified rest of the route."""
from dataclasses import replace
from pathlib import Path

import pytest

from geo_collector.goals import page_guard
from geo_collector.recovery import NeedsRepair, StepEngine, submit_repair
from geo_collector.rules import RuleStore
from geo_collector.storage import read_json
from geo_collector.teach import TeachSession
from test_recovery import FakeDevice, PACKAGE, observation


STEP = "native.open"


def button(stage):
    return {"type": "tap", "target": {"kind": "node", "attr": "resource_id",
                                     "value": f"{PACKAGE}:id/open_{stage}"}}


def scene(stage):
    return replace(observation(color={"menu": "gray", "inserted": "black"}.get(stage, "white")),
                   activity=f"{stage}Activity", nodes=[
                       {"package": PACKAGE, "bounds": [5, 10, 170, 40], "resource_id": f"{PACKAGE}:id/title_{stage}"},
                       {"package": PACKAGE, "bounds": [20, 80, 80, 120], "resource_id": button(stage)["target"]["value"],
                        "clickable": True, "enabled": True, "class_name": "android.widget.Button"}])


class ChangedPhone(FakeDevice):
    def __init__(self):
        super().__init__(scene("home"))
        self.stages = iter(("inserted", "menu", "choice", "done"))
        self.change = None

    def tap(self, point, *, expected_package):
        assert expected_package == self.current.package == PACKAGE
        self.actions.append(self.current.activity)
        self.current = scene(next(self.stages))
        if self.current.activity == "menuActivity" and self.change:
            self.current = self.change(self.current)


def run(engine):
    return engine.perform(STEP, "进入目标页", PACKAGE, lambda obs: obs.activity == "doneActivity")


@pytest.fixture
def interrupted_route(tmp_path, monkeypatch):
    monkeypatch.setattr("geo_collector.recovery.time.sleep", lambda _: None)
    store = RuleStore(tmp_path / "rules")
    route = [{"before": page_guard(scene(start)), "action": button(start), "after": page_guard(scene(end))}
             for start, end in (("home", "menu"), ("menu", "choice"), ("choice", "done"))]
    store.promote(PACKAGE, STEP, {"route": route}, scene("home"), "agent", entry="native")
    engine = StepEngine(ChangedPhone(), store, tmp_path / "run", {"entry": "native", "index": 1, "phase": "open"})
    with pytest.raises(NeedsRepair) as stopped:
        run(engine)
    assert engine.device.actions == ["homeActivity"]
    return engine, Path(stopped.value.request)


def repair(file, *, transient=False):
    submit_repair(file, plan={"actions": [button("inserted")], "transient" if transient else "explore": True},
                  sha256=read_json(file)["sha256"])


@pytest.mark.parametrize("via_teach", [False, True])
def test_one_new_hop_rejoins_the_next_guarded_menu_then_reuses_the_whole_path(interrupted_route, via_teach):
    engine, file = interrupted_route
    phone, store = engine.device, engine.store
    if via_teach:
        TeachSession(phone, store, engine.run_dir, engine.state).act(button("inserted"))
    else:
        repair(file)
    # No in-memory route or model context survives resume.
    engine = StepEngine(phone, store, engine.run_dir, read_json(engine.run_dir / "调试产物/run.json"))
    assert run(engine).activity == "doneActivity"
    assert phone.actions == ["homeActivity", "insertedActivity", "menuActivity", "choiceActivity"]
    assert engine.state["agent_requests"] == 1
    assert engine.state["goal_exploration_steps"] == 1
    assert engine.state["goal_route_replay_steps"] == 2
    assert not engine.state.get("inflight") and not engine.state.get("exploration")
    assert store.get(PACKAGE, STEP)["revision"] == 1
    assert len(engine.state["flow_candidates"][STEP]["recipe"]["route"]) == 4
    engine.commit_flows()
    fresh = StepEngine(ChangedPhone(), store, engine.run_dir.parent / "next",
                       {"entry": "native", "index": 2, "phase": "open"})
    assert run(fresh).activity == "doneActivity"
    assert fresh.device.actions == phone.actions and not fresh.state.get("agent_requests")


@pytest.mark.parametrize("reason", ["disabled", "version", "foreign_node", "ambiguous", "missing_anchor",
                                    "send", "inactive", "transient", "skipped", "moving", "resized", "loading",
                                    "overlay", "editor", "search", "login_control"])
def test_never_guess_or_skip_an_intermediate_menu(interrupted_route, reason):
    engine, file = interrupted_route

    def change(current):
        target = current.nodes[-1]
        if reason == "disabled":
            target["enabled"] = False
        elif reason == "version":
            return replace(current, version="2")
        elif reason == "foreign_node":
            target["package"] = "other"
        elif reason == "ambiguous":
            current.nodes.append(dict(target))
        elif reason == "missing_anchor":
            current.nodes.pop(0)
        elif reason == "send":
            target["description"] = "发送"
        elif reason == "loading":
            current.nodes.append({"class_name": "android.widget.ProgressBar", "bounds": [60, 170, 100, 210]})
        elif reason == "overlay":
            current.nodes.append({"class_name": "android.widget.Button", "clickable": True, "bounds": target["bounds"]})
        elif reason == "editor":
            target["class_name"] = "android.widget.EditText"
        elif reason == "search":
            target["text"] = "搜索"
        elif reason == "login_control":
            target["text"] = "一键登录"
        elif reason == "skipped":
            return scene("choice")
        elif reason == "resized":
            return replace(current, logical_size=(270, 600))
        return current

    if reason == "inactive":
        engine.store.invalidate(PACKAGE, STEP, "已禁用", 1, "1", immediate=True)
    if reason == "moving":
        read = engine.device.observe
        def move(**kwargs):
            current = read(**kwargs)
            if current.activity == "menuActivity":
                engine.device.current = replace(current, nodes=[current.nodes[0], {**current.nodes[1], "bounds": [100, 80, 150, 120]}])
            return current
        engine.device.observe = move
    engine.device.change = change
    repair(file, transient=reason == "transient")
    with pytest.raises(NeedsRepair):
        run(engine)
    assert engine.device.actions == ["homeActivity", "insertedActivity"]
    assert not engine.state.get("flow_candidates") and not engine.state.get("inflight")
    assert engine.store.health()[0]["revision"] == 1


def test_dropped_receipt_while_rejoining_cannot_replay_the_tap(interrupted_route):
    engine, file = interrupted_route
    repair(file)
    tap = engine.device.tap

    def disconnect(*args, **kwargs):
        tap(*args, **kwargs)
        if len(engine.device.actions) == 3:
            raise OSError("USB disconnected")

    engine.device.tap = disconnect
    with pytest.raises(OSError):
        run(engine)
    resumed = StepEngine(engine.device, engine.store, engine.run_dir, read_json(engine.run_dir / "调试产物/run.json"))
    assert resumed.state["inflight"]["risk"] == "route" and resumed.state["exploration"]["dispatched"]
    with pytest.raises(NeedsRepair) as stopped:
        run(resumed)
    assert read_json(Path(stopped.value.request))["allowed_resolutions"] == ["resume"]
    assert len(engine.device.actions) == 3 and not resumed.state.get("flow_candidates")


@pytest.mark.parametrize("problem", ["disabled", "loading", "login", "interrupted"])
def test_ordinary_replay_checks_the_live_intermediate_menu_before_dispatch(interrupted_route, problem):
    previous, _ = interrupted_route
    phone = ChangedPhone()
    phone.stages = iter(("menu", "choice", "done"))

    def change(current):
        if problem == "disabled":
            current.nodes[-1]["enabled"] = False
        elif problem == "loading":
            current.nodes.append({"class_name": "android.widget.ProgressBar", "bounds": [60, 170, 100, 210]})
        elif problem == "login":
            current.activity = "app.LoginActivity"
        else:
            raise SystemExit(9)
        return current

    phone.change = change
    engine = StepEngine(phone, previous.store, previous.run_dir.parent / "ordinary",
                        {"entry": "native", "index": 2, "phase": "open"})
    if problem == "interrupted":
        with pytest.raises(SystemExit):
            run(engine)
        state = read_json(engine.run_dir / "调试产物/run.json")
        assert state["inflight"]["risk"] == "route" and state["exploration"]["dispatched"]
        engine = StepEngine(phone, previous.store, engine.run_dir, state)
    with pytest.raises(NeedsRepair) as stopped:
        run(engine)
    assert phone.actions == ["homeActivity"]
    assert not engine.state.get("flow_candidates")
    if problem in {"login", "interrupted"}:
        assert read_json(Path(stopped.value.request))["allowed_resolutions"] == ["resume"]
