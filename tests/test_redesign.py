"""End-to-end redesign fixtures. All interactions go through the CLI and a synthetic phone."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from geo_collector import cli, device
from geo_collector.goals import bind_roles
from geo_collector.platforms import doubao
from geo_collector.rules import RuleStore
from test_doubao import SyntheticDoubaoPhone, _make_obs, _node


def welcome_target(name="landing_heading"):
    return {"kind": "node", "attr": "resource_id", "value": doubao.PACKAGE + ":id/" + name}


class RedesignedPhone(SyntheticDoubaoPhone):
    def __init__(self, *, revised=False, heading="landing_heading"):
        super().__init__()
        self.voice_mode = False
        self.heading = heading
        self.pages = {
            "old_chat": ("tools", "对话工具", "menu"),
            "menu": ("manage", "管理对话", "create"),
            "create": ("create_chat", "打开空白对话", "clean"),
        }
        if revised:
            self.pages.update(menu=("workspace", "工作区", "workspace"),
                              workspace=("conversations", "全部会话", "create"))
        self.hops = []
        self.sends = []

    def close(self):
        pass

    def observe(self, ocr=False):
        if self.stage in self.pages:
            name, label, _ = self.pages[self.stage]
            return _make_obs([_node("navigation_bar", bounds=(0, 45, 540, 145)),
                              _node(name, text=label, clickable=True, cls="android.widget.Button",
                                    bounds=(40, 250, 500, 320))])
        scene = super().observe(ocr=ocr)
        if self.stage == "clean":
            scene.nodes[-1] = _node(self.heading, text="现在想聊点什么", bounds=(100, 420, 440, 480))
        return scene

    def tap(self, point, expected_package=None):
        if self.stage in self.pages:
            assert self._hit(*point, (40, 250, 500, 320))
            name, _, self.stage = self.pages[self.stage]
            self.hops.append(name)
            return
        draft = self.draft
        super().tap(point, expected_package)
        if draft and self.stage == "answer" and not self.draft:
            self.sends.append(draft)
            self.offset = 0


@pytest.mark.parametrize("conflict", ["history", "draft", "outside", "loading", "old_text", "second_editor",
                                      "ambiguous_title", "obstruction", "other_app", "arbitrary_text"])
def test_welcome_role_cannot_override_conflicting_evidence(conflict):
    phone = RedesignedPhone()
    phone.stage = "clean"
    scene = phone.observe()
    plan = {"perception": {"session_welcome": welcome_target()}}
    assert doubao.clean_session(bind_roles(plan, scene, require=True), "本题")
    if conflict == "draft":
        phone.draft = "别人的草稿"
        scene = phone.observe()
    elif conflict == "outside":
        scene.nodes[-1]["bounds"] = (90, 62, 390, 98)
    elif conflict == "history":
        scene.nodes.append(_node("message_right_container", bounds=(250, 500, 510, 560)))
    elif conflict == "loading":
        scene.nodes.append(_node("spinner", cls="android.widget.ProgressBar", bounds=(140, 160, 200, 220)))
    elif conflict == "old_text":
        scene.nodes.append(_node("unknown_answer", text="之前的回答", bounds=(80, 600, 430, 640)))
    elif conflict == "second_editor":
        scene.nodes.append(_node("other", cls="android.widget.EditText", bounds=(60, 1050, 440, 1080)))
    elif conflict == "ambiguous_title":
        scene.nodes.append(_node("other_title", text="欢迎开始", bounds=(130, 570, 410, 640)))
    elif conflict == "obstruction":
        scene.nodes.append(_node("new_popup", clickable=True, bounds=(20, 215, 530, 770)))
    elif conflict == "other_app":
        scene.package = "other.app"
    elif conflict == "arbitrary_text":
        scene.nodes[-1]["text"] = "一行旧回答"
    assert not doubao.clean_session(bind_roles(plan, scene), "本题")


def test_relearn_changed_route_and_welcome_then_run_fresh_without_agent(tmp_path, monkeypatch, capsys):
    from geo_collector import capture
    rules = tmp_path / "rules"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr("geo_collector.recovery.time.sleep", lambda _: None)
    original = capture.AnswerCapture.__init__

    def fast_capture(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.quiet_seconds = 0

    monkeypatch.setattr(capture.AnswerCapture, "__init__", fast_capture)

    def call(*args, expect=0):
        code = cli.main(list(map(str, args)))
        result = json.loads(capsys.readouterr().out)
        assert code == expect, (args[0], result.get("step"), result.get("error"), result.get("problems"))
        return result

    def run(label, revised=False, *, teach=False, extra_panel=False):
        heading = "welcome_v2" if revised else "landing_heading"
        phone = RedesignedPhone(revised=revised, heading=heading)
        if extra_panel:
            phone.pages.update(old_chat=("tools", "对话工具", "panel"), panel=("panel_menu", "会话菜单", "menu"))
        monkeypatch.setattr(device, "Device", lambda **kwargs: phone)
        question = "合成测试问题" + label
        args = ["run", "--entry", "doubao", "--question", question, "--serial", phone.serial,
                "--rule-dir", rules, "--output", tmp_path / label, "--no-screen"]
        if teach and not revised:
            args.append("--learn")
        report = call(*args, expect=20 if teach else 0)
        root, = (tmp_path / label).iterdir()
        expected = ["tools", "workspace", "conversations", "create_chat"] if revised else ["tools", "manage", "create_chat"]
        if extra_panel:
            expected.insert(1, "panel_menu")
        if teach and extra_panel:
            assert phone.hops == ["tools"] and not phone.sends
            proposal = ["repair", report["request"], "--sha256", report["sha256"], "--plan",
                        json.dumps({"actions": [{"type": "tap", "target": welcome_target("panel_menu")}], "explore": True})]
            assert call(*proposal, "--preview", "--strict")["next"] == "submit_then_resume"
            call(*proposal)
            assert call("handoff", root, expect=20)["allowed_resolutions"] == ["resume"]
            assert len(RuleStore(rules).get(doubao.PACKAGE, "doubao.new_session")["recipe"]["route"]) == 4
            report = call("resume", root, "--no-screen")
            assert report["agent_requests"] == 1 and report["goal_route_replay_steps"] == 3
            stats = call("stats", root)["by_entry"]["doubao"]
            assert stats["resumed_route_steps"] == 3 and stats["completed_after_handoff"] == 1
        elif teach:
            assert report["step"] == "doubao.new_session"
            # Another host must not be able to operate using an earlier revision.
            version = report["revision"]
            if revised:
                assert phone.hops == ["tools"]  # verified prefix executed once
            for target in expected[len(phone.hops):]:
                call("teach", root, "tap", "--node", "resource_id=" + welcome_target(target)["value"])
            call("teach", root, "--revision", version, "back", expect=1)
            assert phone.sends == []
            pause = call("resume", root, "--no-screen", *(["--user-assisted"] if revised else []), expect=20)
            assert pause["step"] == "doubao.new_session"
            title = next(row["id"] for row in pause["candidates"] if row.get("anchor") == heading)
            trial = ["repair", pause["request"], "--sha256", pause["sha256"], "--candidate", title, "--role", "session_welcome"]
            assert call(*trial, "--preview", "--strict")["scene_check"] == "passed"
            call(*trial)
            report = call("resume", root, "--no-screen", expect=0 if revised else 20)
            if not revised:
                assert report["step"] == "page.perception"
                assert not RuleStore(rules).get(doubao.PACKAGE, "perception.session_welcome")
                call("repair", report["request"], "--sha256", report["sha256"], "--plan",
                     json.dumps({"perception": {"input": welcome_target("input_text")}}))
                report = call("resume", root, "--no-screen")
                # This role only matched an editor after submission. Neither the
                # draft nor the completed answer depended on it.
                assert RuleStore(rules).get(doubao.PACKAGE, "perception.input") is None
        else:
            assert report["agent_requests"] == 0
            assert report["saved_rule_reuses"] >= 2
        assert report["host_interventions"] == ((1 if extra_panel else 4 if revised else 5) if teach else 0)
        assert report["user_assists"] == int(teach and revised and not extra_panel)
        assert report["complete"] and call("verify", root)["complete"]
        assert phone.sends == [question] and phone.hops == expected
        assert len(RuleStore(rules).get(doubao.PACKAGE, "doubao.new_session")["recipe"]["route"]) == len(expected)

    run("初次教学", teach=True)
    run("普通换题")
    run("再次改版", revised=True, teach=True)
    run("普通复用", revised=True)
    run("插入新面板", revised=True, extra_panel=True, teach=True)
    run("换题复用面板", revised=True, extra_panel=True)


def test_paused_draft_is_read_only_and_cannot_be_rebound_over_history(tmp_path, monkeypatch):
    from geo_collector.recovery import NeedsRepair, submit_repair
    from geo_collector.storage import read_json
    from geo_collector.teach import TeachSession
    from geo_collector.workflow import run_questions

    class Phone(SyntheticDoubaoPhone):
        dirty = True

        def observe(self, ocr=False):
            page = super().observe(ocr)
            if self.stage == "clean" and self.draft:
                page.nodes[-1] = _node("landing_heading", text="现在想聊点什么", bounds=(100, 420, 440, 480))
                if self.dirty:
                    page.nodes.append(_node("message_right_container", text="旧消息", bounds=(250, 500, 510, 560)))
            return page

    phone = Phone()
    rules = RuleStore(tmp_path / "rules")
    monkeypatch.setattr("geo_collector.recovery.time.sleep", lambda _: None)
    state = {"mode": "batch", "tasks": [{"entry": "doubao", "index": 1, "text": "本题",
                                        "phase": "start", "status": "pending"}]}
    with pytest.raises(NeedsRepair):
        run_questions(phone, rules, tmp_path, state)
    file = Path(state["pending_request"])
    assert read_json(file)["step"] == "doubao.before_send"
    calls = list(phone.calls)
    assert phone.draft == "本题" and not phone.question
    session = TeachSession(phone, rules, tmp_path, state)
    with pytest.raises(ValueError, match="证据|历史"):
        session.perception("session_welcome", welcome_target())
    with pytest.raises(ValueError, match="只读"):
        session.act({"type": "back"})
    with pytest.raises(NeedsRepair):
        run_questions(phone, rules, tmp_path, state)
    assert phone.calls == calls and Path(state["pending_request"]) == file
    with pytest.raises(ValueError):
        submit_repair(file, sha256=read_json(file)["sha256"],
                      plan={"perception": {"session_welcome": welcome_target()}})
    assert not (file.parent / "response.json").exists()
    phone.dirty = False
    session.perception("session_welcome", welcome_target())
    assert session.status()["goal_check"] is True and phone.calls == calls
    phone.draft = "别人的草稿"
    with pytest.raises(NeedsRepair):
        run_questions(phone, rules, tmp_path, state)
    assert phone.calls == calls and not phone.question and phone.draft == "别人的草稿"
    assert state["tasks"][0]["submission"]["status"] == "unattempted"
