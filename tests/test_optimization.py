from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from geo_collector.images import CaptureError
from geo_collector.rules import RuleStore, apply_layout
from geo_collector.capture import answer_viewport, _product_images_ready
from geo_collector.recovery import NeedsRepair, submit_repair
from geo_collector.storage import read_json
from test_capture import FakeDevice, fast_capture, PACKAGE
from test_device import connected
from test_recovery import engine as make_engine, FakeDevice as RepairDevice, recipe


@pytest.mark.parametrize("scale,logical_scale", [(1, 1), (2, 1.5)])
def test_settle_uses_png_probes_and_one_full_observation(scale, logical_scale):
    phone = FakeDevice(scale, logical_scale)
    item = phone.observe()
    capture, engine = fast_capture(phone)
    capture.package = PACKAGE
    capture.viewport = (0, 80 * scale, 360 * scale, 680 * scale)
    full, shots = [], []
    phone.observe = lambda **kw: (full.append(1), item)[1]
    phone.screenshot = lambda: (shots.append(1), item.png)[1]
    assert capture._settled().png == item.png
    assert len(full) == 1 and len(shots) == 2
    assert engine.events[-1][0] == "frame_settled"


def test_settle_uses_fast_ndarray_probes_bracketing_one_lossless_observe():
    import numpy as np

    phone = FakeDevice()
    item = phone.observe()
    capture, engine = fast_capture(phone)
    capture.package = PACKAGE
    capture.viewport = (0, 80, 360, 680)
    frame = np.full((800, 360, 3), 240, dtype=np.uint8)
    full, probes, adb_shots = [], [], []
    phone.observe = lambda **kw: (full.append(1), item)[1]
    phone.probe_image = lambda: (probes.append(1), frame)[1]
    phone.screenshot = lambda: (adb_shots.append(1), item.png)[1]
    settled = capture._settled()
    assert settled.png == item.png
    assert len(full) == 1 and len(probes) == 3 and len(adb_shots) == 0
    assert engine.events[-1][0] == "frame_settled"
    assert engine.events[-1][1]["method"] == "fast_probe_lossless_observe"


def test_settle_rechecks_foreground_after_quiet_pixels():
    phone = FakeDevice()
    item = phone.observe()
    capture, _ = fast_capture(phone)
    capture.package, capture.viewport = PACKAGE, (0, 80, 360, 680)
    phone.screenshot = lambda: item.png
    phone.observe = lambda **kw: replace(item, package="other.app")
    with pytest.raises(CaptureError, match="前台"):
        capture._settled()


def test_settle_reuses_initial_pixels_but_returns_a_new_guarded_observation():
    import numpy as np
    from geo_collector.images import _image

    phone = FakeDevice()
    first = phone.observe()
    fresh = replace(first, xml="<fresh />")
    capture, engine = fast_capture(phone)
    capture.package, capture.viewport = PACKAGE, (0, 80, 360, 680)
    reads = []
    rgb = np.asarray(_image(first.png))
    phone.probe_image = lambda: (reads.append("probe"), rgb)[1]
    phone.observe = lambda **kw: (reads.append("full"), fresh)[1]
    assert capture._settled(first) is fresh
    assert reads == ["probe", "full"]
    assert engine.events[-1][1]["stable_pairs"] == 2


@pytest.mark.parametrize("goal", ["generation", "question"])
def test_final_fast_seek_probe_is_reused_only_after_the_last_swipe(tmp_path, goal):
    phone = FakeDevice(references=False)
    phone.offset = phone.height - 600 if goal == "generation" else 200
    capture, engine = fast_capture(phone)
    capture.package, capture.viewport = PACKAGE, (0, 80, 360, 680)
    capture.geometry = ((360, 800), (360, 800))
    capture.attempt, capture.counter = tmp_path, 0
    capture.quiet_seconds = 0
    source = phone.observe
    reads = []
    phone.probe_image = lambda: (reads.append(("probe", len(phone.swipes))), source().png)[1]
    phone.observe = lambda **kw: (reads.append(("full", len(phone.swipes))), source(**kw))[1]
    if goal == "generation":
        capture._complete(source(), phone.question)
        assert reads[-3:] == [("probe", 2), ("probe", 2), ("full", 2)]
    else:
        current, target = capture._top(source(), phone.question)
        assert target and phone.offset == 0
    assert [kind for kind, step in reads if step == 1] == ["probe", "probe", "full"]
    assert all(ev["stable_pairs"] == 2 for name, ev in engine.events if name == "frame_settled")


@pytest.mark.parametrize("read_seconds", [0, 3.8])
def test_generation_counts_phone_latency_toward_quiet_time_and_keeps_two_real_end_checks(tmp_path, read_seconds):
    phone = FakeDevice(references=False)
    phone.offset = phone.height - 600
    item = phone.observe()
    capture, engine = fast_capture(phone)
    capture.package, capture.viewport = PACKAGE, (0, 80, 360, 680)
    capture.geometry = ((360, 800), (360, 800))
    capture.attempt, capture.counter = tmp_path, 0
    reads = []
    phone.screenshot = lambda: item.png
    phone.observe = lambda **kw: (capture._sleep(read_seconds), reads.append(capture._clock()), item)[2]
    swipe = phone.swipe

    def slow_swipe(*args, **kwargs):
        capture._sleep(.6)
        swipe(*args, **kwargs)

    phone.swipe = slow_swipe
    capture._complete(item, phone.question)
    assert len(phone.swipes) == len(reads) == 2
    assert reads[-1] >= capture.quiet_seconds == 5
    done = next(ev for name, ev in engine.events if name == "answer_generation_complete")
    assert done["probes"] == 2 and done["quiet_seconds"] >= 5
    if read_seconds:
        # The two swipes and reads alone span the quiet window.
        assert reads[-1] == pytest.approx(2 * (.6 + .25 + read_seconds))


def test_generation_restarts_quiet_window_when_new_content_lands_on_second_check(tmp_path):
    phone = FakeDevice(references=False)
    phone.offset = phone.height - 600
    original = phone.observe()
    capture, engine = fast_capture(phone)
    capture.package, capture.viewport = PACKAGE, (0, 80, 360, 680)
    capture.geometry = ((360, 800), (360, 800))
    capture.attempt, capture.counter = tmp_path, 0
    swipe = phone.swipe
    changed = []

    def late_append(*args, **kwargs):
        if len(phone.swipes) == 1:
            phone.height += 116
            changed.append(capture._clock())
        swipe(*args, **kwargs)

    phone.swipe = late_append
    final = capture._complete(original, phone.question)
    assert final.png != original.png and phone.offset == phone.height - 600
    assert len(phone.swipes) >= 4
    assert capture._clock() - changed[0] >= capture.quiet_seconds
    done = [ev for name, ev in engine.events if name == "answer_generation_complete"]
    assert len(done) == 1 and done[0]["probes"] >= 2


def test_douyin_feed_is_rejected_before_any_scroll():
    phone = FakeDevice()
    phone.package = "com.ss.android.ugc.aweme"
    capture, _ = fast_capture(phone)
    capture.package = phone.package
    with pytest.raises(CaptureError, match="不是小程序"):
        capture._observe()
    assert not phone.swipes


def test_ocr_reuses_only_identical_png_and_caches_empty_result(connected):
    # Fixture is declared in test_device; see explicit import below.
    device, _, _, frames = connected
    calls = []
    device._ocr = lambda *a, **k: (calls.append(1), SimpleNamespace(txts=None))[1]
    item = device.observe()
    device.recognize(item)
    device.recognize(device.observe())
    assert len(calls) == 1
    from test_device import png
    frames["png"] = png((1080, 2400))
    device.recognize(device.observe())
    assert len(calls) == 2


def test_action_refuses_same_package_activity_changed_after_observation(connected):
    from geo_collector.device import DeviceError
    device, fake, _, _ = connected
    item = device.observe()
    original = fake.shell
    def changed(args, **kwargs):
        result = original(args, **kwargs)
        result.output = result.output.replace(".MainActivity", ".OtherActivity")
        return result
    fake.shell = changed
    with pytest.raises(DeviceError, match="页面已切换"):
        device.tap((100, 200), item.package)
    assert not fake.calls


@pytest.mark.parametrize("scale,logical_scale", [(1, 1), (2, 1.5)])
def test_layout_candidate_requires_complete_capture_then_replays_without_agent(tmp_path, scale, logical_scale):
    item = FakeDevice(scale, logical_scale).observe()
    item.nodes = [{**item.nodes[0], "resource_id": "new.body", "scrollable": False}]
    machine = make_engine(tmp_path, device=RepairDevice(item))
    def check(o):
        try:
            return answer_viewport(o)
        except CaptureError:
            return None
    with pytest.raises(NeedsRepair) as error:
        machine.layout("answer_container", item, check, request=True)
    file = error.value.request
    plan = {"layout": {"role": "answer_container", "target": {"kind": "node", "attr": "resource_id", "value": "new.body"}}}
    submit_repair(file, plan=plan, sha256=read_json(file)["sha256"])
    assert machine.layout("answer_container", item, check, request=True)
    assert machine.store.get(PACKAGE, "layout.answer_container") is None
    machine.commit_layouts()
    assert read_json(file)["status"] == "verified"
    fresh = make_engine(tmp_path / "next", device=RepairDevice(item), store=machine.store)
    assert fresh.layout("answer_container", item, check, request=True)
    assert fresh.state.get("agent_requests", 0) == 0
    assert fresh.device.actions == []


def test_layout_cannot_hide_unloaded_existing_photo(tmp_path):
    from io import BytesIO
    from PIL import Image
    import numpy as np
    item = FakeDevice().observe()
    picture = Image.new("RGB", (360, 800), "white")
    picture.paste(Image.fromarray(np.random.default_rng(1).integers(0,255,(60,60,3), dtype=np.uint8)), (180, 150))
    data = BytesIO(); picture.save(data, format="PNG")
    item = replace(item, png=data.getvalue(), texts=[], nodes=[
        {"package": PACKAGE, "class_name": "android.widget.ImageView", "bounds": [20, 150, 80, 210]},
        {"package": PACKAGE, "class_name": "vendor.Photo", "resource_id": "photo", "bounds": [180, 150, 240, 210]}])
    plan = {"layout": {"role": "product_images", "target": {"kind":"node", "attr":"resource_id", "value":"photo"}}}
    hinted = apply_layout(plan, item)
    ready, boxes = _product_images_ready(hinted, (0, 100, 360, 700))
    assert len(boxes) == 2 and not ready


def test_rule_variants_keep_distinct_app_versions_and_activities(tmp_path):
    item = FakeDevice().observe()
    store = RuleStore(tmp_path)
    store.promote(PACKAGE, "open", recipe(), item, "agent")
    other = replace(item, version="2", activity="NewActivity")
    store.promote(PACKAGE, "open", recipe("备用入口"), other, "agent")
    assert store.get(PACKAGE, "open", item)["revision"] == 1
    assert store.get(PACKAGE, "open", other)["revision"] == 2
    # An unknown app version still tries the same-activity rule instead of discarding it.
    assert store.get(PACKAGE, "open", replace(item, version="unknown"))["revision"] == 1
    assert store.get(PACKAGE, "open", replace(item, activity="Unrelated")) is None
    store.invalidate(PACKAGE, "open", "changed", revision=2, immediate=True)
    assert store.get(PACKAGE, "open", item)["revision"] == 1
    assert store.get(PACKAGE, "open", other) is None


@pytest.mark.parametrize("phase,products,action", [("submitting", False, "retry-current"), ("capture", True, "reenter-answer"), ("capture", True, "restart-app")])
def test_recovery_refuses_uncertain_sends_and_leaving_products(tmp_path, phase, products, action):
    from geo_collector.workflow import recover_current
    state = {"serial":"phone", "tasks":[{"entry":"douyin", "index":1, "text":"question", "phase":phase}]}
    if products:
        state["products_resume"] = {"phase":"list"}
    with pytest.raises(ValueError):
        recover_current(SimpleNamespace(serial="phone"), RuleStore(tmp_path), tmp_path, state, action, "test")
    assert state["tasks"][0]["phase"] == phase


def test_body_resume_verifies_interrupted_scroll_without_repeating_generation_or_top(tmp_path, monkeypatch):
    import geo_collector.capture as module
    phone = FakeDevice(references=False)
    capture, engine = fast_capture(phone)
    original = module.match_overlap
    from geo_collector.storage import write_json
    engine.save = lambda: write_json(tmp_path / "run.json", engine.state)
    def interrupted(*args, **kwargs):
        raise CaptureError("interrupted seam")
    monkeypatch.setattr(module, "match_overlap", interrupted)
    with pytest.raises(CaptureError, match="interrupted seam"):
        capture.run(phone.question, PACKAGE, tmp_path / "delivery", tmp_path / "debug")
    assert len(engine.state["body_resume"]["frame_files"]) == 1
    assert not (tmp_path / "delivery").exists()
    monkeypatch.setattr(module, "match_overlap", original)
    def forbidden(*args):
        raise AssertionError("resume repeated generation/top traversal")
    capture._complete = capture._top = forbidden
    result = capture.run(phone.question, PACKAGE, tmp_path / "delivery", tmp_path / "debug")
    assert result["end_confirmed"] and "body_resume" not in engine.state
    assert any(name == "answer_body_resumed" for name, _ in engine.events)


def test_existing_drawer_is_closed_before_any_body_swipe():
    from test_capture import DrawerDevice
    phone = DrawerDevice()
    phone.drawer = True
    capture, engine = fast_capture(phone)
    capture.package = PACKAGE
    result = capture._close_existing_drawer(phone.observe(ocr=True))
    assert not phone.drawer and not phone.swipes
    assert engine.calls[0][0] == "capture.close_existing_products"


def test_expanding_medicines_verifies_the_new_viewport_once_before_scrolling(tmp_path):
    from test_capture import DrawerDevice

    phone = DrawerDevice(product_height=420)
    source, reads = phone.observe, []

    def observe(**kwargs):
        if phone.drawer_expanded and len(phone.drawer_swipes) == 1:
            reads.append("expanded")
        return source(**kwargs)

    phone.observe = observe
    phone.probe_image = lambda: source().png
    capture, _ = fast_capture(phone)
    products = capture.run(phone.question, PACKAGE, tmp_path / "delivery", tmp_path / "debug")["products"]
    assert products["first_item_confirmed"] and products["images_ready"]
    assert products["frame_count"] == 1 and products["end_probes"] == 3
    # The expansion postcondition and a fresh stable frame of the full list.
    assert len(reads) == 2


@pytest.mark.parametrize("height", [600, 1600])
def test_stride_only_grows_after_two_strong_seams(height):
    capture, _ = fast_capture(FakeDevice())
    capture.viewport = (0, 0, 360, height)
    seam = {"verified":True, "score":1., "shift":height*.43, "overlap":height*.57}
    assert capture._stride([]) == capture._stride([seam]) == .43
    assert .43 < capture._stride([seam, seam]) <= .56
    assert capture._stride([seam, {**seam,"score":.9}]) == .43


def test_long_medicine_list_keeps_every_pixel_with_adaptive_stride(tmp_path):
    from test_capture import DrawerDevice
    from geo_collector.images import image_size
    phone = DrawerDevice(product_height=5500)
    capture, _ = fast_capture(phone)
    result = capture.run(phone.question, PACKAGE, tmp_path / "delivery", tmp_path / "debug")
    products = result["products"]
    assert products["frame_count"] > 10 and products["end_probes"] >= 2
    assert phone.product_offset == 5500 - 650
    assert max(start[1]-end[1] for start,end,expanded in phone.drawer_swipes if expanded) > 650*.43
    assert sum(image_size(Path(p).read_bytes())[1] for p in products["image_paths"]) == 5500 + 45


def test_verified_long_medicine_list_needs_fewer_landings_without_faster_drags(tmp_path):
    from test_capture import DrawerDevice
    from geo_collector.capture import verify_capture_images

    phone = DrawerDevice(product_height=5500)
    move = phone.swipe
    drags = []

    def swipe(start, end, duration=.4, expected_package=None):
        if phone.drawer_expanded:
            drags.append(((start[1] - end[1]) / 650, duration))
        return move(start, end, duration, expected_package)

    phone.swipe = swipe
    capture, _ = fast_capture(phone)
    result = capture.run(phone.question, PACKAGE, tmp_path / "delivery", tmp_path / "debug")
    products = result["products"]
    assert products["frame_count"] <= 16  # Fixed 45% steps need 18 frames.
    assert all(step <= .45 for step, _ in drags[:2])
    assert all(step / duration <= .45 / .55 + .001 for step, duration in drags)
    assert all(len(s["unique_content_anchors"]) == 2 for s in products["seams"])
    verify_capture_images(result, tmp_path / "debug", tmp_path / "delivery")


def test_layout_check_can_resume_promotion_in_a_different_process(tmp_path):
    from geo_collector.recovery import StepEngine
    scene = FakeDevice().observe()
    scene.nodes = [{**scene.nodes[0], 'resource_id': 'body', 'scrollable': False}]
    engine = make_engine(tmp_path, device=RepairDevice(scene))
    def check(item):
        return next((n for n in item.nodes if n.get('scrollable')), None)
    with pytest.raises(NeedsRepair) as stopped:
        engine.layout('answer_container', scene, check, request=True)
    file = Path(stopped.value.request)
    plan = {'layout': {'role': 'answer_container', 'target': {'kind': 'node', 'attr': 'resource_id', 'value': 'body'}}}
    submit_repair(file, plan=plan, sha256=read_json(file)['sha256'])
    assert engine.layout('answer_container', scene, check, request=True)
    restarted = StepEngine(None, engine.store, engine.run_dir, read_json(engine.run_dir/'调试产物'/'run.json'))
    restarted.commit_layouts()
    assert read_json(file)['status'] == 'verified' and engine.store.get(PACKAGE, 'layout.answer_container')


def test_post_check_uses_lightweight_command_and_parses_display_size(connected):
    import base64
    import io
    from PIL import Image
    import numpy as np
    from geo_collector.device import DeviceError, _COMPOUND_STATE_CMD, _POST_STATE_CMD, _STATE_SEP
    from geo_collector.images import stable

    device, fake, _, _ = connected
    pkg = fake.package
    device._compound_state = True
    device._fast_probe = True
    shell_cmds = []

    def compound_shell(args, timeout=10):
        shell_cmds.append(args)
        if args == ["sh", "-c", _COMPOUND_STATE_CMD]:
            return SimpleNamespace(
                output=_STATE_SEP.join([
                    "deviceLocked=false",
                    "mShowingLockscreen=false",
                    f"  Window #0 Window{{abc u0 {pkg}/.MainActivity}}:\n",
                    f"  Display: mDisplayId=0\n    init=720x1600 320dpi cur=720x1600\n  mCurrentFocus=Window{{abc u0 {pkg}/.MainActivity}}",
                ]),
                exit_code=0,
            )
        if args == ["sh", "-c", _POST_STATE_CMD]:
            return SimpleNamespace(
                output=_STATE_SEP.join([
                    "mShowingLockscreen=false",
                    f"  mCurrentFocus=Window{{abc u0 {pkg}/.MainActivity}}",
                ]),
                exit_code=0,
            )
        raise AssertionError(args)

    fake.shell = compound_shell
    buf = io.BytesIO()
    Image.new("RGB", (720, 1600), "white").save(buf, "JPEG", quality=95)
    raw_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    fake.jsonrpc = SimpleNamespace(setConfigurator=lambda cfg: None, takeScreenshot=lambda s, q: raw_b64)

    obs = device.observe()
    assert obs.package == pkg and device._last_wm_size == (720, 1600)
    assert shell_cmds == [["sh", "-c", _COMPOUND_STATE_CMD], ["sh", "-c", _POST_STATE_CMD]]
    probe = device.probe_image()
    assert isinstance(probe, np.ndarray) and probe.shape == (1600, 720, 3)
    assert stable(probe, obs.png)

    # Post-check must still reject locked screen immediately.
    fake.shell = lambda args, timeout=10: SimpleNamespace(
        output=_STATE_SEP.join(["mShowingLockscreen=true", f"mCurrentFocus=Window{{abc u0 {pkg}/.MainActivity}}"]),
        exit_code=0,
    )
    with pytest.raises(DeviceError, match="锁定"):
        device._state(post_check=True)


def test_position_reuses_verified_no_bubble_top_when_unchanged():
    phone = FakeDevice()
    obs = phone.observe(ocr=True)
    capture, _ = fast_capture(phone)
    capture.package = PACKAGE
    capture.viewport = (0, 80, 360, 680)
    capture._search_source = lambda q: Path("/tmp/source")
    top_calls = []
    saved_target = {"bounds": capture.viewport, "method": "search_entry_and_verified_answer_top", "question_visible": False}
    capture._top = lambda cur, q: (top_calls.append(1), (cur, saved_target))[1]
    out, target = capture._position(obs, "不存在的气泡问题", verified_top=(obs, saved_target))
    assert out is obs and target == saved_target and top_calls == []
    # When viewport pixels change (e.g. citation expansion), _position re-runs _top.
    phone.offset += 200
    changed = phone.observe(ocr=True)
    out2, _ = capture._position(changed, "不存在的气泡问题", verified_top=(obs, saved_target))
    assert len(top_calls) == 1


def test_xiaohe_450_clean_session_and_open_defaults():
    import io
    from PIL import Image
    from geo_collector.device import Observation
    from geo_collector.platforms import xiaohe

    buf = io.BytesIO()
    Image.new("RGB", (1080, 2400), (255, 255, 255)).save(buf, "PNG")
    nodes = [
        {"package": xiaohe.PACKAGE, "text": "小荷AI医生", "description": "", "class_name": "android.widget.TextView", "bounds": (180, 120, 420, 180), "enabled": True},
        {"package": xiaohe.PACKAGE, "text": "", "description": "更多功能", "class_name": "android.widget.Button", "bounds": (930, 120, 1040, 180), "enabled": True},
        {"package": xiaohe.PACKAGE, "text": "", "description": "临时咨询", "class_name": "android.view.View", "bounds": (50, 199, 270, 288), "enabled": True},
        {"package": xiaohe.PACKAGE, "text": "", "description": "本人，咨询人档案", "class_name": "android.view.View", "bounds": (276, 199, 474, 288), "enabled": True},
        {"package": xiaohe.PACKAGE, "text": "", "description": "", "class_name": "android.widget.EditText", "bounds": (180, 2240, 820, 2340), "enabled": True},
    ]
    obs = Observation(buf.getvalue(), "<hierarchy/>", xiaohe.PACKAGE, xiaohe.PACKAGE + ".MainActivity",
                      (1080, 2400), (1080, 2400), "4.5.0", nodes)
    assert xiaohe.clean_session(obs)
    recorded = {}
    class StubEngine:
        def observe(self):
            return obs
        def perform(self, step, goal, package, postcondition, **kwargs):
            recorded["step"] = step
            recorded["defaults"] = kwargs["defaults"]
    xiaohe.open(StubEngine(), {"text": "测试"})
    assert recorded["step"] == "xiaohe.new_session"
    assert any(
        len(d["actions"]) == 2
        and d["actions"][0]["target"]["value"] == "更多功能"
        and d["actions"][1]["target"]["value"] == "新对话"
        for d in recorded["defaults"]
    )


def test_lazy_ocr_and_status_bar_immune_ocr_cache(connected):
    import io
    from PIL import Image, ImageDraw
    import numpy as np

    device, _, _, frames = connected
    ocr_calls = []
    device._ocr = lambda data, **kwargs: (
        ocr_calls.append(1),
        SimpleNamespace(boxes=[[[30, 200], [180, 200], [180, 240], [30, 240]]], txts=["正文内容"], scores=[0.99]),
    )[1]
    base = Image.new("RGB", (720, 1600), (245, 245, 245))
    buf1 = io.BytesIO()
    base.save(buf1, "PNG")
    frames["png"] = buf1.getvalue()

    # ocr="lazy" does not invoke OCR until .texts is read.
    lazy_obs = device.observe(ocr="lazy")
    assert ocr_calls == []
    assert lazy_obs.package == "com.example.capture"
    assert lazy_obs.texts == [{"text": "正文内容", "confidence": 0.99, "bounds": (30, 200, 180, 240)}]
    assert len(ocr_calls) == 1

    # Inject a systemui status bar node [0,0,720,60]; changing status bar pixels must hit body cache.
    lazy_obs.nodes.append({"package": "com.android.systemui", "text": "12:00", "description": "",
                           "resource_id": "com.android.systemui:id/status_bar", "class_name": "android.widget.FrameLayout",
                           "bounds": (0, 0, 720, 60), "clickable": False, "scrollable": False, "focused": False, "enabled": True})
    device._ocr_cache.clear()
    ocr_calls.clear()
    device.recognize(lazy_obs)
    assert len(ocr_calls) == 1

    clock_tick = base.copy()
    ImageDraw.Draw(clock_tick).rectangle((500, 10, 680, 45), fill=(20, 20, 20))
    buf2 = io.BytesIO()
    clock_tick.save(buf2, "PNG")
    ticked_obs = replace(lazy_obs, png=buf2.getvalue(), texts=[])
    device.recognize(ticked_obs)
    assert len(ocr_calls) == 1
    assert ticked_obs.texts == [{"text": "正文内容", "confidence": 0.99, "bounds": (30, 200, 180, 240)}]

    # Changing pixels below the status bar invalidates body cache and re-runs OCR.
    body_changed = clock_tick.copy()
    ImageDraw.Draw(body_changed).rectangle((40, 300, 300, 360), fill=(10, 10, 10))
    buf3 = io.BytesIO()
    body_changed.save(buf3, "PNG")
    changed_obs = replace(lazy_obs, png=buf3.getvalue(), texts=[])
    device.recognize(changed_obs)
    assert len(ocr_calls) == 2

    # Direct two-probe _settled() skips a 3rd probe when probe matches lossless PNG.
    phone = FakeDevice()
    item = phone.observe()
    capture, _ = fast_capture(phone)
    capture.package = PACKAGE
    capture.viewport = (0, 80, 360, 680)
    matching_rgb = np.asarray(Image.open(io.BytesIO(item.png)).convert("RGB"), dtype=np.uint8)
    probes = []
    phone.observe = lambda **kw: item
    phone.probe_image = lambda: (probes.append(1), matching_rgb)[1]
    assert capture._settled().png == item.png
    assert len(probes) == 2


def test_standalone_headerless_welcome_card_and_obfuscated_search_resilience():
    import io
    from PIL import Image, ImageDraw
    from geo_collector.images import _image, _png
    from geo_collector.platforms import douyin_direct as direct
    from geo_collector.platforms.common import edit
    from test_douyin_direct import DirectPhone
    from test_toutiao import ToutiaoPhone

    # 1. Headerless standalone welcome card (Douyin >=41.x style, no inline divider, no AI医生 row).
    phone = DirectPhone(stage="chat")
    phone.marker = False
    o = phone.observe()
    im = _image(o.png).copy()
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 620, 720, 1370), fill=(243, 243, 244))
    draw.rounded_rectangle((24, 650, 680, 1020), radius=18, fill="white")
    body = (0, 635, 720, 1035)
    nodes = [*o.nodes, {**o.nodes[0], "bounds": body, "class_name": "android.view.ViewGroup"}]
    lines = [
        ("你好，我是小荷健康推出的AI健康咨询助手，", (45, 680, 650, 713)),
        ("可以为你提供全天24小时的健康帮助，快来和我对话吧！", (45, 738, 655, 773)),
        ("你可以这样问我：", (45, 805, 240, 837)),
        ("·小肚子胀胀的怎么回事", (45, 875, 360, 909)),
        ("·便秘怎么快速排便", (45, 946, 320, 980)),
    ]
    texts = [t for t in o.texts if t["text"] != "已开始新会话"]
    for label, bounds in lines:
        l, t, r, b = bounds
        draw.rectangle((l + 2, t + 3, r - 2, b - 4), fill=(68, 68, 70))
        texts.append({"text": label, "bounds": bounds, "confidence": .99})
    headerless = replace(o, nodes=nodes, texts=texts, png=_png(im))
    assert direct.clean_session(headerless)
    assert direct.session_evidence(headerless) == "welcome"

    # Extra user bubble below card must immediately fail clean_session.
    im_bad = _image(headerless.png).copy()
    ImageDraw.Draw(im_bad).rectangle((480, 1080, 690, 1140), fill=(40, 200, 160))
    assert not direct.clean_session(replace(headerless, png=_png(im_bad)))

    # 2. Toutiao search input remains editable even if resource_id is re-obfuscated to :id/zz9.
    tp = ToutiaoPhone()
    tp.stage, tp.focused = "search", True
    tobs = tp.observe()
    field = next(n for n in tobs.nodes if n["resource_id"].endswith(":id/d0"))
    field.update(resource_id="com.ss.android.article.news:id/zz9", text="搜索框，新版本测试词", class_name="", clickable=True)
    selected = edit(tobs, "toutiao", focused=True)
    assert selected is not None and selected["text"] == "新版本测试词"


def test_top_fast_seek_accelerates_long_chat_and_stops_at_user_bubble(tmp_path):
    import numpy as np
    from PIL import Image
    import io

    phone = FakeDevice(references=False)
    phone.height = 3600
    phone.offset = phone.height - 600  # Start at bottom of a 6-screen answer.
    obs_calls = []
    orig_observe = phone.observe
    phone.observe = lambda **kw: (obs_calls.append(1), orig_observe(**kw))[1]
    phone.probe_image = lambda: np.asarray(Image.open(io.BytesIO(orig_observe().png)).convert("RGB"), dtype=np.uint8)

    capture, engine = fast_capture(phone)
    capture.package = PACKAGE
    capture.viewport = (0, 80, 360, 680)
    capture.geometry = ((360, 800), (360, 800))
    capture.counter = 0
    capture.attempt = tmp_path / "attempt"
    capture.attempt.mkdir()

    initial = orig_observe()
    obs_calls.clear()
    top_obs, target = capture._top(initial, phone.question)
    assert target is not None
    assert top_obs.package == PACKAGE
    # Multi-hop upward fast-seek should take far fewer full observations than ~10 swipes.
    assert len(obs_calls) <= 4
    seek_events = [details for name, details in engine.events if name == "top_fast_seek"]
    assert seek_events and any(ev["stop_reason"] in ("bubble_detected", "stable", "max_hops") for ev in seek_events)


def test_top_fast_seek_never_overshoots_older_history_bubble(tmp_path):
    import io
    import numpy as np
    from PIL import Image, ImageDraw
    from geo_collector.capture import _probe_has_user_bubble

    # Older question bubble sits at y=40..100, current question bubble sits at y=900..960,
    # current answer extends down to y=2600. Fast-seek starting at y=2000 must stop at y=900
    # and return the current question rather than jumping past it into older history.
    class MultiHistoryPhone(FakeDevice):
        def __init__(self):
            super().__init__(references=False)
            self.height = 2600
            self.offset = 2000
            self.question = "Current question text"
            self.older_question = "Older session question"

        def observe(self, ocr=False):
            doc = Image.new("RGB", (360, self.height), "white")
            draw = ImageDraw.Draw(doc)
            draw.rounded_rectangle((90, 40, 340, 100), 18, fill="#00bdb2")
            draw.rounded_rectangle((90, 900, 340, 960), 18, fill="#00bdb2")
            rng = np.random.default_rng(7)
            texts = [
                {"text": self.older_question, "confidence": .99, "bounds": (105, 55, 325, 85)},
                {"text": self.question, "confidence": .99, "bounds": (105, 915, 325, 945)},
            ]
            for y in range(140, self.height - 60, 32):
                if 870 <= y <= 985:
                    continue
                line = " ".join(str(n) for n in rng.integers(100, 999, 10))
                draw.text((16, y), line, fill="black")
                texts.append({"text": "Answer " + line, "confidence": .99, "bounds": (16, y, 344, y + 14)})
            screen = Image.new("RGB", (360, 800), "#eeeeee")
            screen.paste(doc.crop((0, round(self.offset), 360, round(self.offset) + 600)), (0, 80))
            buf = io.BytesIO()
            screen.save(buf, format="PNG")
            visible = []
            for t in texts:
                l, top, r, bot = t["bounds"]
                top, bot = top - self.offset + 80, bot - self.offset + 80
                if 80 <= top < bot <= 680:
                    visible.append({**t, "bounds": (round(l), round(top), round(r), round(bot))})
            nodes = [
                {"text": "", "class_name": "android.widget.ScrollView", "scrollable": True, "bounds": (0, 80, 360, 680), "package": self.package},
                {"text": "输入问题", "class_name": "android.widget.EditText", "bounds": (0, 700, 360, 775), "package": self.package},
            ]
            from geo_collector.device import Observation
            return Observation(buf.getvalue(), "<h/>", self.package, "DoctorActivity", (360, 800), (360, 800), "4.6.0", nodes, visible)

    phone = MultiHistoryPhone()
    orig_observe = phone.observe
    phone.probe_image = lambda: np.asarray(Image.open(io.BytesIO(orig_observe().png)).convert("RGB"), dtype=np.uint8)
    capture, engine = fast_capture(phone)
    capture.package = PACKAGE
    capture.viewport = (0, 80, 360, 680)
    capture.geometry = ((360, 800), (360, 800))
    capture.counter = 0
    capture.attempt = tmp_path / "attempt"
    capture.attempt.mkdir()

    top_obs, target = capture._top(orig_observe(), phone.question)
    assert target is not None
    assert _probe_has_user_bubble(top_obs.png, PACKAGE, capture.viewport)
    assert phone.offset >= 600  # Stopped at the current question around y=900, never overshot to y=40.
    seek_events = [details for name, details in engine.events if name == "top_fast_seek"]
    assert any(ev["stop_reason"] == "bubble_detected" for ev in seek_events)


def test_top_fast_seek_search_entry_preserves_three_top_observations_and_degrades_safely(tmp_path):
    import io
    import numpy as np
    from PIL import Image, ImageDraw
    from geo_collector.device import DeviceError, Observation

    # No-bubble search landing page (like Douyin / Toutiao MiniApp).
    class NoBubblePhone(FakeDevice):
        def __init__(self):
            super().__init__(references=False)
            self.height = 3000
            self.offset = 2400

        def observe(self, ocr=False):
            doc = Image.new("RGB", (360, self.height), "white")
            draw = ImageDraw.Draw(doc)
            rng = np.random.default_rng(11)
            texts = []
            for y in range(40, self.height - 60, 30):
                line = " ".join(str(n) for n in rng.integers(100, 999, 12))
                draw.text((16, y), line, fill="black")
                texts.append({"text": "医生建议正文 " + line, "confidence": .99, "bounds": (16, y, 344, y + 14)})
            screen = Image.new("RGB", (360, 800), "#eeeeee")
            screen.paste(doc.crop((0, round(self.offset), 360, round(self.offset) + 600)), (0, 80))
            buf = io.BytesIO()
            screen.save(buf, format="PNG")
            visible = []
            for t in texts:
                l, top, r, bot = t["bounds"]
                top, bot = top - self.offset + 80, bot - self.offset + 80
                if 80 <= top < bot <= 680:
                    visible.append({**t, "bounds": (round(l), round(top), round(r), round(bot))})
            nodes = [
                {"text": "", "class_name": "android.widget.ScrollView", "scrollable": True, "bounds": (0, 80, 360, 680), "package": self.package},
                {"text": "输入问题", "class_name": "android.widget.EditText", "bounds": (0, 700, 360, 775), "package": self.package},
            ]
            return Observation(buf.getvalue(), "<h/>", self.package, "MiniApp", (360, 800), (360, 800), "1", nodes, visible)

    # 1. Normal fast-seek on search entry skips intermediate full observations & keeps 3 identical top_observations.
    phone = NoBubblePhone()
    obs_calls = []
    orig = phone.observe
    phone.observe = lambda **kw: (obs_calls.append(1), orig(**kw))[1]
    phone.probe_image = lambda: np.asarray(Image.open(io.BytesIO(orig().png)).convert("RGB"), dtype=np.uint8)
    capture, engine = fast_capture(phone)
    capture.package = PACKAGE
    capture.viewport = (0, 80, 360, 680)
    capture.geometry = ((360, 800), (360, 800))
    capture.counter = 0
    capture.attempt = tmp_path / "search-ok"
    capture.attempt.mkdir()
    capture._search_source = lambda q: tmp_path / "entry-source"

    initial = orig()
    obs_calls.clear()
    top_obs, target = capture._top(initial, phone.question)
    assert target["question_visible"] is False
    assert len(target["top_observations"]) == 3
    assert phone.offset == 0
    # 1 settled at top + 2 unchanged confirmations = 3 (instead of ~9 without fast-seek).
    assert len(obs_calls) <= 4
    seek_events = [d for n, d in engine.events if n == "top_fast_seek"]
    assert seek_events and all(ev["search_entry"] is True for ev in seek_events)
    assert seek_events[0]["stop_reason"] == "max_hops"
    assert any(ev["stop_reason"] == "stable" for ev in seek_events)

    # 2. Broken probe_image gracefully degrades to lossless loop and still succeeds.
    phone2 = NoBubblePhone()
    phone2.offset = 900
    phone2.probe_image = lambda: (_ for _ in ()).throw(RuntimeError("codec failed"))
    capture2, engine2 = fast_capture(phone2)
    capture2.package = PACKAGE
    capture2.viewport = (0, 80, 360, 680)
    capture2.geometry = ((360, 800), (360, 800))
    capture2.counter = 0
    capture2.attempt = tmp_path / "search-degrade"
    capture2.attempt.mkdir()
    capture2._search_source = lambda q: tmp_path / "entry-source"
    _, target2 = capture2._top(phone2.observe(), phone2.question)
    assert target2["question_visible"] is False and len(target2["top_observations"]) == 3
    assert any(n == "top_fast_seek" and d["stop_reason"] == "probe_error" for n, d in engine2.events)

    # 3. DeviceError from probe_image propagates immediately (never swallowed).
    phone3 = NoBubblePhone()
    phone3.probe_image = lambda: (_ for _ in ()).throw(DeviceError("手机仍被锁定"))
    capture3, _ = fast_capture(phone3)
    capture3.package = PACKAGE
    capture3.viewport = (0, 80, 360, 680)
    capture3.geometry = ((360, 800), (360, 800))
    capture3.counter = 0
    capture3.attempt = tmp_path / "search-locked"
    capture3.attempt.mkdir()
    capture3._search_source = lambda q: tmp_path / "entry-source"
    with pytest.raises(DeviceError, match="锁定"):
        capture3._top(phone3.observe(), phone3.question)


def test_top_fast_seek_is_disabled_for_douyin_direct(tmp_path):
    import io
    import numpy as np
    from PIL import Image

    phone = FakeDevice(references=False)
    phone.package = "com.ss.android.ugc.aweme"
    phone.height = 1800
    phone.offset = 1200
    orig = phone.observe
    probe_calls = []
    phone.probe_image = lambda: (probe_calls.append(1), np.asarray(Image.open(io.BytesIO(orig().png)).convert("RGB"), dtype=np.uint8))[1]
    capture, engine = fast_capture(phone)
    engine.state["entry"] = "douyin-direct"
    capture.package = phone.package
    capture.answer_page_check = lambda obs: True
    capture.viewport = (0, 80, 360, 680)
    capture.geometry = ((360, 800), (360, 800))
    capture.counter = 0
    capture.attempt = tmp_path / "direct-top"
    capture.attempt.mkdir()
    capture._direct_identity_verified = lambda q: True
    capture._direct_tail_ready = True

    top_obs, target = capture._top(orig(), phone.question)
    assert target is not None
    assert not any(n == "top_fast_seek" for n, _ in engine.events)
    assert len(capture._direct_backtrack) >= 2


def test_top_checks_final_settled_frame_at_deadline_and_uses_180s_budget(tmp_path):
    phone = FakeDevice(references=False)
    phone.height = 1400
    phone.offset = 700
    now = [0.0]

    def fake_clock():
        return now[0]

    capture, _ = fast_capture(phone)
    capture._clock = fake_clock
    capture._sleep = lambda _: None
    capture.package = PACKAGE
    capture.viewport = (0, 80, 360, 680)
    capture.geometry = ((360, 800), (360, 800))
    capture.counter = 0
    capture.attempt = tmp_path / "top-deadline"
    capture.attempt.mkdir()

    orig_settled = capture._settled
    def slow_settled(*args, **kwargs):
        # Advance clock past the 180s budget on the exact scroll that reveals the bubble!
        phone.offset = 0
        now[0] += 200.0
        return orig_settled(*args, **kwargs)

    capture._settled = slow_settled
    top_obs, target = capture._top(phone.observe(), phone.question)
    assert target is not None
    assert top_obs is not None


def test_rapidocr_params_and_device_clear_text(monkeypatch):
    from types import SimpleNamespace
    from geo_collector.device import Device, rapidocr_params

    params = rapidocr_params()
    assert params["Global.use_cls"] is False
    assert params["Global.max_side_len"] == 1600
    assert params["EngineConfig.onnxruntime.enable_cpu_mem_arena"] is True
    assert 1 <= int(params["EngineConfig.onnxruntime.intra_op_num_threads"]) <= 4
    assert params["EngineConfig.onnxruntime.inter_op_num_threads"] == 1

    # Device.clear_text uses accessibility fast path when EditText clears directly.
    d = Device.__new__(Device)
    d._closed = False
    d._guard = lambda pkg: (1080, 2400)
    set_calls = []

    class FakeTarget:
        exists = True
        info = {"text": ""}
        def set_text(self, value):
            set_calls.append(value)

    d._device = lambda **kw: FakeTarget()
    d.clear_text("com.ss.android.ugc.aweme")
    assert set_calls == [""]

    # Falls back to AdbKeyboard clear_text and restores original IME when accessibility leaves text.
    ime_events = []
    class StickyTarget:
        exists = True
        info = {"text": "still there"}
        def set_text(self, value):
            pass

    class FakeU2:
        def __call__(self, **kw):
            return StickyTarget()
        def current_ime(self):
            return "com.sohu.ime/.SogouIME"
        def set_input_ime(self, enabled):
            ime_events.append(("set_input_ime", enabled))
        def clear_text(self):
            ime_events.append(("clear_text", True))

    d._device = FakeU2()
    d.foreground = lambda: ("com.ss.android.ugc.aweme", ".MiniApp")
    d._shell = lambda *args: (ime_events.append(("shell", args)), "")[1]
    d.clear_text("com.ss.android.ugc.aweme")
    assert ("set_input_ime", True) in ime_events
    assert ("clear_text", True) in ime_events
