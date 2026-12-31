"""Regression tests for production hardening fixes:
1. MIUI/Android unbound AdbKeyboard auto-rebind & system IME restoration.
2. Douyin-direct truncated/wrapped drug monograph filtering & long/split citation list parsing.
3. Multi-point citation detail tap retries, floating-arrow dodging & header back-button return.
4. Zero-token media_masks reuse on pixel_mismatch with suspected_dynamic_media.
"""
from __future__ import annotations

from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from geo_collector.capture import AnswerCapture
from geo_collector.capture_state import answer_viewport, citation_detail_rows
from geo_collector.device import Device, Observation
from geo_collector.playbook import PlaybookStore
from test_capture import FakeDevice, fast_capture
from test_citation_details import DETAIL_ACTIVITY, FakeDirectCitationPhone, FakeEngine, MINIAPP_ACTIVITY, PACKAGE
from test_device import FakeU2, png


def _noise_patch(width: int, height: int, *, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(25, 230, size=(height, width, 3), dtype=np.uint8), "RGB")


class AdbBroadcastError(RuntimeError):
    """Mirrors uiautomator2.exceptions.AdbBroadcastError by class name."""


class _StuckImeU2(FakeU2):
    def __init__(self, *, fail_clear_times: int = 0, fail_input_times: int = 0, hide_error: bool = False):
        super().__init__()
        self.package = PACKAGE
        self.ime = "com.github.uiautomator/.AdbKeyboard"
        self.bound = False
        self.fail_clear_times = fail_clear_times
        self.fail_input_times = fail_input_times
        self.hide_error = hide_error
        self.clear_attempts = 0
        self.send_attempts = 0

    def shell(self, args, **_kwargs):
        if args in (["ime", "list", "-s"], ["ime", "list", "-s", "-a"]):
            return SimpleNamespace(
                output="com.baidu.input_mi/.ImeService\ncom.github.uiautomator/.AdbKeyboard\n",
                exit_code=0,
            )
        if args[:2] == ["ime", "set"]:
            self.ime = args[2]
            if "AdbKeyboard" not in self.ime:
                self.bound = False
            self.calls.append(("ime_set", self.ime))
            return SimpleNamespace(output="", exit_code=0)
        return super().shell(args, **_kwargs)

    def set_input_ime(self, enabled):
        self.calls.append(("set_input_ime", enabled))
        if not enabled:
            self.ime = "com.baidu.input_mi/.ImeService"
            self.bound = False
            return
        # Mirrors uiautomator2 bug: if current_ime() is already AdbKeyboard, returns early without binding!
        if self.ime == "com.github.uiautomator/.AdbKeyboard":
            return
        self.ime = "com.github.uiautomator/.AdbKeyboard"
        self.bound = True

    def clear_text(self):
        self.clear_attempts += 1
        self.calls.append(("clear_text", self.bound))
        if not self.bound or self.clear_attempts <= self.fail_clear_times:
            raise AdbBroadcastError("broadcast ADB_KEYBOARD_CLEAR_TEXT failed: None")

    def send_keys(self, text, clear=True):
        self.send_attempts += 1
        self.calls.append(("send_keys", text, clear, self.bound))
        if self.hide_error:
            raise AdbBroadcastError("broadcast ADB_KEYBOARD_HIDE failed: None")
        if not self.bound or self.send_attempts <= self.fail_input_times:
            raise AdbBroadcastError("broadcast ADB_KEYBOARD_CLEAR_TEXT failed: None")


def _make_device(monkeypatch, fake_u2):
    monkeypatch.setattr("geo_collector.device.time.sleep", lambda _: None)
    monkeypatch.setattr("geo_collector.device.u2.connect", lambda serial: fake_u2)
    sample_png = png()
    monkeypatch.setattr(
        "geo_collector.device.subprocess.run",
        lambda cmd, **kw: SimpleNamespace(
            returncode=0,
            stdout=sample_png if "screencap" in cmd else b"List of devices attached\ndev-miui\tdevice\n",
            stderr=b"",
        ),
    )
    dev = Device("dev-miui", adb="adb")
    dev._adb_device = None
    dev._raw_screencap = False
    return dev


def test_adb_keyboard_unbound_rebinds_and_restores_system_ime_on_clear_and_input(monkeypatch):
    # Case 1: device enters clear_text() already stuck on unbound AdbKeyboard.
    fake = _StuckImeU2()
    dev = _make_device(monkeypatch, fake)
    dev.clear_text(PACKAGE)
    assert fake.clear_attempts == 1
    assert ("ime_set", "com.baidu.input_mi/.ImeService") in fake.calls
    assert fake.ime == "com.baidu.input_mi/.ImeService"

    # Case 2: device starts on normal system IME, AdbKeyboard fails twice with broadcast error, succeeds on 3rd try.
    fake2 = _StuckImeU2(fail_input_times=2)
    fake2.ime = "com.baidu.input_mi/.ImeService"
    dev2 = _make_device(monkeypatch, fake2)
    dev2.input_text("速效救心丸怎么吃", PACKAGE, clear=True)
    assert fake2.send_attempts == 3
    assert fake2.ime == "com.baidu.input_mi/.ImeService"

    # Case 3: ADB_KEYBOARD_HIDE happens AFTER text is entered -> MUST NOT replay send_keys!
    fake3 = _StuckImeU2(hide_error=True)
    fake3.ime = "com.baidu.input_mi/.ImeService"
    dev3 = _make_device(monkeypatch, fake3)
    with pytest.raises(AdbBroadcastError, match="ADB_KEYBOARD_HIDE"):
        dev3.input_text("严禁重放", PACKAGE, clear=True)
    assert fake3.send_attempts == 1
    assert fake3.ime == "com.baidu.input_mi/.ImeService"


def _obs_with_texts(texts, *, size=(1080, 2400)):
    w, h = size
    buf = BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, format="PNG")
    return Observation(
        png=buf.getvalue(),
        xml="<hierarchy/>",
        package=PACKAGE,
        activity=MINIAPP_ACTIVITY,
        logical_size=(w, h),
        physical_size=(w, h),
        version="40.5.0",
        nodes=[],
        texts=[{"text": t, "confidence": 0.99, "bounds": b} for t, b in texts],
    )


def test_citation_monograph_detection_handles_truncated_and_wrapped_rows():
    header = {"text": "参考4篇药品说明书和2篇医学文献", "bounds": (80, 500, 560, 545)}
    obs = _obs_with_texts([
        (header["text"], header["bounds"]),
        ("1. 速效救心丸 40mg*60丸*3瓶_药品说明书...", (80, 570, 990, 615)),
        ("2. 速效救心丸 40mg*60丸*3瓶_药品说...", (80, 635, 990, 680)),
        ("3. 速效救心丸 40mg*60丸_说明书 药监局", (80, 700, 990, 745)),
        ("4. 速效救心丸 40mg*60丸", (80, 765, 620, 810)),
        ("药品说明书 药监局", (120, 818, 420, 858)),
        ("5. 药品说明书中儿童用药信息调查分析", (80, 885, 860, 930)),
        ("6. 速效救心丸治疗冠心病心绞痛疗效分析", (80, 955, 920, 1000)),
    ])
    parsed = citation_detail_rows(obs, (0, 320, 1080, 1958), header, max_total=6)
    assert [r["index"] for r in parsed["monographs"]] == [1, 2, 3, 4]
    assert [r["index"] for r in parsed["literature"]] == [5, 6]


def test_citation_detail_rows_handles_wrapped_titles_split_numbers_and_single_ocr_skip():
    obs = _obs_with_texts([
        ("12. Efficacy of Povidone-Iodine Mouthwash in Severe", (80, 420, 980, 465)),
        ("Periodontitis Randomized Controlled Clinical Trial", (120, 475, 960, 520)),
        ("and Long-Term Follow-up Analysis", (120, 530, 740, 575)),
        # Gap from row 12's first-line bottom (465) to row 13 top (690) is 225px (~9.4% of 2400) > old 7.5% limit!
        # Also row 13's number prefix is split into a separate OCR box.
        ("13.", (80, 690, 132, 735)),
        ("冠心病心绞痛联合治疗临床疗效观察", (142, 692, 860, 737)),
        # Row 14 OCR number missed/garbled -> row 15 still parsed without premature break!
        ("l4 冠心病指南更新摘要", (80, 765, 640, 810)),
        ("15. 急性冠脉综合征二级预防专家共识", (80, 840, 860, 885)),
    ])
    parsed = citation_detail_rows(obs, (0, 320, 1080, 1958), header=None, min_index=12, max_total=15)
    assert [r["index"] for r in parsed["literature"]] == [12, 13, 15]
    assert "冠心病心绞痛联合治疗临床疗效观察" in parsed["literature"][1]["title"]


def test_wait_citation_detail_retries_alternate_horizontal_offsets_and_dodges_floating_arrow(tmp_path):
    phone = FakeDirectCitationPhone()
    source = phone.observe(ocr=True)
    vp = answer_viewport(source)
    cap = AnswerCapture(phone, FakeEngine(tmp_path, entry="douyin-direct"))
    cap.package, cap.viewport = PACKAGE, vp
    cap.geometry = source.logical_size, source.physical_size
    now = [0.0]
    cap._clock = lambda: now[0]
    cap._sleep = lambda dt: now.__setitem__(0, now[0] + dt)
    cap.settle_seconds = 12.0

    # Lower-third row spanning across the center floating arrow zone [0.44*W, 0.56*W]
    lower_row = {"index": 1, "title": phone.items[0][1], "bounds": (50, int(vp[3] * 0.85), 670, int(vp[3] * 0.89))}
    pts = cap._citation_tap_points(source, lower_row)
    assert len(pts) >= 2
    pw = source.physical_size[0]
    assert not (pw * 0.44 <= pts[0][0] <= pw * 0.56)

    # First tap misses (dead zone); second retry at alternate x opens detail cleanly!
    taps = []
    def fake_tap(point, expected_package):
        taps.append(point)
        if point[0] > 320:
            phone.open_detail = phone.items[0]

    phone.tap = fake_tap
    row = {"index": 1, "title": phone.items[0][1], "bounds": (50, 460, 670, 505)}
    cand_pts = cap._citation_tap_points(source, row)
    detail = cap._wait_citation_detail(source, row, cand_pts[0], retry_points=cand_pts[1:])
    assert detail.activity == DETAIL_ACTIVITY
    assert len(taps) == 1 and taps[0] == cand_pts[1]


def test_return_from_citation_detail_falls_back_to_header_back_button(tmp_path):
    phone = FakeDirectCitationPhone()
    source = phone.observe(ocr=True)
    phone.open_detail = phone.items[0]
    detail = phone.observe(ocr=True)
    # Add a clickable top-left back button to detail observation
    detail_with_btn = replace(
        detail,
        nodes=[
            *detail.nodes,
            {
                "package": PACKAGE,
                "class_name": "android.widget.ImageView",
                "text": "",
                "description": "返回",
                "clickable": True,
                "bounds": (16, 60, 96, 140),
            },
        ],
    )
    cap = AnswerCapture(phone, FakeEngine(tmp_path, entry="douyin-direct"))
    cap.package, cap.viewport = PACKAGE, answer_viewport(source)
    cap.geometry = source.logical_size, source.physical_size
    now = [0.0]
    cap._clock = lambda: now[0]
    cap._sleep = lambda dt: now.__setitem__(0, now[0] + dt)
    cap.settle_seconds = 10.0

    # Hardware back does nothing on this WebView; tapping top-left '返回' button closes it!
    actions = []
    phone.press = lambda key, expected_package: actions.append(("press", key))
    def fake_tap(pt, expected_package):
        actions.append(("tap", pt))
        phone.open_detail = None
    phone.tap = fake_tap
    orig_observe = phone.observe
    phone.observe = lambda ocr=False: detail_with_btn if phone.open_detail else orig_observe(ocr=ocr)

    returned = cap._return_from_citation_detail(detail_with_btn)
    assert returned.activity == MINIAPP_ACTIVITY
    assert ("press", "back") in actions
    assert any(a[0] == "tap" and 16 <= a[1][0] <= 96 and 60 <= a[1][1] <= 140 for a in actions)


def test_promoted_media_mask_heals_pixel_mismatch_at_zero_token(tmp_path):
    from geo_collector.capture_verify import verify_capture_images
    from geo_collector.platforms import PACKAGES
    from geo_collector.recovery import StepEngine
    from geo_collector.rules import RuleStore
    from geo_collector.tasks import activate, bind_tasks
    from geo_collector.workflow import save_run

    class NarrowDynamicBoxPhone(FakeDevice):
        """Draws a localized dynamic box confined inside the left band so the middle & right bands still match
        (raising pixel_mismatch + suspected_dynamic_media=True rather than weak_bands)."""
        serial = "phone-pixel-mismatch-mask"

        def __init__(self):
            super().__init__(references=False)
            self.package = PACKAGES["xiaohe"]

        def observe(self, ocr=False):
            obs = super().observe(ocr)
            if self.offset < 0:
                return obs
            im = Image.open(BytesIO(obs.png)).convert("RGB")
            vp_top, vp_bottom = 110, 680
            off = int(round(self.offset))
            vis_top = max(vp_top, vp_top + (340 - off))
            vis_bottom = min(vp_bottom, vp_top + (460 - off))
            if vis_bottom > vis_top + 20:
                # Confined strictly to x=[20..120] on 360px frame (left band only -> pixel_mismatch!)
                patch = _noise_patch(100, int(vis_bottom - vis_top), seed=900 + off)
                im.paste(patch, (20, int(vis_top)))
            buf = BytesIO()
            im.save(buf, format="PNG")
            return replace(obs, png=buf.getvalue())

    phone = NarrowDynamicBoxPhone()
    first_obs = phone.observe(ocr=False)
    store = RuleStore(tmp_path / "rules")
    pb = PlaybookStore(store.root)
    ctx = {
        "activity": first_obs.activity,
        "version": first_obs.version,
        "logical_size": list(first_obs.logical_size),
        "physical_size": list(first_obs.physical_size),
    }
    # Pre-promote a media mask matching the left column [20..120] on the 360x570 viewport
    pb.promote_media_masks(
        phone.package,
        "xiaohe",
        [[20, 120, 120, 260]],
        [360, 570],
        ctx,
    )

    cap, _ = fast_capture(phone)
    run_dir = tmp_path / "run"
    task = {"entry": "xiaohe", "index": 1, "text": phone.question, "phase": "capture", "status": "running"}
    state = {
        "mode": "current",
        "entries": ["xiaohe"],
        "questions": [{"index": 1, "text": phone.question}],
        "tasks": [task],
        "cursor": 0,
        "status": "running",
        "rule_root": str(store.root),
    }
    bind_tasks(state, phone.serial, new=True)
    activate(state, task)
    save_run(run_dir, state)
    cap.engine = StepEngine(phone, store, run_dir, state)
    debug, delivery = run_dir / "调试产物" / "xiaohe" / "001", run_dir / "交付图片" / "xiaohe" / "001"

    # Must auto-heal pixel_mismatch at 0-token with ZERO pauses and pass offline verify_capture_images!
    res = cap.run(phone.question, phone.package, delivery, debug)
    assert res["end_confirmed"] is True
    assert any(s.get("media_regions") for s in res["seams"])
    assert state.get("agent_requests", 0) == 0
    verify_capture_images(res, debug, delivery)


def test_compact_inline_card_accepts_short_drug_and_indication_text():
    """Real Douyin Xiaohe card for 速效救心丸 ('气滞血瘀型冠心病|心绞痛', width ~38%) passes text-only."""
    from geo_collector.capture_state import product_state

    obs = _obs_with_texts([
        ("参考药品", (70, 990, 249, 1049)),
        ("速效救心丸>", (116, 1090, 373, 1140)),
        ("去购买", (800, 1120, 936, 1178)),
        ("气滞血瘀型冠心病心绞痛", (121, 1162, 536, 1202)),
    ])
    ps = product_state(obs, (0, 320, 1080, 1958))
    assert ps["present"] is True and ps["mode"] == "inline"
    assert ps["complete"] is True and ps["text_only"] is True and ps["images_ready"] is True


def test_citation_detail_retries_once_after_transient_spinner_timeout(tmp_path, monkeypatch):
    from geo_collector.platforms import douyin_direct as direct
    from geo_collector.storage import write_json
    from test_citation_details import _make_detail_png, _seed_direct_submission

    class OneTimeSpinnerPhone(FakeDirectCitationPhone):
        def __init__(self):
            super().__init__()
            self.detail_opens = 0
            self.hang_current = False

        def tap(self, point, expected_package):
            super().tap(point, expected_package)
            if self.open_detail is not None and self.open_detail[0] == 2:
                self.detail_opens += 1
                self.hang_current = (self.detail_opens == 1)

        def observe(self, ocr=False):
            obs = super().observe(ocr=ocr)
            if self.open_detail is not None and self.hang_current:
                return replace(
                    obs,
                    png=_make_detail_png(99, blank=True, scale=self.scale),
                    texts=[{"text": "C", "bounds": (340, 760, 380, 800), "confidence": 0.9}],
                )
            return obs

    phone = OneTimeSpinnerPhone()
    engine = FakeEngine(tmp_path / "run", entry="douyin-direct")
    debug, proof = _seed_direct_submission(tmp_path, phone, engine)
    monkeypatch.setattr(direct, "submission_evidence", lambda task, run_dir: proof)
    delivery = tmp_path / "run/交付图片/douyin-direct/001"

    capture = AnswerCapture(phone, engine, answer_page_check=direct.answer_ready, answer_page_error=direct.ANSWER_PAGE_ERROR)
    now = [0.0]
    capture._clock = lambda: now[0]
    capture._sleep = lambda dt: now.__setitem__(0, now[0] + max(float(dt), 0.35))
    capture.quiet_seconds = 0
    capture.settle_seconds = 1.5

    result = capture.run(phone.question, PACKAGE, delivery, debug)
    assert phone.detail_opens == 2
    assert result["citation_details"]["complete"] is True
    assert [item["index"] for item in result["citation_details"]["items"]] == [1, 2]
    assert any(ev[0] == "citation_detail_retry_after_timeout" for ev in engine.events)
