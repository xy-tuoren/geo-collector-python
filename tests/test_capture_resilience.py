"""Regression tests for real-batch capture resilience (q200/q150/q216/keyboard)."""
from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from geo_collector.capture import AnswerCapture, answer_viewport, question_bubble
from geo_collector.device import Observation, _input_method_shown
from geo_collector.images import CaptureError
from geo_collector.platforms import xiaohe
from test_capture import FakeDevice, FakeEngine


def _png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_xiaohe_question_bubble_matches_xml_and_teal_pixels_when_ocr_confuses_cjk_variant():
    """Reproduces real q200: RapidOCR reads 减 as traditional 減 inside teal bubble."""
    img = Image.new("RGB", (1080, 2400), "white")
    draw = ImageDraw.Draw(img)
    # Complete right-aligned Xiaohe teal bubble (exclusive bounds 339, 432, 1025, 560)
    draw.rounded_rectangle((339, 432, 1024, 559), 36, fill="#00bdb2")
    nodes = [
        {"package": xiaohe.PACKAGE, "class_name": "android.widget.ScrollView", "scrollable": True,
         "bounds": (0, 326, 1080, 2025), "text": "", "description": ""},
        {"package": xiaohe.PACKAGE, "class_name": "android.widget.EditText", "clickable": True,
         "bounds": (160, 2180, 1036, 2334), "text": "输入问题 或 按住说话", "description": ""},
        {"package": xiaohe.PACKAGE, "class_name": "android.widget.TextView", "focused": False,
         "bounds": (383, 465, 981, 527), "text": "立天舒降脂通便胶囊能减肥吗", "description": "立天舒降脂通便胶囊能减肥吗"},
    ]
    ocr_with_variant = [
        {"text": "立天舒降脂通便胶囊能減肥吗", "confidence": 0.98, "bounds": (382, 471, 982, 521)},
    ]
    obs = Observation(_png_bytes(img), "<hierarchy/>", xiaohe.PACKAGE, "MainActivity",
                      (1080, 2400), (1080, 2400), "4.0.0", nodes, ocr_with_variant)
    vp = answer_viewport(obs)
    qb = question_bubble(obs, "立天舒降脂通便胶囊能减肥吗", vp)
    assert qb is not None
    assert qb["method"] == "xiaohe_question_node_and_teal_bubble"
    assert qb["bounds"] == (339, 432, 1025, 560)

    # Painting white over the bubble (tampered/plain answer prose) MUST be rejected.
    plain = Image.new("RGB", (1080, 2400), "white")
    obs_plain = Observation(_png_bytes(plain), "<hierarchy/>", xiaohe.PACKAGE, "MainActivity",
                            (1080, 2400), (1080, 2400), "4.0.0", nodes, ocr_with_variant)
    assert question_bubble(obs_plain, "立天舒降脂通便胶囊能减肥吗", vp) is None

    # Focused EditText matching the question MUST NEVER match.
    nodes_focused = [*nodes[:2], {**nodes[2], "focused": True}]
    obs_focused = Observation(_png_bytes(img), "<hierarchy/>", xiaohe.PACKAGE, "MainActivity",
                              (1080, 2400), (1080, 2400), "4.0.0", nodes_focused, ocr_with_variant)
    assert question_bubble(obs_focused, "立天舒降脂通便胶囊能减肥吗", vp) is None


@pytest.mark.parametrize("gain", [2.4, 4.5])
def test_position_breaks_high_gain_overshoot_pingpong_and_converges(gain):
    """Reproduces real q150/q212: ratio ~0.274 with high swipe gain used to ping-pong 8 times."""
    class SlipperyBubbleDevice(FakeDevice):
        def __init__(self, swipe_gain: float):
            super().__init__(references=False)
            self.height = 1800
            self.bubble_y = 165  # 165 / 600 = 0.275
            self.gain = swipe_gain

        def observe(self, ocr=False):
            doc = Image.new("RGB", (360, self.height), "white")
            draw = ImageDraw.Draw(doc)
            rng = np.random.default_rng(11)
            for y in range(12, self.bubble_y - 24, 28):
                draw.text((16, y), "PREV " + " ".join(str(n) for n in rng.integers(100, 999, 6)), fill="#666666")
            draw.rounded_rectangle((90, self.bubble_y, 340, self.bubble_y + 70), 20, fill="#00bdb2")
            draw.text((120, self.bubble_y + 24), "Example full question", fill="white")
            texts = [{"text": self.question, "confidence": .99,
                      "bounds": (115, self.bubble_y + 20, 320, self.bubble_y + 44)}]
            for y in range(self.bubble_y + 95, self.height - 20, 28):
                line = "Answer content " + " ".join(str(n) for n in rng.integers(100, 999, 6))
                draw.text((16, y), line, fill="black")
                texts.append({"text": line, "confidence": .99, "bounds": (16, y, 340, y + 16)})
            screen = Image.new("RGB", (360, 800), "#eeeeee")
            screen.paste(doc.crop((0, round(self.offset), 360, round(self.offset) + 600)), (0, 80))
            visible = []
            for item in texts:
                l, t, r, b = item["bounds"]
                t, b = t - self.offset + 80, b - self.offset + 80
                if 80 <= t < b <= 680:
                    visible.append({**item, "bounds": (l, t, r, b)})
            nodes = [
                {"text": "", "class_name": "android.widget.ScrollView", "scrollable": True,
                 "bounds": (0, 80, 360, 680), "package": self.package},
                {"text": "输入问题", "class_name": "android.widget.EditText",
                 "bounds": (0, 700, 360, 775), "package": self.package},
            ]
            return Observation(_png_bytes(screen), "<hierarchy/>", self.package, "DoctorActivity",
                               (360, 800), (360, 800), "1", nodes, visible)

        def swipe(self, start, end, duration=.4, expected_package=None):
            self.swipes.append((start, end, duration))
            # Slow drags damp real-world fling gain partially, extreme gain stays slippery.
            eff_gain = self.gain * (0.75 if duration >= 0.55 else 1.0)
            delta = (start[1] - end[1]) * eff_gain
            self.offset = max(0, min(max(0, self.height - 600), self.offset + delta))

    dev = SlipperyBubbleDevice(gain)
    eng = FakeEngine(dev)
    cap = AnswerCapture(dev, eng)
    cap._sleep = lambda _: None
    cap.package = dev.package
    cap.viewport = (0, 80, 360, 680)
    cap.geometry = ((360, 800), (360, 800))
    obs, target = cap._position(dev.observe(), dev.question)
    ratio = (target["bounds"][1] - cap.viewport[1]) / (cap.viewport[3] - cap.viewport[1])
    assert ratio <= 0.35
    assert len(dev.swipes) < 8


def test_complete_slow_probe_trips_circuit_breaker_and_static_frame_settles_near_deadline(tmp_path):
    """Reproduces real q216: slow probe + near-deadline static frame must not report '视口持续变化'."""
    clock = [0.0]

    class SlowProbeDevice(FakeDevice):
        def probe_image(self):
            clock[0] += 3.5  # slow RPC (>2.5s) should trip fast_seek circuit breaker immediately
            return np.asarray(Image.open(BytesIO(self.screenshot())).convert("RGB"), dtype=np.uint8)

    dev = SlowProbeDevice(references=False)
    dev.offset = dev.height - 600  # already at bottom, static screen
    eng = FakeEngine(dev)
    cap = AnswerCapture(dev, eng)
    cap._clock = lambda: clock[0]
    cap._sleep = lambda s: clock.__setitem__(0, clock[0] + s)
    cap.package = dev.package
    cap.viewport = (0, 80, 360, 680)
    cap.geometry = ((360, 800), (360, 800))
    cap.attempt = tmp_path
    cap.counter = 0
    cap.generation_timeout_seconds = 60.0
    cap.settle_seconds = 12.0
    cap.quiet_seconds = 2.0

    initial = dev.observe(ocr=True)
    result = cap._complete(initial, dev.question)
    assert result is not None
    assert any(ev == "complete_fast_seek" and d["stop_reason"] == "slow_probe" for ev, d in eng.events)

    # _settled must still raise if screen genuinely changes continuously past expires.
    tick = [0]

    class ChangingDevice(FakeDevice):
        def screenshot(self):
            tick[0] += 1
            img = Image.new("RGB", (360, 800), ((tick[0] * 37) % 255, 100, 150))
            return _png_bytes(img)

    cdev = ChangingDevice(references=False)
    ceng = FakeEngine(cdev)
    ccap = AnswerCapture(cdev, ceng)
    cclock = [0.0]
    ccap._clock = lambda: cclock[0]
    ccap._sleep = lambda s: cclock.__setitem__(0, cclock[0] + s)
    ccap.package = cdev.package
    ccap.viewport = (0, 80, 360, 680)
    ccap.geometry = ((360, 800), (360, 800))
    ccap.settle_seconds = 1.0
    with pytest.raises(CaptureError, match="持续变化"):
        ccap._settled(deadline=0.5)


def test_soft_keyboard_detection_and_safe_dismissal(tmp_path):
    assert _input_method_shown("mShowRequested=true mInputShown=true") is True
    assert _input_method_shown("mShowRequested=false mInputShown=false") is False
    assert _input_method_shown("mIsInputViewShown=true") is True
    assert _input_method_shown("unrelated output") is None

    class KeyboardDevice(FakeDevice):
        def __init__(self):
            super().__init__(references=False)
            self._kb_open = True
            self.hide_calls = 0

        def keyboard_visible(self) -> bool:
            return self._kb_open

        def hide_keyboard(self, expected_package: str) -> bool:
            assert expected_package == self.package
            self.hide_calls += 1
            self._kb_open = False
            return True

    dev = KeyboardDevice()
    eng = FakeEngine(dev)
    cap = AnswerCapture(dev, eng)
    cap.package = dev.package
    assert cap._dismiss_keyboard() is True
    assert dev.hide_calls == 1
    assert any(ev == "soft_keyboard_detected" for ev, _ in eng.events)
    assert any(ev == "soft_keyboard_dismissed" for ev, _ in eng.events)

    # Never dismiss keyboard during terminal products_resume or inflight actions.
    dev._kb_open = True
    eng.state["products_resume"] = {"phase": "list"}
    assert cap._dismiss_keyboard() is False
    assert dev.hide_calls == 1
    eng.state.pop("products_resume")
    eng.state["inflight"] = {"step": "xiaohe.send"}
    assert cap._dismiss_keyboard() is False
    assert dev.hide_calls == 1
