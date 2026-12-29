"""A paused seam is independently reproducible without authority to operate the device."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw
import pytest

from geo_collector.handoff import handoff_summary
from geo_collector.recovery import NeedsRepair, StepEngine, submit_repair
from geo_collector.rules import RuleStore
from geo_collector.storage import read_json
from geo_collector.triage import classify_failure
from test_capture import FakeDevice, fast_capture


@pytest.mark.parametrize("reason,code", [
    ("No matching overlap supported by multiple informative content bands", "weak_bands"),
    ("Candidate overlap failed original-pixel verification", "pixel_mismatch"),
    ("Multiple distinct overlaps match; refusing to crop ambiguous content", "ambiguous"),
    ("Medicine overlap lacks two independent unique content anchors", "medicine_anchors"),
])
def test_exact_legacy_messages_are_diagnostics_only(reason, code):
    request = {"step": "capture.review", "reason": reason, "readonly": True, "allowed_resolutions": ["resume"]}
    verdict = classify_failure(request, {})
    assert verdict["failure_class"] == "seam_review" and verdict["code"] == code
    assert request["allowed_resolutions"] == ["resume"]
    assert classify_failure(request, {}, uncertain=True)["recommended_action"] == "resume_only"
    assert classify_failure(request, {"activity": "app.LoginActivity"})["failure_class"] == "user_action_required"
    assert classify_failure({**request, "step": "capture.question_top"}, {})["failure_class"] != "seam_review"
    # Visible text is data, never a machine error code.
    assert classify_failure({**request, "reason": ""}, {"nodes": [{"text": reason}]})["failure_class"] != "seam_review"


def test_real_pixel_mismatch_retains_a_verifiable_pair_and_never_advances_offline(tmp_path):
    class ChangedPixel(FakeDevice):
        def observe(self, ocr=False):
            observation = super().observe(ocr)
            if self.offset <= 0:
                return observation
            screen = Image.open(BytesIO(observation.png))
            ImageDraw.Draw(screen).rectangle((4, 122, 18, 130), fill="black")
            out = BytesIO()
            screen.save(out, format="PNG")
            return replace(observation, png=out.getvalue())

    phone = ChangedPixel(references=False)
    capture, _ = fast_capture(phone)
    state = {"entry": "xiaohe", "index": 1, "phase": "capture", "mode": "current"}
    capture.engine = StepEngine(phone, RuleStore(tmp_path / "rules"), tmp_path, state)
    debug = tmp_path / "调试产物" / "xiaohe" / "001"
    with pytest.raises(NeedsRepair) as pause:
        capture.run(phone.question, phone.package, tmp_path / "delivery", debug)
    file = Path(pause.value.request)
    request = read_json(file)
    assert request["step"] == "capture.review" and request["readonly"]
    diagnostic = request["seam"]
    assert diagnostic["code"] == "pixel_mismatch" and diagnostic["scope"] == "body"
    assert diagnostic["expected_shift"] > 0 and diagnostic["dynamic_regions"] == []
    assert len(diagnostic["frames"]) == 2 and diagnostic["frames"][0]["viewport_physical"][1] > 80
    before = list(phone.swipes)
    state_bytes = (tmp_path / "调试产物" / "run.json").read_bytes()
    report = handoff_summary(tmp_path)
    assert report["triage"]["failure_class"] == "seam_review"
    assert report["seam"]["pair_check"] == "reproduced"
    assert "teach.explore" not in report["allowed_resolutions"]
    preview = submit_repair(file, sha256=request["sha256"], preview=True)
    assert preview["scene_check"] == "requires_resume"
    assert preview["seam"]["pair_check"] == "reproduced" and not (tmp_path / "delivery").exists()
    with pytest.raises(ValueError):
        submit_repair(file, sha256=request["sha256"], plan={"actions": [{"type": "swipe", "direction": "down"}]})
    frame = tmp_path / diagnostic["frames"][1]["path"]
    frame.write_bytes(phone.observe().png)
    assert handoff_summary(tmp_path)["seam"]["pair_check"] == "invalid"
    assert submit_repair(file, sha256=request["sha256"], preview=True)["scene_check"] == "rejected"
    assert not (file.parent / "response.json").exists()
    assert before == phone.swipes and (tmp_path / "调试产物" / "run.json").read_bytes() == state_bytes


def test_seam_review_surfaces_dynamic_media_diagnostics():
    request = {
        "step": "capture.review",
        "reason": "No matching overlap supported by multiple informative content bands",
        "readonly": True,
        "allowed_resolutions": ["resume"],
        "seam": {
            "code": "weak_bands",
            "details": {
                "suspected_dynamic_media": True,
                "diff_bbox": [77, 679, 617, 1535],
                "band_errors": [0.828, 0.660, 0.0],
                "outside_diff_mean": 0.0,
            },
        },
    }
    verdict = classify_failure(request, {})
    assert verdict["failure_class"] == "seam_review"
    assert verdict["code"] == "weak_bands"
    assert verdict["suspected_dynamic_media"] is True
    assert verdict["diff_bbox"] == [77, 679, 617, 1535]
    assert verdict["recommended_action"] == "mask_dynamic_media"
