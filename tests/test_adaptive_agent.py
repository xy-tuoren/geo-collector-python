from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import pytest

from geo_collector import cli
from geo_collector.capture import AnswerCapture
from geo_collector.capture_state import answer_viewport, capture_viewport, learned_dynamic_regions
from geo_collector.capture_verify import verify_capture_images
from geo_collector.device import Observation
from geo_collector.goals import ROLES, bind_roles, repair_context
from geo_collector.images import CaptureError, crop, match_overlap
from geo_collector.lessons import LessonStore
from geo_collector.evidence import frame_role_applied
from geo_collector.recovery import NeedsRepair, StepEngine, save_observation, submit_repair
from geo_collector.rules import LocateError, RuleStore, apply_layout, validate_recipe
from geo_collector.storage import read_json, write_json


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _base_obs(
    img: Image.Image | None = None,
    *,
    pkg: str = "com.example.ai",
    activity: str = ".ChatActivity",
    version: str = "1.0.0",
    size: tuple[int, int] = (720, 1600),
    nodes: list[dict] | None = None,
    texts: list[dict] | None = None,
) -> Observation:
    w, h = size
    if img is None:
        img = Image.new("RGB", (w, h), (255, 255, 255))
    default_nodes = [
        {
            "package": pkg, "class_name": "android.widget.ScrollView", "text": "", "description": "",
            "resource_id": f"{pkg}:id/list", "bounds": [0, 160, w, 1440],
            "clickable": False, "scrollable": True, "focused": False, "enabled": True,
        },
        {
            "package": pkg, "class_name": "android.widget.EditText", "text": "", "description": "",
            "resource_id": f"{pkg}:id/input", "bounds": [40, 1460, w - 40, 1550],
            "clickable": True, "scrollable": False, "focused": False, "enabled": True,
        },
    ]
    return Observation(
        _png_bytes(img), "<hierarchy/>", pkg, activity, size, size, version,
        default_nodes if nodes is None else nodes,
        list(texts or []),
    )


def test_expanded_perception_roles_shortcut_strip_and_floating_control(tmp_path):
    assert {"completion_marker", "floating_control", "shortcut_strip", "dynamic_region"}.issubset(ROLES)
    obs = _base_obs(
        texts=[
            {"text": "快捷问诊", "confidence": 0.99, "bounds": [40, 1340, 220, 1390]},
            {"text": "回到底部", "confidence": 0.99, "bounds": [600, 1200, 700, 1280]},
            {"text": "悬浮提示", "confidence": 0.99, "bounds": [200, 175, 520, 220]},
        ]
    )
    # 1. shortcut_strip trims answer_viewport bottom above the strip.
    base_vp = answer_viewport(obs)
    assert base_vp[3] == 1440
    stripped = bind_roles({"perception": {"shortcut_strip": {"kind": "ocr", "pattern": "^快捷问诊$"}}}, obs, require=True)
    stripped_vp = answer_viewport(stripped)
    assert stripped_vp[3] == 1340

    # 2. floating_control excludes both top and bottom floating widgets from capture_viewport.
    floated = bind_roles(
        {"perception": {"floating_control": {"kind": "ocr", "pattern": "^(?:回到底部|悬浮提示)$"}}},
        stripped,
        require=True,
    )
    cap_bounds, info = capture_viewport(floated, stripped_vp)
    assert cap_bounds[1] >= 220
    assert cap_bounds[3] <= 1200
    assert len(info["excluded_controls"]) == 2
    save_observation(tmp_path, floated)
    result = {"frame_observations": [str(tmp_path)], "frame_viewports": [info]}
    assert frame_role_applied("shortcut_strip", result)
    assert frame_role_applied("floating_control", result)
    info["excluded_controls"] = []
    assert not frame_role_applied("floating_control", result)


def test_learned_dynamic_region_passes_seam_and_offline_verify(tmp_path):
    w, h = 720, 1000
    # Draw rich distinctive lines across the frame so 3 bands have strong content.
    canvas = Image.new("RGB", (w, 1500), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for idx in range(0, 1500, 32):
        # Distinct horizontal strokes with varying colors/lengths per row.
        c = ((idx * 37) % 180, (idx * 73) % 180, (idx * 113) % 180)
        draw.rectangle((40, idx + 4, 210 + (idx % 90), idx + 18), fill=c)
        draw.rectangle((280, idx + 6, 460 + (idx % 70), idx + 20), fill=c)
        draw.rectangle((500, idx + 4, 670 - (idx % 50), idx + 18), fill=c)

    frame1_img = canvas.crop((0, 0, w, h))
    frame2_img = canvas.crop((0, 420, w, 420 + h)).copy()
    # Mutate a small ticking promo countdown badge inside the overlap on frame 2 (y=220..242).
    ImageDraw.Draw(frame2_img).rectangle((520, 220, 660, 242), fill=(255, 40, 40))

    f1 = _png_bytes(frame1_img)
    f2 = _png_bytes(frame2_img)
    # Without dynamic_region mask, original-pixel verification must fail.
    with pytest.raises(CaptureError):
        match_overlap(f1, f2)

    # Bind perception.dynamic_region via OCR on frame 2 (positioned at viewport top=160 -> y=380..402).
    obs2 = _base_obs(
        frame2_img.resize((w, 1600)),
        texts=[{"text": "限时优惠 00:59:58", "confidence": 0.99, "bounds": [520, 160 + 220, 660, 160 + 242]}],
    )
    bound = bind_roles({"perception": {"dynamic_region": {"kind": "ocr", "pattern": r"限时优惠\s*\d{2}:\d{2}:\d{2}"}}}, obs2, require=True)
    regions = learned_dynamic_regions(bound, (0, 160, w, 160 + h))
    assert len(regions) == 1
    seam = match_overlap(f1, f2, dynamic_regions=regions)
    assert seam["verified"] is True and seam["overlap"] == h - 420
    assert seam.get("dynamic_regions")
    save_observation(tmp_path / "second", bound)
    accepted = {"frame_observations": ["first", str(tmp_path / "second")],
                "frame_viewports": [{}, {"viewport_physical": [0, 160, w, 160 + h]}], "seams": [seam]}
    assert frame_role_applied("dynamic_region", accepted)
    assert not frame_role_applied("dynamic_region", {**accepted, "seams": [{}]})

    # Offline verify_capture_images re-verifies the exact seam using seam["dynamic_regions"].
    debug = tmp_path / "debug"
    delivery = tmp_path / "delivery"
    debug.mkdir()
    delivery.mkdir()
    p1 = debug / "frame-001.png"
    p2 = debug / "frame-002.png"
    p1.write_bytes(f1)
    p2.write_bytes(f2)
    from geo_collector.images import compose
    out_img = delivery / "回答_001.png"
    out_img.write_bytes(compose([f1, f2], [seam["overlap"]])[0])
    result = {
        "question": "测试动态角标",
        "frame_count": 2,
        "frame_files": [str(p1), str(p2)],
        "seams": [seam],
        "image_paths": [str(out_img)],
        "products": {"present": False, "mode": "none"},
    }
    verify_capture_images(result, debug, delivery)

    # Oversized dynamic_region (>28% width or >3.5% height) must be ignored safely.
    obs_big = _base_obs(texts=[{"text": "整段回答", "confidence": 0.99, "bounds": [40, 300, 680, 600]}])
    bound_big = bind_roles({"perception": {"dynamic_region": {"kind": "ocr", "pattern": "整段回答"}}}, obs_big, require=True)
    assert learned_dynamic_regions(bound_big, (0, 160, w, 1160)) == []


def test_learned_completion_marker_triggers_explicit_complete():
    obs = _base_obs(texts=[{"text": "本回答由AI生成完毕", "confidence": 0.99, "bounds": [40, 1200, 340, 1245]}])
    bound = bind_roles({"perception": {"completion_marker": {"kind": "ocr", "pattern": "本回答由AI生成完毕"}}}, obs, require=True)

    # Simulate _complete checking explicit_complete via learned completion_marker.
    class _FakeDevice:
        def observe(self, ocr=False):
            return bound
        def swipe(self, *a, **kw):
            pass
        def screenshot(self):
            return bound.png
        def recognize(self, o):
            return o.texts

    class _FakeEngine:
        def __init__(self):
            self.state = {"entry": "xiaohe", "index": 1, "tasks": [{"entry": "xiaohe", "index": 1, "text": "测试题"}]}
            self.events = []
        def log(self, name, **kw):
            self.events.append((name, kw))
        def decorate(self, o):
            return o
        def save(self):
            pass

    now = [0.0]
    engine = _FakeEngine()
    cap = AnswerCapture(_FakeDevice(), engine)
    cap.package = bound.package
    cap.viewport = (0, 160, 720, 1440)
    cap.geometry = ((720, 1600), (720, 1600))
    cap.counter = 0
    cap.quiet_seconds = 10.0  # Would take 10s without explicit_complete; drops to 2.5s with marker!
    cap._clock = lambda: now[0]
    cap._sleep = lambda s: now.__setitem__(0, now[0] + s)
    cap._settled = lambda *a, **kw: (now.__setitem__(0, now[0] + 1.5), bound)[1]
    cap._save = lambda name, o: f"/tmp/{name}"
    cap._hook = lambda name: None

    # Add body text so _answer_content_visible passes.
    bound.texts.append({"text": "这是一段完整的医疗临床解答正文内容用于测试完成态", "confidence": 0.99, "bounds": [40, 400, 680, 460]})
    cap._complete(bound, "测试题")
    done_ev = next(kw for name, kw in engine.events if name == "answer_generation_complete")
    assert 2.5 <= done_ev["quiet_seconds"] < 6.0


def test_layout_exclude_band_validation_capture_review_and_promotion(tmp_path):
    # 1. Validation guardrails
    with pytest.raises(ValueError, match="edge"):
        validate_recipe({"layout": {"role": "exclude_band", "edge": "left", "margin_fraction": 0.04,
                                    "target": {"kind": "ocr", "pattern": "^免责声明"}}})
    with pytest.raises(ValueError, match="margin_fraction"):
        validate_recipe({"layout": {"role": "exclude_band", "edge": "top", "margin_fraction": 0.15,
                                    "target": {"kind": "ocr", "pattern": "^免责声明"}}})
    with pytest.raises(ValueError, match="锚点"):
        validate_recipe({"layout": {"role": "exclude_band", "edge": "top", "margin_fraction": 0.04,
                                    "target": {"kind": "template", "file": "x.png", "screen_size": [720, 1600], "point": [10, 10]}}})

    # 2. capture.review advertises both repair.perception and repair.layout (still readonly!)
    ctx = repair_context({"entry": "xiaohe", "index": 1, "phase": "capture", "tasks": [{"entry": "xiaohe", "index": 1, "text": "Q"}]},
                         "capture.review", "接缝未通过")
    assert "repair.perception" in ctx["allowed_resolutions"]
    assert "repair.layout" in ctx["allowed_resolutions"]

    # 3. End-to-end: top fade anchor via OCR -> preview -> submit -> review_capture -> capture_viewport -> promote!
    from geo_collector.platforms import PACKAGES

    w, h = 720, 1600
    obs = _base_obs(
        pkg=PACKAGES["xiaohe"],
        texts=[{"text": "AI生成非医疗诊断", "confidence": 0.99, "bounds": [80, 120, 640, 160]}],
    )
    store = RuleStore(tmp_path / "rules")
    state = {"entry": "xiaohe", "index": 1, "phase": "capture", "mode": "batch",
             "tasks": [{"entry": "xiaohe", "index": 1, "text": "测试题"}]}
    phone = SimpleNamespace(
        observe=lambda ocr=False: obs,
        recognize=lambda o: o.texts,
    )
    engine = StepEngine(phone, store, tmp_path / "run", state)
    with pytest.raises(NeedsRepair) as exc:
        engine._request("capture.review", "连续采集实际回答到末尾", obs, (), "顶部渐变导致接缝失败")
    req_file = Path(exc.value.request)
    req = read_json(req_file)

    plan = {
        "layout": {
            "role": "exclude_band",
            "edge": "top",
            "margin_fraction": 0.04,
            "target": {"kind": "ocr", "pattern": "^AI生成非医疗诊断"},
        }
    }
    # Preview validates offline without writing response.json.
    preview = submit_repair(req_file, plan=plan, sha256=req["sha256"], preview=True)
    assert preview["exclude_band"]["edge"] == "top"
    assert preview["exclude_band"]["bounds"][1] == 160
    assert preview["exclude_band"]["bounds"][3] == 224
    assert not (req_file.parent / "response.json").exists()

    # Readonly capture.review still strictly forbids action plans!
    with pytest.raises(ValueError, match="完整性复查"):
        submit_repair(req_file, plan={"actions": [{"type": "back"}]}, sha256=req["sha256"])

    # Submit valid exclude_band plan, then resume via review_capture().
    submit_repair(req_file, plan=plan, sha256=req["sha256"])
    decorated = engine.review_capture(obs)
    vp = answer_viewport(decorated)
    cap_bounds, info = capture_viewport(decorated, vp)
    assert cap_bounds[1] == 224
    assert len(info["excluded_controls"]) == 1

    # Question bubble at top (y=180..260) is NEVER clipped by exclude_top!
    img_with_q = Image.new("RGB", (w, h), (255, 255, 255))
    ImageDraw.Draw(img_with_q).rectangle((320, 180, 700, 260), fill=(40, 200, 160))
    obs_q = _base_obs(img_with_q, pkg="com.ss.android.ugc.aweme", activity=".MiniAppHostActivity0",
                      texts=[{"text": "AI生成非医疗诊断", "confidence": 0.99, "bounds": [80, 120, 640, 160]}])
    obs_q_dec = apply_layout(plan, obs_q)
    cap_q, _ = capture_viewport(obs_q_dec, (0, 160, w, 1440))
    assert cap_q[1] <= 180

    # Promoting layouts persists layout.exclude_band.top to RuleStore.
    engine.commit_layouts()
    saved = store.candidates(obs.package, "layout.exclude_band.top", obs)
    assert len(saved) == 1 and saved[0]["recipe"] == plan

    # Lazy OCR triggers inside decorate() even when an observation arrives with texts=[] (NEEDS_BODY_OCR=False).
    ocr_called = []
    obs_no_ocr = _base_obs(pkg=obs.package, texts=[])
    def fake_recognize(o):
        ocr_called.append(1)
        o.texts = [{"text": "AI生成非医疗诊断", "confidence": 0.99, "bounds": [80, 120, 640, 160]}]
        return o.texts
    engine2 = StepEngine(SimpleNamespace(recognize=fake_recognize), store, tmp_path / "run2", state)
    dec2 = engine2.decorate(obs_no_ocr)
    assert ocr_called == [1]
    assert any(n.get("collector_role") == "exclude_top" for n in dec2.nodes)


def test_cross_version_and_cross_aspect_ratio_semantic_rule_migration(tmp_path):
    store = RuleStore(tmp_path / "rules")
    # 1. Semantic rule promoted on 1080x2400 (20:9) v40.4.0
    obs_v1 = _base_obs(size=(1080, 2400), version="40.4.0",
                       texts=[{"text": "回到底部", "confidence": 0.99, "bounds": [800, 1800, 1020, 1900]}])
    sem_recipe = {"perception": {"floating_control": {"kind": "ocr", "pattern": "^回到底部$"}}}
    store.promote(obs_v1.package, "perception.floating_control", sem_recipe, obs_v1, "agent")

    # Visual template rule promoted on 1080x2400 (20:9) v40.4.0
    tpl_file = store.assets / "btn.png"
    tpl_file.parent.mkdir(parents=True, exist_ok=True)
    tpl_file.write_bytes(_png_bytes(Image.new("RGB", (40, 40), (10, 20, 30))))
    tpl_recipe = {"actions": [{"type": "tap", "target": {
        "kind": "template", "file": "btn.png", "screen_size": [1080, 2400], "point": [540, 1200],
    }}]}
    store.promote(obs_v1.package, "test.tap_icon", tpl_recipe, obs_v1, "agent")

    # 2. On a different-ratio phone 1080x2280 (19:9, ~5.3% ratio diff) & newer version 40.5.0:
    #    Semantic rule matches and runs; template rule stays strict (2%) and does not match.
    obs_v2 = _base_obs(size=(1080, 2280), version="40.5.0",
                       texts=[{"text": "回到底部", "confidence": 0.99, "bounds": [800, 1700, 1020, 1800]}])
    assert len(store.candidates(obs_v2.package, "perception.floating_control", obs_v2)) == 1
    assert len(store.candidates(obs_v2.package, "test.tap_icon", obs_v2)) == 0

    # 3. Using the saved perception rule during decorate() + commit_flows() auto-migrates verified_versions!
    state = {"entry": "xiaohe", "index": 1, "phase": "capture", "tasks": [{"entry": "xiaohe", "index": 1, "text": "Q"}]}
    engine = StepEngine(SimpleNamespace(recognize=lambda o: o.texts), store, tmp_path / "run", state)
    decorated = engine.decorate(obs_v2)
    assert any(n.get("collector_role") == "floating_control" for n in decorated.nodes)
    engine.commit_flows({"outcome": "captured"})
    health = {row["step"]: row for row in store.health()}
    entry = health[f"{obs_v2.package}:perception.floating_control"]
    assert "40.4.0" in entry["verified_versions"] and "40.5.0" in entry["verified_versions"]
    assert entry["successes"] == 1


def test_rule_bundle_export_import_cli_and_tamper_rejection(tmp_path):
    src_dir = tmp_path / "machine_a"
    dst_dir = tmp_path / "machine_b"
    bundle = tmp_path / "shared-rules.zip"

    store_a = RuleStore(src_dir)
    obs = _base_obs(size=(1080, 2400), version="40.5.0")
    store_a.promote(obs.package, "perception.floating_control",
                    {"perception": {"floating_control": {"kind": "ocr", "pattern": "^回到底部$"}}}, obs, "agent")
    # Also promote a visual template rule + an inactive rule (which must NOT be exported).
    tpl_path = store_a.assets / "icon1.png"
    tpl_path.parent.mkdir(parents=True, exist_ok=True)
    tpl_path.write_bytes(_png_bytes(Image.new("RGB", (32, 32), (80, 90, 100))))
    store_a.promote(obs.package, "nav.icon", {"actions": [{"type": "tap", "target": {
        "kind": "template", "file": "icon1.png", "screen_size": [1080, 2400], "point": [100, 100],
    }}]}, obs, "agent")
    store_a.promote(obs.package, "nav.dead", {"actions": [{"type": "back"}]}, obs, "agent")
    store_a.invalidate(obs.package, "nav.dead", "obsolete", immediate=True)
    LessonStore(src_dir).add({"package": obs.package, "note": "遇到悬浮按钮优先绑定 floating_control", "strategy": "bind_role"})

    # Export via CLI
    exported = cli.execute(cli.parser().parse_args(["rules", "export", str(bundle), "--rule-dir", str(src_dir)]))
    assert exported["exported_rules"] == 2
    assert exported["exported_templates"] == 1
    assert exported["exported_lessons"] == 1
    assert bundle.is_file()

    # Import into fresh Machine B via CLI
    imported = cli.execute(cli.parser().parse_args(["rules", "import", str(bundle), "--rule-dir", str(dst_dir)]))
    assert imported["added"] == 2
    assert imported["templates_copied"] == 1
    assert imported["lessons_imported"] == 1
    assert (dst_dir / "templates" / "icon1.png").is_file()

    # Backward-compatible `geo-collect rules --rule-dir ...` still lists health cleanly.
    listed = cli.execute(cli.parser().parse_args(["rules", "--rule-dir", str(dst_dir)]))
    assert len(listed["rules"]) == 2

    # Non-destructive merge into an independent Machine D with its own local rule keeps
    # Machine D's local rule on top and adds the differing imported rule as a variant.
    store_d = RuleStore(tmp_path / "machine_d")
    local_recipe = {"perception": {"floating_control": {"kind": "ocr", "pattern": "^本地按钮$"}}}
    store_d.promote(obs.package, "perception.floating_control", local_recipe, obs, "agent")
    merged = store_d.import_bundle(bundle, replace=False)
    assert merged["variants_added"] == 1
    top_rule = store_d.all()["rules"][f"{obs.package}:perception.floating_control"]
    assert top_rule["recipe"] == local_recipe
    assert any(v["recipe"]["perception"]["floating_control"]["pattern"] == "^回到底部$" for v in top_rule["variants"])

    # Re-importing the same bundle deduplicates existing variants cleanly.
    again = store_d.import_bundle(bundle, replace=False)
    assert again["variants_added"] == 0 and again["merged"] == 2

    # Importing with replace=True promotes the imported rule to top and archives local rule.
    replaced = store_d.import_bundle(bundle, replace=True)
    assert replaced["replaced"] == 1
    assert store_d.all()["rules"][f"{obs.package}:perception.floating_control"]["recipe"]["perception"]["floating_control"]["pattern"] == "^回到底部$"

    # Tampered template inside ZIP is rejected before modifying destination store.
    bad_bundle = tmp_path / "tampered.zip"
    with zipfile.ZipFile(bundle, "r") as zin, zipfile.ZipFile(bad_bundle, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "templates/icon1.png":
                data = data + b"corrupt"
            zout.writestr(item, data)
    with pytest.raises(ValueError, match="校验失败"):
        RuleStore(tmp_path / "machine_c").import_bundle(bad_bundle)

    # `geo-collect goals` advertises the new roles and layout_roles.
    goals = cli.execute(cli.parser().parse_args(["goals"]))
    assert "exclude_band" in goals["layout_roles"]
    assert {"completion_marker", "floating_control", "shortcut_strip", "dynamic_region"}.issubset(set(goals["roles"]))
