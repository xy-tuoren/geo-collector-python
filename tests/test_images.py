from io import BytesIO
import time

import numpy as np
from PIL import Image, ImageDraw
import pytest

from geo_collector.images import CaptureError, compose, crop, image_size, match_overlap, stable, stable_with_jitter


def png(image):
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def texture(width, height, seed=1):
    values = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(values)


def document(width, height):
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(4)
    for y in range(12, height - 14, 29):
        line = " ".join(str(number) for number in rng.integers(1000, 9999, max(10, width // 32)))
        draw.text((int(width * 0.045), y), line, fill="black")
        draw.line((int(width * 0.05), y + 16, int(width * float(rng.uniform(0.65, 0.94))), y + 16), fill=(85, 85, 85), width=2)
    return image


@pytest.mark.parametrize("width,height", [(360, 800), (720, 1600)])
@pytest.mark.parametrize("factory", [texture, document])
def test_exact_scroll_and_short_tail_at_two_scales(width, height, factory):
    source = factory(width, height * 2)
    for shift in (int(height * 0.44), 9):
        before = png(source.crop((0, 0, width, height)))
        after = png(source.crop((0, shift, width, shift + height)))
        result = match_overlap(before, after, expected_shift=height * 0.44)
        assert result["verified"] and result["overlap"] == height - shift
        assert result["shift"] == shift and result["score"] > 0.99
        assert not stable(before, after)


@pytest.mark.parametrize("width,height", [(360, 800), (720, 1600)])
def test_short_first_frame_requires_fixed_controls_to_be_excluded(width, height):
    source = texture(width, height * 2)
    shift, first_crop = int(height * 0.4), int(height * 0.18)
    before = source.crop((0, first_crop, width, height))
    after = source.crop((0, shift, width, height + shift))
    result = match_overlap(png(before), png(after), expected_shift=shift)
    assert result["overlap"] == height - shift
    assert result["shift"] == shift - first_crop
    for image in (before, after):
        ImageDraw.Draw(image).rectangle((width * 0.41, image.height * 0.89, width * 0.59, image.height * 0.98), fill="#202020")
    with pytest.raises(CaptureError, match="original-pixel"):
        match_overlap(png(before), png(after), expected_shift=shift)


@pytest.mark.parametrize("left,right", [(0, .03), (.40, .60), (.70, .95)])
def test_wide_answer_rejects_changed_content_even_when_other_bands_match(left, right):
    width, height, shift = 360, 800, 320
    source = document(width, height * 2)
    before = source.crop((0, 0, width, height))
    after = source.crop((0, shift, width, height + shift))
    ImageDraw.Draw(after).rectangle((round(width * left), 15, round(width * right) - 1, 180), fill="black")
    with pytest.raises(CaptureError, match="original-pixel"):
        match_overlap(png(before), png(after), expected_shift=shift)


def test_overlap_preserves_small_pixel_noise_tolerance():
    source = document(360, 1600)
    before = png(source.crop((0, 0, 360, 800)))
    after = np.asarray(source.crop((0, 320, 360, 1120))).astype(np.int16)
    noise = np.random.default_rng(3).integers(-2, 3, after.shape)
    after = png(Image.fromarray(np.clip(after + noise, 0, 255).astype(np.uint8)))
    assert match_overlap(before, after, expected_shift=320)["overlap"] == 480


def test_overlap_rejects_small_dose_text_update():
    source = document(360, 1600)
    before = source.crop((0, 0, 360, 800))
    after = source.crop((0, 320, 360, 1120))
    ImageDraw.Draw(after).text((265, 11), "1.5mg", fill="black")
    with pytest.raises(CaptureError, match="original-pixel"):
        match_overlap(png(before), png(after), expected_shift=320)


def test_blank_unrelated_and_repeated_content_are_not_verified():
    blank = png(Image.new("RGB", (360, 800), "white"))
    with pytest.raises(CaptureError):
        match_overlap(blank, blank)
    with pytest.raises(CaptureError):
        match_overlap(png(texture(360, 800, 1)), png(texture(360, 800, 2)))
    tile = texture(360, 80)
    repeated = Image.new("RGB", (360, 800))
    for y in range(0, 800, 80):
        repeated.paste(tile, (0, y))
    with pytest.raises(CaptureError, match="ambiguous"):
        match_overlap(png(repeated), png(repeated), expected_shift=320)


@pytest.mark.parametrize("width,height", [(360, 800), (720, 1600)])
def test_narrow_medicine_column_still_requires_multiple_bands_and_full_overlap(width, height):
    source = Image.new("RGB", (width, height * 2), "white")
    source.paste(texture(round(width * .29), height * 2), (round(width * .035), 0))
    before = source.crop((0, 0, width, height))
    ImageDraw.Draw(before).text((width * .45, 15), "MEDICINES", fill="black")
    shift = round(height * .43)
    after = source.crop((0, shift, width, shift + height))
    seam = match_overlap(png(before), png(after), expected_shift=shift)
    assert seam["verified"] and seam["overlap"] == height - shift and seam["score"] > .99
    # Content added in the previously blank side must not be silently cropped.
    ImageDraw.Draw(after).rectangle((width * .5, 0, width * .9, height * .15), fill="black")
    with pytest.raises(CaptureError):
        match_overlap(png(before), png(after), expected_shift=shift)


def test_stability_ignores_pixel_noise_but_not_local_text_movement():
    source = document(360, 800)
    array = np.asarray(source).astype(np.int16)
    noise = np.random.default_rng(3).integers(-2, 3, array.shape)
    assert stable(png(source), png(Image.fromarray(np.clip(array + noise, 0, 255).astype(np.uint8))))
    altered = source.copy()
    altered.paste(source.crop((0, 100, 360, 180)), (0, 107))
    assert not stable(png(source), png(altered))
    assert not stable(png(source), png(source.crop((0, 0, 360, 700))))


def test_full_screenshot_jitter_is_limited_to_the_same_outward_rounded_viewport():
    first = texture(180, 400)
    before = png(first)
    bounds = (0, 48.6, 180, 349.4)

    def scrolled(distance):
        # Both the status bar and keyboard differ between observations.
        second = Image.new("RGB", first.size, "white")
        second.paste(first.crop((0, 48 + distance, 180, 350)), (0, 48))
        return png(second)

    assert stable_with_jitter(before, scrolled(2), max_jitter=2, bounds=bounds)
    assert not stable_with_jitter(before, scrolled(3), max_jitter=2, bounds=bounds)
    assert not stable_with_jitter(before, scrolled(2), max_jitter=2)
    with pytest.raises(CaptureError):
        stable_with_jitter(before, before, bounds=(0, -1, 180, 350))


def test_crop_rounds_outward_and_composition_preserves_every_output_pixel():
    source = texture(72, 730)
    first = crop(png(source), (0, 20.4, 72, 320.2))
    second = png(source.crop((0, 210, 72, 540)))
    third = png(source.crop((0, 450, 72, 730)))
    assert image_size(first) == (72, 301)
    parts = compose([first, second, third], [111, 90], max_height=199)
    assert [image_size(part)[1] for part in parts] == [199, 199, 199, 113]
    combined = np.concatenate([np.asarray(Image.open(BytesIO(part))) for part in parts], axis=0)
    assert np.array_equal(combined, np.asarray(source)[20:730])
    for overlaps in ([], [-1, 90], [500, 90], [True, 90]):
        with pytest.raises(CaptureError):
            compose([first, second, third], overlaps)
    with pytest.raises(CaptureError):
        crop(first, (1, 1, float("nan"), 10))


def test_in_memory_crop_preserves_source_pixels_and_cannot_modify_cached_screenshot():
    from geo_collector.images import crop_image

    source = texture(91, 240)
    original = png(source)
    bounds = (-.1, 10.4, 90.2, 200.2)
    view = crop_image(original, bounds)
    assert view.size == (91, 191)
    assert view.tobytes() == source.crop((0, 10, 91, 201)).tobytes()
    view.paste("black", (0, 0, 91, 191))
    assert crop_image(original, bounds).tobytes() == source.crop((0, 10, 91, 201)).tobytes()
    with pytest.raises(CaptureError):
        crop_image(original, (91, 0, 99, 12))


def test_stability_accepts_rgb_crops_and_keeps_changed_text_visible():
    from geo_collector.images import crop_image

    screen = png(document(360, 800))
    view = crop_image(screen, (0, 20, 360, 650))
    frame = crop(screen, (0, 20, 360, 650))
    assert stable(view, frame)
    assert stable_with_jitter(frame, view)
    view.paste("black", (10, 10, 65, 38))
    assert not stable(frame, view)
    assert not stable_with_jitter(frame, view)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), -1])
def test_stability_rejects_invalid_thresholds_even_for_identical_frames(threshold):
    screen = png(document(360, 800))
    for compare in (stable, stable_with_jitter):
        with pytest.raises(CaptureError):
            compare(screen, screen, threshold=threshold)


def test_exact_pixel_check_rejects_reshaping_and_one_changed_channel():
    from geo_collector.images import same_pixels

    original = Image.new("RGB", (10, 20), "white")
    other = original.copy()
    other.info["comment"] = "unrelated PNG metadata"
    assert same_pixels(original, other)
    assert not same_pixels(original, Image.new("RGB", (20, 10), "white"))
    other.putpixel((0, 0), (255, 254, 255))
    assert not same_pixels(original, other)


def test_overlap_runtime_is_bounded_for_a_normal_phone():
    source = texture(1080, 3400)
    before = png(source.crop((0, 0, 1080, 2000)))
    after = png(source.crop((0, 850, 1080, 2850)))
    started = time.monotonic()
    assert match_overlap(before, after, expected_shift=850)["overlap"] == 1150
    # A generous regression ceiling, not a claim about every host or phone.
    assert time.monotonic() - started < 5


def test_match_overlap_handles_single_column_card_between_full_width_rows():
    from geo_collector.images import match_product_overlap
    # Simulate a 1-card medicine row (left 35% only) sandwiched between 2-card (top) and 3-card (bottom) rows.
    canvas = Image.new("RGB", (600, 1800), (255, 255, 255))
    top_wide = texture(560, 420, seed=10)
    mid_narrow = texture(200, 620, seed=20)
    bot_wide = texture(560, 500, seed=30)
    canvas.paste(top_wide, (20, 20))
    canvas.paste(mid_narrow, (20, 520))
    canvas.paste(bot_wide, (20, 1220))
    frame1 = png(canvas.crop((0, 0, 600, 1180)))
    frame2 = png(canvas.crop((0, 480, 600, 1660)))
    seam = match_product_overlap(frame1, frame2, expected_shift=480)
    assert seam["verified"] and seam["overlap"] == 700 and seam["shift"] == 480


def test_dynamic_media_card_diagnoses_diff_bbox_and_verifies_via_static_column_3band():
    from geo_collector.images import SeamError

    width, height, shift = 540, 1200, 420
    source = document(width, height * 2)
    before = source.crop((0, 0, width, height)).copy()
    after = source.crop((0, shift, width, shift + height)).copy()
    # Place an auto-play video card on the left 50% of the overlap region [36, 480, 306, 1080] in frame 1
    # -> shifts to [36, 60, 306, 660] in frame 2 (exact same overlap-relative box [36, 60, 306, 660]!).
    video_box = [36, 60, 306, 660]
    before.paste(texture(video_box[2] - video_box[0], video_box[3] - video_box[1], seed=101), (video_box[0], shift + video_box[1]))
    after.paste(texture(video_box[2] - video_box[0], video_box[3] - video_box[1], seed=202), (video_box[0], video_box[1]))

    # 1) Without media_regions: fails with weak_bands AND pinpoints diff_bbox + suspected_dynamic_media.
    with pytest.raises(SeamError) as exc:
        match_overlap(png(before), png(after), expected_shift=shift)
    assert exc.value.code == "weak_bands"
    details = exc.value.details
    assert details.get("suspected_dynamic_media") is True
    assert details.get("outside_diff_mean", 99.0) <= 0.5
    bbox = details.get("diff_bbox")
    assert bbox is not None and abs(bbox[0] - video_box[0]) <= 8 and abs(bbox[2] - video_box[2]) <= 8

    # 2) With media_regions=[video_box]: verifies via 3 independent static-column bands on right side!
    seam = match_overlap(png(before), png(after), expected_shift=shift, media_regions=[video_box])
    assert seam["verified"] and seam["overlap"] == height - shift and seam["shift"] == shift
    assert seam["media_regions"] == [video_box]

    # 3) Tampering dosage text OUTSIDE the media mask MUST still fail original-pixel check!
    tampered = after.copy()
    ImageDraw.Draw(tampered).text((360, 120), "999mg", fill="black")
    with pytest.raises(SeamError) as tamper_exc:
        match_overlap(png(before), png(tampered), expected_shift=shift, media_regions=[video_box])
    assert tamper_exc.value.code == "pixel_mismatch"

    # 4) Oversized mask (> 65% width) MUST be rejected by kernel.
    with pytest.raises(CaptureError):
        match_overlap(png(before), png(after), expected_shift=shift, media_regions=[[10, 60, 450, 660]])

    # 5) Centered video card (left + right static columns combined >= 35%) also verifies!
    before_c = source.crop((0, 0, width, height)).copy()
    after_c = source.crop((0, shift, width, shift + height)).copy()
    center_box = [135, 80, 405, 620]
    before_c.paste(texture(270, 540, seed=303), (135, shift + 80))
    after_c.paste(texture(270, 540, seed=404), (135, 80))
    seam_c = match_overlap(png(before_c), png(after_c), expected_shift=shift, media_regions=[center_box])
    assert seam_c["verified"] and seam_c["overlap"] == height - shift and seam_c["shift"] == shift


def test_stable_and_jitter_with_media_exclude_boxes_rejects_static_text_changes():
    width, height = 540, 1200
    base = document(width, height)
    video_box = [40, 180, 310, 740]  # 50% width, ~23% area
    frame_a = base.copy()
    frame_b = base.copy()
    frame_a.paste(texture(270, 560, seed=11), (40, 180))
    frame_b.paste(texture(270, 560, seed=22), (40, 180))

    # Without exclude_boxes: continuously changing video breaks stability.
    assert not stable(png(frame_a), png(frame_b))
    assert not stable_with_jitter(png(frame_a), png(frame_b), max_jitter=2)

    # With exclude_boxes=[video_box]: static pixels outside video card settle cleanly.
    assert stable(png(frame_a), png(frame_b), exclude_boxes=[video_box])
    assert stable_with_jitter(png(frame_a), png(frame_b), max_jitter=2, exclude_boxes=[video_box])

    # Changing answer text OUTSIDE video_box MUST still fail stability!
    tampered = frame_b.copy()
    ImageDraw.Draw(tampered).rectangle((360, 220, 510, 300), fill="black")
    assert not stable(png(frame_a), png(tampered), exclude_boxes=[video_box])
    assert not stable_with_jitter(png(frame_a), png(tampered), max_jitter=2, exclude_boxes=[video_box])

    # Oversized mask (> 65% width) raises CaptureError.
    with pytest.raises(CaptureError):
        stable(png(frame_a), png(frame_b), exclude_boxes=[[10, 100, 460, 700]])
