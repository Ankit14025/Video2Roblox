"""Tests for the experimental visual reconstruction prototype using real video frames."""

import sys
from pathlib import Path

import pytest

PROTO_ROOT = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\visual_reconstruction_prototype")
REAL_PROJ = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\projects\029f62722118")


def test_prototype_proportion_and_texture_extraction_on_real_frames(tmp_path: Path) -> None:
    if not REAL_PROJ.exists():
        pytest.skip("Real project 029f62722118 not present")

    sys.path.insert(0, str(PROTO_ROOT / "character_prototype"))
    from extractor import estimate_character_proportions, extract_clothing_and_appearance_textures

    crops = sorted((REAL_PROJ / "characters" / "character_crops" / "unresolved_001").glob("frame_*.png"))
    full_crops = [c for c in crops if int(c.stem.split("_")[1]) >= 190][:3]
    assert len(full_crops) == 3

    from app.modules.clothing_appearance.segmenter import ForegroundSegmenter
    import cv2

    seg = ForegroundSegmenter(model_path=Path(r"c:\Users\Ankit\Desktop\Video2Roblox\models\yolov8n-seg.pt"))
    masks = []
    for i, cp in enumerate(full_crops):
        m, _ = seg.segment_crop(cv2.imread(str(cp)))
        mp = tmp_path / f"m_{i}.png"
        cv2.imwrite(str(mp), m)
        masks.append(mp)

    props = estimate_character_proportions(full_crops, masks)
    assert 0.78 <= props["BodyWidthScale"] <= 1.15
    assert 0.90 <= props["BodyHeightScale"] <= 1.12

    tex = extract_clothing_and_appearance_textures(full_crops, masks, tmp_path / "tex")
    assert Path(tex["upper_texture_path"]).exists()
    assert Path(tex["lower_texture_path"]).exists()
    assert tex["skin_observed_from_video"] is True


def test_prototype_environment_perspective_on_real_frame(tmp_path: Path) -> None:
    bg_plate = REAL_PROJ / "environment" / "environment_materials" / "background_plate.png"
    if not bg_plate.exists():
        pytest.skip("Real background plate not present")

    sys.path.insert(0, str(PROTO_ROOT / "environment_prototype"))
    from perspective_analyzer import analyze_reference_frame

    info = analyze_reference_frame(bg_plate, tmp_path / "env_tex")
    assert 0.35 <= info["horizon_y_norm"] <= 0.60
    assert Path(info["floor_tex_path"]).exists()
    assert Path(info["wall_tex_path"]).exists()
    assert len(info["detected_windows"]) >= 1
