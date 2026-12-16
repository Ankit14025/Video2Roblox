"""Automated tests for Milestone 2 Phase 2C — Roblox R15 Character Generation."""

import json
from pathlib import Path

from PIL import Image

from app.models.schemas import (
    CharacterAppearanceProfile,
    ClothingGarment,
    ObservedAttribute,
    RobloxR15AssetMapping,
    SuppliedSheetMatch,
)
from app.modules.character_recon import CharacterGenerator, validate_rbxmx


def test_phase2c_r15_generation_blender_and_resumability(tmp_path: Path) -> None:
    chars_dir = tmp_path / "characters"
    app_dir = chars_dir / "appearance_analysis"
    app_dir.mkdir(parents=True)

    profiles = [
        CharacterAppearanceProfile(
            character_id="character_001",
            identity_status="confirmed",
            identity_confidence=1.0,
            appearance_confidence=0.85,
            reference_source="video_crops",
            supplied_sheet_match=SuppliedSheetMatch(matched=False),
            hair=ObservedAttribute(value="blonde hair", observability="medium", confidence=0.7, rgb=[160, 130, 90], hex_color="#a0825a"),
            skin_appearance=ObservedAttribute(value="unobservable", observability="unobservable", confidence=0.0),
            upper_clothing=ClothingGarment(
                garment_type="top/shirt",
                primary_color_name="black",
                primary_rgb=[30, 28, 35],
                primary_hex="#1e1c23",
                pattern="solid",
                observability="high",
                confidence=0.82,
            ),
            lower_clothing=ClothingGarment(
                garment_type="skirt_or_wide_lower",
                primary_color_name="charcoal",
                primary_rgb=[60, 55, 65],
                primary_hex="#3c3741",
                pattern="solid",
                observability="high",
                confidence=0.80,
            ),
            body_proportions={"mean_bbox_aspect_ratio": 0.42},
            cache_version="v1",
        ),
        CharacterAppearanceProfile(
            character_id="unresolved_001",
            identity_status="unresolved",
            identity_confidence=0.72,
            appearance_confidence=0.85,
            reference_source="video_crops",
            supplied_sheet_match=SuppliedSheetMatch(matched=False),
            hair=ObservedAttribute(value="tan hat/head", observability="medium", confidence=0.68, rgb=[150, 135, 110], hex_color="#96876e"),
            skin_appearance=ObservedAttribute(value="unobservable", observability="unobservable", confidence=0.0),
            upper_clothing=ClothingGarment(
                garment_type="top/shirt",
                primary_color_name="white",
                primary_rgb=[220, 220, 225],
                primary_hex="#dcdce1",
                pattern="solid",
                observability="high",
                confidence=0.85,
            ),
            lower_clothing=ClothingGarment(
                garment_type="pants_or_fitted_lower",
                primary_color_name="navy",
                primary_rgb=[40, 45, 70],
                primary_hex="#282d46",
                pattern="solid",
                observability="high",
                confidence=0.82,
            ),
            body_proportions={"mean_bbox_aspect_ratio": 0.38},
            cache_version="v1",
        ),
    ]

    mappings = [
        RobloxR15AssetMapping(
            character_id="character_001",
            reference_source="video_crops",
            r15_scales={"BodyHeightScale": 1.0, "BodyWidthScale": 0.90, "BodyDepthScale": 0.90, "HeadScale": 1.0},
            body_colors_rgb={
                "HeadColor3": [215, 180, 150],
                "LeftArmColor3": [215, 180, 150],
                "RightArmColor3": [215, 180, 150],
                "UpperTorsoColor3": [30, 28, 35],
                "LowerTorsoColor3": [60, 55, 65],
                "LeftLegColor3": [60, 55, 65],
                "RightLegColor3": [60, 55, 65],
            },
            skin_is_placeholder=True,
            hair_accessory_spec={"color_name": "blonde", "rgb": [160, 130, 90], "hex": "#a0825a"},
            headwear_accessory_spec=None,
            shirt_template_spec={"garment_type": "top/shirt", "primary_rgb": [30, 28, 35], "pattern": "solid"},
            pants_template_spec={"garment_type": "skirt_or_wide_lower", "primary_rgb": [60, 55, 65], "pattern": "solid"},
            material_hints={"UpperClothing": "Fabric", "LowerClothing": "Fabric", "Skin": "SmoothPlastic"},
        ),
        RobloxR15AssetMapping(
            character_id="unresolved_001",
            reference_source="video_crops",
            r15_scales={"BodyHeightScale": 1.0, "BodyWidthScale": 0.87, "BodyDepthScale": 0.87, "HeadScale": 1.0},
            body_colors_rgb={
                "HeadColor3": [215, 180, 150],
                "LeftArmColor3": [215, 180, 150],
                "RightArmColor3": [215, 180, 150],
                "UpperTorsoColor3": [220, 220, 225],
                "LowerTorsoColor3": [40, 45, 70],
                "LeftLegColor3": [40, 45, 70],
                "RightLegColor3": [40, 45, 70],
            },
            skin_is_placeholder=True,
            hair_accessory_spec={"color_name": "tan", "rgb": [150, 135, 110], "hex": "#96876e"},
            headwear_accessory_spec={"type": "hat", "rgb": [165, 145, 105], "attachment": "HatAttachment", "confidence": 0.7},
            shirt_template_spec={"garment_type": "top/shirt", "primary_rgb": [220, 220, 225], "pattern": "solid"},
            pants_template_spec={"garment_type": "pants_or_fitted_lower", "primary_rgb": [40, 45, 70], "pattern": "solid"},
            material_hints={"UpperClothing": "Fabric", "LowerClothing": "Fabric", "Skin": "SmoothPlastic"},
        ),
    ]

    (app_dir / "character_appearance_profiles.json").write_text(
        json.dumps([p.model_dump() for p in profiles], indent=2), encoding="utf-8"
    )
    (app_dir / "character_asset_mapping.json").write_text(
        json.dumps([m.model_dump() for m in mappings], indent=2), encoding="utf-8"
    )

    gen = CharacterGenerator()
    report = gen.run("test_p2c", chars_dir)

    assert report.phase2a_2b_hashes_verified is True
    assert report.total_generated == 2
    assert report.all_valid_r15 is True
    assert Path(report.validation_report_path).exists()
    assert Path(report.html_report_path).exists()
    assert Path(report.import_instructions_path).exists()

    for res in report.characters:
        assert res.validation.valid is True
        assert res.validation.parts_count == 16
        assert res.validation.motor6d_count == 15
        assert res.validation.has_humanoid_r15 is True
        assert validate_rbxmx(Path(res.rbxmx_path)).valid is True
        with Image.open(res.shirt_template_path) as sh:
            assert sh.size == (585, 559)
        with Image.open(res.pants_template_path) as pa:
            assert pa.size == (585, 559)
        if report.blender_executable:
            assert res.blender_used is True
            assert Path(res.glb_path).exists()
            assert Path(res.fbx_path).exists()
            assert Path(res.preview_front_path).exists()
            assert Path(res.preview_side_path).exists()
            assert Path(res.preview_back_path).exists()
            assert Path(res.preview_triptych_path).exists()
