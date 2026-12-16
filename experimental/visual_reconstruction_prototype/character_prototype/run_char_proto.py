"""Runner for Character Prototype (unresolved_001 from real_people.mp4)."""

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

# Ensure backend package is importable for Roblox .rbxmx validation
BACKEND_DIR = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\backend")
sys.path.insert(0, str(BACKEND_DIR))

from app.models.schemas import (
    CharacterAppearanceProfile,
    ClothingGarment,
    ObservedAttribute,
    RobloxR15AssetMapping,
    SuppliedSheetMatch,
)
from app.modules.character_recon.r15_rig import (
    build_rbxmx_character,
    generate_clothing_templates,
    validate_rbxmx,
)

from extractor import estimate_character_proportions, extract_clothing_and_appearance_textures


def run_character_prototype() -> dict:
    proj_dir = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\projects\029f62722118\characters")
    out_dir = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\visual_reconstruction_prototype\character_output")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use the actual Phase 2A crops & Phase 2B masks for unresolved_001
    crop_dir = proj_dir / "character_crops" / "unresolved_001"
    all_crops = sorted(crop_dir.glob("frame_*.png"))
    # Select the 4 full-body frames (skipping the first cropped head-only frame)
    full_crops = [c for c in all_crops if int(c.stem.split("_")[1]) >= 190]
    step = max(1, len(full_crops) // 4)
    selected_crops = full_crops[::step][:4]

    # Generate exact 1:1 masks for these 4 selected crops using CPU YOLOv8n-seg
    from app.modules.clothing_appearance.segmenter import ForegroundSegmenter
    import cv2

    seg = ForegroundSegmenter(model_path=Path(r"c:\Users\Ankit\Desktop\Video2Roblox\models\yolov8n-seg.pt"))
    mask_dir = out_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    selected_masks: list[Path] = []
    for i, cp in enumerate(selected_crops):
        bgr = cv2.imread(str(cp))
        m, _ = seg.segment_crop(bgr)
        mp = mask_dir / f"mask_{i:02d}.png"
        cv2.imwrite(str(mp), m)
        selected_masks.append(mp)

    proportions = estimate_character_proportions(selected_crops, selected_masks)
    tex_info = extract_clothing_and_appearance_textures(selected_crops, selected_masks, out_dir / "textures")

    cfg = {
        "character_id": "unresolved_001_proto",
        "proportions": proportions,
        **tex_info,
        "glb_path": str(out_dir / "unresolved_001_proto.glb"),
        "fbx_path": str(out_dir / "unresolved_001_proto.fbx"),
        "render_front": str(out_dir / "render_front.png"),
        "render_side": str(out_dir / "render_side.png"),
        "render_3q": str(out_dir / "render_3q.png"),
    }
    cfg_path = out_dir / "_proto_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    blender_exe = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
    script_path = Path(__file__).parent / "blender_char_proto.py"
    subprocess.run([blender_exe, "--background", "--python", str(script_path), "--", str(cfg_path)], check=True)

    # Generate matching Roblox R15 .rbxmx + templates using the exact same proportions & extracted colors
    profile = CharacterAppearanceProfile(
        character_id="unresolved_001_proto",
        identity_status="unresolved",
        identity_confidence=0.7021,
        appearance_confidence=0.88,
        reference_source="video_crops",
        supplied_sheet_match=SuppliedSheetMatch(matched=False),
        hair=ObservedAttribute(value="dark shoulder-length bob", observability="medium", confidence=0.75, rgb=tex_info["hair_rgb"]),
        skin_appearance=ObservedAttribute(value="visible lower-leg skin", observability="medium", confidence=0.72, rgb=tex_info["skin_rgb"]),
        upper_clothing=ClothingGarment(
            garment_type="long_sleeve_top",
            primary_color_name="slate blue",
            primary_rgb=tex_info["upper_rgb"],
            primary_hex="#404868",
            pattern="solid",
            observability="high",
            confidence=0.85,
        ),
        lower_clothing=ClothingGarment(
            garment_type="pleated_striped_skirt",
            primary_color_name="beige/brown striped",
            primary_rgb=tex_info["lower_rgb"],
            primary_hex="#8a7a6c",
            pattern="striped_or_patterned",
            observability="high",
            confidence=0.85,
        ),
        body_proportions=proportions,
        cache_version="proto_v1",
    )
    mapping = RobloxR15AssetMapping(
        character_id="unresolved_001_proto",
        reference_source="video_crops",
        r15_scales={
            "BodyHeightScale": proportions["BodyHeightScale"],
            "BodyWidthScale": proportions["BodyWidthScale"],
            "BodyDepthScale": proportions["BodyDepthScale"],
            "HeadScale": proportions["HeadScale"],
        },
        body_colors_rgb={
            "HeadColor3": tex_info["skin_rgb"],
            "LeftArmColor3": tex_info["skin_rgb"],
            "RightArmColor3": tex_info["skin_rgb"],
            "UpperTorsoColor3": tex_info["upper_rgb"],
            "LowerTorsoColor3": tex_info["lower_rgb"],
            "LeftLegColor3": tex_info["skin_rgb"],
            "RightLegColor3": tex_info["skin_rgb"],
        },
        skin_is_placeholder=not tex_info["skin_observed_from_video"],
        hair_accessory_spec={"color_name": "dark brown", "rgb": tex_info["hair_rgb"]},
        shirt_template_spec={"garment_type": "long_sleeve_top", "primary_rgb": tex_info["upper_rgb"], "pattern": "solid"},
        pants_template_spec={"garment_type": "pleated_striped_skirt", "primary_rgb": tex_info["lower_rgb"], "secondary_rgb": [65, 50, 44], "pattern": "striped_or_patterned"},
        material_hints={"UpperClothing": "Fabric", "LowerClothing": "Fabric", "Skin": "SmoothPlastic"},
    )
    generate_clothing_templates(mapping, out_dir)
    rbxmx_p = build_rbxmx_character(profile, mapping, out_dir / "unresolved_001_proto.rbxmx")
    validation = validate_rbxmx(rbxmx_p)

    # Build side-by-side comparison image: Original Crops vs Front / Side / 3-Quarter Renders
    comp_path = out_dir.parent / "character_comparison.png"
    cw, ch = 320, 400
    pad = 12
    canvas = Image.new("RGB", (cw * 4 + pad * 5, ch + 60), color=(15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), "Character Prototype Comparison — Original Video (unresolved_001) vs. Improved Blender R15", fill=(248, 250, 252))

    # Original reference crop
    orig_im = Image.open(selected_crops[1]).convert("RGB")
    orig_im.thumbnail((cw, ch), Image.Resampling.LANCZOS)
    bg0 = Image.new("RGB", (cw, ch), (2, 6, 23))
    bg0.paste(orig_im, ((cw - orig_im.width) // 2, (ch - orig_im.height) // 2))
    canvas.paste(bg0, (pad, 44))
    draw.text((pad + 8, 50), "ORIGINAL VIDEO CROP", fill=(110, 231, 183))

    for idx, (label, rp) in enumerate(
        [("FRONT (NEW)", cfg["render_front"]), ("SIDE (NEW)", cfg["render_side"]), ("3-QUARTER (NEW)", cfg["render_3q"])],
        start=1,
    ):
        x = pad + idx * (cw + pad)
        im = Image.open(rp).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, 44))
        draw.text((x + 8, 50), label, fill=(56, 189, 248))
        im.close()
    canvas.save(comp_path)

    result = {
        "proportions": proportions,
        "skin_observed_from_video": tex_info["skin_observed_from_video"],
        "rbxmx_valid": validation.valid,
        "comparison_path": str(comp_path),
    }
    (out_dir / "prototype_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_character_prototype(), indent=2))
