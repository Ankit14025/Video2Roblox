"""Runner for the uploaded anime character Roblox R15 build + side-by-side comparison."""

import json
import subprocess
import sys
from pathlib import Path
from PIL import Image, ImageDraw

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


def main() -> None:
    out_dir = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\visual_reconstruction_prototype\anime_character_proto")
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_img = Path(r"C:\Users\Ankit\.gemini\antigravity\brain\7259afbb-1e4b-43f5-86fc-213c615b59dd\.user_uploaded\media_1797450859327_b1ca8595.jpg")

    cfg = {
        "face_tex_path": str(out_dir / "anime_face.png"),
        "glb_path": str(out_dir / "gojo_casual_r15.glb"),
        "fbx_path": str(out_dir / "gojo_casual_r15.fbx"),
        "render_front": str(out_dir / "render_front.png"),
        "render_side": str(out_dir / "render_side.png"),
        "render_3q": str(out_dir / "render_3q.png"),
    }
    # Generate anime face texture via Pillow before calling Blender
    face_img = Image.new("RGB", (512, 512), (235, 200, 178))
    fd = ImageDraw.Draw(face_img)
    for ex in (205, 307):
        fd.line([(ex - 26, 215), (ex + 26, 222)], fill=(210, 215, 225), width=5)
        fd.ellipse([ex - 22, 232, ex + 22, 258], fill=(248, 250, 255), outline=(40, 42, 50), width=3)
        fd.ellipse([ex - 11, 234, ex + 11, 256], fill=(55, 165, 235))
        fd.ellipse([ex - 5, 240, ex + 5, 250], fill=(18, 30, 55))
        fd.ellipse([ex - 7, 237, ex - 2, 242], fill=(255, 255, 255))
    fd.line([(256, 272), (253, 286)], fill=(185, 145, 125), width=3)
    fd.arc([232, 294, 280, 316], start=15, end=165, fill=(95, 65, 60), width=4)
    face_img.save(cfg["face_tex_path"])
    cfg_p = out_dir / "_cfg.json"
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    blender_exe = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
    subprocess.run([blender_exe, "--background", "--python", str(Path(__file__).parent / "blender_anime_r15.py"), "--", str(cfg_p)], check=True)

    # Also build & validate genuine Roblox R15 .rbxmx
    profile = CharacterAppearanceProfile(
        character_id="gojo_casual_r15",
        identity_status="confirmed",
        identity_confidence=1.0,
        appearance_confidence=0.95,
        reference_source="supplied_sheet",
        supplied_sheet_match=SuppliedSheetMatch(matched=True, sheet_name=ref_img.name, sheet_path=str(ref_img), overall_similarity=1.0),
        hair=ObservedAttribute(value="spiky white/silver anime hair", observability="high", confidence=0.95, rgb=[235, 238, 245], hex_color="#ebeef5"),
        skin_appearance=ObservedAttribute(value="fair skin", observability="high", confidence=0.95, rgb=[235, 200, 178], hex_color="#ebc8b2"),
        upper_clothing=ClothingGarment(garment_type="oversized_white_long_sleeve", primary_color_name="white", primary_rgb=[240, 242, 247], primary_hex="#f0f2f7", pattern="solid", observability="high", confidence=0.95),
        lower_clothing=ClothingGarment(garment_type="slim_black_pants", primary_color_name="black", primary_rgb=[22, 23, 28], primary_hex="#16171c", pattern="solid", observability="high", confidence=0.95),
        accessories_and_headwear=[ObservedAttribute(value="round dark sunglasses", observability="high", confidence=0.95, rgb=[22, 24, 34])],
        cache_version="anime_v1",
    )
    mapping = RobloxR15AssetMapping(
        character_id="gojo_casual_r15",
        reference_source="supplied_sheet",
        r15_scales={"BodyHeightScale": 1.05, "BodyWidthScale": 0.88, "BodyDepthScale": 0.84, "HeadScale": 1.0},
        body_colors_rgb={
            "HeadColor3": [235, 200, 178],
            "LeftArmColor3": [235, 200, 178],
            "RightArmColor3": [235, 200, 178],
            "UpperTorsoColor3": [240, 242, 247],
            "LowerTorsoColor3": [22, 23, 28],
            "LeftLegColor3": [22, 23, 28],
            "RightLegColor3": [22, 23, 28],
        },
        skin_is_placeholder=False,
        hair_accessory_spec={"color_name": "white/silver", "rgb": [235, 238, 245]},
        headwear_accessory_spec={"type": "round_sunglasses", "rgb": [22, 24, 34], "attachment": "FaceFrontAttachment", "confidence": 0.95},
        shirt_template_spec={"garment_type": "oversized_white_long_sleeve", "primary_rgb": [240, 242, 247], "pattern": "solid"},
        pants_template_spec={"garment_type": "slim_black_pants", "primary_rgb": [22, 23, 28], "pattern": "solid"},
        material_hints={"UpperClothing": "Fabric", "LowerClothing": "Fabric", "Skin": "SmoothPlastic"},
    )
    generate_clothing_templates(mapping, out_dir)
    rbxmx_p = build_rbxmx_character(profile, mapping, out_dir / "gojo_casual_r15.rbxmx")
    val = validate_rbxmx(rbxmx_p)

    # Side-by-side comparison
    comp_path = out_dir / "anime_character_comparison.png"
    cw, ch, pad = 320, 420, 12
    canvas = Image.new("RGB", (cw * 4 + pad * 5, ch + 56), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), "Anime Reference vs. Custom Roblox R15 Reconstruction", fill=(248, 250, 252))

    orig = Image.open(ref_img).convert("RGB")
    orig.thumbnail((cw, ch), Image.Resampling.LANCZOS)
    bg0 = Image.new("RGB", (cw, ch), (245, 245, 247))
    bg0.paste(orig, ((cw - orig.width) // 2, (ch - orig.height) // 2))
    canvas.paste(bg0, (pad, 42))
    draw.text((pad + 8, 48), "REFERENCE", fill=(15, 23, 42))

    for i, (lbl, rp) in enumerate([("FRONT R15", cfg["render_front"]), ("SIDE R15", cfg["render_side"]), ("3-QUARTER R15", cfg["render_3q"])], start=1):
        x = pad + i * (cw + pad)
        im = Image.open(rp).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, 42))
        draw.text((x + 8, 48), lbl, fill=(56, 189, 248))
        im.close()
    canvas.save(comp_path)
    print(json.dumps({"rbxmx_valid": val.valid, "parts": val.parts_count, "motor6d": val.motor6d_count, "comparison": str(comp_path)}, indent=2))


if __name__ == "__main__":
    main()
