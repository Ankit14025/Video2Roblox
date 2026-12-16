"""Runner for Authentic Roblox-Style Character Prototype (single character visual test)."""

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw

from build_rbxmx import BASE_PART_SIZES, R15_JOINTS, build_authentic_rbxmx
from extract_clean_skirt_tex import extract_clean_textures


def validate_rbxmx(rbxmx_path: Path) -> dict:
    tree = ET.parse(rbxmx_path)
    root = tree.getroot()
    parts = {
        el.find("./Properties/string[@name='Name']").text
        for el in root.findall(".//Item[@class='Part']")
        if el.find("./Properties/string[@name='Name']") is not None
    }
    joints = {
        el.find("./Properties/string[@name='Name']").text
        for el in root.findall(".//Item[@class='Motor6D']")
        if el.find("./Properties/string[@name='Name']") is not None
    }
    has_humanoid = root.find(".//Item[@class='Humanoid']") is not None
    accessories = [
        el.find("./Properties/string[@name='Name']").text
        for el in root.findall(".//Item[@class='Accessory']")
    ]
    missing_parts = [p for p in BASE_PART_SIZES if p not in parts]
    missing_joints = [j[0] for j in R15_JOINTS if j[0] not in joints]
    return {
        "valid_r15": (not missing_parts and not missing_joints and has_humanoid),
        "missing_parts": missing_parts,
        "missing_joints": missing_joints,
        "has_humanoid": has_humanoid,
        "accessories": accessories,
    }


def main() -> None:
    proto_dir = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\authentic_roblox_char_proto")
    out_dir = proto_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    crop_dir = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\projects\029f62722118\characters\character_crops\unresolved_001")
    mask_dir = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\visual_reconstruction_prototype\character_output_v2\masks")
    prev_cfg = json.loads(
        Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\visual_reconstruction_prototype\character_output_v2\_proto_cfg.json").read_text(encoding="utf-8")
    )

    frame_stems = ("frame_000192", "frame_000204", "frame_000216", "frame_000228")
    all_crops = sorted(crop_dir.glob("frame_*.png"))
    selected_crops = [c for c in all_crops if any(c.stem.startswith(s) for s in frame_stems)]
    selected_masks = sorted(mask_dir.glob("mask_*.png"))

    tex_info = extract_clean_textures(selected_crops, selected_masks, out_dir / "textures")

    cfg = {
        "character_id": "unresolved_001_authentic_roblox",
        "upper_tex_path": tex_info["upper_tex_path"],
        "skirt_tex_path": tex_info["skirt_tex_path"],
        "hair_rgb": prev_cfg["hair_rgb"],
        "skin_rgb": prev_cfg["skin_rgb"],
        "shoe_rgb": prev_cfg["shoe_rgb"],
        "upper_rgb": tex_info["upper_rgb"],
        "skirt_rgb": tex_info["skirt_rgb"],
        "waist_rgb": tex_info["waist_rgb"],
        "glb_path": str(out_dir / "unresolved_001_roblox.glb"),
        "render_front": str(out_dir / "render_front.png"),
        "render_side": str(out_dir / "render_side.png"),
        "render_back": str(out_dir / "render_back.png"),
        "render_rear_3q": str(out_dir / "render_rear_3q.png"),
        "ref_roblox_front": str(out_dir / "ref_roblox_front.png"),
        "ref_roblox_side": str(out_dir / "ref_roblox_side.png"),
    }
    cfg_path = out_dir / "_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    blender_exe = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
    subprocess.run(
        [blender_exe, "--background", "--python", str(proto_dir / "blender_roblox_char.py"), "--", str(cfg_path)],
        check=True,
    )

    rbxmx_path = out_dir / "unresolved_001_roblox.rbxmx"
    build_authentic_rbxmx(
        out_path=rbxmx_path,
        upper_rgb=cfg["upper_rgb"],
        skin_rgb=cfg["skin_rgb"],
        hair_rgb=cfg["hair_rgb"],
        shoe_rgb=cfg["shoe_rgb"],
        waist_rgb=cfg["waist_rgb"],
    )
    rbx_val = validate_rbxmx(rbxmx_path)

    # Build 6-panel visual comparison sheet
    comp_path = proto_dir / "authentic_roblox_comparison.png"
    cw, ch, pad = 270, 350, 12
    canvas = Image.new("RGB", (cw * 6 + pad * 7, ch + 60), color=(15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        "Authentic Roblox R15 Prototype — Reference Person vs Roblox R15 Reference vs Reconstructed Roblox Avatar (Front / Side / Back)",
        fill=(248, 250, 252),
    )

    panels = [
        ("ORIG PERSON (REAR-3/4)", str(selected_crops[1]), (110, 231, 183)),
        ("ORIG PERSON (SIDE)", str(selected_crops[2]), (110, 231, 183)),
        ("ROBLOX R15 REF (FRONT)", cfg["ref_roblox_front"], (253, 224, 71)),
        ("RECON ROBLOX (FRONT)", cfg["render_front"], (56, 189, 248)),
        ("RECON ROBLOX (SIDE)", cfg["render_side"], (56, 189, 248)),
        ("RECON ROBLOX (BACK)", cfg["render_back"], (56, 189, 248)),
    ]
    for idx, (lbl, img_p, col) in enumerate(panels):
        x = pad + idx * (cw + pad)
        im = Image.open(img_p).convert("RGB")
        im.thumbnail((cw, ch - 24), Image.Resampling.LANCZOS)
        bg = Image.new("RGB", (cw, ch), (22, 26, 36))
        bg.paste(im, ((cw - im.width) // 2, 26 + (ch - 26 - im.height) // 2))
        canvas.paste(bg, (x, 44))
        draw.text((x + 8, 49), lbl, fill=col)
        im.close()

    canvas.save(comp_path)
    print(json.dumps({"comparison": str(comp_path), "rbxmx": str(rbxmx_path), "rbxmx_validation": rbx_val}, indent=2))


if __name__ == "__main__":
    main()
