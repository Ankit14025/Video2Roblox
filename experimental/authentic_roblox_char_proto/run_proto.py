"""Runner for Authentic Roblox-Style Character Prototype V2."""

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw

from build_rbxmx import REQUIRED_R15_PARTS, build_authentic_rbxmx
from extract_clean_skirt_tex import extract_clean_textures

REQUIRED_JOINTS = [
    "Root", "Waist", "Neck",
    "LeftShoulder", "LeftElbow", "LeftWrist",
    "RightShoulder", "RightElbow", "RightWrist",
    "LeftHip", "LeftKnee", "LeftAnkle",
    "RightHip", "RightKnee", "RightAnkle",
]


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
    has_face_decal = root.find(".//Item[@class='Decal']") is not None
    accessories = [
        el.find("./Properties/string[@name='Name']").text
        for el in root.findall(".//Item[@class='Accessory']")
    ]
    missing_parts = [p for p in REQUIRED_R15_PARTS if p not in parts]
    missing_joints = [j for j in REQUIRED_JOINTS if j not in joints]
    return {
        "valid_r15": (not missing_parts and not missing_joints and has_humanoid),
        "missing_parts": missing_parts,
        "missing_joints": missing_joints,
        "has_humanoid": has_humanoid,
        "has_face_decal": has_face_decal,
        "accessories": accessories,
    }


def build_studio_place_rbxlx(rbxmx_path: Path, out_rbxlx: Path) -> Path:
    """Wrap the RBXMX character inside a clean Baseplate .rbxlx for direct Roblox Studio preview."""
    char_tree = ET.parse(rbxmx_path)
    char_model = char_tree.getroot().find("./Item[@class='Model']")

    root = ET.Element("roblox", {"version": "4"})
    ET.SubElement(root, "External").text = "null"
    ET.SubElement(root, "External").text = "nil"
    ws = ET.SubElement(root, "Item", {"class": "Workspace", "referent": "RBX_WS"})
    ET.SubElement(ws, "Properties").append(ET.Element("string", {"name": "Name"}))
    ws.find("./Properties/string[@name='Name']").text = "Workspace"

    # Baseplate at Y = -1 (top surface at Y = 0)
    bp = ET.SubElement(ws, "Item", {"class": "Part", "referent": "RBX_BP"})
    bp_p = ET.SubElement(bp, "Properties")
    for tag, nm, txt in (("string", "Name", "Baseplate"), ("bool", "Anchored", "true"), ("bool", "Locked", "true")):
        el = ET.SubElement(bp_p, tag, {"name": nm})
        el.text = txt
    sz = ET.SubElement(bp_p, "Vector3", {"name": "size"})
    for ax, val in (("X", "64"), ("Y", "2"), ("Z", "64")):
        ET.SubElement(sz, ax).text = val
    cf = ET.SubElement(bp_p, "CoordinateFrame", {"name": "CFrame"})
    for k, v in (("X", "0"), ("Y", "-1"), ("Z", "0"), ("R00", "1"), ("R01", "0"), ("R02", "0"), ("R10", "0"), ("R11", "1"), ("R12", "0"), ("R20", "0"), ("R21", "0"), ("R22", "1")):
        ET.SubElement(cf, k).text = v

    if char_model is not None:
        ws.append(char_model)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(out_rbxlx, encoding="utf-8", xml_declaration=True)
    return out_rbxlx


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
        "character_id": "unresolved_001_authentic_roblox_v2",
        "upper_tex_path": tex_info["upper_tex_path"],
        "skirt_tex_path": tex_info["skirt_tex_path"],
        "head_face_path": tex_info["head_face_path"],
        "hair_rgb": prev_cfg["hair_rgb"],
        "skin_rgb": tex_info["skin_rgb"],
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
        skirt_stripe_rgbs=tex_info["skirt_stripe_rgbs"],
    )
    rbx_val = validate_rbxmx(rbxmx_path)
    rbxlx_path = build_studio_place_rbxlx(rbxmx_path, out_dir / "unresolved_001_studio_preview.rbxlx")

    comp_path = proto_dir / "authentic_roblox_comparison.png"
    cw, ch, pad = 270, 350, 12
    canvas = Image.new("RGB", (cw * 6 + pad * 7, ch + 60), color=(15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        "Authentic Roblox R15 V2 — Reference Person vs Roblox R15 Dummy vs Reconstructed Roblox Avatar (Front / Side / Back)",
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
    print(json.dumps({"comparison": str(comp_path), "rbxmx": str(rbxmx_path), "rbxlx": str(rbxlx_path), "rbxmx_validation": rbx_val}, indent=2))


if __name__ == "__main__":
    main()
