"""Non-destructive P0 verification runner for unresolved_001 and character_001."""

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(r"c:\Users\Ankit\Desktop\Video2Roblox")
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "experimental" / "authentic_roblox_char_proto"))

from app.modules.clothing_appearance.segmenter import ForegroundSegmenter
from build_rbxmx import REQUIRED_R15_PARTS, build_authentic_rbxmx
from extract_clean_skirt_tex import extract_clean_textures
from run_proto import REQUIRED_JOINTS, build_studio_place_rbxlx, validate_rbxmx


def extract_hair_and_shoe_rgb(crops: list[Path], masks: list[Path]) -> tuple[list[int], list[int]]:
    hair_px, shoe_px = [], []
    for cp, mp in zip(crops, masks):
        img = cv2.imread(str(cp))
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        ys, _ = np.where(mask > 127)
        if len(ys) < 50:
            continue
        y0, y1 = int(ys.min()), int(ys.max())
        h = max(1, y1 - y0)
        hm = mask[y0 : y0 + int(0.18 * h), :] > 127
        if hm.any():
            hair_px.append(np.median(img[y0 : y0 + int(0.18 * h), :][hm][:, ::-1], axis=0))
        sm = mask[y0 + int(0.90 * h) : y1, :] > 127
        if sm.any():
            shoe_px.append(np.median(img[y0 + int(0.90 * h) : y1, :][sm][:, ::-1], axis=0))
    hair_rgb = np.median(np.stack(hair_px, axis=0), axis=0).astype(int).tolist() if hair_px else [120, 102, 88]
    shoe_rgb = np.median(np.stack(shoe_px, axis=0), axis=0).astype(int).tolist() if shoe_px else [40, 36, 38]
    return hair_rgb, shoe_rgb


def deep_rig_audit(rbxmx_path: Path) -> dict:
    tree = ET.parse(rbxmx_path)
    root = tree.getroot()
    base = validate_rbxmx(rbxmx_path)

    # Map referent -> Name
    ref_to_name: dict[str, str] = {}
    for item in root.findall(".//Item[@class='Part']"):
        ref = item.attrib.get("referent", "")
        nm_el = item.find("./Properties/string[@name='Name']")
        if ref and nm_el is not None and nm_el.text:
            ref_to_name[ref] = nm_el.text

    # Verify every Motor6D Part0 & Part1 resolves to valid Part referents
    broken_joints = []
    joint_chain = {}
    for j in root.findall(".//Item[@class='Motor6D']"):
        jn = j.find("./Properties/string[@name='Name']").text
        p0 = j.find("./Properties/Ref[@name='Part0']").text
        p1 = j.find("./Properties/Ref[@name='Part1']").text
        if p0 not in ref_to_name or p1 not in ref_to_name:
            broken_joints.append(jn)
        else:
            joint_chain[jn] = f"{ref_to_name[p0]} -> {ref_to_name[p1]}"

    # Verify every WeldConstraint Part0 & Part1 resolves
    broken_welds = []
    weld_count = 0
    for w in root.findall(".//Item[@class='WeldConstraint']"):
        weld_count += 1
        wn = w.find("./Properties/string[@name='Name']").text
        p0 = w.find("./Properties/Ref[@name='Part0']").text
        p1 = w.find("./Properties/Ref[@name='Part1']").text
        if p0 not in ref_to_name or p1 not in ref_to_name:
            broken_welds.append(wn)

    # Verify Face Decal direction
    decal = root.find(".//Item[@class='Decal']")
    decal_face = decal.find("./Properties/token[@name='Face']").text if decal is not None else None
    decal_tex = decal.find("./Properties/Content[@name='Texture']").text if decal is not None else None

    return {
        **base,
        "broken_joints": broken_joints,
        "broken_welds": broken_welds,
        "weld_count": weld_count,
        "joint_count": len(joint_chain),
        "decal_face_token": decal_face,
        "decal_texture": decal_tex,
    }


def main() -> None:
    ver_dir = ROOT / "experimental" / "p0_verification"
    c1_dir = ver_dir / "character_001"
    c1_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify unresolved_001 existing RBXMX without modifying it
    u1_rbxmx = ROOT / "experimental" / "authentic_roblox_char_proto" / "output" / "unresolved_001_roblox.rbxmx"
    u1_audit = deep_rig_audit(u1_rbxmx)

    # 2. Generate second character (character_001) using existing prototype pipeline
    crop_dir = ROOT / "projects" / "029f62722118" / "characters" / "character_crops" / "character_001"
    stems = ("frame_000036", "frame_000038", "frame_000042", "frame_000046")
    selected_crops = [c for c in sorted(crop_dir.glob("frame_*.png")) if any(c.stem.startswith(s) for s in stems)]

    seg = ForegroundSegmenter(model_path=ROOT / "models" / "yolov8n-seg.pt")
    mask_dir = c1_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    selected_masks: list[Path] = []
    for i, cp in enumerate(selected_crops):
        m, _ = seg.segment_crop(cv2.imread(str(cp)))
        mp = mask_dir / f"mask_{i:02d}.png"
        cv2.imwrite(str(mp), m)
        selected_masks.append(mp)

    tex_info = extract_clean_textures(selected_crops, selected_masks, c1_dir / "textures")
    hair_rgb, shoe_rgb = extract_hair_and_shoe_rgb(selected_crops, selected_masks)

    cfg = {
        "character_id": "character_001_p0_verify",
        "upper_tex_path": tex_info["upper_tex_path"],
        "skirt_tex_path": tex_info["skirt_tex_path"],
        "head_face_path": tex_info["head_face_path"],
        "hair_rgb": hair_rgb,
        "skin_rgb": tex_info["skin_rgb"],
        "shoe_rgb": shoe_rgb,
        "upper_rgb": tex_info["upper_rgb"],
        "skirt_rgb": tex_info["skirt_rgb"],
        "waist_rgb": tex_info["waist_rgb"],
        "glb_path": str(c1_dir / "character_001_roblox.glb"),
        "render_front": str(c1_dir / "render_front.png"),
        "render_side": str(c1_dir / "render_side.png"),
        "render_back": str(c1_dir / "render_back.png"),
        "render_rear_3q": str(c1_dir / "render_rear_3q.png"),
        "ref_roblox_front": str(c1_dir / "ref_roblox_front.png"),
        "ref_roblox_side": str(c1_dir / "ref_roblox_side.png"),
    }
    cfg_path = c1_dir / "_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    blender_exe = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
    blender_script = ROOT / "experimental" / "authentic_roblox_char_proto" / "blender_roblox_char.py"
    subprocess.run([blender_exe, "--background", "--python", str(blender_script), "--", str(cfg_path)], check=True)

    c1_rbxmx = c1_dir / "character_001_roblox.rbxmx"
    build_authentic_rbxmx(
        out_path=c1_rbxmx,
        upper_rgb=cfg["upper_rgb"],
        skin_rgb=cfg["skin_rgb"],
        hair_rgb=cfg["hair_rgb"],
        shoe_rgb=cfg["shoe_rgb"],
        waist_rgb=cfg["waist_rgb"],
        skirt_stripe_rgbs=tex_info["skirt_stripe_rgbs"],
    )
    c1_rbxlx = build_studio_place_rbxlx(c1_rbxmx, c1_dir / "character_001_studio_preview.rbxlx")
    c1_audit = deep_rig_audit(c1_rbxmx)

    # 3. Build 6-panel comparison sheet for character_001
    comp_path = ver_dir / "character_001_comparison.png"
    cw, ch, pad = 270, 350, 12
    canvas = Image.new("RGB", (cw * 6 + pad * 7, ch + 60), color=(15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        "P0 Verify (character_001) — Orig Person vs Classic R15 Ref vs Reconstructed Roblox Avatar (Front / Side / Back)",
        fill=(248, 250, 252),
    )
    panels = [
        ("ORIG PERSON (3.0s)", str(selected_crops[0]), (110, 231, 183)),
        ("ORIG PERSON (3.8s)", str(selected_crops[3]), (110, 231, 183)),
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

    report = {
        "unresolved_001_audit": u1_audit,
        "character_001_audit": c1_audit,
        "character_001_palette": {
            "hair_rgb": hair_rgb,
            "skin_rgb": tex_info["skin_rgb"],
            "upper_rgb": tex_info["upper_rgb"],
            "skirt_rgb": tex_info["skirt_rgb"],
            "shoe_rgb": shoe_rgb,
        },
        "character_001_comparison": str(comp_path),
        "character_001_rbxlx": str(c1_rbxlx),
    }
    (ver_dir / "p0_structural_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
