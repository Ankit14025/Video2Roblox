"""Runner for Character Prototype V2 (matching rear-3/4 and side views)."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

BACKEND_DIR = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\backend")
sys.path.insert(0, str(BACKEND_DIR))

from app.modules.clothing_appearance.segmenter import ForegroundSegmenter
from extractor import estimate_character_proportions, extract_clothing_and_appearance_textures


def run_character_prototype_v2() -> dict:
    proj_dir = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\projects\029f62722118\characters")
    out_dir = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\visual_reconstruction_prototype\character_output_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    crop_dir = proj_dir / "character_crops" / "unresolved_001"
    all_crops = sorted(crop_dir.glob("frame_*.png"))
    # Select rear-3/4 (192, 204) and side-walking (216, 228) full-body frames
    selected_crops = [
        c for c in all_crops if any(c.stem.startswith(p) for p in ("frame_000192", "frame_000204", "frame_000216", "frame_000228"))
    ]

    seg = ForegroundSegmenter(model_path=Path(r"c:\Users\Ankit\Desktop\Video2Roblox\models\yolov8n-seg.pt"))
    mask_dir = out_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    selected_masks: list[Path] = []
    for i, cp in enumerate(selected_crops):
        m, _ = seg.segment_crop(cv2.imread(str(cp)))
        mp = mask_dir / f"mask_{i:02d}.png"
        cv2.imwrite(str(mp), m)
        selected_masks.append(mp)

    proportions = estimate_character_proportions(selected_crops, selected_masks)
    tex_info = extract_clothing_and_appearance_textures(selected_crops, selected_masks, out_dir / "textures")

    cfg = {
        "character_id": "unresolved_001_v2",
        "proportions": proportions,
        **tex_info,
        "glb_path": str(out_dir / "unresolved_001_v2.glb"),
        "fbx_path": str(out_dir / "unresolved_001_v2.fbx"),
        "render_rear_3q": str(out_dir / "render_rear_3q.png"),
        "render_side": str(out_dir / "render_side.png"),
        "render_front": str(out_dir / "render_front.png"),
    }
    cfg_path = out_dir / "_proto_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    blender_exe = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
    subprocess.run([blender_exe, "--background", "--python", str(Path(__file__).parent / "blender_char_proto.py"), "--", str(cfg_path)], check=True)

    # Matching-angle comparison: Rear-3/4 Orig vs Rear-3/4 3D | Side Orig vs Side 3D | Front 3D
    comp_path = out_dir.parent / "character_comparison_v2.png"
    cw, ch, pad = 290, 360, 12
    canvas = Image.new("RGB", (cw * 5 + pad * 6, ch + 56), color=(15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), "Character V2 Comparison — Matching Rear-3/4 & Side Views (No Front-vs-Rear Mismatch)", fill=(248, 250, 252))

    panels = [
        ("ORIG REAR-3/4 (17s)", selected_crops[1], (110, 231, 183)),
        ("3D REAR-3/4 (MATCHED)", cfg["render_rear_3q"], (56, 189, 248)),
        ("ORIG SIDE (18s)", selected_crops[2], (110, 231, 183)),
        ("3D SIDE (MATCHED)", cfg["render_side"], (56, 189, 248)),
        ("3D FRONT (NO FAKE FACE)", cfg["render_front"], (253, 224, 71)),
    ]
    for idx, (lbl, img_p, col) in enumerate(panels):
        x = pad + idx * (cw + pad)
        im = Image.open(img_p).convert("RGB")
        im.thumbnail((cw, ch), Image.Resampling.LANCZOS)
        bg = Image.new("RGB", (cw, ch), (2, 6, 23))
        bg.paste(im, ((cw - im.width) // 2, (ch - im.height) // 2))
        canvas.paste(bg, (x, 42))
        draw.text((x + 6, 48), lbl, fill=col)
        im.close()
    canvas.save(comp_path)

    return {"proportions": proportions, "splits": tex_info["detected_garment_splits"], "comparison_v2": str(comp_path)}


if __name__ == "__main__":
    print(json.dumps(run_character_prototype_v2(), indent=2))
