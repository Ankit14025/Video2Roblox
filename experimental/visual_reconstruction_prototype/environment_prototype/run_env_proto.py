"""Runner for Environment Prototype V2 with Canny Edge Alignment Overlay."""

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from perspective_analyzer import analyze_reference_frame


def run_environment_prototype_v2() -> dict:
    bg_plate = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\projects\029f62722118\environment\environment_materials\background_plate.png")
    out_dir = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\visual_reconstruction_prototype\environment_output_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    info = analyze_reference_frame(bg_plate, out_dir / "textures")
    cfg = {
        **info,
        "glb_path": str(out_dir / "env_proto_v2.glb"),
        "fbx_path": str(out_dir / "env_proto_v2.fbx"),
        "render_matched": str(out_dir / "env_matched_perspective.png"),
    }
    cfg_path = out_dir / "_env_proto_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    blender_exe = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
    subprocess.run([blender_exe, "--background", "--python", str(Path(__file__).parent / "blender_env_proto.py"), "--", str(cfg_path)], check=True)

    # Build 3-panel comparison: Original | Matched Render | Canny Edge Alignment Overlay
    orig_bgr = cv2.resize(cv2.imread(str(bg_plate)), (768, 432))
    rend_bgr = cv2.resize(cv2.imread(cfg["render_matched"]), (768, 432))

    e_orig = cv2.Canny(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY), 50, 140)
    e_rend = cv2.Canny(cv2.cvtColor(rend_bgr, cv2.COLOR_BGR2GRAY), 50, 140)
    overlay = np.zeros_like(orig_bgr)
    overlay[:, :, 1] = e_orig  # Green = Original video edges
    overlay[:, :, 0] = e_rend  # Blue/Cyan = Reconstructed render edges
    overlay[:, :, 2] = 0

    comp_path = out_dir.parent / "environment_comparison_v2.png"
    pad = 12
    canvas = Image.new("RGB", (768 * 3 + pad * 4, 432 + 56), color=(15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), "Environment V2 Comparison — Original vs. Reconstructed vs. Edge Alignment Overlay (Green=Orig, Blue=3D)", fill=(248, 250, 252))

    for idx, (lbl, bgr_im, col) in enumerate([
        ("ORIGINAL VIDEO", orig_bgr, (110, 231, 183)),
        ("RECONSTRUCTED 3D (V2)", rend_bgr, (56, 189, 248)),
        ("EDGE OVERLAY (GREEN=ORIG, BLUE=3D)", overlay, (253, 224, 71)),
    ]):
        x = pad + idx * (768 + pad)
        pil_im = Image.fromarray(bgr_im[:, :, ::-1])
        canvas.paste(pil_im, (x, 42))
        draw.text((x + 8, 50), lbl, fill=col)
    canvas.save(comp_path)

    return {
        "horizon_y_norm": info["horizon_y_norm"],
        "room_dimensions_studs": info["room_dimensions_studs"],
        "detected_windows": info["detected_windows"],
        "column_x_studs": info["column_x_studs"],
        "estimation_provenance": info["estimation_provenance"],
        "comparison_v2": str(comp_path),
    }


if __name__ == "__main__":
    print(json.dumps(run_environment_prototype_v2(), indent=2))
