"""Runner for Environment Prototype on real_people.mp4 background plate."""

import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from perspective_analyzer import analyze_reference_frame


def run_environment_prototype() -> dict:
    bg_plate = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\projects\029f62722118\environment\environment_materials\background_plate.png")
    out_dir = Path(r"c:\Users\Ankit\Desktop\Video2Roblox\experimental\visual_reconstruction_prototype\environment_output")
    out_dir.mkdir(parents=True, exist_ok=True)

    info = analyze_reference_frame(bg_plate, out_dir / "textures")
    cfg = {
        **info,
        "glb_path": str(out_dir / "env_proto.glb"),
        "fbx_path": str(out_dir / "env_proto.fbx"),
        "render_matched": str(out_dir / "env_matched_perspective.png"),
        "render_overview": str(out_dir / "env_overview.png"),
    }
    cfg_path = out_dir / "_env_proto_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    blender_exe = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"
    script_path = Path(__file__).parent / "blender_env_proto.py"
    subprocess.run([blender_exe, "--background", "--python", str(script_path), "--", str(cfg_path)], check=True)

    # Side-by-side comparison: Original Frame vs Matched-Camera Blender Render
    comp_path = out_dir.parent / "environment_comparison.png"
    a = Image.open(bg_plate).convert("RGB").resize((768, 432), Image.Resampling.LANCZOS)
    b = Image.open(cfg["render_matched"]).convert("RGB").resize((768, 432), Image.Resampling.LANCZOS)
    pad = 12
    canvas = Image.new("RGB", (768 * 2 + pad * 3, 432 + 56), color=(15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), "Environment Prototype Comparison — Original Video vs. Video-Driven Blender 3D", fill=(248, 250, 252))
    canvas.paste(a, (pad, 42))
    canvas.paste(b, (768 + pad * 2, 42))
    draw.text((pad + 8, 50), "ORIGINAL VIDEO (BACKGROUND PLATE)", fill=(110, 231, 183))
    draw.text((768 + pad * 2 + 8, 50), "RECONSTRUCTED (MATCHED CAMERA)", fill=(56, 189, 248))
    a.close()
    b.close()
    canvas.save(comp_path)

    return {
        "horizon_y_norm": info["horizon_y_norm"],
        "detected_windows": info["detected_windows"],
        "comparison_path": str(comp_path),
    }


if __name__ == "__main__":
    print(json.dumps(run_environment_prototype(), indent=2))
