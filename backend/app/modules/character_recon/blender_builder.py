"""Blender 5.3 subprocess wrapper for rigged R15 GLB/FBX export and 3D previews."""

import json
import logging
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from app.models.schemas import CharacterAppearanceProfile, RobloxR15AssetMapping

logger = logging.getLogger(__name__)

_BLENDER_SCRIPT = Path(__file__).resolve().parent / "blender_r15_script.py"


def find_blender_executable(configured_path: str | None = None) -> tuple[str | None, str | None]:
    """Locate Blender executable and return (path, version_string)."""
    candidates: list[Path] = []
    if configured_path:
        candidates.append(Path(configured_path))
    which_b = shutil.which("blender")
    if which_b:
        candidates.append(Path(which_b))
    prog_root = Path(r"C:\Program Files\Blender Foundation")
    if prog_root.exists():
        for sub in sorted(prog_root.glob("Blender *"), reverse=True):
            exe = sub / "blender.exe"
            if exe.exists():
                candidates.append(exe)

    for exe in candidates:
        if exe.exists():
            res = subprocess.run([str(exe), "--version"], capture_output=True, text=True, check=False)
            if res.returncode == 0:
                first_line = res.stdout.splitlines()[0].strip() if res.stdout else "Blender"
                return str(exe), first_line
    return None, None


class BlenderR15Builder:
    """Runs Blender headless on CPU to export GLB/FBX and render Front/Side/Back previews."""

    def __init__(self, blender_exe: str) -> None:
        self.blender_exe = blender_exe

    def build_and_render(
        self,
        profile: CharacterAppearanceProfile,
        mapping: RobloxR15AssetMapping,
        out_dir: Path,
    ) -> dict[str, str]:
        out_dir.mkdir(parents=True, exist_ok=True)
        cid = profile.character_id
        glb_path = out_dir / f"{cid}.glb"
        fbx_path = out_dir / f"{cid}.fbx"
        front_path = out_dir / "preview_front.png"
        side_path = out_dir / "preview_side.png"
        back_path = out_dir / "preview_back.png"
        triptych_path = out_dir / "preview_triptych.png"

        cfg = {
            "character_id": cid,
            "r15_scales": mapping.r15_scales,
            "skin_rgb": mapping.body_colors_rgb["HeadColor3"],
            "upper_rgb": mapping.shirt_template_spec["primary_rgb"],
            "lower_rgb": mapping.pants_template_spec["primary_rgb"],
            "lower_garment_type": mapping.pants_template_spec.get("garment_type", "pants"),
            "hair_rgb": mapping.hair_accessory_spec.get("rgb") or [60, 50, 55],
            "headwear_rgb": (
                mapping.headwear_accessory_spec.get("rgb") if mapping.headwear_accessory_spec else None
            ),
            "glb_path": str(glb_path),
            "fbx_path": str(fbx_path),
            "preview_front_path": str(front_path),
            "preview_side_path": str(side_path),
            "preview_back_path": str(back_path),
        }
        cfg_file = out_dir / "_blender_cfg.json"
        cfg_file.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        cmd = [
            self.blender_exe,
            "--background",
            "--python",
            str(_BLENDER_SCRIPT),
            "--",
            str(cfg_file),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Blender failed for {cid}: {res.stderr.strip() or res.stdout[-500:]}")

        self._build_triptych(cid, front_path, side_path, back_path, triptych_path)
        return {
            "glb_path": str(glb_path),
            "fbx_path": str(fbx_path),
            "preview_front_path": str(front_path),
            "preview_side_path": str(side_path),
            "preview_back_path": str(back_path),
            "preview_triptych_path": str(triptych_path),
        }

    @staticmethod
    def _build_triptych(
        character_id: str,
        front: Path,
        side: Path,
        back: Path,
        out_path: Path,
    ) -> None:
        imgs = [Image.open(p).convert("RGB") for p in (front, side, back)]
        w, h = imgs[0].size
        pad = 12
        sheet = Image.new("RGB", (w * 3 + pad * 4, h + 48), color=(15, 23, 42))
        draw = ImageDraw.Draw(sheet)
        draw.text((pad, 10), f"{character_id} — Roblox R15 3D Previews (Front / Side / Back)", fill=(248, 250, 252))
        for idx, (im, label) in enumerate(zip(imgs, ("FRONT", "SIDE", "BACK"))):
            x = pad + idx * (w + pad)
            sheet.paste(im, (x, 36))
            draw.text((x + 8, 42), label, fill=(56, 189, 248))
            im.close()
        sheet.save(out_path, format="PNG")
