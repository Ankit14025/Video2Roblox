"""EnvironmentReconstructor: orchestrates analysis, Blender 3D export, .rbxmx, and reports."""

import hashlib
import html
import json
import logging
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from app.config import settings
from app.models.schemas import EnvironmentReconstructionReport
from app.modules.character_recon.blender_builder import find_blender_executable
from app.modules.environment_recon.analyzer import EnvironmentAnalyzer
from app.modules.environment_recon.rbxmx_env import (
    build_and_validate_test_scene,
    build_environment_rbxmx,
)

logger = logging.getLogger(__name__)

_BLENDER_ENV_SCRIPT = Path(__file__).resolve().parent / "blender_env_script.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EnvironmentReconstructor:
    """Reconstructs the scene environment into Blender GLB/FBX and Roblox .rbxmx."""

    def __init__(self, blender_exe: str | None = None, blender_version: str | None = None) -> None:
        if blender_exe:
            self.blender_exe = blender_exe
            self.blender_version = blender_version or "Blender"
        else:
            self.blender_exe, self.blender_version = find_blender_executable(settings.blender_path)

    def run(self, project_id: str, project_dir: Path) -> EnvironmentReconstructionReport:
        frame_det_path = project_dir / "detections" / "frame_detections.json"
        if not frame_det_path.exists():
            raise FileNotFoundError(f"frame_detections.json not found at {frame_det_path}")

        # Verify prior Milestone 1 & 2 files remain read-only
        ro_files = [
            p
            for p in (
                project_dir / "manifest.json",
                frame_det_path,
                project_dir / "characters" / "character_database.json",
                project_dir / "characters" / "appearance_analysis" / "character_appearance_profiles.json",
            )
            if p.exists()
        ]
        hashes_before = {p.name: _sha256(p) for p in ro_files}

        env_dir = project_dir / "environment"
        geom_dir = env_dir / "environment_geometry"
        mat_dir = env_dir / "environment_materials"
        for d in (env_dir, geom_dir, mat_dir):
            d.mkdir(parents=True, exist_ok=True)

        analyzer = EnvironmentAnalyzer()
        analysis, objects = analyzer.analyze(
            project_id=project_id,
            frame_detections_path=frame_det_path,
            materials_dir=mat_dir,
        )

        analysis_path = env_dir / "environment_analysis.json"
        analysis_path.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

        objects_path = env_dir / "environment_objects.json"
        objects_path.write_text(
            json.dumps([o.model_dump() for o in objects], indent=2),
            encoding="utf-8",
        )

        rbxmx_path = build_environment_rbxmx(analysis, objects, geom_dir / "environment.rbxmx")
        char0_rbxmx = project_dir / "characters" / "generated" / "character_001" / "character_001.rbxmx"
        test_scene_path = geom_dir / "test_scene.rbxmx"
        test_scene_valid = build_and_validate_test_scene(rbxmx_path, char0_rbxmx, test_scene_path)

        glb_path: str | None = None
        fbx_path: str | None = None
        p_front = p_side = p_top = p_persp = p_quad = p_comp = None

        if self.blender_exe:
            glb_f = geom_dir / "environment.glb"
            fbx_f = geom_dir / "environment.fbx"
            front_f = env_dir / "preview_front.png"
            side_f = env_dir / "preview_side.png"
            top_f = env_dir / "preview_top.png"
            persp_f = env_dir / "preview_perspective.png"
            quad_f = env_dir / "preview_quad.png"
            comp_f = env_dir / "original_vs_reconstructed.png"

            cfg = {
                "room_dimensions_studs": analysis.room_dimensions_studs,
                "floor_rgb": analysis.floor_color_rgb,
                "wall_rgb": analysis.wall_color_rgb,
                "trim_rgb": analysis.trim_color_rgb,
                "floor_tex": str(mat_dir / "floor_texture.png"),
                "objects": [o.model_dump() for o in objects],
                "glb_path": str(glb_f),
                "fbx_path": str(fbx_f),
                "preview_front_path": str(front_f),
                "preview_side_path": str(side_f),
                "preview_top_path": str(top_f),
                "preview_perspective_path": str(persp_f),
            }
            cfg_file = env_dir / "_blender_env_cfg.json"
            cfg_file.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

            res = subprocess.run(
                [self.blender_exe, "--background", "--python", str(_BLENDER_ENV_SCRIPT), "--", str(cfg_file)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Blender environment failed: {res.stderr.strip() or res.stdout[-500:]}")

            self._build_quad(front_f, side_f, top_f, persp_f, quad_f)
            self._build_comparison(Path(analysis.background_plate_path), persp_f, comp_f)
            glb_path, fbx_path = str(glb_f), str(fbx_f)
            p_front, p_side, p_top, p_persp = str(front_f), str(side_f), str(top_f), str(persp_f)
            p_quad, p_comp = str(quad_f), str(comp_f)

        hashes_after = {p.name: _sha256(p) for p in ro_files}
        prior_verified = hashes_before == hashes_after
        if not prior_verified:
            raise RuntimeError("Prior milestone read-only hash verification failed!")

        html_path = env_dir / "environment_reconstruction_report.html"
        report = EnvironmentReconstructionReport(
            project_id=project_id,
            prior_hashes_verified=prior_verified,
            blender_executable=self.blender_exe,
            blender_version=self.blender_version,
            environment_analysis_path=str(analysis_path),
            environment_objects_path=str(objects_path),
            rbxmx_path=str(rbxmx_path),
            test_scene_rbxmx_path=str(test_scene_path),
            glb_path=glb_path,
            fbx_path=fbx_path,
            preview_front_path=p_front,
            preview_side_path=p_side,
            preview_top_path=p_top,
            preview_perspective_path=p_persp,
            preview_quad_path=p_quad,
            comparison_image_path=p_comp,
            html_report_path=str(html_path),
            test_scene_valid=test_scene_valid,
            total_objects=len(objects),
        )
        self._write_html_report(report, analysis, objects, html_path)
        (env_dir / "environment_reconstruction_report.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        return report

    @staticmethod
    def _build_quad(front: Path, side: Path, top: Path, persp: Path, out: Path) -> None:
        imgs = [Image.open(p).convert("RGB") for p in (front, side, top, persp)]
        w, h = imgs[0].size
        pad = 10
        sheet = Image.new("RGB", (w * 2 + pad * 3, h * 2 + pad * 3 + 32), color=(15, 23, 42))
        draw = ImageDraw.Draw(sheet)
        draw.text((pad, 8), "Reconstructed 3D Environment — Front / Side / Top / Perspective", fill=(248, 250, 252))
        coords = [(pad, 36), (w + pad * 2, 36), (pad, h + pad + 36), (w + pad * 2, h + pad + 36)]
        labels = ["FRONT", "SIDE", "TOP", "PERSPECTIVE"]
        for im, (x, y), lbl in zip(imgs, coords, labels):
            sheet.paste(im, (x, y))
            draw.text((x + 8, y + 8), lbl, fill=(56, 189, 248))
            im.close()
        sheet.save(out, format="PNG")

    @staticmethod
    def _build_comparison(orig_bg: Path, recon_persp: Path, out: Path) -> None:
        a = Image.open(orig_bg).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
        b = Image.open(recon_persp).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
        pad = 12
        comp = Image.new("RGB", (1280 + pad * 3, 360 + pad * 2 + 32), color=(15, 23, 42))
        draw = ImageDraw.Draw(comp)
        draw.text((pad, 8), "Original Video Background Plate vs. Reconstructed 3D Environment", fill=(248, 250, 252))
        comp.paste(a, (pad, 36))
        comp.paste(b, (640 + pad * 2, 36))
        draw.text((pad + 8, 44), "ORIGINAL (MEDIAN BACKGROUND)", fill=(110, 231, 183))
        draw.text((640 + pad * 2 + 8, 44), "RECONSTRUCTED (BLENDER 3D)", fill=(56, 189, 248))
        a.close()
        b.close()
        comp.save(out, format="PNG")

    @staticmethod
    def _write_html_report(report, analysis, objects, out_path: Path) -> None:
        rows = "".join(
            f"<tr><td>{html.escape(o.object_id)}</td><td>{html.escape(o.label)}</td>"
            f"<td>{html.escape(o.category)}</td><td>{o.is_static}</td>"
            f"<td>{o.observation_count}</td><td>{o.estimated_position_studs}</td>"
            f"<td>{o.estimated_dimensions_studs}</td><td>{html.escape(o.material_hint)}</td></tr>"
            for o in objects
        )
        doc = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8" /><title>Milestone 3 — Environment Reconstruction Report</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #0b1120; color: #e2e8f0; padding: 24px; }}
  img {{ max-width: 100%; border-radius: 8px; border: 1px solid #334155; margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border: 1px solid #334155; padding: 6px 10px; text-align: left; }}
  th {{ background: #1e293b; color: #94a3b8; }}
</style></head>
<body>
  <h1>Milestone 3 — Environment Reconstruction Report</h1>
  <p>Project: <code>{html.escape(report.project_id)}</code> | Room (studs): <code>{analysis.room_dimensions_studs}</code> | Test Scene Valid: <b>{report.test_scene_valid}</b> | Prior Hashes Verified: <b>{report.prior_hashes_verified}</b></p>
  <h2>Original vs. Reconstructed</h2>
  <img src="original_vs_reconstructed.png" />
  <h2>4-View Renders</h2>
  <img src="preview_quad.png" />
  <h2>Environment Objects &amp; Props</h2>
  <table><thead><tr><th>ID</th><th>Label</th><th>Category</th><th>Static</th><th>Obs</th><th>Position (studs)</th><th>Dimensions (studs)</th><th>Material</th></tr></thead><tbody>{rows}</tbody></table>
</body></html>"""
        out_path.write_text(doc, encoding="utf-8")
