"""CharacterGenerator orchestrating Roblox R15 .rbxmx, Blender 3D exports, and validation."""

import hashlib
import html
import json
import logging
from pathlib import Path

from app.config import settings
from app.models.schemas import (
    CharacterAppearanceProfile,
    CharacterGenerationReport,
    GeneratedCharacterResult,
    RobloxR15AssetMapping,
)
from app.modules.character_recon.blender_builder import BlenderR15Builder, find_blender_executable
from app.modules.character_recon.r15_rig import (
    build_rbxmx_character,
    generate_clothing_templates,
    validate_rbxmx,
)

logger = logging.getLogger(__name__)

PHASE2C_CACHE_VERSION = "v1_r15_blender53"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CharacterGenerator:
    """Generates validated Roblox R15 .rbxmx models, Blender GLB/FBX rigs, and 3D previews."""

    def __init__(self, blender_exe: str | None = None, blender_version: str | None = None) -> None:
        if blender_exe:
            self.blender_exe = blender_exe
            self.blender_version = blender_version or "Blender"
        else:
            self.blender_exe, self.blender_version = find_blender_executable(settings.blender_path)

    def run(self, project_id: str, characters_dir: Path) -> CharacterGenerationReport:
        app_dir = characters_dir / "appearance_analysis"
        profiles_path = app_dir / "character_appearance_profiles.json"
        mapping_path = app_dir / "character_asset_mapping.json"
        if not profiles_path.exists() or not mapping_path.exists():
            raise FileNotFoundError("Phase 2B outputs not found. Run Phase 2B first.")

        # Read-only integrity check for Phase 2A & 2B files
        ro_files = [
            p
            for p in (
                characters_dir / "character_database.json",
                characters_dir / "character_tracks.json",
                characters_dir / "identity_merge_audit.json",
                profiles_path,
                mapping_path,
            )
            if p.exists()
        ]
        hashes_before = {p.name: _sha256(p) for p in ro_files}

        profiles = [
            CharacterAppearanceProfile.model_validate(item)
            for item in json.loads(profiles_path.read_text(encoding="utf-8"))
        ]
        mappings = {
            m["character_id"]: RobloxR15AssetMapping.model_validate(m)
            for m in json.loads(mapping_path.read_text(encoding="utf-8"))
        }

        gen_root = characters_dir / "generated"
        gen_root.mkdir(parents=True, exist_ok=True)
        blender_builder = BlenderR15Builder(self.blender_exe) if self.blender_exe else None

        results: list[GeneratedCharacterResult] = []
        for profile in profiles:
            cid = profile.character_id
            mapping = mappings[cid]
            char_dir = gen_root / cid
            char_dir.mkdir(parents=True, exist_ok=True)
            manifest_file = char_dir / "character_manifest.json"

            # Resumability check
            if manifest_file.exists():
                try:
                    cached = json.loads(manifest_file.read_text(encoding="utf-8"))
                    if cached.get("cache_version") == PHASE2C_CACHE_VERSION:
                        res = GeneratedCharacterResult.model_validate(cached["result"])
                        if Path(res.rbxmx_path).exists() and res.validation.valid:
                            results.append(res)
                            continue
                except Exception:
                    pass

            shirt_p, pants_p = generate_clothing_templates(mapping, char_dir)
            rbxmx_p = build_rbxmx_character(profile, mapping, char_dir / f"{cid}.rbxmx")
            validation = validate_rbxmx(rbxmx_p)

            blender_outputs: dict[str, str] = {}
            blender_used = False
            warnings = list(mapping.notes)
            if blender_builder is not None:
                blender_outputs = blender_builder.build_and_render(profile, mapping, char_dir)
                blender_used = True
            else:
                warnings.append("Blender CLI not found; skipped GLB/FBX export and 3D preview renders.")

            res = GeneratedCharacterResult(
                character_id=cid,
                identity_status=profile.identity_status,
                reference_source=profile.reference_source,
                rbxmx_path=str(rbxmx_p),
                glb_path=blender_outputs.get("glb_path"),
                fbx_path=blender_outputs.get("fbx_path"),
                shirt_template_path=str(shirt_p),
                pants_template_path=str(pants_p),
                preview_front_path=blender_outputs.get("preview_front_path"),
                preview_side_path=blender_outputs.get("preview_side_path"),
                preview_back_path=blender_outputs.get("preview_back_path"),
                preview_triptych_path=blender_outputs.get("preview_triptych_path"),
                validation=validation,
                blender_used=blender_used,
                warnings=warnings,
            )
            manifest_file.write_text(
                json.dumps({"cache_version": PHASE2C_CACHE_VERSION, "result": res.model_dump()}, indent=2),
                encoding="utf-8",
            )
            results.append(res)

        hashes_after = {p.name: _sha256(p) for p in ro_files}
        hashes_verified = hashes_before == hashes_after
        if not hashes_verified:
            raise RuntimeError("Phase 2A/2B read-only integrity check failed during Phase 2C!")

        val_report_path = gen_root / "asset_mapping_validation_report.json"
        val_report = {
            "project_id": project_id,
            "total_characters": len(results),
            "all_valid_r15": all(r.validation.valid for r in results),
            "validations": [
                {
                    "character_id": r.character_id,
                    "valid": r.validation.valid,
                    "parts_count": r.validation.parts_count,
                    "motor6d_count": r.validation.motor6d_count,
                    "attachments_count": r.validation.attachments_count,
                    "has_humanoid_r15": r.validation.has_humanoid_r15,
                    "errors": r.validation.errors,
                }
                for r in results
            ],
        }
        val_report_path.write_text(json.dumps(val_report, indent=2), encoding="utf-8")

        import_md_path = gen_root / "ROBLOX_STUDIO_IMPORT.md"
        self._write_import_instructions(import_md_path, results)

        html_path = gen_root / "character_generation_report.html"
        report = CharacterGenerationReport(
            project_id=project_id,
            blender_executable=self.blender_exe,
            blender_version=self.blender_version,
            phase2a_2b_hashes_verified=hashes_verified,
            total_generated=len(results),
            all_valid_r15=all(r.validation.valid for r in results),
            characters=results,
            validation_report_path=str(val_report_path),
            html_report_path=str(html_path),
            import_instructions_path=str(import_md_path),
        )
        self._write_html_report(report, html_path)

        gen_report_path = gen_root / "character_generation_report.json"
        gen_report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

        logger.info(
            "Phase 2C complete: %d R15 characters generated, all_valid_r15=%s",
            len(results),
            report.all_valid_r15,
        )
        return report

    @staticmethod
    def _write_import_instructions(out_path: Path, results: list[GeneratedCharacterResult]) -> None:
        lines = [
            "# Roblox Studio R15 Character Import Instructions",
            "",
            "Each generated folder under `characters/generated/<character_id>/` contains:",
            "- `<character_id>.rbxmx`: Complete, animatable Roblox R15 `Model` (`Humanoid` with `RigType=R15`, 16 R15 `Part`s, 15 `Motor6D` joints, `Attachment`s, `BodyColors`, `Shirt`, `Pants`, `HairAccessory`, and optional `HeadwearAccessory`).",
            "- `shirt_template.png` & `pants_template.png`: 585×559 Roblox Classic clothing templates.",
            "- `<character_id>.glb` & `<character_id>.fbx`: Rigged 3D Blender exports with 16-bone R15 `Armature`.",
            "",
            "## Steps to Import & Animate in Roblox Studio",
            "1. Open Roblox Studio (Baseplate or target place).",
            "2. Drag `<character_id>.rbxmx` directly into the **Explorer** under `Workspace` (or right-click `Workspace` -> **Insert from File...**).",
            "3. Verify in Explorer that `Humanoid.RigType == Enum.HumanoidRigType.R15` and all 15 `Motor6D` joints are present.",
            "4. (Optional) Upload `shirt_template.png` and `pants_template.png` via **Asset Manager** to obtain `rbxassetid://` URLs and paste them into the `Shirt.ShirtTemplate` and `Pants.PantsTemplate` properties.",
            "5. Open **Avatar -> Animation Editor**, select the imported `<character_id>` model, and test rotating `Waist`, `Neck`, `LeftShoulder`, and `LeftHip` joints.",
            "",
            "## Generated Characters",
        ]
        for r in results:
            lines.append(
                f"- `{r.character_id}` ({r.identity_status}): valid_r15=`{r.validation.valid}`, "
                f"parts=`{r.validation.parts_count}`, motor6d=`{r.validation.motor6d_count}`"
            )
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def _write_html_report(report: CharacterGenerationReport, out_path: Path) -> None:
        cards: list[str] = []
        for r in report.characters:
            trip_rel = f"{r.character_id}/preview_triptych.png" if r.preview_triptych_path else ""
            cards.append(
                f"""
                <div class="card">
                  <div class="head">
                    <span>{html.escape(r.character_id)} ({html.escape(r.identity_status)})</span>
                    <span>R15 Valid: <b>{r.validation.valid}</b> | Parts: {r.validation.parts_count} | Motor6D: {r.validation.motor6d_count}</span>
                  </div>
                  <img src="{html.escape(trip_rel)}" class="trip" />
                  <div class="meta">
                    <div><b>RBXMX:</b> <code>{html.escape(Path(r.rbxmx_path).name)}</code> | <b>GLB:</b> <code>{html.escape(Path(r.glb_path).name) if r.glb_path else 'N/A'}</code> | <b>FBX:</b> <code>{html.escape(Path(r.fbx_path).name) if r.fbx_path else 'N/A'}</code></div>
                  </div>
                </div>
                """
            )
        doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Phase 2C — Roblox R15 Character Generation Report</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 24px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; margin-bottom: 18px; }}
    .head {{ display: flex; justify-content: space-between; font-weight: 700; margin-bottom: 10px; }}
    .trip {{ max-width: 100%; border-radius: 6px; border: 1px solid #334155; }}
    .meta {{ margin-top: 8px; font-size: 13px; color: #cbd5e1; }}
  </style>
</head>
<body>
  <h1>Phase 2C — Roblox R15 Character Generation Report</h1>
  <p>Project: <code>{html.escape(report.project_id)}</code> | Blender: <code>{html.escape(report.blender_version or 'N/A')}</code> | All Valid R15: <b>{report.all_valid_r15}</b> | Phase 2A/2B Hashes Verified: <b>{report.phase2a_2b_hashes_verified}</b></p>
  {''.join(cards)}
</body>
</html>
"""
        out_path.write_text(doc, encoding="utf-8")
