"""Milestone 2 — Phase 2C: Roblox R15 Character Generation Pipeline."""

import logging
from pathlib import Path
from typing import Callable

from app.models.schemas import CharacterGenerationReport, JobState
from app.modules.character_recon import CharacterGenerator

logger = logging.getLogger(__name__)


def run_phase2c_pipeline(
    project_id: str,
    project_dir: Path,
    *,
    job_id: str | None = None,
    progress_cb: Callable[..., object] | None = None,
    generator: CharacterGenerator | None = None,
) -> CharacterGenerationReport:
    """Execute Phase 2C (Roblox R15 .rbxmx & Blender 3D character generation)."""

    def _report(stage: str, progress: float, message: str) -> None:
        if progress_cb and job_id:
            progress_cb(
                job_id,
                status=JobState.RUNNING,
                stage=stage,
                progress=progress,
                message=message,
            )

    characters_dir = project_dir / "characters"
    if not (characters_dir / "appearance_analysis" / "character_appearance_profiles.json").exists():
        raise FileNotFoundError(
            f"Phase 2B character_appearance_profiles.json not found in {characters_dir}. Run Phase 2B first."
        )

    _report("initializing_generator", 15.0, "Checking Blender CLI and preparing R15 generator")
    active_gen = generator or CharacterGenerator()

    _report("generating_r15_models", 50.0, "Generating R15 .rbxmx rigs, templates, GLB/FBX, and 3D previews")
    report = active_gen.run(project_id=project_id, characters_dir=characters_dir)

    _report("phase2c_complete", 95.0, "Generated and validated all Roblox R15 character models")
    logger.info("Phase 2C pipeline complete for project %s", project_id)
    return report
