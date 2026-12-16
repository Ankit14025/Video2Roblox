"""Milestone 3: Environment Reconstruction Pipeline."""

import logging
from pathlib import Path
from typing import Callable

from app.models.schemas import EnvironmentReconstructionReport, JobState
from app.modules.environment_recon import EnvironmentReconstructor

logger = logging.getLogger(__name__)


def run_milestone3_pipeline(
    project_id: str,
    project_dir: Path,
    *,
    job_id: str | None = None,
    progress_cb: Callable[..., object] | None = None,
    reconstructor: EnvironmentReconstructor | None = None,
) -> EnvironmentReconstructionReport:
    """Execute Milestone 3 environment analysis, Blender 3D export, and .rbxmx generation."""

    def _report(stage: str, progress: float, message: str) -> None:
        if progress_cb and job_id:
            progress_cb(
                job_id,
                status=JobState.RUNNING,
                stage=stage,
                progress=progress,
                message=message,
            )

    _report("analyzing_environment", 25.0, "Extracting clean background plate and tracking objects")
    active = reconstructor or EnvironmentReconstructor()

    _report("reconstructing_3d", 65.0, "Generating Roblox .rbxmx, Blender GLB/FBX, and 4-view renders")
    report = active.run(project_id=project_id, project_dir=project_dir)

    _report("milestone3_complete", 95.0, "Environment reconstruction and test scene validation complete")
    logger.info("Milestone 3 pipeline complete for project %s", project_id)
    return report
