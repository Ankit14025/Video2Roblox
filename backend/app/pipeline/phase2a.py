"""Milestone 2 — Phase 2A: Character Identity and Re-Identification Pipeline."""

import logging
from pathlib import Path
from typing import Callable

from app.models.schemas import CharacterDatabase, JobState
from app.modules.character_identity import CharacterIdentityTracker

logger = logging.getLogger(__name__)


def run_phase2a_pipeline(
    project_id: str,
    project_dir: Path,
    *,
    job_id: str | None = None,
    progress_cb: Callable[..., object] | None = None,
    tracker: CharacterIdentityTracker | None = None,
) -> CharacterDatabase:
    """
    Execute Phase 2A (Character Identity & Re-Identification) on an existing
    Milestone 1 project directory containing `detections/frame_detections.json`.
    """

    def _report(stage: str, progress: float, message: str) -> None:
        if progress_cb and job_id:
            progress_cb(
                job_id,
                status=JobState.RUNNING,
                stage=stage,
                progress=progress,
                message=message,
            )

    frame_det_path = project_dir / "detections" / "frame_detections.json"
    if not frame_det_path.exists():
        raise FileNotFoundError(
            f"Milestone 1 frame_detections.json not found at {frame_det_path}. Run Milestone 1 first."
        )

    _report("loading_embedder", 20.0, "Initializing appearance embedder and reading detections")
    active_tracker = tracker or CharacterIdentityTracker()

    _report("tracking_and_reid", 55.0, "Tracking people across frames and running cross-scene Re-ID")
    db = active_tracker.run(
        project_id=project_id,
        frame_detections_path=frame_det_path,
        characters_dir=project_dir / "characters",
    )

    _report("phase2a_complete", 95.0, "Saved character database, tracks, contact sheet, and HTML report")
    logger.info("Phase 2A pipeline complete for project %s", project_id)
    return db
