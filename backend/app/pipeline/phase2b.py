"""Milestone 2 — Phase 2B: Character Appearance Reconstruction Pipeline."""

import logging
from pathlib import Path
from typing import Callable

from app.config import settings
from app.models.schemas import CharacterAppearanceReport, JobState
from app.modules.clothing_appearance import AppearanceAnalyzer, ForegroundSegmenter

logger = logging.getLogger(__name__)


def run_phase2b_pipeline(
    project_id: str,
    project_dir: Path,
    supplied_zip_path: Path | None = None,
    *,
    job_id: str | None = None,
    progress_cb: Callable[..., object] | None = None,
    analyzer: AppearanceAnalyzer | None = None,
) -> CharacterAppearanceReport:
    """
    Execute Phase 2B (Character Appearance Analysis & R15 Asset Mapping)
    on an existing Phase 2A project directory without modifying Phase 2A files.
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

    characters_dir = project_dir / "characters"
    if not (characters_dir / "character_database.json").exists():
        raise FileNotFoundError(
            f"Phase 2A character_database.json not found in {characters_dir}. Run Phase 2A first."
        )

    _report("initializing_segmenter", 20.0, "Loading CPU foreground segmenter and indexing supplied sheets")
    if analyzer is None:
        segmenter = ForegroundSegmenter(model_path=settings.models_dir / "yolov8n-seg.pt")
        active_analyzer = AppearanceAnalyzer(segmenter=segmenter)
    else:
        active_analyzer = analyzer

    _report("analyzing_appearance", 55.0, "Extracting segmented appearance profiles and R15 mappings")
    report = active_analyzer.run(
        project_id=project_id,
        characters_dir=characters_dir,
        supplied_zip_path=supplied_zip_path,
    )

    _report("phase2b_complete", 95.0, "Generated appearance profiles, R15 mappings, and comparison report")
    logger.info("Phase 2B pipeline complete for project %s", project_id)
    return report
