"""Milestone 1: Video Intelligence Pipeline."""

import logging
from pathlib import Path
from typing import Callable

from app.config import settings
from app.models.schemas import JobState, ProjectManifest, TimelineEntry
from app.modules.object_recon import ObjectDetector
from app.modules.scene_detector import detect_scenes_and_extract_keyframes
from app.modules.video_analyzer import (
    extract_frames,
    generate_contact_sheet,
    probe_video,
)

logger = logging.getLogger(__name__)


def run_milestone1_pipeline(
    project_id: str,
    video_path: Path,
    project_dir: Path,
    *,
    job_id: str | None = None,
    progress_cb: Callable[..., object] | None = None,
    detector: ObjectDetector | None = None,
) -> ProjectManifest:
    """
    Execute the complete Milestone 1 Video Intelligence pipeline for a project.

    1. Probe metadata via ffprobe.
    2. Extract timestamped sampled frames and build global contact sheet.
    3. Detect scene boundaries, extract keyframes, and build per-scene contact sheets.
    4. Run YOLOv8 character & object detection across scene keyframes.
    5. Save `manifest.json` in `project_dir`.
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

    _report("probing_video", 15.0, "Probing video metadata and stream timestamps")
    metadata = probe_video(video_path)

    _report("extracting_frames", 30.0, "Extracting timestamped frames")
    frames_dir = project_dir / "frames"
    sampled_frames = extract_frames(
        video_path=video_path,
        output_dir=frames_dir,
        max_frames=settings.max_sampled_frames,
    )

    global_contact_sheet_path: str | None = None
    if sampled_frames:
        # Pick up to 16 evenly spaced frames for the global overview sheet
        step = max(1, len(sampled_frames) // 16)
        overview_frames = sampled_frames[::step][:16]
        cs_path = project_dir / "global_contact_sheet.png"
        generate_contact_sheet(
            [Path(f.file_path) for f in overview_frames],
            cs_path,
            labels=[f"#{f.frame_index} ({f.timestamp_sec:.2f}s)" for f in overview_frames],
            cols=4,
        )
        global_contact_sheet_path = str(cs_path)

    _report("detecting_scenes", 55.0, "Detecting scene changes and extracting keyframes")
    scenes_dir = project_dir / "scenes"
    scenes = detect_scenes_and_extract_keyframes(
        video_path=video_path,
        scenes_dir=scenes_dir,
        metadata=metadata,
        threshold=settings.scene_threshold,
        min_scene_duration_sec=settings.min_scene_duration_sec,
    )

    _report("detecting_objects", 75.0, "Running YOLOv8 detection across keyframes and all sampled frames")
    active_detector = detector or ObjectDetector(
        model_path=settings.models_dir / settings.yolo_model_name,
        confidence=settings.yolo_confidence,
    )
    scenes = active_detector.annotate_scenes(scenes)
    detection_artifacts = active_detector.detect_sampled_frames(
        sampled_frames=sampled_frames,
        scenes=scenes,
        detections_dir=project_dir / "detections",
    )

    _report("building_manifest", 92.0, "Generating scene timeline and JSON manifest")
    timeline = [
        TimelineEntry(
            scene_id=s.scene_id,
            scene_index=s.scene_index,
            start_sec=round(s.start_ms / 1000.0, 4),
            end_sec=round(s.end_ms / 1000.0, 4),
            duration_sec=round(s.duration_ms / 1000.0, 4),
            character_count_max=s.character_count_max,
            object_labels=s.object_labels,
        )
        for s in scenes
    ]

    manifest = ProjectManifest(
        project_id=project_id,
        original_video_path=str(video_path),
        metadata=metadata,
        total_scenes=len(scenes),
        timeline=timeline,
        scenes=scenes,
        sampled_frames_count=len(sampled_frames),
        global_contact_sheet_path=global_contact_sheet_path,
        detections=detection_artifacts,
        model_info=active_detector.get_model_info(),
    )

    manifest_path = project_dir / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Saved manifest to %s (%d scenes)", manifest_path, len(scenes))
    return manifest
