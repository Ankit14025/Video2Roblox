"""Scene boundary detection and keyframe extraction."""

import logging
from pathlib import Path

import cv2
import numpy as np

from app.models.schemas import KeyframeInfo, SceneInfo, VideoMetadata
from app.modules.video_analyzer.analyzer import generate_contact_sheet, get_frame_timestamps_ms

logger = logging.getLogger(__name__)


def _compute_hsv_hist(frame: np.ndarray) -> np.ndarray:
    """Compute a normalized 2D Hue-Saturation histogram for a BGR frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def detect_scenes_and_extract_keyframes(
    video_path: Path,
    scenes_dir: Path,
    metadata: VideoMetadata,
    threshold: float = 0.32,
    min_scene_duration_sec: float = 0.8,
) -> list[SceneInfo]:
    """
    Detect scene changes across all frames using HSV histogram distance + pixel delta,
    then save start/middle/end/peak_motion keyframes and per-scene contact sheets.
    """
    scenes_dir.mkdir(parents=True, exist_ok=True)
    pts_list = get_frame_timestamps_ms(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for scene detection: {video_path}")

    frame_timestamps: list[float] = []
    motion_scores: list[float] = [0.0]
    cut_candidates: list[int] = [0]

    prev_hist: np.ndarray | None = None
    prev_gray: np.ndarray | None = None
    last_cut_ms = 0.0
    min_scene_ms = min_scene_duration_sec * 1000.0

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx < len(pts_list):
                pts_ms = pts_list[frame_idx]
            else:
                pts_ms = round(float(cap.get(cv2.CAP_PROP_POS_MSEC)), 3)
                if pts_ms == 0.0 and frame_idx > 0 and metadata.fps > 0:
                    pts_ms = round((frame_idx / metadata.fps) * 1000.0, 3)

            frame_timestamps.append(pts_ms)
            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            hist = _compute_hsv_hist(small)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if prev_hist is not None and prev_gray is not None:
                hist_dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                mad = float(np.mean(cv2.absdiff(prev_gray, gray))) / 255.0
                motion_scores.append(mad)
                combined_score = 0.7 * hist_dist + 0.3 * mad

                if combined_score >= threshold and (pts_ms - last_cut_ms) >= min_scene_ms:
                    cut_candidates.append(frame_idx)
                    last_cut_ms = pts_ms

            prev_hist = hist
            prev_gray = gray
            frame_idx += 1
    finally:
        cap.release()

    total_read = len(frame_timestamps)
    if total_read == 0:
        raise ValueError(f"Video contains 0 readable frames: {video_path}")

    # Build (start_frame, end_frame) inclusive ranges
    scene_ranges: list[tuple[int, int]] = []
    for i, start_idx in enumerate(cut_candidates):
        end_idx = (cut_candidates[i + 1] - 1) if i + 1 < len(cut_candidates) else (total_read - 1)
        if end_idx >= start_idx:
            scene_ranges.append((start_idx, end_idx))

    # Merge trailing micro-scene into previous scene if shorter than min_scene_ms
    if len(scene_ranges) > 1:
        last_start, last_end = scene_ranges[-1]
        last_dur = frame_timestamps[last_end] - frame_timestamps[last_start]
        if last_dur < min_scene_ms * 0.5:
            prev_start, _ = scene_ranges[-2]
            scene_ranges[-2] = (prev_start, last_end)
            scene_ranges.pop()

    # Determine which frame indices we need to save as keyframes
    scene_keyframe_targets: list[list[tuple[str, int]]] = []
    needed_frames: set[int] = set()
    for start_idx, end_idx in scene_ranges:
        mid_idx = (start_idx + end_idx) // 2
        targets: list[tuple[str, int]] = [("start", start_idx)]
        if mid_idx != start_idx and mid_idx != end_idx:
            targets.append(("middle", mid_idx))

        if end_idx > start_idx + 2:
            slice_scores = motion_scores[start_idx + 1 : end_idx]
            if slice_scores:
                peak_offset = int(np.argmax(slice_scores))
                peak_idx = start_idx + 1 + peak_offset
                if peak_idx not in {start_idx, mid_idx, end_idx}:
                    targets.append(("peak_motion", peak_idx))

        if end_idx != start_idx:
            targets.append(("end", end_idx))

        scene_keyframe_targets.append(targets)
        for _, f_idx in targets:
            needed_frames.add(f_idx)

    # Single sequential pass to extract exact keyframes
    cap = cv2.VideoCapture(str(video_path))
    captured_frames: dict[int, np.ndarray] = {}
    idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx in needed_frames:
                captured_frames[idx] = frame
            idx += 1
    finally:
        cap.release()

    scenes: list[SceneInfo] = []
    for scene_i, ((start_idx, end_idx), targets) in enumerate(zip(scene_ranges, scene_keyframe_targets)):
        scene_id = f"scene_{scene_i + 1:03d}"
        kf_dir = scenes_dir / scene_id / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)

        keyframes: list[KeyframeInfo] = []
        kf_paths: list[Path] = []
        kf_labels: list[str] = []

        for role, f_idx in targets:
            frame_img = captured_frames.get(f_idx)
            if frame_img is None:
                continue
            pts_ms = frame_timestamps[f_idx]
            kf_path = kf_dir / f"{role}_{f_idx:06d}_{int(round(pts_ms))}ms.png"
            cv2.imwrite(str(kf_path), frame_img)
            kf_paths.append(kf_path)
            kf_labels.append(f"{scene_id} | {role} | {pts_ms/1000.0:.2f}s")
            keyframes.append(
                KeyframeInfo(
                    role=role,
                    frame_index=f_idx,
                    pts_ms=pts_ms,
                    timestamp_sec=round(pts_ms / 1000.0, 4),
                    file_path=str(kf_path),
                )
            )

        contact_sheet_path: str | None = None
        if kf_paths:
            cs_path = scenes_dir / scene_id / "contact_sheet.png"
            generate_contact_sheet(kf_paths, cs_path, labels=kf_labels, cols=4)
            contact_sheet_path = str(cs_path)

        start_ms = frame_timestamps[start_idx]
        end_ms = frame_timestamps[end_idx]
        # Account for single frame duration at end of scene
        frame_dur_ms = (1000.0 / metadata.fps) if metadata.fps > 0 else 33.333
        duration_ms = max(frame_dur_ms, (end_ms - start_ms) + frame_dur_ms)

        scenes.append(
            SceneInfo(
                scene_id=scene_id,
                scene_index=scene_i,
                start_frame=start_idx,
                end_frame=end_idx,
                start_ms=round(start_ms, 3),
                end_ms=round(end_ms, 3),
                duration_ms=round(duration_ms, 3),
                keyframes=keyframes,
                contact_sheet_path=contact_sheet_path,
            )
        )

    logger.info("Detected %d scenes in %s", len(scenes), video_path.name)
    return scenes
