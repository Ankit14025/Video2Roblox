"""Automated tests for Milestone 2 Phase 2A — Character Identity and Re-Identification."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.models.schemas import DetectedObject, FrameDetectionRecord
from app.modules.character_identity import AppearanceEmbedder, CharacterIdentityTracker


def _draw_person(
    frame: np.ndarray,
    x1: int,
    y1: int,
    w: int,
    h: int,
    upper_bgr: tuple[int, int, int],
    lower_bgr: tuple[int, int, int],
    hair_bgr: tuple[int, int, int] = (180, 200, 220),
) -> None:
    """Draw a distinct colored silhouette (head/hair + upper torso + lower legs) on a frame."""
    # Head / hair
    cv2.rectangle(frame, (x1 + w // 4, y1), (x1 + 3 * w // 4, y1 + h // 5), hair_bgr, -1)
    # Upper body
    cv2.rectangle(frame, (x1, y1 + h // 5), (x1 + w, y1 + int(h * 0.58)), upper_bgr, -1)
    # Lower body
    cv2.rectangle(frame, (x1 + w // 6, y1 + int(h * 0.58)), (x1 + 5 * w // 6, y1 + h), lower_bgr, -1)


def test_phase2a_tracking_reid_and_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    # Person A: Red shirt, Blue pants; Person B: Green shirt, Yellow pants
    # Frames 0, 2, 4 in scene_001; gap; Frames 30, 32 in scene_002
    records: list[FrameDetectionRecord] = []
    frame_specs = [
        (0, 0.0, "scene_001", 40, 380),
        (2, 166.7, "scene_001", 55, 365),
        (4, 333.3, "scene_001", 70, 350),
        (30, 2500.0, "scene_002", 120, 420),
        (32, 2666.7, "scene_002", 135, 405),
    ]

    for idx, pts_ms, scene_id, ax, bx in frame_specs:
        img = np.full((360, 640, 3), (35, 35, 40), dtype=np.uint8)
        _draw_person(img, ax, 60, 70, 200, (30, 30, 230), (220, 60, 30))  # Person A (red/blue)
        _draw_person(img, bx, 60, 70, 200, (40, 210, 40), (30, 220, 230))  # Person B (green/yellow)
        fp = frames_dir / f"frame_{idx:06d}_{int(pts_ms)}ms.png"
        cv2.imwrite(str(fp), img)

        records.append(
            FrameDetectionRecord(
                frame_index=idx,
                pts_ms=pts_ms,
                timestamp_sec=pts_ms / 1000.0,
                scene_id=scene_id,
                file_path=str(fp),
                character_count=2,
                object_count=0,
                detections=[
                    DetectedObject(
                        class_id=0,
                        label="person",
                        category="character",
                        confidence=0.92,
                        bbox=[float(ax), 60.0, float(ax + 70), 260.0],
                        normalized_bbox=[ax / 640, 60 / 360, (ax + 70) / 640, 260 / 360],
                    ),
                    DetectedObject(
                        class_id=0,
                        label="person",
                        category="character",
                        confidence=0.90,
                        bbox=[float(bx), 60.0, float(bx + 70), 260.0],
                        normalized_bbox=[bx / 640, 60 / 360, (bx + 70) / 640, 260 / 360],
                    ),
                ],
            )
        )

    det_path = tmp_path / "detections" / "frame_detections.json"
    det_path.parent.mkdir(parents=True)
    det_path.write_text(json.dumps([r.model_dump() for r in records], indent=2), encoding="utf-8")

    embedder = AppearanceEmbedder()
    extract_calls = 0
    orig_extract = embedder.extract

    def _counting_extract(crop: np.ndarray):
        nonlocal extract_calls
        extract_calls += 1
        return orig_extract(crop)

    monkeypatch.setattr(embedder, "extract", _counting_extract)

    tracker = CharacterIdentityTracker(
        embedder=embedder,
        max_frame_gap=5,
        reid_match_thresh=0.72,
        reid_uncertain_thresh=0.55,
        min_deep_sim=0.60,
        min_hair_sim=0.60,
        min_texture_sim=0.60,
    )
    chars_dir = tmp_path / "characters"
    db = tracker.run(
        project_id="test_p2a",
        frame_detections_path=det_path,
        characters_dir=chars_dir,
    )

    assert extract_calls == 10
    assert db.total_confirmed_characters == 2
    assert db.total_unresolved_identities == 0
    assert db.total_track_points == 10

    for rec in db.characters:
        assert rec.total_appearances == 5
        assert rec.scenes_present == ["scene_001", "scene_002"]
        assert Path(rec.representative_crop_path).exists()
        assert Path(rec.embedding_path).exists()

    # Check required directories & files
    assert (chars_dir / "character_database.json").exists()
    assert (chars_dir / "character_tracks.json").exists()
    assert (chars_dir / "character_tracking_contact_sheet.jpg").exists()
    assert (chars_dir / "character_identity_report.html").exists()
    assert (chars_dir / "identity_merge_audit.json").exists()
    assert (chars_dir / "identity_comparison_report.html").exists()
    assert (chars_dir / "appearance_analysis").is_dir()
    assert (chars_dir / "models").is_dir()

    # Verify resumability: re-running should reuse cached crop embeddings (0 new extract calls)
    extract_calls = 0
    tracker.run(project_id="test_p2a", frame_detections_path=det_path, characters_dir=chars_dir)
    assert extract_calls == 0


def test_phase2a_unresolved_identity_when_ambiguous(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    records: list[FrameDetectionRecord] = []

    for idx in (0, 50):
        img = np.full((240, 320, 3), (50, 50, 50), dtype=np.uint8)
        _draw_person(img, 100, 30, 60, 160, (120, 120, 120), (80, 80, 80))
        fp = frames_dir / f"frame_{idx:06d}_{idx*100}ms.png"
        cv2.imwrite(str(fp), img)
        records.append(
            FrameDetectionRecord(
                frame_index=idx,
                pts_ms=float(idx * 100),
                timestamp_sec=idx * 0.1,
                scene_id="scene_001",
                file_path=str(fp),
                character_count=1,
                object_count=0,
                detections=[
                    DetectedObject(
                        class_id=0,
                        label="person",
                        category="character",
                        confidence=0.85,
                        bbox=[100.0, 30.0, 160.0, 190.0],
                        normalized_bbox=[0.31, 0.125, 0.5, 0.79],
                    )
                ],
            )
        )

    det_path = tmp_path / "frame_detections.json"
    det_path.write_text(json.dumps([r.model_dump() for r in records]), encoding="utf-8")

    embedder = AppearanceEmbedder()
    monkeypatch.setattr(
        embedder,
        "compute_similarity_breakdown",
        lambda a, b: {
            "overall_sim": 0.70,
            "deep_sim": 0.70,
            "hair_sim": 0.65,
            "clothing_color_sim": 0.85,
            "texture_sim": 0.72,
            "proportion_sim": 0.80,
        },
    )

    tracker = CharacterIdentityTracker(
        embedder=embedder,
        max_frame_gap=5,
        reid_match_thresh=0.82,
        reid_uncertain_thresh=0.64,
    )
    db = tracker.run("test_ambig", det_path, tmp_path / "characters")

    assert db.total_confirmed_characters == 1
    assert db.total_unresolved_identities == 1
    unresolved = [c for c in db.characters if c.identity_status == "unresolved"]
    assert len(unresolved) == 1
    assert "character_001" in unresolved[0].candidate_matches
    assert len(unresolved[0].uncertainty_warnings) >= 1


def test_phase2a_regression_similar_clothing_different_hair_not_merged(tmp_path: Path) -> None:
    """Two different people wearing black top + dark skirt but different hair must NOT merge."""
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    records: list[FrameDetectionRecord] = []

    # Person 1 (frames 0, 2): blonde/bright hair, black top, dark skirt
    # Person 2 (frames 40, 42): black/dark hair, black top, dark skirt
    specs = [
        (0, 0.0, (110, 190, 230)),
        (2, 166.7, (110, 190, 230)),
        (40, 3333.3, (25, 25, 30)),
        (42, 3500.0, (25, 25, 30)),
    ]
    for idx, pts_ms, hair_bgr in specs:
        img = np.full((360, 640, 3), (90, 110, 130), dtype=np.uint8)
        _draw_person(img, 200, 60, 70, 200, (25, 25, 30), (35, 35, 45), hair_bgr=hair_bgr)
        fp = frames_dir / f"frame_{idx:06d}_{int(pts_ms)}ms.png"
        cv2.imwrite(str(fp), img)
        records.append(
            FrameDetectionRecord(
                frame_index=idx,
                pts_ms=pts_ms,
                timestamp_sec=pts_ms / 1000.0,
                scene_id="scene_001",
                file_path=str(fp),
                character_count=1,
                object_count=0,
                detections=[
                    DetectedObject(
                        class_id=0,
                        label="person",
                        category="character",
                        confidence=0.90,
                        bbox=[200.0, 60.0, 270.0, 260.0],
                        normalized_bbox=[200 / 640, 60 / 360, 270 / 640, 260 / 360],
                    )
                ],
            )
        )

    det_path = tmp_path / "frame_detections.json"
    det_path.write_text(json.dumps([r.model_dump() for r in records]), encoding="utf-8")

    tracker = CharacterIdentityTracker(max_frame_gap=5)
    db = tracker.run("test_no_false_merge", det_path, tmp_path / "characters")

    # Must NOT merge into 1 confirmed character
    assert db.total_confirmed_characters + db.total_unresolved_identities == 2
    assert all(c.total_appearances == 2 for c in db.characters)
