"""Automated tests for Milestone 2 Phase 2B — Character Appearance Reconstruction."""

import hashlib
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import settings
from app.models.schemas import DetectedObject, FrameDetectionRecord
from app.modules.character_identity import CharacterIdentityTracker
from app.modules.clothing_appearance import AppearanceAnalyzer, ForegroundSegmenter


def _draw_person(
    frame: np.ndarray,
    x1: int,
    y1: int,
    w: int,
    h: int,
    upper_bgr: tuple[int, int, int],
    lower_bgr: tuple[int, int, int],
    hair_bgr: tuple[int, int, int],
) -> None:
    cv2.rectangle(frame, (x1 + w // 4, y1), (x1 + 3 * w // 4, y1 + h // 5), hair_bgr, -1)
    cv2.rectangle(frame, (x1, y1 + h // 5), (x1 + w, y1 + int(h * 0.58)), upper_bgr, -1)
    cv2.rectangle(frame, (x1 + w // 6, y1 + int(h * 0.58)), (x1 + 5 * w // 6, y1 + h), lower_bgr, -1)


def test_phase2b_appearance_sheet_match_mismatch_hashes_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    # Person 1: Red top, Blue pants, Blonde hair; Person 2: Green top, Yellow pants, Black hair
    img = np.full((360, 640, 3), (40, 40, 45), dtype=np.uint8)
    _draw_person(img, 60, 50, 80, 220, (30, 30, 220), (210, 60, 30), (100, 190, 230))
    _draw_person(img, 360, 50, 80, 220, (40, 200, 40), (30, 210, 220), (25, 25, 30))
    fp = frames_dir / "frame_000000_0ms.png"
    cv2.imwrite(str(fp), img)

    records = [
        FrameDetectionRecord(
            frame_index=0,
            pts_ms=0.0,
            timestamp_sec=0.0,
            scene_id="scene_001",
            file_path=str(fp),
            character_count=2,
            object_count=0,
            detections=[
                DetectedObject(
                    class_id=0,
                    label="person",
                    category="character",
                    confidence=0.92,
                    bbox=[60.0, 50.0, 140.0, 270.0],
                    normalized_bbox=[60 / 640, 50 / 360, 140 / 640, 270 / 360],
                ),
                DetectedObject(
                    class_id=0,
                    label="person",
                    category="character",
                    confidence=0.90,
                    bbox=[360.0, 50.0, 440.0, 270.0],
                    normalized_bbox=[360 / 640, 50 / 360, 440 / 640, 270 / 360],
                ),
            ],
        )
    ]

    det_path = tmp_path / "detections" / "frame_detections.json"
    det_path.parent.mkdir(parents=True)
    det_path.write_text(json.dumps([r.model_dump() for r in records]), encoding="utf-8")

    chars_dir = tmp_path / "characters"
    tracker = CharacterIdentityTracker()
    tracker.run("test_p2b", det_path, chars_dir)

    # Record Phase 2A hashes before Phase 2B
    p2a_files = [
        chars_dir / "character_database.json",
        chars_dir / "character_tracks.json",
        chars_dir / "identity_merge_audit.json",
    ]
    before_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in p2a_files}

    # Build a supplied ZIP containing a sheet matching character_001's crop and an unrelated sheet
    zip_path = tmp_path / "supplied_sheets.zip"
    char1_crop = chars_dir / "character_references" / "character_001_reference.png"
    unrelated_sheet = tmp_path / "unrelated.png"
    cv2.imwrite(str(unrelated_sheet), np.full((220, 120, 3), (240, 240, 240), dtype=np.uint8))

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(char1_crop, arcname="char1_sheet.png")
        zf.write(unrelated_sheet, arcname="unrelated_sheet.png")

    segmenter = ForegroundSegmenter(model_path=settings.models_dir / "yolov8n-seg.pt")
    seg_calls = 0
    orig_seg = segmenter.segment_crop

    def _counting_seg(bgr: np.ndarray):
        nonlocal seg_calls
        seg_calls += 1
        return orig_seg(bgr)

    monkeypatch.setattr(segmenter, "segment_crop", _counting_seg)

    analyzer = AppearanceAnalyzer(segmenter=segmenter)
    report = analyzer.run(
        project_id="test_p2b",
        characters_dir=chars_dir,
        supplied_zip_path=zip_path,
    )

    assert seg_calls == 2
    assert report.phase2a_hashes_verified is True
    assert report.phase2a_hashes_before == before_hashes
    assert report.phase2a_hashes_after == before_hashes
    assert report.supplied_sheets_indexed == 2
    assert report.supplied_sheet_matches_count == 1
    assert report.video_derived_count == 1

    profiles = json.loads(Path(report.profiles_path).read_text(encoding="utf-8"))
    by_id = {p["character_id"]: p for p in profiles}
    assert by_id["character_001"]["reference_source"] == "supplied_sheet"
    assert by_id["character_001"]["supplied_sheet_match"]["matched"] is True
    assert by_id["character_002"]["reference_source"] == "video_crops"
    assert by_id["character_002"]["supplied_sheet_match"]["matched"] is False
    assert by_id["character_002"]["supplied_sheet_match"]["mismatch_reason"]

    # Verify separate confidences and non-fabricated unobservable skin
    assert "identity_confidence" in by_id["character_001"]
    assert "appearance_confidence" in by_id["character_001"]
    assert by_id["character_001"]["skin_appearance"]["observability"] == "unobservable"
    assert len(by_id["character_001"]["unresolved_details"]) >= 1

    assert Path(report.asset_mapping_path).exists()
    assert Path(report.html_report_path).exists()

    # Verify resumability: re-running uses _cache (0 new segment_crop calls)
    seg_calls = 0
    analyzer.run(project_id="test_p2b", characters_dir=chars_dir, supplied_zip_path=zip_path)
    assert seg_calls == 0
