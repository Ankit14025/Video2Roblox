"""Automated tests for Milestone 3 — Environment Reconstruction."""

import json
from pathlib import Path

import cv2
import numpy as np

from app.models.schemas import DetectedObject, FrameDetectionRecord
from app.modules.environment_recon import EnvironmentReconstructor


def test_milestone3_environment_reconstruction_and_test_scene(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    det_dir = tmp_path / "detections"
    det_dir.mkdir()

    # Build 8 frames of a room with warm wood floor + light grey wall + static chair (6 frames) + transient cup (1 frame)
    records: list[FrameDetectionRecord] = []
    for i in range(8):
        img = np.full((360, 640, 3), (200, 195, 195), dtype=np.uint8)  # light grey wall
        img[180:, :] = (55, 105, 155)  # warm wood floor in BGR
        dets: list[DetectedObject] = []
        if i < 6:
            dets.append(
                DetectedObject(
                    class_id=56,
                    label="chair",
                    category="object",
                    confidence=0.82,
                    bbox=[200.0, 180.0, 280.0, 300.0],
                    normalized_bbox=[200 / 640, 180 / 360, 280 / 640, 300 / 360],
                )
            )
        if i == 3:
            dets.append(
                DetectedObject(
                    class_id=41,
                    label="cup",
                    category="object",
                    confidence=0.55,
                    bbox=[400.0, 220.0, 430.0, 260.0],
                    normalized_bbox=[400 / 640, 220 / 360, 430 / 640, 260 / 360],
                )
            )
        fp = frames_dir / f"frame_{i:06d}_{i*100}ms.png"
        cv2.imwrite(str(fp), img)
        records.append(
            FrameDetectionRecord(
                frame_index=i,
                pts_ms=float(i * 100),
                timestamp_sec=i * 0.1,
                scene_id="scene_001",
                file_path=str(fp),
                character_count=0,
                object_count=len(dets),
                detections=dets,
            )
        )

    (det_dir / "frame_detections.json").write_text(
        json.dumps([r.model_dump() for r in records]), encoding="utf-8"
    )

    recon = EnvironmentReconstructor()
    report = recon.run("test_m3", tmp_path)

    assert report.prior_hashes_verified is True
    assert report.test_scene_valid is True
    assert Path(report.environment_analysis_path).exists()
    assert Path(report.environment_objects_path).exists()
    assert Path(report.rbxmx_path).exists()
    assert Path(report.test_scene_rbxmx_path).exists()
    assert Path(report.html_report_path).exists()

    objs = json.loads(Path(report.environment_objects_path).read_text(encoding="utf-8"))
    by_label = {o["label"]: o for o in objs}
    assert by_label["chair"]["is_static"] is True
    assert by_label["chair"]["category"] == "static_prop"
    assert by_label["cup"]["is_static"] is False
    assert by_label["cup"]["category"] == "movable_or_transient"

    if report.blender_executable:
        assert Path(report.glb_path).exists()
        assert Path(report.fbx_path).exists()
        assert Path(report.preview_front_path).exists()
        assert Path(report.preview_side_path).exists()
        assert Path(report.preview_top_path).exists()
        assert Path(report.preview_perspective_path).exists()
        assert Path(report.preview_quad_path).exists()
        assert Path(report.comparison_image_path).exists()
