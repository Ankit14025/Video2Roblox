"""Automated tests for Milestone 1 — Video Intelligence Pipeline and API."""

import hashlib
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import create_app
from app.models.schemas import JobState
from app.modules.object_recon import ObjectDetector
from app.modules.scene_detector import detect_scenes_and_extract_keyframes
from app.modules.video_analyzer import (
    extract_frames,
    generate_contact_sheet,
    get_frame_timestamps_ms,
    probe_video,
)
from app.pipeline.milestone1 import run_milestone1_pipeline


def _create_two_scene_video(output_path: Path, fps: int = 24) -> Path:
    """Create a real 2-scene MP4/MOV video (4 seconds total) with distinct visual scenes."""
    width, height = 640, 360
    temp_avi = output_path.with_suffix(".raw.avi")
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(temp_avi), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to open VideoWriter"

    # Scene 1 (0.0s - 2.0s): Bright sky-blue outdoor scene with moving orange box
    for i in range(fps * 2):
        frame = np.full((height, width, 3), (220, 160, 60), dtype=np.uint8)
        cv2.rectangle(frame, (0, 260), (width, height), (60, 150, 70), -1)
        x = 60 + i * 8
        cv2.rectangle(frame, (x, 140), (x + 60, 260), (40, 100, 240), -1)
        writer.write(frame)

    # Scene 2 (2.0s - 4.0s): Dark indoor magenta/purple scene with moving cyan circle
    for i in range(fps * 2):
        frame = np.full((height, width, 3), (45, 20, 55), dtype=np.uint8)
        cv2.rectangle(frame, (100, 80), (540, 280), (90, 40, 110), -1)
        cx = 500 - i * 6
        cv2.circle(frame, (cx, 180), 40, (240, 220, 50), -1)
        writer.write(frame)

    writer.release()

    # Transcode with FFmpeg to standard H.264 MP4/MOV so container PTS metadata is standard
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(temp_avi),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    temp_avi.unlink(missing_ok=True)
    assert res.returncode == 0, f"FFmpeg transcode failed: {res.stderr}"
    return output_path


def test_video_analyzer_metadata_and_timestamps(tmp_path: Path) -> None:
    video_path = _create_two_scene_video(tmp_path / "sample.mp4", fps=24)
    meta = probe_video(video_path)

    assert meta.filename == "sample.mp4"
    assert meta.width == 640
    assert meta.height == 360
    assert meta.aspect_ratio == "16:9"
    assert meta.fps == pytest.approx(24.0, abs=0.5)
    assert meta.duration_sec == pytest.approx(4.0, abs=0.2)
    assert meta.total_frames == 96

    pts = get_frame_timestamps_ms(video_path)
    assert len(pts) == 96
    assert pts == sorted(pts)

    frames_dir = tmp_path / "frames"
    frames = extract_frames(video_path, frames_dir, sample_fps=4.0)
    assert len(frames) >= 12
    assert all(Path(f.file_path).exists() for f in frames)
    assert [f.pts_ms for f in frames] == sorted(f.pts_ms for f in frames)

    cs_path = generate_contact_sheet(
        [Path(f.file_path) for f in frames[:8]],
        tmp_path / "sheet.png",
        labels=[f"{f.timestamp_sec:.2f}s" for f in frames[:8]],
    )
    assert cs_path.exists()
    assert cs_path.stat().st_size > 0


def test_scene_detection_splits_two_scenes(tmp_path: Path) -> None:
    video_path = _create_two_scene_video(tmp_path / "two_scenes.mp4", fps=24)
    meta = probe_video(video_path)
    scenes = detect_scenes_and_extract_keyframes(
        video_path=video_path,
        scenes_dir=tmp_path / "scenes",
        metadata=meta,
        threshold=0.30,
        min_scene_duration_sec=0.8,
    )

    assert len(scenes) == 2
    assert scenes[0].start_frame == 0
    assert scenes[0].end_frame < scenes[1].start_frame
    assert scenes[1].end_frame == meta.total_frames - 1
    for scene in scenes:
        assert len(scene.keyframes) >= 2
        assert scene.contact_sheet_path and Path(scene.contact_sheet_path).exists()
        for kf in scene.keyframes:
            assert Path(kf.file_path).exists()


def test_milestone1_pipeline_and_mov_support(tmp_path: Path) -> None:
    mov_path = _create_two_scene_video(tmp_path / "clip.mov", fps=24)
    project_dir = tmp_path / "proj"
    project_dir.mkdir()

    detector = ObjectDetector(model_path=settings.models_dir / settings.yolo_model_name, confidence=0.35)
    manifest = run_milestone1_pipeline(
        project_id="testproj",
        video_path=mov_path,
        project_dir=project_dir,
        detector=detector,
    )

    assert manifest.project_id == "testproj"
    assert manifest.total_scenes == 2
    assert len(manifest.timeline) == 2
    assert (project_dir / "manifest.json").exists()
    assert manifest.global_contact_sheet_path and Path(manifest.global_contact_sheet_path).exists()
    assert manifest.model_info["detector"] == "Ultralytics YOLOv8"


def test_api_upload_validation_and_e2e_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "projects_dir", tmp_path / "projects")
    video_path = _create_two_scene_video(tmp_path / "upload_test.mp4", fps=24)
    original_sha256 = hashlib.sha256(video_path.read_bytes()).hexdigest()

    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["ffprobe_available"] is True

        bad_ext = client.post(
            "/api/projects/upload",
            files={"file": ("notes.txt", b"not a video", "text/plain")},
        )
        assert bad_ext.status_code == 400

        empty_mp4 = client.post(
            "/api/projects/upload",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        assert empty_mp4.status_code == 400

        with video_path.open("rb") as f:
            resp = client.post(
                "/api/projects/upload",
                files={"file": ("upload_test.mp4", f, "video/mp4")},
            )
        assert resp.status_code == 200
        payload = resp.json()
        project_id = payload["project_id"]
        job_id = payload["job_id"]

        # Poll job until completed
        deadline = time.time() + 60
        job_data = {}
        while time.time() < deadline:
            jr = client.get(f"/api/jobs/{job_id}")
            assert jr.status_code == 200
            job_data = jr.json()
            if job_data["status"] in (JobState.COMPLETED.value, JobState.FAILED.value):
                break
            time.sleep(0.5)

        assert job_data.get("status") == JobState.COMPLETED.value, f"Job failed: {job_data}"

        manifest_resp = client.get(f"/api/projects/{project_id}/manifest")
        assert manifest_resp.status_code == 200
        manifest_json = manifest_resp.json()
        assert manifest_json["total_scenes"] == 2
        assert Path(manifest_json["original_video_path"]).exists()

        preserved_sha256 = hashlib.sha256(
            Path(manifest_json["original_video_path"]).read_bytes()
        ).hexdigest()
        assert preserved_sha256 == original_sha256

        cs_resp = client.get(f"/api/projects/{project_id}/contact-sheet")
        assert cs_resp.status_code == 200
        assert cs_resp.headers["content-type"] == "image/png"

        det_info = manifest_json.get("detections")
        assert det_info is not None
        assert Path(det_info["frame_detections_path"]).exists()
        assert Path(det_info["detection_timeline_path"]).exists()
        assert Path(det_info["detection_summary_path"]).exists()
        assert det_info["total_sampled_frames_evaluated"] == manifest_json["sampled_frames_count"]


def test_sampled_frame_detections_multitimestamp_and_resumable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.models.schemas import DetectedObject, FrameInfo, SceneInfo

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    sampled_frames = []
    for idx, ts_ms in [(0, 0.0), (36, 3000.0), (216, 18000.0), (540, 45000.0)]:
        img_path = frames_dir / f"frame_{idx:06d}_{int(ts_ms)}ms.png"
        cv2.imwrite(str(img_path), np.zeros((180, 320, 3), dtype=np.uint8))
        sampled_frames.append(
            FrameInfo(
                frame_index=idx,
                pts_ms=ts_ms,
                timestamp_sec=ts_ms / 1000.0,
                file_path=str(img_path),
            )
        )

    scenes = [
        SceneInfo(
            scene_id="scene_001",
            scene_index=0,
            start_frame=0,
            end_frame=300,
            start_ms=0.0,
            end_ms=25000.0,
            duration_ms=25000.0,
        ),
        SceneInfo(
            scene_id="scene_002",
            scene_index=1,
            start_frame=301,
            end_frame=600,
            start_ms=25083.0,
            end_ms=50000.0,
            duration_ms=24917.0,
        ),
    ]

    detector = ObjectDetector(
        model_path=settings.models_dir / settings.yolo_model_name,
        confidence=0.35,
    )

    calls: list[str] = []

    def _fake_detect(image_path: Path) -> list[DetectedObject]:
        calls.append(image_path.name)
        if "frame_000036" in image_path.name:
            return [
                DetectedObject(
                    class_id=0,
                    label="person",
                    category="character",
                    confidence=0.91,
                    bbox=[10.0, 10.0, 50.0, 100.0],
                    normalized_bbox=[0.03, 0.05, 0.16, 0.55],
                ),
                DetectedObject(
                    class_id=56,
                    label="chair",
                    category="object",
                    confidence=0.72,
                    bbox=[60.0, 40.0, 120.0, 140.0],
                    normalized_bbox=[0.19, 0.22, 0.38, 0.78],
                ),
            ]
        if "frame_000216" in image_path.name or "frame_000540" in image_path.name:
            return [
                DetectedObject(
                    class_id=0,
                    label="person",
                    category="character",
                    confidence=0.88,
                    bbox=[80.0, 20.0, 140.0, 160.0],
                    normalized_bbox=[0.25, 0.11, 0.44, 0.89],
                )
            ]
        return []

    monkeypatch.setattr(detector, "detect_image", _fake_detect)

    det_dir = tmp_path / "detections"
    artifacts = detector.detect_sampled_frames(
        sampled_frames=sampled_frames,
        scenes=scenes,
        detections_dir=det_dir,
        checkpoint_interval=2,
    )

    assert len(calls) == 4
    assert artifacts.total_sampled_frames_evaluated == 4
    assert artifacts.frames_with_characters == 3
    assert artifacts.max_simultaneous_characters == 1
    assert artifacts.unique_object_labels == ["chair"]

    timeline = json.loads((det_dir / "detection_timeline.json").read_text(encoding="utf-8"))
    assert [t["timestamp_sec"] for t in timeline] == [3.0, 18.0, 45.0]
    assert [t["scene_id"] for t in timeline] == ["scene_001", "scene_001", "scene_002"]

    summary = json.loads((det_dir / "detection_summary.json").read_text(encoding="utf-8"))
    assert summary["total_character_detections"] == 3
    assert summary["unique_object_labels"] == ["chair"]
    assert summary["per_scene"][0]["active_character_timestamps_sec"] == [3.0, 18.0]
    assert summary["per_scene"][1]["active_character_timestamps_sec"] == [45.0]

    # Verify resumability: remove last 2 records from checkpoint and re-run
    frame_dets = json.loads((det_dir / "frame_detections.json").read_text(encoding="utf-8"))
    (det_dir / "frame_detections.json").write_text(json.dumps(frame_dets[:2]), encoding="utf-8")
    calls.clear()

    detector.detect_sampled_frames(
        sampled_frames=sampled_frames,
        scenes=scenes,
        detections_dir=det_dir,
        checkpoint_interval=2,
    )
    assert len(calls) == 2
    resumed_dets = json.loads((det_dir / "frame_detections.json").read_text(encoding="utf-8"))
    assert [r["frame_index"] for r in resumed_dets] == [0, 36, 216, 540]
