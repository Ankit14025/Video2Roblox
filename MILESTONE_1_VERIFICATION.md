# MILESTONE 1 VERIFICATION REPORT — Video Intelligence

Date: 2026-12-16
Verified Project ID (Updated Real-Video Run): `029f62722118` (prior baseline run: `885a32c1c56d`)
Source Video: `real_people.mp4` (`5,482,579` bytes, SHA-256 `18ffe8672d741e3e29c9d891d22c59d453720b086c25b35c88b393d55f92f693`)

---

## 1. Verification Matrix

| Feature | Implementation Status | Evidence | Test Result | Known Limitations |
|---|---|---|---|---|
| **MP4 / MOV Video Upload & Preservation** | Implemented | `POST /api/projects/upload` saved `projects/029f62722118/original/real_people.mp4` untouched. | **PASS** | Max upload size capped at 500 MB (`V2R_MAX_UPLOAD_BYTES`). |
| **FFprobe Metadata Extraction** | Implemented | `probe_video` extracted `filename: real_people.mp4`, `duration_sec: 49.6667`, `fps: 12.0`, `width: 768`, `height: 432`, `total_frames: 596`, `has_audio: true`, `codec_name: h264`, `aspect_ratio: 16:9`. | **PASS** | Requires `ffprobe` on `PATH` (verified available). |
| **Timestamp-Accurate Frame Extraction** | Implemented | `extract_frames` saved `298` sampled PNG frames (`stride=2`, `max_sampled_frames=300`) with exact `pts_ms` timestamps (`0ms` to `49500ms`, 0 PTS mismatches). | **PASS** | Videos >300 frames are evenly strided (`max_sampled_frames=300`); all frames are still scanned during scene detection. |
| **Scene Boundary Detection & Timeline** | Implemented | `detect_scenes_and_extract_keyframes` produced `scene_001` (`start_frame: 0`, `end_frame: 595`, `duration_ms: 49666.666`). Multi-scene splitting verified on 2-scene MP4/MOV clips in pytest. | **PASS** | Single fixed threshold (`0.32`); gradual dissolves may merge. |
| **Keyframe & Contact Sheet Generation** | Implemented | Generated `global_contact_sheet.png` (`1320x856`, 16 tiles), `scenes/scene_001/contact_sheet.png` (4 tiles), and 4 scene keyframes (`start`, `middle`, `peak_motion`, `end`). | **PASS** | Global sheet caps at 16 evenly spaced tiles. |
| **Full Sampled-Frame YOLO Detection** | Implemented (Detection only; no Re-ID) | `ObjectDetector.detect_sampled_frames` ran YOLOv8n (`yolov8n.pt`, conf `0.35`) across **all 298 sampled frames** with checkpointing (`checkpoint_interval=25`). Detected `202` character occurrences across `116` frames (`max_simultaneous_characters=3`). Verified detections at **3.0s** (1 person, `conf=0.8773`), **18.0s** (2 persons, `conf=0.8863`, `0.8327`), and **45.0s** (1 person, `conf=0.8896`). | **PASS** | 1) **Not character identity tracking / Re-ID** (planned for Milestone 2). 2) COCO 80-class vocabulary only (e.g., occasional `skateboard`/`tv` false positives in indoor floor/window regions); no SAM 2 masks yet. |
| **Separate Reusable Detection Artifacts** | Implemented | Persisted `detections/frame_detections.json`, `detections/detection_timeline.json`, and `detections/detection_summary.json` (deduplicated summary + per-scene active timestamps), all referenced in `manifest.json`. | **PASS** | — |
| **Resumable Detection Checkpointing** | Implemented | `detect_sampled_frames` loads existing `frame_detections.json`, skips already-evaluated `frame_index` entries, and checkpoints every 25 frames. Verified in `test_sampled_frame_detections_multitimestamp_and_resumable`. | **PASS** | — |
| **JSON Scene Manifest (`manifest.json`)** | Implemented | `projects/029f62722118/manifest.json` updated with `detections` artifact paths, `frames_with_characters: 116`, `max_simultaneous_characters: 3`, and `unique_object_labels`. | **PASS** | — |
| **Background Job System** | Implemented (Local ThreadPool) | `JobManager` tracked `job_id=6cbed68e641c` to `completed` (`progress: 100.0`). | **PASS** | Uses `ThreadPoolExecutor` + disk JSON rather than Celery + Redis. |
| **Frontend Dashboard** | Not Started | — | N/A | Planned for Milestone 7 / incremental UI integration. |

---

## 2. Automated Test Suite Results

Command: `cd c:\Users\Ankit\Desktop\Video2Roblox\backend; uv run pytest -v`

- `tests/test_milestone1.py::test_video_analyzer_metadata_and_timestamps` — **PASSED**
- `tests/test_milestone1.py::test_scene_detection_splits_two_scenes` — **PASSED**
- `tests/test_milestone1.py::test_milestone1_pipeline_and_mov_support` — **PASSED**
- `tests/test_milestone1.py::test_api_upload_validation_and_e2e_job` — **PASSED**
- `tests/test_milestone1.py::test_sampled_frame_detections_multitimestamp_and_resumable` — **PASSED**

**Total: 5 passed in 23.88s.**

---

## 3. Targeted Real-Video Detection Verification (`projects/029f62722118/`)

- **`3.0s` (`frame_index=36`, `pts_ms=3000.0`)**: `1` `person` detected (`conf=0.8773`, `bbox=[338.8, 102.11, 415.33, 326.18]`).
- **`18.0s` (`frame_index=216`, `pts_ms=18000.0`)**: `2` `person`s detected (`conf=0.8863`, `bbox=[122.11, 83.96, 211.79, 299.98]`; `conf=0.8327`, `bbox=[213.53, 83.38, 304.17, 263.99]`).
- **`45.0s` (`frame_index=540`, `pts_ms=45000.0`)**: `1` `person` detected (`conf=0.8896`, `bbox=[212.69, 66.39, 337.9, 297.13]`).
