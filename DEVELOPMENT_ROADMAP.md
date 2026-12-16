# VIDEO2ROBLOX AI — Development Roadmap

## Milestone 0: Codebase Audit & Architecture (Current)
- Audit repository, host tools, and constraints.
- Author `ARCHITECTURE.md`, `DEVELOPMENT_ROADMAP.md`, and `IMPLEMENTATION_STATUS.md`.

## Milestone 1: Video Intelligence (Current Target)
- **Backend Foundation**: FastAPI app, Windows-safe config, structured logging, background job queue, project asset directory layout.
- **Module 1 (`video_analyzer`)**:
  - Upload validation for `.mp4` and `.mov` (preserving original file untouched in `original/`).
  - Exact metadata extraction via `ffprobe` (duration, FPS, resolution, codec, frame count).
  - Timestamp-accurate frame extraction (`pts_ms` recorded per frame).
  - Contact sheet generation for visual inspection.
- **Module 2 (`scene_detector`)**:
  - Content-aware scene boundary detection (histogram + structural/frame difference thresholding with minimum scene duration).
  - Keyframe extraction (start, middle, end, and peak-motion frames per scene).
  - Scene timeline generation.
- **Module 7 (Initial Pass — `object_recon` detector)**:
  - Real YOLO (`ultralytics` YOLOv8n) character (`person`) and object detection on keyframes and sampled frames, with bounding boxes, confidence scores, and class labels.
- **Outputs**:
  - JSON scene manifest (`manifest.json`) linking scenes, timestamps, keyframes, contact sheets, and detected characters/objects.
  - Automated pytest suite + live end-to-end test with a real uploaded MP4 video.

## Milestone 2: Character Reconstruction
- Module 3 (`character_identity`): Multi-object tracking + cross-scene Re-ID embeddings.
- Module 5 (`clothing_appearance`): Face, hair, clothing segmentation (SAM 2) and color/texture extraction.
- Module 4 (`character_recon`): Blender R15 rig + custom proportion/mesh/texture generation.

## Milestone 3: Environment Reconstruction
- Module 6 (`environment_recon`) & Module 7 (`object_recon` 3D): Depth/layout estimation, static prop/furniture/building generation in Blender, lighting & material reconstruction.

## Milestone 4: Motion Capture & Retargeting
- Module 8 (`motion_retarget`): 3D pose estimation (MediaPipe / 3D pose model), temporal smoothing, object interaction detection, R15 `KeyframeSequence` retargeting.

## Milestone 5: Camera Reconstruction
- Module 9 (`camera_tracker`): Background-masked optical flow / PnP camera pose & zoom estimation synchronized to timeline.

## Milestone 6: Roblox Export
- Module 10 (`roblox_generator`) & Module 12 (`export_manager`): `.rbxlx` place generation, R15 rigs, Luau camera/animation controllers, asset bundling.

## Milestone 7: Final Video Rendering & Full Dashboard
- Module 11 (`video_renderer`): Automated rendering to MP4 preserving duration & aspect ratio.
- Full 9-page React + Vite + Tailwind CSS dark-themed dashboard wired to live backend APIs and job progress.
