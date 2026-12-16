# VIDEO2ROBLOX AI — System Architecture

## 1. Codebase Audit Summary (Milestone 0)

- **Workspace Path**: `c:\Users\Ankit\Desktop\Video2Roblox`
- **Initial State**: Empty greenfield repository (no existing frontend, backend, or configuration files).
- **Verified Host Environment (Windows)**:
  - Python `3.12.10`
  - `uv` package manager
  - Node.js `v22.20.0` / npm `10.9.3`
  - FFmpeg `8.1.1` (`ffmpeg` / `ffprobe` on `PATH`)
  - Git
  - **Missing on PATH**: Blender CLI (`blender`) and NVIDIA CUDA (`nvidia-smi` not detected). CPU-compatible inference paths (ONNX/PyTorch CPU, MediaPipe, OpenCV) are required by default, with optional GPU acceleration when CUDA is present. Blender installation will be required prior to Milestone 3/7 execution.

---

## 2. High-Level Architecture

VIDEO2ROBLOX AI is structured as a modular Python backend + React/Vite/Tailwind frontend, organized around per-project and per-scene asset workspaces.

```
video2roblox/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI application & router registration
│   │   ├── config.py                # Paths, limits, model settings (Windows-safe)
│   │   ├── models/                  # Pydantic schemas (Project, Scene, Job, Manifest)
│   │   ├── api/                     # Route handlers (/projects, /jobs, /assets)
│   │   ├── jobs/                    # Background job runner (Celery-compatible / local async worker)
│   │   └── modules/                 # 12 core domain modules
│   │       ├── video_analyzer/      # Module 1: FFprobe metadata, VFR/CFR frame extraction, contact sheets
│   │       ├── scene_detector/      # Module 2: Shot boundary & scene change detection, keyframes, manifest
│   │       ├── character_identity/  # Module 3: Cross-scene Re-ID & tracking
│   │       ├── character_recon/     # Module 4: 3D mesh & R15 rig generation
│   │       ├── clothing_appearance/ # Module 5: Face, hair, clothing & texture extraction
│   │       ├── environment_recon/   # Module 6: Room/outdoor layout, lighting & materials
│   │       ├── object_recon/        # Module 7: YOLO + SAM 2 object detection & 3D prop reconstruction
│   │       ├── motion_retarget/     # Module 8: 3D pose estimation & R15 joint retargeting
│   │       ├── camera_tracker/      # Module 9: Camera trajectory, FOV/focal length estimation
│   │       ├── roblox_generator/    # Module 10: Editable .rbxlx / Luau scripts / R15 assets
│   │       ├── video_renderer/      # Module 11: Blender/Roblox scene rendering to MP4
│   │       └── export_manager/      # Module 12: Project packaging & download bundles
│   └── tests/                       # Unit & integration tests per module
├── frontend/                        # React + Vite + Tailwind CSS dark-themed dashboard (9 pages)
├── projects/                        # Runtime project data (gitignored), organized by <project_id>/
│   └── <project_id>/
│       ├── original/                # Preserved original uploaded video (read-only/untouched)
│       ├── frames/                  # Timestamped extracted frames
│       ├── scenes/                  # Per-scene keyframes, crops, contact sheets
│       ├── characters/              # Character references, textures, R15 rigs
│       ├── environment/             # Environment meshes, lighting, props
│       ├── motion/                  # Pose sequences & retargeted R15 keyframes
│       ├── camera/                  # Camera tracks
│       ├── roblox/                  # Editable Roblox Studio project & Luau scripts
│       ├── renders/                 # Final rendered MP4 outputs
│       └── manifest.json            # Master project & scene manifest
├── ARCHITECTURE.md
├── DEVELOPMENT_ROADMAP.md
└── IMPLEMENTATION_STATUS.md
```

---

## 3. Hardest Technical Problems & Concrete Solutions

### 3.1 Preserving Exact Timing Across Variable Frame Rate (VFR) Videos
- **Problem**: Uploaded MP4/MOV files (especially screen recordings and mobile videos) often use Variable Frame Rate (VFR). Extracting frames naively with `cv2.VideoCapture` loses exact presentation timestamps (PTS), causing audio/motion/camera desynchronization in later milestones.
- **Solution**:
  - Use `ffprobe -show_packets` / `ffprobe -show_streams` to inspect exact duration, SAR/DAR, and frame rate.
  - Extract frames via OpenCV/FFmpeg while recording exact millisecond timestamps (`pts_ms`) for every saved frame and keyframe in the manifest, and compute scene boundaries using exact frame indices + `pts_ms`.

### 3.2 Cross-Scene Character Identity Persistence
- **Problem**: A character appearing in Scene 1, leaving in Scene 2, and returning in Scene 3 from a different angle or lighting will receive a new tracker ID from standard single-shot trackers (ByteTrack/BoT-SORT).
- **Solution**:
  - Combine intra-scene tracking with appearance embeddings (CLIP / OSNet / ArcFace face embeddings where visible + upper/lower body color/texture histograms) stored in a per-project identity gallery.
  - Human-in-the-loop override in the Character Manager dashboard to merge/split identities before 3D generation.

### 3.3 2D/Stylized Character Reconstruction into Editable R15 Roblox Rigs
- **Problem**: Reference videos may contain 2D cartoons, anime, or real humans. Generic Roblox blocky avatars break visual fidelity.
- **Solution**:
  - Segment characters cleanly with SAM 2 / YOLO segmentation masks.
  - Extract multi-angle reference crops + dominant palette + clothing/hair/accessory descriptors.
  - Build custom R15-compatible proportions and layered UV textures in Blender Python (`bpy`), preserving the reference's silhouette, colors, and face expression textures while keeping standard R15 joint hierarchy (`HumanoidRootPart`, `LowerTorso`, `UpperTorso`, `Head`, `LeftUpperArm`, etc.).

### 3.4 3D Motion Capture & R15 Joint Retargeting Without Generic Clips
- **Problem**: Monocular 2D/3D pose estimators (MediaPipe Pose / WHAM / HMR2) output world or camera-space joint coordinates with depth jitter, whereas Roblox R15 requires local joint Euler/quaternion rotations relative to parent bones.
- **Solution**:
  - Run 3D pose estimation per tracked character across all frames.
  - Apply temporal smoothing (One-Euro / Savitzky-Golay filter) to eliminate jitter while preserving sharp gestures.
  - Compute bone-vector-to-local-rotation solvers mapped onto the R15 hierarchy and export `KeyframeSequence` / Luau-compatible pose data.

### 3.5 Monocular Camera Tracking & Synchronization
- **Problem**: Distinguishing camera pan/tilt/zoom from character movement in a single RGB video.
- **Solution**:
  - Mask out dynamic foreground characters (using YOLO/SAM2 masks) before running optical flow / feature matching (ORB/SIFT + RANSAC homography/essential matrix) on static background pixels.
  - Estimate focal length changes (zoom) and camera rotation/translation deltas synchronized frame-for-frame with the scene timeline.

### 3.6 Editable Roblox Studio Export on Windows Without Cloud Dependencies
- **Problem**: Roblox `.rbxl` binary format is proprietary, whereas `.rbxlx` (XML place format) is human-readable, editable in Roblox Studio, and can be generated deterministically in Python alongside `.fbx`/`.obj` meshes and `.luau` scripts.
- **Solution**:
  - Generate valid `.rbxlx` XML place files with `Workspace`, `Lighting`, `ReplicatedStorage`, `StarterPlayer`, `Model` hierarchies, `Motor6D` R15 rigs, `KeyframeSequence` instances, and `Luau` playback/camera controller scripts.
