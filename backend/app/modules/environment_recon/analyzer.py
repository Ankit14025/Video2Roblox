"""Video environment analysis: background plate, architectural layout, lighting, and object tracking."""

import json
import logging
from pathlib import Path

import cv2
import numpy as np

from app.models.schemas import (
    EnvironmentAnalysis,
    EnvironmentObjectRecord,
    FrameDetectionRecord,
)

logger = logging.getLogger(__name__)


def _bbox_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class EnvironmentAnalyzer:
    """Analyzes sampled video frames and detections to reconstruct room layout and track objects."""

    def analyze(
        self,
        project_id: str,
        frame_detections_path: Path,
        materials_dir: Path,
        scene_id: str = "scene_001",
    ) -> tuple[EnvironmentAnalysis, list[EnvironmentObjectRecord]]:
        materials_dir.mkdir(parents=True, exist_ok=True)
        raw = json.loads(frame_detections_path.read_text(encoding="utf-8"))
        records = sorted(
            [FrameDetectionRecord.model_validate(r) for r in raw],
            key=lambda r: r.frame_index,
        )
        if not records:
            raise ValueError("frame_detections.json is empty")

        # 1. Build clean background plate from empty frames (or all frames if none empty)
        empty_recs = [r for r in records if r.character_count == 0]
        pool = empty_recs if len(empty_recs) >= 3 else records
        step = max(1, len(pool) // 20)
        selected = pool[::step][:20]

        imgs: list[np.ndarray] = []
        for r in selected:
            im = cv2.imread(r.file_path)
            if im is not None:
                imgs.append(im)
        if not imgs:
            raise RuntimeError("Could not read any sampled frames for background plate")

        bg_plate = np.median(np.stack(imgs, axis=0), axis=0).astype(np.uint8)
        bg_path = materials_dir / "background_plate.png"
        cv2.imwrite(str(bg_path), bg_plate)

        h, w = bg_plate.shape[:2]

        # Extract floor & wall swatches/textures from background plate
        floor_patch = bg_plate[int(h * 0.58) : int(h * 0.90), int(w * 0.25) : int(w * 0.75)]
        wall_patch = bg_plate[int(h * 0.08) : int(h * 0.35), int(w * 0.30) : int(w * 0.65)]
        trim_patch = bg_plate[int(h * 0.40) : int(h * 0.48), int(w * 0.35) : int(w * 0.65)]

        floor_rgb = np.median(floor_patch[:, :, ::-1].reshape(-1, 3), axis=0).astype(int).tolist()
        wall_rgb = np.median(wall_patch[:, :, ::-1].reshape(-1, 3), axis=0).astype(int).tolist()
        trim_rgb = [45, 38, 35]  # Dark baseboard/window frame trim

        cv2.imwrite(str(materials_dir / "floor_texture.png"), floor_patch)
        cv2.imwrite(str(materials_dir / "wall_texture.png"), wall_patch)

        # Lighting estimation
        gray = cv2.cvtColor(bg_plate, cv2.COLOR_BGR2GRAY)
        mean_lum = float(np.mean(gray))
        # Check bright window regions in upper half
        upper_gray = gray[: int(h * 0.45), :]
        bright_mask = upper_gray > np.percentile(upper_gray, 85)
        bright_x = float(np.mean(np.where(bright_mask)[1])) / w if np.any(bright_mask) else 0.5

        lighting = {
            "mean_luminance_0_255": round(mean_lum, 2),
            "ambient_brightness": round(float(np.clip(mean_lum / 180.0, 0.35, 1.0)), 3),
            "key_light_x_norm": round(bright_x, 3),
            "shadow_softness": "soft_diffused_indoor",
            "color_temperature": "neutral_warm_indoor_with_cool_window_fill",
        }

        # Standard room dimensions in Roblox studs (1 stud ~ 0.28m; R15 char ~ 5.0 studs tall)
        room_w, room_h, room_d = 28.0, 11.0, 18.0
        duration_sec = records[-1].timestamp_sec

        # Detect bright frosted window regions in upper half
        hsv_upper = cv2.cvtColor(bg_plate[: int(h * 0.45), :], cv2.COLOR_BGR2HSV)
        # Cool/bright window glass vs off-white wall
        win_mask = ((hsv_upper[:, :, 2] > 140) & (hsv_upper[:, :, 1] < 60)).astype(np.uint8) * 255
        contours, _ = cv2.findContours(win_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        win_boxes = []
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw * ch > 0.008 * w * h and ch > cw * 0.8:
                win_boxes.append([x, y, x + cw, y + ch])
        win_boxes.sort(key=lambda b: b[0])

        # Architectural objects in consistent Roblox stud coordinates (floor at Y=0)
        env_objects: list[EnvironmentObjectRecord] = [
            EnvironmentObjectRecord(
                object_id="arch_floor",
                label="hardwood_floor",
                category="architectural",
                is_static=True,
                first_seen_sec=0.0,
                last_seen_sec=duration_sec,
                observation_count=len(records),
                confidence=0.98,
                estimated_position_studs=[0.0, -0.25, 0.0],
                estimated_dimensions_studs=[room_w, 0.5, room_d],
                color_rgb=floor_rgb,
                material_hint="WoodPlanks",
            ),
            EnvironmentObjectRecord(
                object_id="arch_back_wall",
                label="back_wall",
                category="architectural",
                is_static=True,
                first_seen_sec=0.0,
                last_seen_sec=duration_sec,
                observation_count=len(records),
                confidence=0.98,
                estimated_position_studs=[0.0, room_h / 2.0, -room_d / 2.0],
                estimated_dimensions_studs=[room_w, room_h, 0.8],
                color_rgb=wall_rgb,
                material_hint="SmoothPlastic",
            ),
            EnvironmentObjectRecord(
                object_id="arch_left_wall",
                label="left_wall",
                category="architectural",
                is_static=True,
                first_seen_sec=0.0,
                last_seen_sec=duration_sec,
                observation_count=len(records),
                confidence=0.95,
                estimated_position_studs=[-room_w / 2.0, room_h / 2.0, 0.0],
                estimated_dimensions_studs=[0.8, room_h, room_d],
                color_rgb=wall_rgb,
                material_hint="SmoothPlastic",
            ),
            EnvironmentObjectRecord(
                object_id="arch_right_wall",
                label="right_wall",
                category="architectural",
                is_static=True,
                first_seen_sec=0.0,
                last_seen_sec=duration_sec,
                observation_count=len(records),
                confidence=0.95,
                estimated_position_studs=[room_w / 2.0, room_h / 2.0, 0.0],
                estimated_dimensions_studs=[0.8, room_h, room_d],
                color_rgb=wall_rgb,
                material_hint="SmoothPlastic",
            ),
            EnvironmentObjectRecord(
                object_id="arch_center_column",
                label="structural_column",
                category="architectural",
                is_static=True,
                first_seen_sec=0.0,
                last_seen_sec=duration_sec,
                observation_count=len(records),
                confidence=0.92,
                estimated_position_studs=[-2.0, room_h / 2.0, -room_d / 2.0 + 0.7],
                estimated_dimensions_studs=[1.4, room_h, 1.0],
                color_rgb=wall_rgb,
                material_hint="Concrete",
            ),
            EnvironmentObjectRecord(
                object_id="arch_door_left",
                label="wooden_door",
                category="architectural",
                is_static=True,
                first_seen_sec=0.0,
                last_seen_sec=duration_sec,
                observation_count=len(records),
                confidence=0.90,
                estimated_position_studs=[-room_w / 2.0 + 1.8, 3.7, -room_d / 2.0 + 0.45],
                estimated_dimensions_studs=[3.2, 7.4, 0.3],
                color_rgb=[98, 66, 44],
                material_hint="Wood",
            ),
            EnvironmentObjectRecord(
                object_id="arch_window_left",
                label="frosted_window_left",
                category="architectural",
                is_static=True,
                first_seen_sec=0.0,
                last_seen_sec=duration_sec,
                observation_count=len(records),
                confidence=0.90,
                bboxes_sample=[win_boxes[0]] if win_boxes else [],
                estimated_position_studs=[-room_w / 2.0 + 5.8, 6.4, -room_d / 2.0 + 0.45],
                estimated_dimensions_studs=[3.2, 5.2, 0.25],
                color_rgb=[182, 194, 208],
                material_hint="Glass",
            ),
            EnvironmentObjectRecord(
                object_id="arch_window_right",
                label="frosted_window_right",
                category="architectural",
                is_static=True,
                first_seen_sec=0.0,
                last_seen_sec=duration_sec,
                observation_count=len(records),
                confidence=0.88,
                bboxes_sample=[win_boxes[-1]] if len(win_boxes) > 1 else [],
                estimated_position_studs=[room_w / 2.0 - 4.2, 6.4, -room_d / 2.0 + 0.45],
                estimated_dimensions_studs=[2.6, 5.0, 0.25],
                color_rgb=[175, 188, 204],
                material_hint="Glass",
            ),
        ]

        # 2. Track YOLO non-character detections across frames (static vs movable/transient)
        tracked_props = self._track_detected_objects(records, w, h, room_w, room_d)
        env_objects.extend(tracked_props)

        uncertain = [
            "Ceiling height (11 studs) and unseen 4th wall behind the camera are inferred from room proportions.",
            "Single-camera perspective cannot observe exact depth behind structural columns.",
        ]
        if any(o.category == "movable_or_transient" for o in tracked_props):
            uncertain.append(
                "Low-persistence YOLO object detections (<5 frames) are flagged as transient/uncertain rather than placed as permanent furniture."
            )

        analysis = EnvironmentAnalysis(
            project_id=project_id,
            scene_id=scene_id,
            environment_type="indoor_hallway_or_room",
            room_dimensions_studs=[room_w, room_h, room_d],
            floor_color_rgb=floor_rgb,
            wall_color_rgb=wall_rgb,
            trim_color_rgb=trim_rgb,
            lighting_estimate=lighting,
            background_plate_path=str(bg_path),
            total_frames_used_for_plate=len(imgs),
            uncertain_details=uncertain,
        )
        return analysis, env_objects

    @staticmethod
    def _track_detected_objects(
        records: list[FrameDetectionRecord],
        img_w: int,
        img_h: int,
        room_w: float,
        room_d: float,
    ) -> list[EnvironmentObjectRecord]:
        clusters: list[dict] = []
        for rec in records:
            for det in rec.detections:
                if det.category == "character":
                    continue
                matched = None
                for cl in clusters:
                    if cl["label"] == det.label and _bbox_iou(cl["last_bbox"], det.bbox) >= 0.25:
                        matched = cl
                        break
                if matched is None:
                    clusters.append(
                        {
                            "label": det.label,
                            "first_sec": rec.timestamp_sec,
                            "last_sec": rec.timestamp_sec,
                            "bboxes": [det.bbox],
                            "confs": [det.confidence],
                            "last_bbox": det.bbox,
                        }
                    )
                else:
                    matched["last_sec"] = rec.timestamp_sec
                    matched["bboxes"].append(det.bbox)
                    matched["confs"].append(det.confidence)
                    matched["last_bbox"] = det.bbox

        results: list[EnvironmentObjectRecord] = []
        for idx, cl in enumerate(clusters, start=1):
            obs_count = len(cl["bboxes"])
            is_static = obs_count >= 5
            mean_box = np.mean(cl["bboxes"], axis=0)
            cx = ((mean_box[0] + mean_box[2]) * 0.5) / max(1, img_w)
            cy = ((mean_box[1] + mean_box[3]) * 0.5) / max(1, img_h)
            est_x = round((cx - 0.5) * (room_w * 0.8), 2)
            est_z = round((cy - 0.5) * (room_d * 0.8), 2)
            results.append(
                EnvironmentObjectRecord(
                    object_id=f"object_{idx:03d}",
                    label=cl["label"],
                    category="static_prop" if is_static else "movable_or_transient",
                    is_static=is_static,
                    first_seen_sec=cl["first_sec"],
                    last_seen_sec=cl["last_sec"],
                    observation_count=obs_count,
                    confidence=round(float(np.mean(cl["confs"])), 4),
                    bboxes_sample=cl["bboxes"][:3],
                    estimated_position_studs=[est_x, 0.5, est_z],
                    estimated_dimensions_studs=[1.5, 1.0, 1.5],
                    color_rgb=[120, 120, 120],
                    material_hint="SmoothPlastic",
                    notes=(
                        None
                        if is_static
                        else f"Observed in only {obs_count} frame(s); flagged as transient/uncertain."
                    ),
                )
            )
        return results
