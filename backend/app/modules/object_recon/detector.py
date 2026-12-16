"""Real character and object detection powered by Ultralytics YOLOv8."""

import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image
from ultralytics import YOLO

from app.models.schemas import (
    DetectedObject,
    DetectionArtifacts,
    DetectionSummary,
    DetectionTimelineEntry,
    FrameDetectionRecord,
    FrameInfo,
    SceneDetectionSummary,
    SceneInfo,
)

logger = logging.getLogger(__name__)


def _resolve_scene_id(frame_index: int, scenes: list[SceneInfo]) -> str | None:
    """Return the scene_id containing `frame_index`, or None if unmatched."""
    for scene in scenes:
        if scene.start_frame <= frame_index <= scene.end_frame:
            return scene.scene_id
    return None


class ObjectDetector:
    """Detects characters ('person') and scene objects using official YOLOv8 weights."""

    def __init__(self, model_path: Path, confidence: float = 0.35) -> None:
        self.model_path = model_path
        self.confidence = confidence
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Loading YOLO model from %s (conf=%.2f)", self.model_path, self.confidence)
        self._model = YOLO(str(self.model_path))

    def detect_image(self, image_path: Path) -> list[DetectedObject]:
        """Run YOLOv8 inference on a single image file."""
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found for detection: {image_path}")

        with Image.open(image_path) as im:
            width, height = im.size

        results = self._model.predict(
            source=str(image_path),
            conf=self.confidence,
            verbose=False,
        )

        detections: list[DetectedObject] = []
        if not results:
            return detections

        result = results[0]
        names = result.names
        if result.boxes is None:
            return detections

        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            label = str(names.get(cls_id, f"class_{cls_id}"))
            category = "character" if label == "person" else "object"

            detections.append(
                DetectedObject(
                    class_id=cls_id,
                    label=label,
                    category=category,
                    confidence=round(conf, 4),
                    bbox=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    normalized_bbox=[
                        round(x1 / width, 4) if width > 0 else 0.0,
                        round(y1 / height, 4) if height > 0 else 0.0,
                        round(x2 / width, 4) if width > 0 else 0.0,
                        round(y2 / height, 4) if height > 0 else 0.0,
                    ],
                )
            )
        return detections

    def annotate_scenes(self, scenes: list[SceneInfo]) -> list[SceneInfo]:
        """Run detection across all keyframes in each scene and aggregate counts/labels."""
        for scene in scenes:
            max_chars = 0
            obj_labels: set[str] = set()
            for kf in scene.keyframes:
                dets = self.detect_image(Path(kf.file_path))
                kf.detections = dets
                char_count = sum(1 for d in dets if d.category == "character")
                max_chars = max(max_chars, char_count)
                for d in dets:
                    if d.category == "object":
                        obj_labels.add(d.label)

            scene.character_count_max = max_chars
            scene.object_labels = sorted(obj_labels)

        logger.info("Annotated %d scenes with YOLOv8 detections", len(scenes))
        return scenes

    def detect_sampled_frames(
        self,
        sampled_frames: list[FrameInfo],
        scenes: list[SceneInfo],
        detections_dir: Path,
        checkpoint_interval: int = 25,
    ) -> DetectionArtifacts:
        """
        Run resumable YOLOv8 detection across all sampled frames, associate each
        detection with its scene_id, and persist frame-level, timeline, and
        deduplicated summary JSON files for Milestone 2 reuse.
        """
        detections_dir.mkdir(parents=True, exist_ok=True)
        frame_det_path = detections_dir / "frame_detections.json"
        timeline_path = detections_dir / "detection_timeline.json"
        summary_path = detections_dir / "detection_summary.json"

        # Load any existing checkpoint for resumability
        existing_by_idx: dict[int, FrameDetectionRecord] = {}
        if frame_det_path.exists():
            try:
                raw = json.loads(frame_det_path.read_text(encoding="utf-8"))
                for item in raw:
                    rec = FrameDetectionRecord.model_validate(item)
                    existing_by_idx[rec.frame_index] = rec
                logger.info(
                    "Resuming detection: loaded %d already-processed frames from %s",
                    len(existing_by_idx),
                    frame_det_path,
                )
            except Exception as exc:
                logger.warning("Could not load detection checkpoint %s (%s); starting fresh", frame_det_path, exc)
                existing_by_idx.clear()

        ordered_frames = sorted(sampled_frames, key=lambda f: f.frame_index)
        records_by_idx: dict[int, FrameDetectionRecord] = {}
        newly_processed = 0

        for frame in ordered_frames:
            scene_id = _resolve_scene_id(frame.frame_index, scenes)
            if frame.frame_index in existing_by_idx:
                rec = existing_by_idx[frame.frame_index]
                rec.scene_id = scene_id
                records_by_idx[frame.frame_index] = rec
                continue

            dets = self.detect_image(Path(frame.file_path))
            char_count = sum(1 for d in dets if d.category == "character")
            obj_count = sum(1 for d in dets if d.category == "object")
            records_by_idx[frame.frame_index] = FrameDetectionRecord(
                frame_index=frame.frame_index,
                pts_ms=frame.pts_ms,
                timestamp_sec=frame.timestamp_sec,
                scene_id=scene_id,
                file_path=frame.file_path,
                character_count=char_count,
                object_count=obj_count,
                detections=dets,
            )
            newly_processed += 1

            if newly_processed % checkpoint_interval == 0:
                self._write_frame_detections(frame_det_path, records_by_idx)

        ordered_records = self._write_frame_detections(frame_det_path, records_by_idx)

        # Build chronological detection timeline (frames with >= 1 detection)
        timeline_entries: list[DetectionTimelineEntry] = []
        for rec in ordered_records:
            if not rec.detections:
                continue
            obj_labels = sorted({d.label for d in rec.detections if d.category == "object"})
            timeline_entries.append(
                DetectionTimelineEntry(
                    frame_index=rec.frame_index,
                    pts_ms=rec.pts_ms,
                    timestamp_sec=rec.timestamp_sec,
                    scene_id=rec.scene_id,
                    character_count=rec.character_count,
                    object_labels=obj_labels,
                )
            )
        timeline_path.write_text(
            json.dumps([e.model_dump() for e in timeline_entries], indent=2),
            encoding="utf-8",
        )

        # Build deduplicated summary + update scene stats across all sampled frames
        per_scene_summaries: list[SceneDetectionSummary] = []
        all_unique_obj_labels: set[str] = set()

        for scene in scenes:
            scene_recs = [r for r in ordered_records if r.scene_id == scene.scene_id]
            scene_obj_labels: set[str] = set(scene.object_labels)
            max_chars = scene.character_count_max
            frames_with_chars = 0
            total_char_dets = 0
            active_ts: list[float] = []

            for rec in scene_recs:
                if rec.character_count > 0:
                    frames_with_chars += 1
                    active_ts.append(rec.timestamp_sec)
                total_char_dets += rec.character_count
                max_chars = max(max_chars, rec.character_count)
                for d in rec.detections:
                    if d.category == "object":
                        scene_obj_labels.add(d.label)

            sorted_scene_objs = sorted(scene_obj_labels)
            all_unique_obj_labels.update(sorted_scene_objs)

            scene.character_count_max = max_chars
            scene.object_labels = sorted_scene_objs

            per_scene_summaries.append(
                SceneDetectionSummary(
                    scene_id=scene.scene_id,
                    frames_evaluated=len(scene_recs),
                    frames_with_characters=frames_with_chars,
                    max_simultaneous_characters=max_chars,
                    total_character_detections=total_char_dets,
                    unique_object_labels=sorted_scene_objs,
                    active_character_timestamps_sec=active_ts,
                )
            )

        for rec in ordered_records:
            for d in rec.detections:
                if d.category == "object":
                    all_unique_obj_labels.add(d.label)

        frames_with_detections = sum(1 for r in ordered_records if r.detections)
        frames_with_characters = sum(1 for r in ordered_records if r.character_count > 0)
        max_simultaneous_chars = max((r.character_count for r in ordered_records), default=0)
        total_char_dets = sum(r.character_count for r in ordered_records)
        total_obj_dets = sum(r.object_count for r in ordered_records)
        sorted_all_objs = sorted(all_unique_obj_labels)

        summary = DetectionSummary(
            total_sampled_frames=len(ordered_records),
            frames_with_detections=frames_with_detections,
            frames_with_characters=frames_with_characters,
            max_simultaneous_characters=max_simultaneous_chars,
            total_character_detections=total_char_dets,
            total_object_detections=total_obj_dets,
            unique_object_labels=sorted_all_objs,
            per_scene=per_scene_summaries,
        )
        summary_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

        logger.info(
            "Sampled-frame detection complete: evaluated=%d (new=%d), frames_with_chars=%d, max_chars=%d",
            len(ordered_records),
            newly_processed,
            frames_with_characters,
            max_simultaneous_chars,
        )

        return DetectionArtifacts(
            frame_detections_path=str(frame_det_path),
            detection_timeline_path=str(timeline_path),
            detection_summary_path=str(summary_path),
            total_sampled_frames_evaluated=len(ordered_records),
            frames_with_characters=frames_with_characters,
            max_simultaneous_characters=max_simultaneous_chars,
            unique_object_labels=sorted_all_objs,
        )

    @staticmethod
    def _write_frame_detections(
        path: Path,
        records_by_idx: dict[int, FrameDetectionRecord],
    ) -> list[FrameDetectionRecord]:
        ordered = [records_by_idx[k] for k in sorted(records_by_idx)]
        path.write_text(
            json.dumps([r.model_dump() for r in ordered], indent=2),
            encoding="utf-8",
        )
        return ordered

    def get_model_info(self) -> dict[str, Any]:
        """Return model metadata and known limitations for manifest transparency."""
        return {
            "detector": "Ultralytics YOLOv8",
            "weights": self.model_path.name,
            "confidence_threshold": self.confidence,
            "limitations": (
                "Pretrained on COCO 80 classes; non-COCO props or highly stylized 2D characters "
                "may have lower recall until SAM 2 / open-vocabulary refinement in Milestone 2/3. "
                "YOLO person detection is frame-level only and does not perform character re-identification."
            ),
        }
