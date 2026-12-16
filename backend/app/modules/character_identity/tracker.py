"""ByteTrack-style multi-object tracking and conservative cross-scene character Re-ID."""

import html
import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.models.schemas import (
    CharacterDatabase,
    CharacterRecord,
    CharacterTrackPoint,
    FrameDetectionRecord,
    IdentityAuditEntry,
    IdentityMergeAudit,
)
from app.modules.character_identity.embedder import (
    EMBEDDER_VERSION,
    AppearanceEmbedder,
    CropAppearance,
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


def _bbox_center(b: list[float]) -> tuple[float, float, float, float]:
    cx = (b[0] + b[2]) * 0.5
    cy = (b[1] + b[3]) * 0.5
    w = max(1.0, b[2] - b[0])
    h = max(1.0, b[3] - b[1])
    return cx, cy, w, h


def _l2_norm(vec: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    return (vec / n).astype(np.float32) if n > 1e-8 else vec.astype(np.float32)


def _describe_rgb(rgb: list[int]) -> str:
    r, g, b = rgb
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if lum < 55:
        return "black/very dark"
    if lum > 200 and max(r, g, b) - min(r, g, b) < 30:
        return "white/light"
    if max(r, g, b) - min(r, g, b) < 25:
        return "grey" if lum < 140 else "light grey"
    if r >= g and r >= b:
        return "warm brown/tan" if g > 80 else "reddish"
    if g >= r and g >= b:
        return "greenish"
    return "blue/navy" if lum < 110 else "light blue"


@dataclass
class _DetectionItem:
    frame_index: int
    pts_ms: float
    timestamp_sec: float
    scene_id: str | None
    bbox: list[float]
    confidence: float
    crop_path: Path
    appearance: CropAppearance


@dataclass
class _Tracklet:
    tracklet_id: str
    items: list[_DetectionItem] = field(default_factory=list)
    vx: float = 0.0
    vy: float = 0.0

    @property
    def last_item(self) -> _DetectionItem:
        return self.items[-1]

    @property
    def frame_indices(self) -> set[int]:
        return {it.frame_index for it in self.items}

    @property
    def rep_crop(self) -> Path:
        best = max(
            self.items,
            key=lambda it: it.confidence * max(1.0, (it.bbox[2] - it.bbox[0]) * (it.bbox[3] - it.bbox[1])),
        )
        return best.crop_path

    def predict_bbox(self, target_frame_idx: int) -> list[float]:
        last = self.last_item
        dt = max(1, target_frame_idx - last.frame_index)
        damp = 1.0 if dt <= 3 else 0.5
        dx = self.vx * dt * damp
        dy = self.vy * dt * damp
        b = last.bbox
        return [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy]

    def add(self, item: _DetectionItem) -> None:
        if self.items:
            prev = self.items[-1]
            dt = max(1, item.frame_index - prev.frame_index)
            pcx, pcy, _, _ = _bbox_center(prev.bbox)
            ccx, ccy, _, _ = _bbox_center(item.bbox)
            nvx = (ccx - pcx) / dt
            nvy = (ccy - pcy) / dt
            self.vx = 0.6 * self.vx + 0.4 * nvx
            self.vy = 0.6 * self.vy + 0.4 * nvy
        self.items.append(item)

    def mean_appearance(self) -> CropAppearance:
        deep = _l2_norm(np.mean([it.appearance.deep_embedding for it in self.items], axis=0))
        hair = _l2_norm(np.mean([it.appearance.hair_hist for it in self.items], axis=0))
        upper = _l2_norm(np.mean([it.appearance.upper_hist for it in self.items], axis=0))
        lower = _l2_norm(np.mean([it.appearance.lower_hist for it in self.items], axis=0))
        u_tex = _l2_norm(np.mean([it.appearance.upper_texture for it in self.items], axis=0))
        l_tex = _l2_norm(np.mean([it.appearance.lower_texture for it in self.items], axis=0))
        sil = _l2_norm(np.mean([it.appearance.silhouette_profile for it in self.items], axis=0))
        ar = float(np.mean([it.appearance.aspect_ratio for it in self.items]))
        dom_h = np.median([it.appearance.dominant_hair_rgb for it in self.items], axis=0).astype(int).tolist()
        dom_u = np.median([it.appearance.dominant_upper_rgb for it in self.items], axis=0).astype(int).tolist()
        dom_l = np.median([it.appearance.dominant_lower_rgb for it in self.items], axis=0).astype(int).tolist()
        face_descs = [it.appearance.face_descriptor for it in self.items if it.appearance.face_descriptor is not None]
        face_mean = _l2_norm(np.mean(face_descs, axis=0)) if face_descs else None
        return CropAppearance(
            deep_embedding=deep,
            hair_hist=hair,
            upper_hist=upper,
            lower_hist=lower,
            upper_texture=u_tex,
            lower_texture=l_tex,
            silhouette_profile=sil,
            aspect_ratio=ar,
            dominant_hair_rgb=dom_h,
            dominant_upper_rgb=dom_u,
            dominant_lower_rgb=dom_l,
            face_visible=bool(face_descs),
            face_descriptor=face_mean,
        )


class CharacterIdentityTracker:
    """
    Two-stage conservative Character Identity & Re-Identification engine:
      1. ByteTrack-style intra-scene tracking (IoU + velocity + multi-cue appearance).
      2. Conservative cross-gap Re-ID requiring multi-cue agreement (deep + hair + texture),
         never merging simultaneous people or clothing-color-only matches.
    """

    def __init__(
        self,
        embedder: AppearanceEmbedder | None = None,
        high_conf_thresh: float = 0.50,
        max_frame_gap: int = 12,
        reid_match_thresh: float = 0.82,
        reid_uncertain_thresh: float = 0.64,
        min_deep_sim: float = 0.72,
        min_hair_sim: float = 0.72,
        min_texture_sim: float = 0.75,
        reid_margin: float = 0.05,
    ) -> None:
        self.embedder = embedder or AppearanceEmbedder()
        self.high_conf_thresh = high_conf_thresh
        self.max_frame_gap = max_frame_gap
        self.reid_match_thresh = reid_match_thresh
        self.reid_uncertain_thresh = reid_uncertain_thresh
        self.min_deep_sim = min_deep_sim
        self.min_hair_sim = min_hair_sim
        self.min_texture_sim = min_texture_sim
        self.reid_margin = reid_margin

    def run(
        self,
        project_id: str,
        frame_detections_path: Path,
        characters_dir: Path,
    ) -> CharacterDatabase:
        """Execute Phase 2A tracking, conservative Re-ID, audit logging, and reporting."""
        if not frame_detections_path.exists():
            raise FileNotFoundError(f"frame_detections.json not found: {frame_detections_path}")

        raw_records = json.loads(frame_detections_path.read_text(encoding="utf-8"))
        frame_records = sorted(
            [FrameDetectionRecord.model_validate(r) for r in raw_records],
            key=lambda r: r.frame_index,
        )

        crops_dir = characters_dir / "character_crops"
        raw_crops_dir = crops_dir / "_cache"
        emb_dir = characters_dir / "character_embeddings"
        emb_cache_dir = emb_dir / "_cache"
        refs_dir = characters_dir / "character_references"
        app_dir = characters_dir / "appearance_analysis"
        models_dir = characters_dir / "models"
        for d in (raw_crops_dir, emb_cache_dir, refs_dir, app_dir, models_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Clean previously organized per-character crop folders on re-run so split identities don't leave stale folders
        for existing in crops_dir.iterdir():
            if existing.is_dir() and existing.name != "_cache":
                shutil.rmtree(existing, ignore_errors=True)

        detections_by_frame: dict[int, list[_DetectionItem]] = {}
        for rec in frame_records:
            char_dets = [d for d in rec.detections if d.category == "character"]
            if not char_dets:
                continue

            img_path = Path(rec.file_path)
            bgr_img: np.ndarray | None = None
            frame_items: list[_DetectionItem] = []

            for det_i, det in enumerate(char_dets):
                cache_crop = raw_crops_dir / f"f{rec.frame_index:06d}_{det_i:02d}.png"
                cache_emb = emb_cache_dir / f"f{rec.frame_index:06d}_{det_i:02d}.npz"

                appearance: CropAppearance | None = None
                if cache_crop.exists() and cache_emb.exists():
                    appearance = self._load_cached_appearance(cache_emb)

                if appearance is None:
                    if bgr_img is None:
                        bgr_img = cv2.imread(str(img_path))
                        if bgr_img is None:
                            logger.warning("Could not read frame image %s; skipping", img_path)
                            break
                    h_img, w_img = bgr_img.shape[:2]
                    x1 = max(0, int(round(det.bbox[0])))
                    y1 = max(0, int(round(det.bbox[1])))
                    x2 = min(w_img, int(round(det.bbox[2])))
                    y2 = min(h_img, int(round(det.bbox[3])))
                    if x2 <= x1 + 4 or y2 <= y1 + 4:
                        continue
                    crop = bgr_img[y1:y2, x1:x2]
                    cv2.imwrite(str(cache_crop), crop)
                    appearance = self.embedder.extract(crop)
                    self._save_cached_appearance(cache_emb, appearance)

                frame_items.append(
                    _DetectionItem(
                        frame_index=rec.frame_index,
                        pts_ms=rec.pts_ms,
                        timestamp_sec=rec.timestamp_sec,
                        scene_id=rec.scene_id,
                        bbox=det.bbox,
                        confidence=det.confidence,
                        crop_path=cache_crop,
                        appearance=appearance,
                    )
                )

            if frame_items:
                detections_by_frame[rec.frame_index] = frame_items

        tracklets = self._build_tracklets(detections_by_frame)
        assignments, audit_entries = self._reidentify_tracklets(tracklets)

        track_points: list[CharacterTrackPoint] = []
        char_records: list[CharacterRecord] = []

        for char_id, info in assignments.items():
            char_tracklets: list[_Tracklet] = info["tracklets"]
            identity_status: str = info["identity_status"]
            match_confs: dict[str, float] = info["tracklet_confs"]
            candidate_matches: dict[str, float] = info["candidate_matches"]
            matching_evidence: list[str] = info["matching_evidence"]
            uncertainty_warnings: list[str] = info["uncertainty_warnings"]

            char_crop_dir = crops_dir / char_id
            char_crop_dir.mkdir(parents=True, exist_ok=True)

            all_items: list[tuple[str, float, _DetectionItem]] = []
            for trk in char_tracklets:
                t_conf = match_confs[trk.tracklet_id]
                for it in trk.items:
                    all_items.append((trk.tracklet_id, t_conf, it))
            all_items.sort(key=lambda x: x[2].frame_index)

            saved_crop_paths: list[str] = []
            scenes_set: set[str] = set()
            face_vis_count = 0

            for trk_id, t_conf, it in all_items:
                dest_crop = char_crop_dir / f"frame_{it.frame_index:06d}_{int(round(it.pts_ms))}ms.png"
                shutil.copy2(it.crop_path, dest_crop)
                saved_crop_paths.append(str(dest_crop))
                if it.scene_id:
                    scenes_set.add(it.scene_id)
                if it.appearance.face_visible:
                    face_vis_count += 1

                track_points.append(
                    CharacterTrackPoint(
                        character_id=char_id,
                        tracklet_id=trk_id,
                        frame_index=it.frame_index,
                        pts_ms=it.pts_ms,
                        timestamp_sec=it.timestamp_sec,
                        scene_id=it.scene_id,
                        bbox=it.bbox,
                        detection_confidence=it.confidence,
                        match_confidence=round(t_conf, 4),
                        identity_status=identity_status,
                        crop_path=str(dest_crop),
                    )
                )

            best_idx = max(
                range(len(all_items)),
                key=lambda i: all_items[i][2].confidence
                * max(1.0, (all_items[i][2].bbox[2] - all_items[i][2].bbox[0]) * (all_items[i][2].bbox[3] - all_items[i][2].bbox[1])),
            )
            rep_crop_src = Path(saved_crop_paths[best_idx])
            rep_ref_path = refs_dir / f"{char_id}_reference.png"
            shutil.copy2(rep_crop_src, rep_ref_path)

            mean_deep = _l2_norm(np.mean([x[2].appearance.deep_embedding for x in all_items], axis=0))
            emb_path = emb_dir / f"{char_id}.npy"
            np.save(str(emb_path), mean_deep)

            dom_h = np.median([x[2].appearance.dominant_hair_rgb for x in all_items], axis=0).astype(int).tolist()
            dom_u = np.median([x[2].appearance.dominant_upper_rgb for x in all_items], axis=0).astype(int).tolist()
            dom_l = np.median([x[2].appearance.dominant_lower_rgb for x in all_items], axis=0).astype(int).tolist()

            desc = (
                f"Hair/head: {_describe_rgb(dom_h)}; "
                f"Upper clothing: {_describe_rgb(dom_u)}; "
                f"Lower clothing: {_describe_rgb(dom_l)}"
            )

            char_records.append(
                CharacterRecord(
                    character_id=char_id,
                    identity_status=identity_status,
                    total_appearances=len(all_items),
                    first_seen_sec=all_items[0][2].timestamp_sec,
                    last_seen_sec=all_items[-1][2].timestamp_sec,
                    observed_timestamps_sec=[x[2].timestamp_sec for x in all_items],
                    scenes_present=sorted(scenes_set),
                    mean_match_confidence=round(float(np.mean([x[1] for x in all_items])), 4),
                    candidate_matches=candidate_matches,
                    appearance_description=desc,
                    matching_evidence=matching_evidence,
                    uncertainty_warnings=uncertainty_warnings,
                    representative_crop_path=str(rep_ref_path),
                    crop_paths=saved_crop_paths,
                    embedding_path=str(emb_path),
                    face_visible_frames=face_vis_count,
                    dominant_hair_color_rgb=dom_h,
                    dominant_upper_color_rgb=dom_u,
                    dominant_lower_color_rgb=dom_l,
                )
            )

        track_points.sort(key=lambda tp: (tp.frame_index, tp.character_id))
        tracks_path = characters_dir / "character_tracks.json"
        tracks_path.write_text(json.dumps([tp.model_dump() for tp in track_points], indent=2), encoding="utf-8")

        audit = IdentityMergeAudit(
            project_id=project_id,
            rules_applied=[
                "Never merge tracklets with temporal frame overlap.",
                "Never merge based on clothing color alone; require multi-cue agreement (deep, hair/head, texture, overall).",
                "Prefer unresolved_XXX over forced low-confidence merges.",
            ],
            entries=audit_entries,
        )
        audit_path = characters_dir / "identity_merge_audit.json"
        audit_path.write_text(audit.model_dump_json(indent=2), encoding="utf-8")

        cs_path = characters_dir / "character_tracking_contact_sheet.jpg"
        if char_records:
            self._generate_tracking_contact_sheet(char_records, cs_path)

        report_path = characters_dir / "character_identity_report.html"
        comp_path = characters_dir / "identity_comparison_report.html"
        confirmed_count = sum(1 for c in char_records if c.identity_status == "confirmed")
        unresolved_count = sum(1 for c in char_records if c.identity_status == "unresolved")

        db = CharacterDatabase(
            project_id=project_id,
            total_confirmed_characters=confirmed_count,
            total_unresolved_identities=unresolved_count,
            total_tracklets=len(tracklets),
            total_track_points=len(track_points),
            characters=char_records,
            contact_sheet_path=str(cs_path) if cs_path.exists() else None,
            identity_report_path=str(report_path),
            comparison_report_path=str(comp_path),
            merge_audit_path=str(audit_path),
            model_info=self.embedder.get_model_info(),
        )

        self._generate_html_report(db, track_points, report_path)
        self._generate_comparison_report(db, audit, comp_path)

        db_path = characters_dir / "character_database.json"
        db_path.write_text(db.model_dump_json(indent=2), encoding="utf-8")

        logger.info(
            "Phase 2A complete: %d confirmed, %d unresolved, %d tracklets, %d points",
            confirmed_count,
            unresolved_count,
            len(tracklets),
            len(track_points),
        )
        return db

    def _build_tracklets(self, detections_by_frame: dict[int, list[_DetectionItem]]) -> list[_Tracklet]:
        active: list[_Tracklet] = []
        finished: list[_Tracklet] = []
        next_trk_num = 1

        for frame_idx in sorted(detections_by_frame):
            items = detections_by_frame[frame_idx]
            still_active: list[_Tracklet] = []
            for trk in active:
                if frame_idx - trk.last_item.frame_index > self.max_frame_gap:
                    finished.append(trk)
                else:
                    still_active.append(trk)
            active = still_active

            high_items = [it for it in items if it.confidence >= self.high_conf_thresh]
            low_items = [it for it in items if it.confidence < self.high_conf_thresh]

            unmatched_trks = list(active)
            matched_pairs: list[tuple[_Tracklet, _DetectionItem]] = []
            unmatched_high: list[_DetectionItem] = []

            for it in high_items:
                best_trk: _Tracklet | None = None
                best_score = 0.0
                for trk in unmatched_trks:
                    if trk.last_item.scene_id and it.scene_id and trk.last_item.scene_id != it.scene_id:
                        continue
                    pred_box = trk.predict_bbox(frame_idx)
                    iou = _bbox_iou(pred_box, it.bbox)
                    app_sim = self.embedder.compute_similarity(trk.last_item.appearance, it.appearance)
                    if iou < 0.10 and app_sim < 0.80:
                        continue
                    score = 0.60 * iou + 0.40 * app_sim
                    if score > best_score and score >= 0.42:
                        best_score = score
                        best_trk = trk
                if best_trk is not None:
                    matched_pairs.append((best_trk, it))
                    unmatched_trks.remove(best_trk)
                else:
                    unmatched_high.append(it)

            for it in low_items:
                best_trk = None
                best_score = 0.0
                for trk in unmatched_trks:
                    if trk.last_item.scene_id and it.scene_id and trk.last_item.scene_id != it.scene_id:
                        continue
                    pred_box = trk.predict_bbox(frame_idx)
                    iou = _bbox_iou(pred_box, it.bbox)
                    app_sim = self.embedder.compute_similarity(trk.last_item.appearance, it.appearance)
                    if iou >= 0.25 and app_sim >= 0.65:
                        score = 0.70 * iou + 0.30 * app_sim
                        if score > best_score:
                            best_score = score
                            best_trk = trk
                if best_trk is not None:
                    matched_pairs.append((best_trk, it))
                    unmatched_trks.remove(best_trk)

            for trk, it in matched_pairs:
                trk.add(it)

            for it in unmatched_high:
                new_trk = _Tracklet(tracklet_id=f"trk_{next_trk_num:03d}")
                next_trk_num += 1
                new_trk.add(it)
                active.append(new_trk)

        finished.extend(active)
        finished.sort(key=lambda t: t.items[0].frame_index)
        return finished

    def _reidentify_tracklets(
        self, tracklets: list[_Tracklet]
    ) -> tuple[dict[str, dict[str, Any]], list[IdentityAuditEntry]]:
        confirmed_clusters: dict[str, dict[str, Any]] = {}
        unresolved_clusters: dict[str, dict[str, Any]] = {}
        audit_entries: list[IdentityAuditEntry] = []
        next_char_num = 1
        next_unres_num = 1

        for trk in tracklets:
            trk_app = trk.mean_appearance()
            trk_frames = trk.frame_indices
            t_span = [trk.items[0].timestamp_sec, trk.items[-1].timestamp_sec]

            candidates: list[tuple[str, dict[str, float], str]] = []
            for char_id, cdata in confirmed_clusters.items():
                if trk_frames & cdata["frames"]:
                    continue
                bd = self.embedder.compute_similarity_breakdown(trk_app, cdata["mean_app"])
                candidates.append((char_id, bd, cdata["rep_crop"]))

            candidates.sort(key=lambda x: x[1]["overall_sim"], reverse=True)
            cand_map = {cid: bd["overall_sim"] for cid, bd, _ in candidates[:3]}

            if candidates:
                best_cid, best_bd, best_crop = candidates[0]
                second_sim = candidates[1][1]["overall_sim"] if len(candidates) > 1 else 0.0
                margin = best_bd["overall_sim"] - second_sim

                cues_ok = (
                    best_bd["overall_sim"] >= self.reid_match_thresh
                    and best_bd["deep_sim"] >= self.min_deep_sim
                    and best_bd["hair_sim"] >= self.min_hair_sim
                    and best_bd["texture_sim"] >= self.min_texture_sim
                    and (len(candidates) == 1 or margin >= self.reid_margin)
                )

                if cues_ok:
                    cdata = confirmed_clusters[best_cid]
                    cdata["tracklets"].append(trk)
                    cdata["frames"].update(trk_frames)
                    cdata["tracklet_confs"][trk.tracklet_id] = best_bd["overall_sim"]
                    cdata["mean_app"] = self._merge_cluster_appearance(cdata["tracklets"])
                    reason = (
                        f"Multi-cue match to {best_cid}: overall={best_bd['overall_sim']:.3f}, "
                        f"deep={best_bd['deep_sim']:.3f}, hair={best_bd['hair_sim']:.3f}, "
                        f"texture={best_bd['texture_sim']:.3f}"
                    )
                    cdata["matching_evidence"].append(f"{trk.tracklet_id} ({t_span[0]:.1f}s-{t_span[1]:.1f}s): {reason}")
                    audit_entries.append(
                        IdentityAuditEntry(
                            tracklet_id=trk.tracklet_id,
                            assigned_id=best_cid,
                            identity_status="confirmed",
                            time_span_sec=t_span,
                            candidate_id=best_cid,
                            overall_score=best_bd["overall_sim"],
                            component_scores=best_bd,
                            decision="merged",
                            reason=reason,
                            tracklet_rep_crop=str(trk.rep_crop),
                            candidate_rep_crop=best_crop,
                        )
                    )
                    continue

                # Check if similar clothing or moderate overall score -> conservative handling
                if best_bd["overall_sim"] >= self.reid_uncertain_thresh:
                    failed_cues: list[str] = []
                    if best_bd["deep_sim"] < self.min_deep_sim:
                        failed_cues.append(f"deep={best_bd['deep_sim']:.3f} < {self.min_deep_sim}")
                    if best_bd["hair_sim"] < self.min_hair_sim:
                        failed_cues.append(f"hair/head={best_bd['hair_sim']:.3f} < {self.min_hair_sim}")
                    if best_bd["texture_sim"] < self.min_texture_sim:
                        failed_cues.append(f"texture={best_bd['texture_sim']:.3f} < {self.min_texture_sim}")
                    if len(candidates) > 1 and margin < self.reid_margin:
                        failed_cues.append(f"ambiguous margin={margin:.3f} < {self.reid_margin}")

                    uid = f"unresolved_{next_unres_num:03d}"
                    next_unres_num += 1
                    warn = (
                        f"Potential match to {best_cid} (overall={best_bd['overall_sim']:.3f}, "
                        f"clothing_color={best_bd['clothing_color_sim']:.3f}) rejected from auto-merge: "
                        + (", ".join(failed_cues) if failed_cues else f"below confirm threshold {self.reid_match_thresh}")
                    )
                    unresolved_clusters[uid] = {
                        "identity_status": "unresolved",
                        "tracklets": [trk],
                        "frames": set(trk_frames),
                        "tracklet_confs": {trk.tracklet_id: best_bd["overall_sim"]},
                        "candidate_matches": cand_map,
                        "matching_evidence": [f"Closest candidate {best_cid}: overall={best_bd['overall_sim']:.3f}"],
                        "uncertainty_warnings": [warn],
                    }
                    audit_entries.append(
                        IdentityAuditEntry(
                            tracklet_id=trk.tracklet_id,
                            assigned_id=uid,
                            identity_status="unresolved",
                            time_span_sec=t_span,
                            candidate_id=best_cid,
                            overall_score=best_bd["overall_sim"],
                            component_scores=best_bd,
                            decision="unresolved",
                            reason=warn,
                            tracklet_rep_crop=str(trk.rep_crop),
                            candidate_rep_crop=best_crop,
                        )
                    )
                    continue

                # Below uncertain threshold -> separate confirmed identity
                cid = f"character_{next_char_num:03d}"
                next_char_num += 1
                reason = (
                    f"Assigned new identity {cid}; best candidate {best_cid} scored "
                    f"overall={best_bd['overall_sim']:.3f} < {self.reid_uncertain_thresh}"
                )
                confirmed_clusters[cid] = {
                    "identity_status": "confirmed",
                    "tracklets": [trk],
                    "frames": set(trk_frames),
                    "tracklet_confs": {trk.tracklet_id: 1.0},
                    "candidate_matches": cand_map,
                    "mean_app": trk_app,
                    "rep_crop": str(trk.rep_crop),
                    "matching_evidence": [f"Initial continuous tracklet {trk.tracklet_id} ({t_span[0]:.1f}s-{t_span[1]:.1f}s)"],
                    "uncertainty_warnings": [],
                }
                audit_entries.append(
                    IdentityAuditEntry(
                        tracklet_id=trk.tracklet_id,
                        assigned_id=cid,
                        identity_status="confirmed",
                        time_span_sec=t_span,
                        candidate_id=best_cid,
                        overall_score=best_bd["overall_sim"],
                        component_scores=best_bd,
                        decision="rejected_different_person",
                        reason=reason,
                        tracklet_rep_crop=str(trk.rep_crop),
                        candidate_rep_crop=best_crop,
                    )
                )
                continue

            # First character or all existing characters overlap temporally
            cid = f"character_{next_char_num:03d}"
            next_char_num += 1
            reason = f"Assigned new identity {cid} (no non-overlapping prior candidate)."
            confirmed_clusters[cid] = {
                "identity_status": "confirmed",
                "tracklets": [trk],
                "frames": set(trk_frames),
                "tracklet_confs": {trk.tracklet_id: 1.0},
                "candidate_matches": {},
                "mean_app": trk_app,
                "rep_crop": str(trk.rep_crop),
                "matching_evidence": [f"Initial continuous tracklet {trk.tracklet_id} ({t_span[0]:.1f}s-{t_span[1]:.1f}s)"],
                "uncertainty_warnings": [],
            }
            audit_entries.append(
                IdentityAuditEntry(
                    tracklet_id=trk.tracklet_id,
                    assigned_id=cid,
                    identity_status="confirmed",
                    time_span_sec=t_span,
                    candidate_id=None,
                    overall_score=1.0,
                    component_scores={},
                    decision="new_identity",
                    reason=reason,
                    tracklet_rep_crop=str(trk.rep_crop),
                    candidate_rep_crop=None,
                )
            )

        combined: dict[str, dict[str, Any]] = {}
        combined.update(confirmed_clusters)
        combined.update(unresolved_clusters)
        return combined, audit_entries

    @staticmethod
    def _merge_cluster_appearance(tracklets: list[_Tracklet]) -> CropAppearance:
        apps = [t.mean_appearance() for t in tracklets]
        deep = _l2_norm(np.mean([a.deep_embedding for a in apps], axis=0))
        hair = _l2_norm(np.mean([a.hair_hist for a in apps], axis=0))
        upper = _l2_norm(np.mean([a.upper_hist for a in apps], axis=0))
        lower = _l2_norm(np.mean([a.lower_hist for a in apps], axis=0))
        u_tex = _l2_norm(np.mean([a.upper_texture for a in apps], axis=0))
        l_tex = _l2_norm(np.mean([a.lower_texture for a in apps], axis=0))
        sil = _l2_norm(np.mean([a.silhouette_profile for a in apps], axis=0))
        ar = float(np.mean([a.aspect_ratio for a in apps]))
        dom_h = np.median([a.dominant_hair_rgb for a in apps], axis=0).astype(int).tolist()
        dom_u = np.median([a.dominant_upper_rgb for a in apps], axis=0).astype(int).tolist()
        dom_l = np.median([a.dominant_lower_rgb for a in apps], axis=0).astype(int).tolist()
        faces = [a.face_descriptor for a in apps if a.face_descriptor is not None]
        face_mean = _l2_norm(np.mean(faces, axis=0)) if faces else None
        return CropAppearance(
            deep_embedding=deep,
            hair_hist=hair,
            upper_hist=upper,
            lower_hist=lower,
            upper_texture=u_tex,
            lower_texture=l_tex,
            silhouette_profile=sil,
            aspect_ratio=ar,
            dominant_hair_rgb=dom_h,
            dominant_upper_rgb=dom_u,
            dominant_lower_rgb=dom_l,
            face_visible=bool(faces),
            face_descriptor=face_mean,
        )

    @staticmethod
    def _save_cached_appearance(path: Path, app: CropAppearance) -> None:
        np.savez(
            str(path),
            version=np.array([EMBEDDER_VERSION]),
            deep_embedding=app.deep_embedding,
            hair_hist=app.hair_hist,
            upper_hist=app.upper_hist,
            lower_hist=app.lower_hist,
            upper_texture=app.upper_texture,
            lower_texture=app.lower_texture,
            silhouette_profile=app.silhouette_profile,
            aspect_ratio=np.array([app.aspect_ratio], dtype=np.float32),
            dominant_hair_rgb=np.array(app.dominant_hair_rgb, dtype=np.int32),
            dominant_upper_rgb=np.array(app.dominant_upper_rgb, dtype=np.int32),
            dominant_lower_rgb=np.array(app.dominant_lower_rgb, dtype=np.int32),
            face_visible=np.array([1 if app.face_visible else 0], dtype=np.int32),
            face_descriptor=app.face_descriptor if app.face_descriptor is not None else np.array([], dtype=np.float32),
        )

    @staticmethod
    def _load_cached_appearance(path: Path) -> CropAppearance | None:
        try:
            with np.load(str(path)) as data:
                if "version" not in data or str(data["version"][0]) != EMBEDDER_VERSION:
                    return None
                face_arr = data["face_descriptor"]
                return CropAppearance(
                    deep_embedding=data["deep_embedding"],
                    hair_hist=data["hair_hist"],
                    upper_hist=data["upper_hist"],
                    lower_hist=data["lower_hist"],
                    upper_texture=data["upper_texture"],
                    lower_texture=data["lower_texture"],
                    silhouette_profile=data["silhouette_profile"],
                    aspect_ratio=float(data["aspect_ratio"][0]),
                    dominant_hair_rgb=data["dominant_hair_rgb"].tolist(),
                    dominant_upper_rgb=data["dominant_upper_rgb"].tolist(),
                    dominant_lower_rgb=data["dominant_lower_rgb"].tolist(),
                    face_visible=bool(int(data["face_visible"][0])),
                    face_descriptor=face_arr if face_arr.size > 0 else None,
                )
        except Exception:
            return None

    @staticmethod
    def _generate_tracking_contact_sheet(records: list[CharacterRecord], out_path: Path) -> None:
        max_cols = 5
        cell_w, cell_h = 160, 220
        label_h = 28
        pad = 10
        header_w = 225

        rows = len(records)
        width = header_w + max_cols * (cell_w + pad) + pad
        height = rows * (cell_h + label_h + pad) + pad
        sheet = Image.new("RGB", (width, height), color=(15, 23, 42))
        draw = ImageDraw.Draw(sheet)

        for r_idx, rec in enumerate(records):
            y = pad + r_idx * (cell_h + label_h + pad)
            badge_col = (16, 185, 129) if rec.identity_status == "confirmed" else (245, 158, 11)
            draw.rectangle([pad, y, header_w - pad, y + cell_h + label_h], fill=(30, 41, 59))
            draw.text((pad + 10, y + 12), rec.character_id, fill=badge_col)
            draw.text((pad + 10, y + 34), f"status: {rec.identity_status}", fill=(226, 232, 240))
            draw.text((pad + 10, y + 54), f"hits: {rec.total_appearances}", fill=(148, 163, 184))
            draw.text((pad + 10, y + 74), f"{rec.first_seen_sec:.1f}s - {rec.last_seen_sec:.1f}s", fill=(148, 163, 184))
            draw.text((pad + 10, y + 94), f"conf: {rec.mean_match_confidence:.2f}", fill=(148, 163, 184))

            crops = rec.crop_paths
            step = max(1, len(crops) // max_cols)
            selected = crops[::step][:max_cols]
            for c_idx, cp in enumerate(selected):
                x = header_w + pad + c_idx * (cell_w + pad)
                p = Path(cp)
                if p.exists():
                    with Image.open(p) as im:
                        im_rgb = im.convert("RGB")
                        im_rgb.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
                        bg = Image.new("RGB", (cell_w, cell_h), color=(2, 6, 23))
                        bg.paste(im_rgb, ((cell_w - im_rgb.width) // 2, (cell_h - im_rgb.height) // 2))
                        sheet.paste(bg, (x, y))
                draw.rectangle([x, y + cell_h, x + cell_w, y + cell_h + label_h], fill=(30, 41, 59))
                draw.text((x + 6, y + cell_h + 7), p.stem[-14:], fill=(203, 213, 225))

        sheet.save(out_path, format="JPEG", quality=92)
        logger.info("Saved character tracking contact sheet to %s", out_path)

    @staticmethod
    def _generate_html_report(
        db: CharacterDatabase,
        track_points: list[CharacterTrackPoint],
        out_path: Path,
    ) -> None:
        cards_html: list[str] = []
        for rec in db.characters:
            badge_cls = "confirmed" if rec.identity_status == "confirmed" else "unresolved"
            ref_rel = f"character_references/{Path(rec.representative_crop_path).name}" if rec.representative_crop_path else ""
            h_rgb = rec.dominant_hair_color_rgb or [128, 128, 128]
            u_rgb = rec.dominant_upper_color_rgb or [128, 128, 128]
            l_rgb = rec.dominant_lower_color_rgb or [128, 128, 128]
            cand_str = ", ".join(f"{k}: {v:.3f}" for k, v in rec.candidate_matches.items()) or "None"
            ev_str = "; ".join(rec.matching_evidence) or "None"
            warn_html = "".join(f"<div class='warn'>{html.escape(w)}</div>" for w in rec.uncertainty_warnings)

            cards_html.append(
                f"""
                <div class="card">
                  <div class="card-head">
                    <span class="cid">{html.escape(rec.character_id)}</span>
                    <span class="badge {badge_cls}">{html.escape(rec.identity_status.upper())}</span>
                  </div>
                  <div class="card-body">
                    <img src="{html.escape(ref_rel)}" alt="{html.escape(rec.character_id)}" class="ref-img" />
                    <div class="meta">
                      <div><b>Appearances:</b> {rec.total_appearances} frames ({rec.first_seen_sec:.2f}s &rarr; {rec.last_seen_sec:.2f}s)</div>
                      <div><b>Description:</b> {html.escape(rec.appearance_description)}</div>
                      <div><b>Mean Confidence:</b> {rec.mean_match_confidence:.3f}</div>
                      <div><b>Hair / Upper / Lower:</b>
                        <span class="swatch" style="background:rgb({h_rgb[0]},{h_rgb[1]},{h_rgb[2]})"></span>
                        <span class="swatch" style="background:rgb({u_rgb[0]},{u_rgb[1]},{u_rgb[2]})"></span>
                        <span class="swatch" style="background:rgb({l_rgb[0]},{l_rgb[1]},{l_rgb[2]})"></span>
                      </div>
                      <div><b>Candidates:</b> {html.escape(cand_str)}</div>
                      <div><b>Evidence:</b> {html.escape(ev_str)}</div>
                      {warn_html}
                    </div>
                  </div>
                </div>
                """
            )

        rows_html: list[str] = [
            f"<tr><td>{tp.frame_index}</td><td>{tp.timestamp_sec:.2f}s</td>"
            f"<td>{html.escape(tp.scene_id or '-')}</td><td>{html.escape(tp.character_id)}</td>"
            f"<td>{html.escape(tp.tracklet_id)}</td><td>{tp.detection_confidence:.3f}</td>"
            f"<td>{tp.match_confidence:.3f}</td><td>{html.escape(tp.identity_status)}</td></tr>"
            for tp in track_points[:120]
        ]

        doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>VIDEO2ROBLOX AI — Phase 2A Character Identity Report ({html.escape(db.project_id)})</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 24px; }}
    .summary {{ display: flex; gap: 16px; flex-wrap: wrap; margin: 16px 0 24px; }}
    .stat {{ background: #1e293b; padding: 14px 18px; border-radius: 8px; border: 1px solid #334155; }}
    .stat .val {{ font-size: 22px; font-weight: 700; color: #38bdf8; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(400px, 1fr)); gap: 16px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }}
    .card-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
    .cid {{ font-weight: 700; font-size: 16px; }}
    .badge {{ padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
    .badge.confirmed {{ background: #065f46; color: #6ee7b7; }}
    .badge.unresolved {{ background: #78350f; color: #fcd34d; }}
    .card-body {{ display: flex; gap: 14px; }}
    .ref-img {{ width: 96px; height: 144px; object-fit: contain; background: #020617; border-radius: 6px; }}
    .meta {{ font-size: 12.5px; line-height: 1.5; color: #cbd5e1; }}
    .warn {{ margin-top: 6px; padding: 6px 8px; background: #451a03; border-left: 3px solid #f59e0b; color: #fde68a; border-radius: 4px; }}
    .swatch {{ display: inline-block; width: 14px; height: 14px; border-radius: 3px; vertical-align: middle; border: 1px solid #94a3b8; margin-right: 4px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
    th, td {{ border: 1px solid #334155; padding: 6px 10px; text-align: left; }}
    th {{ background: #1e293b; color: #94a3b8; }}
    .sheet {{ max-width: 100%; border-radius: 8px; border: 1px solid #334155; margin-top: 12px; }}
  </style>
</head>
<body>
  <h1>Phase 2A — Character Identity &amp; Re-Identification Report</h1>
  <p>Project: <code>{html.escape(db.project_id)}</code> | <a href="identity_comparison_report.html" style="color:#38bdf8;">Open Candidate Comparison Report</a></p>
  <div class="summary">
    <div class="stat"><div>Confirmed Characters</div><div class="val">{db.total_confirmed_characters}</div></div>
    <div class="stat"><div>Unresolved Identities</div><div class="val">{db.total_unresolved_identities}</div></div>
    <div class="stat"><div>Tracklets</div><div class="val">{db.total_tracklets}</div></div>
    <div class="stat"><div>Total Track Points</div><div class="val">{db.total_track_points}</div></div>
  </div>
  <h2>Identified &amp; Unresolved Characters</h2>
  <div class="grid">{''.join(cards_html)}</div>
  <h2>Tracking Contact Sheet</h2>
  <img src="character_tracking_contact_sheet.jpg" alt="Character Tracking Contact Sheet" class="sheet" />
  <h2>Track Timeline (First 120 Points)</h2>
  <table>
    <thead><tr><th>Frame</th><th>Time</th><th>Scene</th><th>Character ID</th><th>Tracklet</th><th>Det Conf</th><th>Match Conf</th><th>Status</th></tr></thead>
    <tbody>{''.join(rows_html)}</tbody>
  </table>
</body>
</html>
"""
        out_path.write_text(doc, encoding="utf-8")

    @staticmethod
    def _generate_comparison_report(
        db: CharacterDatabase,
        audit: IdentityMergeAudit,
        out_path: Path,
    ) -> None:
        """Render a visual side-by-side comparison report for all candidate identity pairs."""
        pairs_html: list[str] = []
        for entry in audit.entries:
            if entry.candidate_id is None:
                continue
            t_rel = f"character_crops/_cache/{Path(entry.tracklet_rep_crop).name}" if entry.tracklet_rep_crop else ""
            c_rel = f"character_crops/_cache/{Path(entry.candidate_rep_crop).name}" if entry.candidate_rep_crop else ""
            scores = entry.component_scores
            bars = "".join(
                f"<div><b>{html.escape(k)}:</b> {v:.3f}</div>"
                for k, v in scores.items()
            )
            pairs_html.append(
                f"""
                <div class="pair">
                  <div class="pair-head">
                    <span>{html.escape(entry.tracklet_id)} ({entry.time_span_sec[0]:.1f}s–{entry.time_span_sec[1]:.1f}s) &rarr; {html.escape(entry.assigned_id)}</span>
                    <span class="dec {html.escape(entry.decision)}">{html.escape(entry.decision.upper())}</span>
                  </div>
                  <div class="pair-body">
                    <div class="img-box"><img src="{html.escape(t_rel)}" /><div>Tracklet ({html.escape(entry.tracklet_id)})</div></div>
                    <div class="img-box"><img src="{html.escape(c_rel)}" /><div>Candidate ({html.escape(entry.candidate_id)})</div></div>
                    <div class="scores">{bars}<p class="reason">{html.escape(entry.reason)}</p></div>
                  </div>
                </div>
                """
            )

        doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Identity Candidate Comparison Report ({html.escape(db.project_id)})</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 24px; }}
    .pair {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; margin-bottom: 16px; }}
    .pair-head {{ display: flex; justify-content: space-between; font-weight: 700; margin-bottom: 10px; }}
    .pair-body {{ display: flex; gap: 18px; align-items: flex-start; }}
    .img-box {{ text-align: center; font-size: 12px; color: #94a3b8; }}
    .img-box img {{ width: 96px; height: 144px; object-fit: contain; background: #020617; border-radius: 6px; display: block; margin-bottom: 4px; }}
    .scores {{ font-size: 13px; line-height: 1.5; }}
    .reason {{ color: #fde68a; margin-top: 6px; }}
    .dec {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; }}
    .dec.merged {{ background: #065f46; color: #6ee7b7; }}
    .dec.unresolved {{ background: #78350f; color: #fcd34d; }}
    .dec.rejected_different_person {{ background: #7f1d1d; color: #fca5a5; }}
  </style>
</head>
<body>
  <h1>Identity Candidate Comparison Report</h1>
  <p>Project: <code>{html.escape(db.project_id)}</code></p>
  {''.join(pairs_html) or '<p>No candidate comparisons recorded.</p>'}
</body>
</html>
"""
        out_path.write_text(doc, encoding="utf-8")
        logger.info("Saved identity comparison report to %s", out_path)
