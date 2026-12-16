"""Character appearance analysis, R15 asset mapping, and comparison reporting."""

import hashlib
import html
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.models.schemas import (
    CharacterAppearanceProfile,
    CharacterAppearanceReport,
    CharacterDatabase,
    CharacterRecord,
    ClothingGarment,
    ObservedAttribute,
    RobloxR15AssetMapping,
)
from app.modules.character_identity.embedder import AppearanceEmbedder, CropAppearance
from app.modules.clothing_appearance.segmenter import ForegroundSegmenter
from app.modules.clothing_appearance.sheet_matcher import SuppliedSheetMatcher

logger = logging.getLogger(__name__)

APPEARANCE_CACHE_VERSION = "v1_yolo8seg_multicue"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rgb_to_hex(rgb: list[int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        max(0, min(255, int(rgb[0]))),
        max(0, min(255, int(rgb[1]))),
        max(0, min(255, int(rgb[2]))),
    )


def _color_name(rgb: list[int]) -> str:
    r, g, b = rgb
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = max(r, g, b) - min(r, g, b)
    if lum < 50:
        return "black / very dark"
    if lum > 205 and sat < 32:
        return "white / off-white"
    if sat < 28:
        return "charcoal grey" if lum < 115 else "light grey"
    if r >= g and r >= b:
        if g > 130 and b < 110:
            return "tan / beige"
        return "brown" if lum < 130 else "red / warm"
    if g >= r and g >= b:
        return "olive / green"
    return "navy / dark blue" if lum < 110 else "blue"


def _masked_colors_and_pattern(
    bgr_region: np.ndarray, mask_region: np.ndarray
) -> tuple[list[int], list[int] | None, str]:
    """Extract dominant RGB, optional secondary RGB, and texture/pattern inside mask."""
    fg = mask_region > 127
    fg_pixels_bgr = bgr_region[fg]
    if len(fg_pixels_bgr) < 16:
        fg_pixels_bgr = bgr_region.reshape(-1, 3)

    if len(fg_pixels_bgr) == 0:
        return [128, 128, 128], None, "uncertain"

    rgb_pixels = fg_pixels_bgr[:, ::-1].astype(np.float32)
    primary_rgb = np.median(rgb_pixels, axis=0).astype(int).tolist()

    # Check color spread for secondary color / stripe/plaid pattern
    dists = np.linalg.norm(rgb_pixels - np.array(primary_rgb, dtype=np.float32), axis=1)
    std_dist = float(np.std(dists))
    secondary_rgb: list[int] | None = None
    if std_dist > 28.0:
        far_pixels = rgb_pixels[dists > np.percentile(dists, 70)]
        if len(far_pixels) >= 8:
            secondary_rgb = np.median(far_pixels, axis=0).astype(int).tolist()

    gray = cv2.cvtColor(bgr_region, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if std_dist > 34.0 and lap_var > 220.0:
        pattern = "striped_or_patterned"
    elif lap_var > 120.0:
        pattern = "textured"
    else:
        pattern = "solid"

    return primary_rgb, secondary_rgb, pattern


def _detect_visible_skin_rgb(bgr_crop: np.ndarray, mask: np.ndarray) -> tuple[list[int] | None, float]:
    """Estimate skin tone only when sufficient bare skin pixels are present in foreground."""
    fg = mask > 127
    if np.count_nonzero(fg) < 50:
        return None, 0.0
    ycrcb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2YCrCb)
    # Conservative skin range in YCrCb
    skin_mask = (
        fg
        & (ycrcb[:, :, 0] > 60)
        & (ycrcb[:, :, 1] >= 133)
        & (ycrcb[:, :, 1] <= 173)
        & (ycrcb[:, :, 2] >= 77)
        & (ycrcb[:, :, 2] <= 127)
    )
    skin_ratio = float(np.count_nonzero(skin_mask)) / float(np.count_nonzero(fg))
    if skin_ratio < 0.06 or np.count_nonzero(skin_mask) < 40:
        return None, 0.0
    skin_bgr = bgr_crop[skin_mask]
    skin_rgb = np.median(skin_bgr[:, ::-1], axis=0).astype(int).tolist()
    return skin_rgb, round(min(0.9, 0.45 + skin_ratio * 2.0), 4)


class AppearanceAnalyzer:
    """Extracts segmented appearance profiles, matches supplied sheets, and maps to R15."""

    def __init__(
        self,
        segmenter: ForegroundSegmenter,
        embedder: AppearanceEmbedder | None = None,
    ) -> None:
        self.segmenter = segmenter
        self.embedder = embedder or AppearanceEmbedder()

    def run(
        self,
        project_id: str,
        characters_dir: Path,
        supplied_zip_path: Path | None = None,
    ) -> CharacterAppearanceReport:
        db_path = characters_dir / "character_database.json"
        tracks_path = characters_dir / "character_tracks.json"
        audit_path = characters_dir / "identity_merge_audit.json"

        if not db_path.exists() or not tracks_path.exists():
            raise FileNotFoundError("Phase 2A outputs (character_database.json / character_tracks.json) not found")

        # 1. Record Phase 2A hashes BEFORE processing (strictly read-only guarantee)
        phase2a_files = [p for p in (db_path, tracks_path, audit_path) if p.exists()]
        hashes_before = {p.name: _sha256(p) for p in phase2a_files}

        db = CharacterDatabase.model_validate_json(db_path.read_text(encoding="utf-8"))

        refs_dir = characters_dir / "character_references"
        supplied_dir = refs_dir / "supplied_sheets"
        app_dir = characters_dir / "appearance_analysis"
        cache_dir = app_dir / "_cache"
        masks_dir = app_dir / "masks"
        for d in (refs_dir, supplied_dir, app_dir, cache_dir, masks_dir):
            d.mkdir(parents=True, exist_ok=True)

        matcher = SuppliedSheetMatcher(embedder=self.embedder)
        sheets_indexed = matcher.index_zip(supplied_zip_path, supplied_dir)

        profiles: list[CharacterAppearanceProfile] = []
        mappings: list[RobloxR15AssetMapping] = []

        for rec in db.characters:
            cache_file = cache_dir / f"{rec.character_id}.json"
            profile: CharacterAppearanceProfile | None = None
            if cache_file.exists():
                try:
                    cached = CharacterAppearanceProfile.model_validate_json(cache_file.read_text(encoding="utf-8"))
                    if cached.cache_version == APPEARANCE_CACHE_VERSION:
                        # Re-evaluate supplied sheet match if ZIP was supplied
                        profile = cached
                except Exception:
                    profile = None

            if profile is None:
                profile = self._analyze_character(rec, matcher, masks_dir, refs_dir)
                cache_file.write_text(profile.model_dump_json(indent=2), encoding="utf-8")

            profiles.append(profile)
            mappings.append(self._map_to_r15(profile))

        profiles_path = app_dir / "character_appearance_profiles.json"
        profiles_path.write_text(
            json.dumps([p.model_dump() for p in profiles], indent=2),
            encoding="utf-8",
        )

        mapping_path = app_dir / "character_asset_mapping.json"
        mapping_path.write_text(
            json.dumps([m.model_dump() for m in mappings], indent=2),
            encoding="utf-8",
        )

        html_path = app_dir / "character_appearance_report.html"
        report_json_path = app_dir / "character_appearance_report.json"

        # 2. Verify Phase 2A hashes AFTER processing
        hashes_after = {p.name: _sha256(p) for p in phase2a_files}
        hashes_verified = hashes_before == hashes_after
        if not hashes_verified:
            raise RuntimeError("Phase 2A read-only integrity check failed: file hashes changed!")

        matched_count = sum(1 for p in profiles if p.reference_source == "supplied_sheet")
        report = CharacterAppearanceReport(
            project_id=project_id,
            phase2a_hashes_verified=hashes_verified,
            phase2a_hashes_before=hashes_before,
            phase2a_hashes_after=hashes_after,
            supplied_zip_path=str(supplied_zip_path) if supplied_zip_path and supplied_zip_path.exists() else None,
            supplied_sheets_indexed=sheets_indexed,
            total_profiles=len(profiles),
            supplied_sheet_matches_count=matched_count,
            video_derived_count=len(profiles) - matched_count,
            profiles_path=str(profiles_path),
            asset_mapping_path=str(mapping_path),
            html_report_path=str(html_path),
            model_info={
                "segmenter": "Ultralytics YOLOv8n-seg (CPU) + GrabCut/Ellipse fallback",
                "sheet_matcher": "Multi-cue MobileNetV3-Large + Hair/Clothing gating",
                "cache_version": APPEARANCE_CACHE_VERSION,
            },
        )

        self._generate_html_report(report, profiles, mappings, html_path)
        report_json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        logger.info(
            "Phase 2B complete: %d profiles (%d sheet-matched, %d video-derived), hashes_verified=%s",
            len(profiles),
            matched_count,
            len(profiles) - matched_count,
            hashes_verified,
        )
        return report

    def _analyze_character(
        self,
        rec: CharacterRecord,
        matcher: SuppliedSheetMatcher,
        masks_dir: Path,
        refs_dir: Path,
    ) -> CharacterAppearanceProfile:
        crop_paths = [Path(p) for p in rec.crop_paths if Path(p).exists()]
        if not crop_paths and rec.representative_crop_path and Path(rec.representative_crop_path).exists():
            crop_paths = [Path(rec.representative_crop_path)]

        # Pick up to 5 evenly spaced crops with preference for larger crops
        step = max(1, len(crop_paths) // 5)
        selected_crops = crop_paths[::step][:5]

        mask_paths: list[str] = []
        hair_rgbs: list[list[int]] = []
        upper_rgbs: list[list[int]] = []
        upper_secs: list[list[int]] = []
        upper_patterns: list[str] = []
        lower_rgbs: list[list[int]] = []
        lower_secs: list[list[int]] = []
        lower_patterns: list[str] = []
        skin_rgbs: list[list[int]] = []
        skin_confs: list[float] = []
        aspect_ratios: list[float] = []
        lower_width_ratios: list[float] = []
        appearances: list[CropAppearance] = []
        crop_mask_pairs: list[tuple[Path, Path]] = []

        for idx, cp in enumerate(selected_crops):
            bgr = cv2.imread(str(cp))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            aspect_ratios.append(w / max(1.0, float(h)))

            mask, _ = self.segmenter.segment_crop(bgr)
            m_path = masks_dir / f"{rec.character_id}_mask_{idx:02d}.png"
            cv2.imwrite(str(m_path), mask)
            mask_paths.append(str(m_path))
            crop_mask_pairs.append((cp, m_path))

            # Hair (2%..22%), Upper (22%..55%), Lower (55%..92%)
            h1, h2 = int(h * 0.02), max(int(h * 0.02) + 2, int(h * 0.22))
            u1, u2 = int(h * 0.22), max(int(h * 0.22) + 2, int(h * 0.55))
            l1, l2 = int(h * 0.55), max(int(h * 0.55) + 2, int(h * 0.92))

            h_rgb, _, _ = _masked_colors_and_pattern(bgr[h1:h2, :], mask[h1:h2, :])
            u_rgb, u_sec, u_pat = _masked_colors_and_pattern(bgr[u1:u2, :], mask[u1:u2, :])
            l_rgb, l_sec, l_pat = _masked_colors_and_pattern(bgr[l1:l2, :], mask[l1:l2, :])

            hair_rgbs.append(h_rgb)
            upper_rgbs.append(u_rgb)
            if u_sec:
                upper_secs.append(u_sec)
            upper_patterns.append(u_pat)
            lower_rgbs.append(l_rgb)
            if l_sec:
                lower_secs.append(l_sec)
            lower_patterns.append(l_pat)

            # Skirt vs pants silhouette heuristic: ratio of foreground width in lower band vs upper band
            u_cols = np.where((mask[u1:u2, :] > 127).any(axis=0))[0]
            l_cols = np.where((mask[l1:l2, :] > 127).any(axis=0))[0]
            if len(u_cols) > 0 and len(l_cols) > 0:
                u_w = float(u_cols[-1] - u_cols[0] + 1)
                l_w = float(l_cols[-1] - l_cols[0] + 1)
                lower_width_ratios.append(l_w / max(1.0, u_w))

            s_rgb, s_conf = _detect_visible_skin_rgb(bgr, mask)
            if s_rgb is not None:
                skin_rgbs.append(s_rgb)
                skin_confs.append(s_conf)

            appearances.append(self.embedder.extract(bgr))

        # Aggregate colors
        med_hair = np.median(hair_rgbs, axis=0).astype(int).tolist() if hair_rgbs else [80, 80, 80]
        med_upper = np.median(upper_rgbs, axis=0).astype(int).tolist() if upper_rgbs else [80, 80, 80]
        med_lower = np.median(lower_rgbs, axis=0).astype(int).tolist() if lower_rgbs else [80, 80, 80]
        med_u_sec = np.median(upper_secs, axis=0).astype(int).tolist() if upper_secs else None
        med_l_sec = np.median(lower_secs, axis=0).astype(int).tolist() if lower_secs else None
        u_pattern = max(set(upper_patterns), key=upper_patterns.count) if upper_patterns else "uncertain"
        l_pattern = max(set(lower_patterns), key=lower_patterns.count) if lower_patterns else "uncertain"

        # Garment silhouette classification
        mean_lw_ratio = float(np.mean(lower_width_ratios)) if lower_width_ratios else 0.85
        lower_type = "skirt_or_wide_lower" if mean_lw_ratio >= 0.96 else "pants_or_fitted_lower"

        # Views & unresolved details
        observable_views = ["overhead_or_rear_body"] if rec.face_visible_frames == 0 else ["front_body", "face_visible"]
        unresolved: list[str] = []
        if rec.face_visible_frames == 0:
            unresolved.append("Facial features and expression are unobservable (no clear frontal face frames).")

        if skin_rgbs:
            med_skin = np.median(skin_rgbs, axis=0).astype(int).tolist()
            skin_attr = ObservedAttribute(
                value=f"visible skin tone ({_color_name(med_skin)})",
                observability="medium",
                confidence=round(float(np.mean(skin_confs)), 4),
                rgb=med_skin,
                hex_color=_rgb_to_hex(med_skin),
            )
        else:
            skin_attr = ObservedAttribute(
                value="unobservable",
                observability="unobservable",
                confidence=0.0,
                notes="Insufficient bare skin pixels visible in overhead/clothed crops; not fabricated.",
            )
            unresolved.append("Skin tone is unobservable from available crops.")

        hair_color_name = _color_name(med_hair)
        hair_attr = ObservedAttribute(
            value=f"{hair_color_name} hair/head region",
            observability="medium" if rec.face_visible_frames == 0 else "high",
            confidence=0.68 if rec.face_visible_frames == 0 else 0.82,
            rgb=med_hair,
            hex_color=_rgb_to_hex(med_hair),
            notes="Exact front hairline/parting uncertain from overhead angle." if rec.face_visible_frames == 0 else None,
        )
        if rec.face_visible_frames == 0:
            unresolved.append("Front hairstyle / bangs detail uncertain due to overhead camera angle.")

        # Headwear / accessory check (light tan/white cap vs hair)
        accessories: list[ObservedAttribute] = []
        if med_hair[0] > 140 and med_hair[1] > 125 and med_hair[2] < 130:
            accessories.append(
                ObservedAttribute(
                    value="possible light tan hat/cap or blonde hair",
                    observability="low",
                    confidence=0.55,
                    rgb=med_hair,
                    hex_color=_rgb_to_hex(med_hair),
                    notes="Head region shows warm tan/light tone; verify visually in appearance sheet.",
                )
            )
        else:
            unresolved.append("Small accessories (glasses, jewelry, footwear details) are low-resolution/unconfirmed.")

        # Supplied sheet matching
        if appearances:
            mean_app = CropAppearance(
                deep_embedding=np.mean([a.deep_embedding for a in appearances], axis=0),
                hair_hist=np.mean([a.hair_hist for a in appearances], axis=0),
                upper_hist=np.mean([a.upper_hist for a in appearances], axis=0),
                lower_hist=np.mean([a.lower_hist for a in appearances], axis=0),
                upper_texture=np.mean([a.upper_texture for a in appearances], axis=0),
                lower_texture=np.mean([a.lower_texture for a in appearances], axis=0),
                silhouette_profile=np.mean([a.silhouette_profile for a in appearances], axis=0),
                aspect_ratio=float(np.mean(aspect_ratios)) if aspect_ratios else 0.4,
                dominant_hair_rgb=med_hair,
                dominant_upper_rgb=med_upper,
                dominant_lower_rgb=med_lower,
                face_visible=rec.face_visible_frames > 0,
            )
            sheet_match = matcher.match(mean_app)
        else:
            sheet_match = matcher.match(
                CropAppearance(
                    deep_embedding=np.zeros(960, dtype=np.float32),
                    hair_hist=np.zeros(256, dtype=np.float32),
                    upper_hist=np.zeros(256, dtype=np.float32),
                    lower_hist=np.zeros(256, dtype=np.float32),
                    upper_texture=np.zeros(12, dtype=np.float32),
                    lower_texture=np.zeros(12, dtype=np.float32),
                    silhouette_profile=np.zeros(8, dtype=np.float32),
                    aspect_ratio=0.4,
                    dominant_hair_rgb=med_hair,
                    dominant_upper_rgb=med_upper,
                    dominant_lower_rgb=med_lower,
                    face_visible=False,
                )
            )

        ref_source = "supplied_sheet" if sheet_match.matched else "video_crops"
        app_conf = round(
            min(0.92, 0.55 + 0.06 * len(selected_crops) + (0.10 if rec.face_visible_frames > 0 else 0.0)),
            4,
        )

        sheet_png = refs_dir / f"{rec.character_id}_appearance_sheet.png"
        if crop_mask_pairs:
            self._generate_appearance_sheet(
                rec.character_id,
                crop_mask_pairs,
                med_hair,
                med_upper,
                med_lower,
                sheet_match.sheet_path if sheet_match.matched else None,
                sheet_png,
            )

        mean_ar = round(float(np.mean(aspect_ratios)), 4) if aspect_ratios else 0.40
        return CharacterAppearanceProfile(
            character_id=rec.character_id,
            identity_status=rec.identity_status,
            identity_confidence=rec.mean_match_confidence,
            appearance_confidence=app_conf,
            reference_source=ref_source,
            supplied_sheet_match=sheet_match,
            observable_views=observable_views,
            hair=hair_attr,
            skin_appearance=skin_attr,
            upper_clothing=ClothingGarment(
                garment_type="top/shirt",
                primary_color_name=_color_name(med_upper),
                primary_rgb=med_upper,
                primary_hex=_rgb_to_hex(med_upper),
                secondary_color_name=_color_name(med_u_sec) if med_u_sec else None,
                secondary_rgb=med_u_sec,
                pattern=u_pattern,
                observability="high",
                confidence=0.82,
            ),
            lower_clothing=ClothingGarment(
                garment_type=lower_type,
                primary_color_name=_color_name(med_lower),
                primary_rgb=med_lower,
                primary_hex=_rgb_to_hex(med_lower),
                secondary_color_name=_color_name(med_l_sec) if med_l_sec else None,
                secondary_rgb=med_l_sec,
                pattern=l_pattern,
                observability="high",
                confidence=0.80,
            ),
            accessories_and_headwear=accessories,
            body_proportions={
                "mean_bbox_aspect_ratio": mean_ar,
                "lower_to_upper_width_ratio": round(mean_lw_ratio, 3),
                "silhouette_hint": "flared_lower" if mean_lw_ratio >= 0.96 else "straight_lower",
            },
            unresolved_details=unresolved,
            appearance_sheet_path=str(sheet_png) if sheet_png.exists() else None,
            mask_paths=mask_paths,
            cache_version=APPEARANCE_CACHE_VERSION,
        )

    @staticmethod
    def _map_to_r15(profile: CharacterAppearanceProfile) -> RobloxR15AssetMapping:
        ar = float(profile.body_proportions.get("mean_bbox_aspect_ratio", 0.40))
        width_scale = round(float(np.clip(0.85 + (ar - 0.35) * 0.8, 0.80, 1.15)), 3)

        skin_placeholder = profile.skin_appearance.rgb is None
        skin_rgb = profile.skin_appearance.rgb or [215, 180, 150]

        headwear = None
        if profile.accessories_and_headwear:
            acc = profile.accessories_and_headwear[0]
            headwear = {
                "type": acc.value,
                "rgb": acc.rgb,
                "attachment": "HatAttachment",
                "confidence": acc.confidence,
            }

        notes = list(profile.unresolved_details)
        if skin_placeholder:
            notes.append("Neutral skin placeholder used for R15 BodyColors because skin was unobservable.")

        return RobloxR15AssetMapping(
            character_id=profile.character_id,
            reference_source=profile.reference_source,
            r15_scales={
                "BodyHeightScale": 1.0,
                "BodyWidthScale": width_scale,
                "BodyDepthScale": width_scale,
                "HeadScale": 1.0,
            },
            body_colors_rgb={
                "HeadColor3": skin_rgb,
                "LeftArmColor3": skin_rgb,
                "RightArmColor3": skin_rgb,
                "UpperTorsoColor3": profile.upper_clothing.primary_rgb,
                "LowerTorsoColor3": profile.lower_clothing.primary_rgb,
                "LeftLegColor3": profile.lower_clothing.primary_rgb,
                "RightLegColor3": profile.lower_clothing.primary_rgb,
            },
            skin_is_placeholder=skin_placeholder,
            hair_accessory_spec={
                "color_name": profile.hair.value,
                "rgb": profile.hair.rgb,
                "hex": profile.hair.hex_color,
                "attachment": "HairAttachment",
            },
            headwear_accessory_spec=headwear,
            shirt_template_spec={
                "garment_type": profile.upper_clothing.garment_type,
                "primary_rgb": profile.upper_clothing.primary_rgb,
                "secondary_rgb": profile.upper_clothing.secondary_rgb,
                "pattern": profile.upper_clothing.pattern,
            },
            pants_template_spec={
                "garment_type": profile.lower_clothing.garment_type,
                "primary_rgb": profile.lower_clothing.primary_rgb,
                "secondary_rgb": profile.lower_clothing.secondary_rgb,
                "pattern": profile.lower_clothing.pattern,
            },
            material_hints={
                "UpperClothing": "Fabric",
                "LowerClothing": "Fabric",
                "Skin": "SmoothPlastic",
            },
            notes=notes,
        )

    @staticmethod
    def _generate_appearance_sheet(
        character_id: str,
        crop_mask_pairs: list[tuple[Path, Path]],
        hair_rgb: list[int],
        upper_rgb: list[int],
        lower_rgb: list[int],
        matched_sheet_path: str | None,
        out_path: Path,
    ) -> None:
        cell_w, cell_h = 130, 190
        pad = 10
        cols = min(4, len(crop_mask_pairs))
        width = max(600, cols * (cell_w + pad) + pad + 180)
        height = 2 * cell_h + 3 * pad + 60
        sheet = Image.new("RGB", (width, height), color=(15, 23, 42))
        draw = ImageDraw.Draw(sheet)

        draw.text((pad, 8), f"{character_id} — Appearance & Segmentation Sheet", fill=(248, 250, 252))

        for i, (cp, mp) in enumerate(crop_mask_pairs[:cols]):
            x = pad + i * (cell_w + pad)
            with Image.open(cp) as im:
                im_rgb = im.convert("RGB")
                im_rgb.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
                sheet.paste(im_rgb, (x, 36))
            with Image.open(mp) as mk:
                mk_rgb = mk.convert("RGB")
                mk_rgb.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
                sheet.paste(mk_rgb, (x, 36 + cell_h + pad))

        sx = cols * (cell_w + pad) + 20
        draw.text((sx, 36), "Extracted Palette:", fill=(203, 213, 225))
        for idx, (label, rgb) in enumerate([("Hair", hair_rgb), ("Upper", upper_rgb), ("Lower", lower_rgb)]):
            sy = 64 + idx * 42
            draw.rectangle([sx, sy, sx + 28, sy + 28], fill=tuple(rgb), outline=(148, 163, 184))
            draw.text((sx + 36, sy + 6), f"{label}: {_rgb_to_hex(rgb)}", fill=(226, 232, 240))

        if matched_sheet_path and Path(matched_sheet_path).exists():
            draw.text((sx, 200), "Matched Sheet:", fill=(110, 231, 183))
            with Image.open(matched_sheet_path) as sm:
                sm_rgb = sm.convert("RGB")
                sm_rgb.thumbnail((140, 160), Image.Resampling.LANCZOS)
                sheet.paste(sm_rgb, (sx, 222))
        else:
            draw.text((sx, 200), "Ref: Video Crops", fill=(253, 224, 71))

        sheet.save(out_path, format="PNG")

    @staticmethod
    def _generate_html_report(
        report: CharacterAppearanceReport,
        profiles: list[CharacterAppearanceProfile],
        mappings: list[RobloxR15AssetMapping],
        out_path: Path,
    ) -> None:
        map_by_id = {m.character_id: m for m in mappings}
        cards: list[str] = []
        for p in profiles:
            m = map_by_id[p.character_id]
            sheet_rel = f"../character_references/{Path(p.appearance_sheet_path).name}" if p.appearance_sheet_path else ""
            sm = p.supplied_sheet_match
            sm_text = (
                f"MATCHED: {sm.sheet_name} (overall={sm.overall_similarity:.3f})"
                if sm.matched
                else (sm.mismatch_reason or "No sheet matched")
            )
            unres_html = "".join(f"<li>{html.escape(u)}</li>" for u in p.unresolved_details) or "<li>None</li>"

            cards.append(
                f"""
                <div class="card">
                  <div class="head">
                    <span>{html.escape(p.character_id)} ({html.escape(p.identity_status)})</span>
                    <span>id_conf={p.identity_confidence:.3f} | app_conf={p.appearance_confidence:.3f} | src={html.escape(p.reference_source)}</span>
                  </div>
                  <div class="body">
                    <img src="{html.escape(sheet_rel)}" class="sheet-img" />
                    <div class="info">
                      <div><b>Hair:</b> {html.escape(p.hair.value)} ({html.escape(p.hair.hex_color or '-')})</div>
                      <div><b>Skin:</b> {html.escape(p.skin_appearance.value)} ({p.skin_appearance.observability})</div>
                      <div><b>Upper:</b> {html.escape(p.upper_clothing.primary_color_name)} {html.escape(p.upper_clothing.garment_type)} [{html.escape(p.upper_clothing.pattern)}]</div>
                      <div><b>Lower:</b> {html.escape(p.lower_clothing.primary_color_name)} {html.escape(p.lower_clothing.garment_type)} [{html.escape(p.lower_clothing.pattern)}]</div>
                      <div><b>R15 WidthScale:</b> {m.r15_scales['BodyWidthScale']} | <b>SkinPlaceholder:</b> {m.skin_is_placeholder}</div>
                      <div class="mismatch"><b>Supplied Sheet Check:</b> {html.escape(sm_text)}</div>
                      <div><b>Unresolved Details:</b><ul>{unres_html}</ul></div>
                    </div>
                  </div>
                </div>
                """
            )

        doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Phase 2B — Character Appearance &amp; R15 Mapping Report ({html.escape(report.project_id)})</title>
  <style>
    body {{ font-family: system-ui, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 24px; }}
    .summary {{ display: flex; gap: 14px; flex-wrap: wrap; margin: 16px 0 24px; }}
    .stat {{ background: #1e293b; padding: 12px 16px; border-radius: 8px; border: 1px solid #334155; }}
    .stat .val {{ font-size: 20px; font-weight: 700; color: #38bdf8; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; margin-bottom: 16px; }}
    .head {{ display: flex; justify-content: space-between; font-weight: 700; margin-bottom: 10px; color: #f8fafc; }}
    .body {{ display: flex; gap: 16px; align-items: flex-start; flex-wrap: wrap; }}
    .sheet-img {{ max-width: 480px; border-radius: 6px; border: 1px solid #334155; }}
    .info {{ font-size: 13px; line-height: 1.55; flex: 1; min-width: 280px; }}
    .mismatch {{ margin: 6px 0; padding: 6px 8px; background: #172554; border-left: 3px solid #60a5fa; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>Phase 2B — Character Appearance &amp; Roblox R15 Mapping Report</h1>
  <p>Project: <code>{html.escape(report.project_id)}</code> | Phase 2A Hashes Verified: <b>{report.phase2a_hashes_verified}</b></p>
  <div class="summary">
    <div class="stat"><div>Total Profiles</div><div class="val">{report.total_profiles}</div></div>
    <div class="stat"><div>Supplied Sheets Indexed</div><div class="val">{report.supplied_sheets_indexed}</div></div>
    <div class="stat"><div>Sheet Matches</div><div class="val">{report.supplied_sheet_matches_count}</div></div>
    <div class="stat"><div>Video-Derived</div><div class="val">{report.video_derived_count}</div></div>
  </div>
  {''.join(cards)}
</body>
</html>
"""
        out_path.write_text(doc, encoding="utf-8")
