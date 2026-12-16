"""Data-driven body proportion & multi-frame UV texture extractor for character prototype."""

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def estimate_character_proportions(crop_paths: list[Path], mask_paths: list[Path]) -> dict[str, float]:
    """
    Measure foreground silhouette widths & segment ratios across multiple frames
    to derive individualized R15 proportions (instead of hardcoded 1.0 scales).
    """
    head_widths: list[float] = []
    shoulder_widths: list[float] = []
    waist_widths: list[float] = []
    hip_widths: list[float] = []
    aspect_ratios: list[float] = []

    for cp, mp in zip(crop_paths, mask_paths):
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        ys, xs = np.where(mask > 127)
        if len(ys) < 100:
            continue
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())
        fg_h = max(1, y_max - y_min + 1)
        fg_w = max(1, x_max - x_min + 1)
        aspect_ratios.append(fg_w / fg_h)

        def _band_width(y0_frac: float, y1_frac: float) -> float:
            b1 = y_min + int(fg_h * y0_frac)
            b2 = max(b1 + 1, y_min + int(fg_h * y1_frac))
            band = mask[b1:b2, :] > 127
            cols = np.where(band.any(axis=0))[0]
            return float(cols[-1] - cols[0] + 1) / fg_h if len(cols) > 0 else 0.25

        head_widths.append(_band_width(0.03, 0.18))
        shoulder_widths.append(_band_width(0.20, 0.34))
        waist_widths.append(_band_width(0.42, 0.54))
        hip_widths.append(_band_width(0.55, 0.72))

    if not aspect_ratios:
        raise ValueError("No valid foreground masks available for proportion estimation")

    mean_ar = float(np.median(aspect_ratios))
    mean_sh = float(np.median(shoulder_widths))
    mean_hip = float(np.median(hip_widths))
    mean_head = float(np.median(head_widths))

    # Map measured silhouette ratios to Roblox R15 scale bounds
    width_scale = round(float(np.clip(0.80 + (mean_sh - 0.28) * 1.4, 0.78, 1.15)), 3)
    depth_scale = round(float(np.clip(width_scale * 0.92, 0.75, 1.10)), 3)
    height_scale = round(float(np.clip(1.0 + (0.40 - mean_ar) * 0.35, 0.90, 1.12)), 3)
    head_scale = round(float(np.clip(0.92 + (mean_head - 0.18) * 0.8, 0.88, 1.10)), 3)

    return {
        "BodyHeightScale": height_scale,
        "BodyWidthScale": width_scale,
        "BodyDepthScale": depth_scale,
        "HeadScale": head_scale,
        "measured_shoulder_to_height": round(mean_sh, 4),
        "measured_hip_to_height": round(mean_hip, 4),
        "measured_hip_to_shoulder": round(mean_hip / max(1e-4, mean_sh), 4),
    }


def extract_clothing_and_appearance_textures(
    crop_paths: list[Path],
    mask_paths: list[Path],
    out_dir: Path,
) -> dict[str, Any]:
    """
    Extract multi-frame foreground-masked UV textures for upper clothing,
    lower clothing (preserving stripes/patterns), hair color, and visible leg skin tone.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    upper_strips: list[np.ndarray] = []
    lower_strips: list[np.ndarray] = []
    hair_rgbs: list[list[int]] = []
    skin_rgbs: list[list[int]] = []
    shoe_rgbs: list[list[int]] = []

    for cp, mp in zip(crop_paths, mask_paths):
        bgr = cv2.imread(str(cp))
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if bgr is None or mask is None:
            continue
        ys, xs = np.where(mask > 127)
        if len(ys) < 100:
            continue
        y1, y2 = int(ys.min()), int(ys.max())
        x1, x2 = int(xs.min()), int(xs.max())
        fg_bgr = bgr[y1 : y2 + 1, x1 : x2 + 1]
        fg_mask = mask[y1 : y2 + 1, x1 : x2 + 1]
        fh, fw = fg_bgr.shape[:2]
        if fh < 40 or fw < 20:
            continue

        # Hair (top 4%-18%, center 30%-70%)
        hb = fg_bgr[int(fh * 0.04) : int(fh * 0.18), int(fw * 0.30) : int(fw * 0.70)]
        hm = fg_mask[int(fh * 0.04) : int(fh * 0.18), int(fw * 0.30) : int(fw * 0.70)] > 127
        if np.count_nonzero(hm) > 15:
            hair_rgbs.append(np.median(hb[hm][:, ::-1], axis=0).astype(int).tolist())

        # Upper clothing patch (26%-44%, center 32%-68% to avoid background bleed)
        ub = fg_bgr[int(fh * 0.26) : int(fh * 0.44), int(fw * 0.32) : int(fw * 0.68)]
        if ub.size > 0:
            upper_strips.append(cv2.resize(ub, (128, 128), interpolation=cv2.INTER_AREA))

        # Lower clothing / striped skirt patch (54%-72%, center 28%-72%)
        lb = fg_bgr[int(fh * 0.54) : int(fh * 0.72), int(fw * 0.28) : int(fw * 0.72)]
        if lb.size > 0:
            lower_strips.append(cv2.resize(lb, (128, 128), interpolation=cv2.INTER_AREA))

        # Lower legs / ankles (78%-90%) for visible bare skin tone
        leg_b = fg_bgr[int(fh * 0.78) : int(fh * 0.90), :]
        leg_m = fg_mask[int(fh * 0.78) : int(fh * 0.90), :] > 127
        if np.count_nonzero(leg_m) > 20:
            ycrcb = cv2.cvtColor(leg_b, cv2.COLOR_BGR2YCrCb)
            sm = leg_m & (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173) & (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127)
            if np.count_nonzero(sm) > 15:
                skin_rgbs.append(np.median(leg_b[sm][:, ::-1], axis=0).astype(int).tolist())

        # Shoes (91%-99%)
        sh_b = fg_bgr[int(fh * 0.91) : fh, :]
        sh_m = fg_mask[int(fh * 0.91) : fh, :] > 127
        if np.count_nonzero(sh_m) > 15:
            shoe_rgbs.append(np.median(sh_b[sh_m][:, ::-1], axis=0).astype(int).tolist())

    # Synthesize tiled 256x256 upper & lower garment textures from best/median crops
    upper_tex_path = out_dir / "upper_garment_texture.png"
    lower_tex_path = out_dir / "lower_garment_texture.png"

    if upper_strips:
        # Pick sharpest strip (highest Laplacian) and tile seamlessly
        best_u = max(upper_strips, key=lambda im: cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        u_tile = cv2.resize(best_u, (256, 256), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(upper_tex_path), u_tile)
        upper_rgb = np.median(best_u[:, :, ::-1].reshape(-1, 3), axis=0).astype(int).tolist()
    else:
        upper_rgb = [64, 72, 108]
        Image.new("RGB", (256, 256), tuple(upper_rgb)).save(upper_tex_path)

    if lower_strips:
        # Enhance contrast slightly on skirt stripes while preserving original colors
        best_l = max(lower_strips, key=lambda im: cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        l_tile = np.hstack([best_l, cv2.flip(best_l, 1)])
        l_tile = cv2.resize(l_tile, (256, 256), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(lower_tex_path), l_tile)
        lower_rgb = np.median(best_l[:, :, ::-1].reshape(-1, 3), axis=0).astype(int).tolist()
    else:
        lower_rgb = [135, 118, 105]
        Image.new("RGB", (256, 256), tuple(lower_rgb)).save(lower_tex_path)

    hair_rgb = np.median(hair_rgbs, axis=0).astype(int).tolist() if hair_rgbs else [42, 32, 36]
    skin_rgb = np.median(skin_rgbs, axis=0).astype(int).tolist() if skin_rgbs else [196, 152, 126]
    shoe_rgb = np.median(shoe_rgbs, axis=0).astype(int).tolist() if shoe_rgbs else [35, 32, 34]

    return {
        "upper_texture_path": str(upper_tex_path),
        "lower_texture_path": str(lower_tex_path),
        "hair_rgb": hair_rgb,
        "skin_rgb": skin_rgb,
        "skin_observed_from_video": bool(skin_rgbs),
        "upper_rgb": upper_rgb,
        "lower_rgb": lower_rgb,
        "shoe_rgb": shoe_rgb,
    }
