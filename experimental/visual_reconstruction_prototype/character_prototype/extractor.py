"""Data-driven garment boundary detection, proportion estimation, and foreground-masked textures."""

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def estimate_character_proportions(crop_paths: list[Path], mask_paths: list[Path]) -> dict[str, float]:
    """Measure foreground silhouette widths & segment ratios across multiple frames."""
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
        raise ValueError("No valid foreground masks available")

    mean_ar = float(np.median(aspect_ratios))
    mean_sh = float(np.median(shoulder_widths))
    mean_hip = float(np.median(hip_widths))
    mean_head = float(np.median(head_widths))

    return {
        "BodyHeightScale": round(float(np.clip(1.0 + (0.40 - mean_ar) * 0.35, 0.90, 1.12)), 3),
        "BodyWidthScale": round(float(np.clip(0.80 + (mean_sh - 0.28) * 1.4, 0.78, 1.15)), 3),
        "BodyDepthScale": round(float(np.clip((0.80 + (mean_sh - 0.28) * 1.4) * 0.92, 0.75, 1.10)), 3),
        "HeadScale": round(float(np.clip(0.92 + (mean_head - 0.18) * 0.8, 0.88, 1.10)), 3),
        "measured_shoulder_to_height": round(mean_sh, 4),
        "measured_hip_to_height": round(mean_hip, 4),
    }


def _find_garment_split_rows(fg_bgr: np.ndarray, fg_mask: np.ndarray) -> tuple[float, float, float]:
    """
    Detect actual head->upper, upper->lower (waistband), and lower->legs row fractions
    from foreground-masked color/luminance transitions instead of fixed vertical bands.
    """
    fh, _ = fg_bgr.shape[:2]
    row_lum = np.zeros(fh, dtype=np.float32)
    row_blue_dom = np.zeros(fh, dtype=np.float32)
    row_width = np.zeros(fh, dtype=np.float32)

    for r in range(fh):
        cols = np.where(fg_mask[r] > 127)[0]
        if len(cols) == 0:
            continue
        pix = fg_bgr[r, cols].astype(np.float32)  # BGR
        row_lum[r] = float(np.mean(pix))
        # Blue-slate top has B > R; hair/legs are darker or warmer (R > B)
        row_blue_dom[r] = float(np.mean(pix[:, 0] - pix[:, 2]))
        row_width[r] = float(len(cols))

    # 1. Head->Upper boundary: where blue-slate top begins (between 14% and 32%)
    head_end = 0.21
    for r in range(int(fh * 0.14), int(fh * 0.32)):
        if row_blue_dom[r] > 4.0 and row_width[r] > np.max(row_width) * 0.45:
            head_end = r / fh
            break

    # 2. Upper->Lower boundary (waistband): peak luminance or sharp drop in blue_dom between 38% and 60%
    waist_y = 0.48
    search_a, search_b = int(fh * 0.38), int(fh * 0.60)
    if search_b > search_a + 2:
        # Look for bright waistband / cream skirt start
        grad = np.diff(row_lum[search_a:search_b])
        if len(grad) > 0:
            waist_y = (search_a + int(np.argmax(grad))) / fh

    # 3. Skirt->Legs boundary: width narrows sharply between 65% and 84%
    skirt_end = 0.75
    s_a, s_b = int(fh * 0.65), int(fh * 0.84)
    if s_b > s_a + 2:
        w_grad = np.diff(row_width[s_a:s_b])
        if len(w_grad) > 0:
            skirt_end = (s_a + int(np.argmin(w_grad))) / fh

    return round(head_end, 3), round(waist_y, 3), round(skirt_end, 3)


def extract_clothing_and_appearance_textures(
    crop_paths: list[Path],
    mask_paths: list[Path],
    out_dir: Path,
) -> dict[str, Any]:
    """Extract foreground-masked UV textures using data-driven garment boundaries."""
    out_dir.mkdir(parents=True, exist_ok=True)

    upper_patches: list[np.ndarray] = []
    lower_patches: list[np.ndarray] = []
    hair_rgbs: list[list[int]] = []
    skin_rgbs: list[list[int]] = []
    shoe_rgbs: list[list[int]] = []
    split_records: list[tuple[float, float, float]] = []

    for cp, mp in zip(crop_paths, mask_paths):
        bgr = cv2.imread(str(cp))
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if bgr is None or mask is None:
            continue
        if mask.shape[:2] != bgr.shape[:2]:
            mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

        ys, xs = np.where(mask > 127)
        if len(ys) < 100:
            continue
        y1, y2 = int(ys.min()), int(ys.max())
        x1, x2 = int(xs.min()), int(xs.max())
        fg_bgr = bgr[y1 : y2 + 1, x1 : x2 + 1]
        fg_mask = mask[y1 : y2 + 1, x1 : x2 + 1]
        fh, fw = fg_bgr.shape[:2]

        head_end, waist_y, skirt_end = _find_garment_split_rows(fg_bgr, fg_mask)
        split_records.append((head_end, waist_y, skirt_end))

        # Hair (inside mask, 2% .. head_end)
        hm = fg_mask[int(fh * 0.02) : int(fh * head_end), :] > 127
        hb = fg_bgr[int(fh * 0.02) : int(fh * head_end), :]
        if np.count_nonzero(hm) > 15:
            hair_rgbs.append(np.median(hb[hm][:, ::-1], axis=0).astype(int).tolist())

        # Upper garment (inside mask, head_end .. waist_y) -> sample clean interior columns per row
        u_rows = []
        for r in range(int(fh * (head_end + 0.03)), int(fh * (waist_y - 0.02))):
            cols = np.where(fg_mask[r] > 127)[0]
            if len(cols) >= 8:
                c0 = cols[int(len(cols) * 0.20)]
                c1 = cols[int(len(cols) * 0.80)]
                if c1 > c0 + 4:
                    u_rows.append(cv2.resize(fg_bgr[r : r + 1, c0:c1], (128, 1), interpolation=cv2.INTER_LINEAR))
        if len(u_rows) >= 6:
            upper_patches.append(cv2.resize(np.vstack(u_rows), (256, 256), interpolation=cv2.INTER_CUBIC))

        # Lower garment / striped skirt (inside mask, waist_y .. skirt_end) -> preserves cream & dark vertical stripes!
        l_rows = []
        for r in range(int(fh * (waist_y + 0.02)), int(fh * (skirt_end - 0.02))):
            cols = np.where(fg_mask[r] > 127)[0]
            if len(cols) >= 10:
                c0 = cols[int(len(cols) * 0.14)]
                c1 = cols[int(len(cols) * 0.86)]
                if c1 > c0 + 6:
                    l_rows.append(cv2.resize(fg_bgr[r : r + 1, c0:c1], (128, 1), interpolation=cv2.INTER_LINEAR))
        if len(l_rows) >= 6:
            skirt_raw = np.vstack(l_rows)
            # Mild white-balance/exposure lift so indoor dimness doesn't crush cream stripes into dark grey
            skirt_hsv = cv2.cvtColor(skirt_raw, cv2.COLOR_BGR2HSV).astype(np.float32)
            skirt_hsv[:, :, 2] = np.clip(skirt_hsv[:, :, 2] * 1.38 + 14.0, 0, 255)
            skirt_lifted = cv2.cvtColor(skirt_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            skirt_tiled = np.hstack([skirt_lifted, cv2.flip(skirt_lifted, 1)])
            lower_patches.append(cv2.resize(skirt_tiled, (256, 256), interpolation=cv2.INTER_CUBIC))

        # Bare legs skin tone (skirt_end .. 90%)
        leg_b = fg_bgr[int(fh * skirt_end) : int(fh * 0.90), :]
        leg_m = fg_mask[int(fh * skirt_end) : int(fh * 0.90), :] > 127
        if np.count_nonzero(leg_m) > 20:
            ycrcb = cv2.cvtColor(leg_b, cv2.COLOR_BGR2YCrCb)
            sm = leg_m & (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173) & (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127)
            if np.count_nonzero(sm) > 15:
                skin_rgbs.append(np.median(leg_b[sm][:, ::-1], axis=0).astype(int).tolist())

        # Shoes (91% .. 99%)
        sh_b = fg_bgr[int(fh * 0.91) : fh, :]
        sh_m = fg_mask[int(fh * 0.91) : fh, :] > 127
        if np.count_nonzero(sh_m) > 15:
            shoe_rgbs.append(np.median(sh_b[sh_m][:, ::-1], axis=0).astype(int).tolist())

    upper_tex_path = out_dir / "upper_garment_texture.png"
    lower_tex_path = out_dir / "lower_garment_texture.png"

    best_u = max(upper_patches, key=lambda im: cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    cv2.imwrite(str(upper_tex_path), best_u)
    upper_rgb = np.median(best_u[:, :, ::-1].reshape(-1, 3), axis=0).astype(int).tolist()

    best_l = max(lower_patches, key=lambda im: cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    cv2.imwrite(str(lower_tex_path), best_l)
    lower_rgb = np.median(best_l[:, :, ::-1].reshape(-1, 3), axis=0).astype(int).tolist()

    return {
        "upper_texture_path": str(upper_tex_path),
        "lower_texture_path": str(lower_tex_path),
        "hair_rgb": np.median(hair_rgbs, axis=0).astype(int).tolist() if hair_rgbs else [42, 32, 36],
        "skin_rgb": np.median(skin_rgbs, axis=0).astype(int).tolist() if skin_rgbs else [196, 152, 126],
        "skin_observed_from_video": bool(skin_rgbs),
        "upper_rgb": upper_rgb,
        "lower_rgb": lower_rgb,
        "shoe_rgb": np.median(shoe_rgbs, axis=0).astype(int).tolist() if shoe_rgbs else [35, 32, 34],
        "detected_garment_splits": {
            "median_head_end": round(float(np.median([s[0] for s in split_records])), 3),
            "median_waist_y": round(float(np.median([s[1] for s in split_records])), 3),
            "median_skirt_end": round(float(np.median([s[2] for s in split_records])), 3),
        },
    }
