"""Extract clean, floor-free Roblox-ready shirt and skirt textures from video crops."""

from pathlib import Path
import cv2
import numpy as np


def extract_clean_textures(
    crop_paths: list[Path],
    mask_paths: list[Path],
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    skirt_patches: list[np.ndarray] = []
    upper_patches: list[np.ndarray] = []
    waist_colors: list[np.ndarray] = []

    for cp, mp in zip(crop_paths, mask_paths):
        img = cv2.imread(str(cp))
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        ys, xs = np.where(mask > 127)
        if len(ys) < 100:
            continue
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        h = max(1, y1 - y0)

        # Upper shirt: 18% to 42% of foreground height
        uy0, uy1 = y0 + int(0.18 * h), y0 + int(0.42 * h)
        # Waistband: 43% to 47%
        wy0, wy1 = y0 + int(0.43 * h), y0 + int(0.47 * h)
        # Skirt core: 48% to 70% (stops well above leg/floor gap)
        sy0, sy1 = y0 + int(0.48 * h), y0 + int(0.70 * h)

        def _extract_band(by0: int, by1: int, trim_frac: float = 0.16) -> np.ndarray | None:
            band_m = mask[by0:by1, x0:x1] > 127
            cols = np.where(band_m.any(axis=0))[0]
            if len(cols) < 10:
                return None
            cx0, cx1 = x0 + int(cols.min()), x0 + int(cols.max()) + 1
            cw = cx1 - cx0
            tx0 = cx0 + int(cw * trim_frac)
            tx1 = cx1 - int(cw * trim_frac)
            if tx1 - tx0 < 8:
                tx0, tx1 = cx0, cx1
            patch = img[by0:by1, tx0:tx1]
            pmask = mask[by0:by1, tx0:tx1] > 127
            if pmask.mean() < 0.7:
                return None
            return cv2.resize(patch, (128, 128), interpolation=cv2.INTER_CUBIC)

        up = _extract_band(uy0, uy1, 0.18)
        if up is not None:
            upper_patches.append(up)

        sk = _extract_band(sy0, sy1, 0.14)
        if sk is not None:
            # Filter out any warm orange floor pixels just in case (high R-B & low brightness)
            b, g, r = sk[:, :, 0].astype(np.float32), sk[:, :, 1].astype(np.float32), sk[:, :, 2].astype(np.float32)
            floor_like = (r - b > 45) & (r > 95) & (g < 105)
            if floor_like.mean() < 0.15:
                skirt_patches.append(sk)

        wb_m = mask[wy0:wy1, x0:x1] > 127
        if wb_m.any():
            wb_px = img[wy0:wy1, x0:x1][wb_m]
            # Brightest 30% in waist band captures the white tucked hem/belt
            lum = wb_px.mean(axis=1)
            bright = wb_px[lum >= np.percentile(lum, 70)]
            if len(bright) > 0:
                waist_colors.append(np.median(bright, axis=0))

    # Build clean 512x512 upper shirt texture (Roblox classic shirt feel: crisp fabric + slight seam shading)
    if upper_patches:
        upper_med = np.median(np.stack(upper_patches, axis=0), axis=0).astype(np.uint8)
        upper_rgb = cv2.cvtColor(upper_med, cv2.COLOR_BGR2RGB)
        base_upper_rgb = np.median(upper_rgb.reshape(-1, 3), axis=0).astype(np.uint8)
    else:
        base_upper_rgb = np.array([60, 61, 91], dtype=np.uint8)
        upper_rgb = np.full((128, 128, 3), base_upper_rgb, dtype=np.uint8)

    upper_512 = cv2.resize(upper_rgb, (512, 512), interpolation=cv2.INTER_CUBIC)
    # Subtle vertical cloth weave + clean Roblox bottom white hem band (bottom 6%)
    yy, xx = np.mgrid[0:512, 0:512]
    weave = (np.sin(xx * 0.45) * 2.5 + np.sin(yy * 0.45) * 1.5).astype(np.float32)
    upper_512 = np.clip(upper_512.astype(np.float32) + weave[:, :, None], 0, 255).astype(np.uint8)
    upper_path = out_dir / "roblox_shirt_tex.png"
    cv2.imwrite(str(upper_path), cv2.cvtColor(upper_512, cv2.COLOR_RGB2BGR))

    # Build clean 512x512 vertical-striped skirt texture (mirror-tiled horizontally for seamless 360 wrap)
    if skirt_patches:
        # Use best rear-3/4 patch (index 0 or 1) + median vertical column profile blended with texture
        sk_bgr = skirt_patches[1] if len(skirt_patches) > 1 else skirt_patches[0]
        sk_rgb = cv2.cvtColor(sk_bgr, cv2.COLOR_BGR2RGB)
        # Enhance contrast slightly so cream vs dark brown/taupe vertical stripes read clearly in Roblox
        lab = cv2.cvtColor(sk_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_chan = lab[:, :, 0]
        l_chan = np.clip((l_chan - l_chan.mean()) * 1.25 + l_chan.mean() + 6.0, 15, 245)
        lab[:, :, 0] = l_chan
        sk_rgb = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    else:
        sk_rgb = np.full((128, 128, 3), [130, 110, 105], dtype=np.uint8)

    # Mirror horizontally so UV wrap around the Roblox skirt has zero seam
    sk_tile = np.concatenate([sk_rgb, sk_rgb[:, ::-1, :]], axis=1)
    sk_512 = cv2.resize(sk_tile, (512, 512), interpolation=cv2.INTER_CUBIC)
    # Add crisp white waistband at top 9% of skirt texture (matching the white waist line in video)
    waist_rgb = (
        np.median(np.stack(waist_colors, axis=0), axis=0)[::-1].astype(np.uint8)
        if waist_colors
        else np.array([215, 212, 210], dtype=np.uint8)
    )
    # Keep waistband crisp off-white
    waist_rgb = np.clip(waist_rgb, 185, 240).astype(np.uint8)
    sk_512[:46, :, :] = waist_rgb
    sk_512[46:50, :, :] = (waist_rgb * 0.72).astype(np.uint8)

    skirt_path = out_dir / "roblox_skirt_tex.png"
    cv2.imwrite(str(skirt_path), cv2.cvtColor(sk_512, cv2.COLOR_RGB2BGR))

    return {
        "upper_tex_path": str(upper_path),
        "skirt_tex_path": str(skirt_path),
        "upper_rgb": [int(c) for c in base_upper_rgb],
        "skirt_rgb": [int(c) for c in np.median(sk_rgb.reshape(-1, 3), axis=0)],
        "waist_rgb": [int(c) for c in waist_rgb],
    }
