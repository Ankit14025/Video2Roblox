"""Extract clean Roblox-ready shirt, skirt, stripe palette, and face textures."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROBLOX_STUDIO_FACE = Path(
    r"C:\Users\Ankit\AppData\Local\Roblox\Versions\version-9b2d1d8c74404035\content\textures\face.png"
)


def extract_clean_textures(
    crop_paths: list[Path],
    mask_paths: list[Path],
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    skirt_patches: list[np.ndarray] = []
    upper_patches: list[np.ndarray] = []
    waist_colors: list[np.ndarray] = []
    leg_skin_samples: list[np.ndarray] = []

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

        uy0, uy1 = y0 + int(0.18 * h), y0 + int(0.42 * h)
        wy0, wy1 = y0 + int(0.43 * h), y0 + int(0.47 * h)
        sy0, sy1 = y0 + int(0.48 * h), y0 + int(0.70 * h)
        ly0, ly1 = y0 + int(0.75 * h), y0 + int(0.88 * h)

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
            b, g, r = sk[:, :, 0].astype(np.float32), sk[:, :, 1].astype(np.float32), sk[:, :, 2].astype(np.float32)
            floor_like = (r - b > 45) & (r > 95) & (g < 105)
            if floor_like.mean() < 0.15:
                skirt_patches.append(sk)

        wb_m = mask[wy0:wy1, x0:x1] > 127
        if wb_m.any():
            wb_px = img[wy0:wy1, x0:x1][wb_m]
            lum = wb_px.mean(axis=1)
            bright = wb_px[lum >= np.percentile(lum, 70)]
            if len(bright) > 0:
                waist_colors.append(np.median(bright, axis=0))

        leg_m = mask[ly0:ly1, x0:x1] > 127
        if leg_m.any():
            lpx = img[ly0:ly1, x0:x1][leg_m]
            # Use lit 55-85th percentile skin pixels (avoids deep shadow)
            lum = lpx.mean(axis=1)
            lit = lpx[(lum >= np.percentile(lum, 50)) & (lum <= np.percentile(lum, 88))]
            if len(lit) > 0:
                leg_skin_samples.append(np.median(lit, axis=0))

    # Skin RGB (lit warm brown from legs, never pitch-dark shadow)
    if leg_skin_samples:
        skin_bgr = np.median(np.stack(leg_skin_samples, axis=0), axis=0)
        skin_rgb = [int(np.clip(c, 80, 220)) for c in skin_bgr[::-1]]
    else:
        skin_rgb = [132, 94, 78]

    # Build 512x512 upper shirt texture
    if upper_patches:
        upper_med = np.median(np.stack(upper_patches, axis=0), axis=0).astype(np.uint8)
        upper_rgb = cv2.cvtColor(upper_med, cv2.COLOR_BGR2RGB)
        base_upper_rgb = np.median(upper_rgb.reshape(-1, 3), axis=0).astype(np.uint8)
    else:
        base_upper_rgb = np.array([72, 82, 118], dtype=np.uint8)
        upper_rgb = np.full((128, 128, 3), base_upper_rgb, dtype=np.uint8)

    upper_512 = cv2.resize(upper_rgb, (512, 512), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.mgrid[0:512, 0:512]
    weave = (np.sin(xx * 0.45) * 2.5 + np.sin(yy * 0.45) * 1.5).astype(np.float32)
    upper_512 = np.clip(upper_512.astype(np.float32) + weave[:, :, None], 0, 255).astype(np.uint8)
    upper_path = out_dir / "roblox_shirt_tex.png"
    cv2.imwrite(str(upper_path), cv2.cvtColor(upper_512, cv2.COLOR_RGB2BGR))

    # Build 585x559 Roblox Classic Shirt template PNG
    shirt_tpl_path = out_dir / "shirt_template.png"
    shirt_tpl = Image.new("RGBA", (585, 559), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shirt_tpl)
    u_col = tuple(int(c) for c in base_upper_rgb) + (255,)
    for rect in ([231, 74, 359, 202], [427, 74, 555, 202], [165, 74, 229, 202], [361, 74, 425, 202], [231, 8, 359, 72], [231, 204, 359, 268], [19, 355, 275, 483], [308, 355, 564, 483]):
        sd.rectangle(rect, fill=u_col)
    shirt_tpl.save(shirt_tpl_path, format="PNG")

    # Build clean 512x512 vertical-striped skirt texture
    if skirt_patches:
        sk_bgr = skirt_patches[1] if len(skirt_patches) > 1 else skirt_patches[0]
        sk_rgb = cv2.cvtColor(sk_bgr, cv2.COLOR_BGR2RGB)
        lab = cv2.cvtColor(sk_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_chan = lab[:, :, 0]
        l_chan = np.clip((l_chan - l_chan.mean()) * 1.30 + l_chan.mean() + 8.0, 18, 245)
        lab[:, :, 0] = l_chan
        sk_rgb = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    else:
        sk_rgb = np.full((128, 128, 3), [130, 110, 105], dtype=np.uint8)

    sk_tile = np.concatenate([sk_rgb, sk_rgb[:, ::-1, :]], axis=1)
    sk_512 = cv2.resize(sk_tile, (512, 512), interpolation=cv2.INTER_CUBIC)
    waist_rgb = (
        np.median(np.stack(waist_colors, axis=0), axis=0)[::-1].astype(np.uint8)
        if waist_colors
        else np.array([218, 215, 212], dtype=np.uint8)
    )
    waist_rgb = np.clip(waist_rgb, 190, 242).astype(np.uint8)
    sk_512[:46, :, :] = waist_rgb
    sk_512[46:50, :, :] = (waist_rgb * 0.72).astype(np.uint8)

    skirt_path = out_dir / "roblox_skirt_tex.png"
    cv2.imwrite(str(skirt_path), cv2.cvtColor(sk_512, cv2.COLOR_RGB2BGR))

    # Sample 16 vertical column colors from the skirt body (y=100..460) for matching RBXMX pleated stripes
    skirt_stripe_rgbs: list[list[int]] = []
    for i in range(16):
        cx0 = int(i * 512 / 16)
        cx1 = int((i + 1) * 512 / 16)
        col_med = np.median(sk_512[100:460, cx0:cx1, :].reshape(-1, 3), axis=0)
        skirt_stripe_rgbs.append([int(c) for c in col_med])

    # Build Blender head face texture by compositing Roblox Studio's built-in face.png over skin_rgb
    head_face_path = out_dir / "roblox_head_face.png"
    head_img = Image.new("RGBA", (256, 256), tuple(skin_rgb) + (255,))
    if ROBLOX_STUDIO_FACE.exists():
        face_decal = Image.open(ROBLOX_STUDIO_FACE).convert("RGBA").resize((196, 196), Image.Resampling.LANCZOS)
        head_img.alpha_composite(face_decal, (30, 34))
    head_img.convert("RGB").save(head_face_path, format="PNG")

    return {
        "upper_tex_path": str(upper_path),
        "shirt_template_path": str(shirt_tpl_path),
        "skirt_tex_path": str(skirt_path),
        "head_face_path": str(head_face_path),
        "upper_rgb": [int(c) for c in base_upper_rgb],
        "skirt_rgb": [int(c) for c in np.median(sk_rgb.reshape(-1, 3), axis=0)],
        "skirt_stripe_rgbs": skirt_stripe_rgbs,
        "waist_rgb": [int(c) for c in waist_rgb],
        "skin_rgb": skin_rgb,
    }
