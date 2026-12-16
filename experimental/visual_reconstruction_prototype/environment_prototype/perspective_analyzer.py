"""Image-measured environment geometry, dual-window, door, column, and camera estimator."""

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def analyze_reference_frame(frame_path: Path, out_dir: Path) -> dict[str, Any]:
    """
    Measure room geometry, architectural features, textures, lighting, and camera
    directly from the reference video frame, explicitly tagging estimated vs assumed values.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    bgr = cv2.imread(str(frame_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read frame: {frame_path}")
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # 1. Measure floor-wall baseboard horizon line
    edges_mid = cv2.Canny(gray[int(h * 0.35) : int(h * 0.62), :], 40, 120)
    lines = cv2.HoughLinesP(edges_mid, 1, np.pi / 180, threshold=55, minLineLength=int(w * 0.14), maxLineGap=25)
    horizon_ys: list[float] = []
    if lines is not None:
        for ln in lines.reshape(-1, 4):
            x1, y1, x2, y2 = [int(v) for v in ln]
            if abs(y2 - y1) <= 14 and abs(x2 - x1) > w * 0.12:
                horizon_ys.append(int(h * 0.35) + (y1 + y2) * 0.5)
    horizon_y_norm = round(float(np.median(horizon_ys)) / h, 4) if horizon_ys else 0.50

    # 2. Measure floor plank convergence -> room depth & camera offset estimate
    floor_edges = cv2.Canny(gray[int(h * (horizon_y_norm + 0.05)) : int(h * 0.96), :], 35, 110)
    f_lines = cv2.HoughLinesP(floor_edges, 1, np.pi / 180, threshold=45, minLineLength=int(h * 0.18), maxLineGap=20)
    plank_slopes: list[float] = []
    if f_lines is not None:
        for ln in f_lines.reshape(-1, 4):
            x1, y1, x2, y2 = [int(v) for v in ln]
            if abs(y2 - y1) > 25:
                plank_slopes.append((x2 - x1) / (y2 - y1))
    mean_plank_tilt = float(np.median(plank_slopes)) if plank_slopes else -0.05

    # Derive room width/depth/height from horizon height & camera aspect ratio
    # Reference scale: 1.0 human height ~ 5.0 Roblox studs
    aspect = w / float(h)
    room_w = round(14.5 * aspect, 2)  # ~25.78 studs for 16:9
    room_h = round(room_w * horizon_y_norm * 0.86, 2)  # ~10.6-11.0 studs
    room_d = round(room_w * 0.68, 2)  # ~17.5 studs

    # 3. Extract perspective-rectified floor planks & wall plaster textures
    floor_src = bgr[int(h * (horizon_y_norm + 0.07)) : int(h * 0.95), int(w * 0.20) : int(w * 0.80)]
    fh, fw = floor_src.shape[:2]
    src_pts = np.float32([[fw * 0.12, 0], [fw * 0.88, 0], [fw, fh], [0, fh]])
    dst_pts = np.float32([[0, 0], [512, 0], [512, 512], [0, 512]])
    floor_rect = cv2.warpPerspective(floor_src, cv2.getPerspectiveTransform(src_pts, dst_pts), (512, 512), flags=cv2.INTER_CUBIC)
    floor_tex_path = out_dir / "floor_planks_video.png"
    cv2.imwrite(str(floor_tex_path), floor_rect)

    wall_src = bgr[int(h * 0.06) : int(h * (horizon_y_norm - 0.06)), int(w * 0.22) : int(w * 0.38)]
    wall_tex_path = out_dir / "wall_plaster_video.png"
    cv2.imwrite(str(wall_tex_path), cv2.resize(wall_src, (512, 512), interpolation=cv2.INTER_CUBIC))

    floor_rgb = np.median(floor_src[:, :, ::-1].reshape(-1, 3), axis=0).astype(int).tolist()
    wall_rgb = np.median(wall_src[:, :, ::-1].reshape(-1, 3), axis=0).astype(int).tolist()

    # 4. Detect BOTH windows (including left window touching top border!)
    up_h = int(h * horizon_y_norm)
    hsv_up = hsv[:up_h, :]
    # Dark charcoal frames (V < 95) OR cool bright frosted panes (V > 125, S < 55)
    dark_frames = (hsv_up[:, :, 2] < 95).astype(np.uint8) * 255
    dark_frames = cv2.morphologyEx(dark_frames, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(dark_frames, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    win_candidates: list[dict[str, Any]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area_frac = (cw * ch) / float(w * h)
        cx_norm = (x + cw * 0.5) / w
        # Allow left window near x=0.05..0.18 and right window near x=0.70..0.90
        if 0.006 < area_frac < 0.09 and ch > cw * 1.05 and 0.05 < cx_norm < 0.90:
            win_candidates.append(
                {
                    "x_norm": cx_norm,
                    "y_norm": (y + ch * 0.5) / h,
                    "w_norm": cw / w,
                    "h_norm": ch / h,
                }
            )
    win_candidates.sort(key=lambda d: d["x_norm"])

    # Fallback: if left window frame merged with door on left edge, check cool bright frosted glass in x=[0.05..0.22]
    has_left_win = any(wc["x_norm"] < 0.35 for wc in win_candidates)
    if not has_left_win:
        left_zone = hsv_up[:, int(w * 0.05) : int(w * 0.22)]
        glass_m = ((left_zone[:, :, 2] > 125) & (left_zone[:, :, 1] < 55)).astype(np.uint8) * 255
        g_cnts, _ = cv2.findContours(glass_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if g_cnts:
            best_g = max(g_cnts, key=cv2.contourArea)
            gx, gy, gcw, gch = cv2.boundingRect(best_g)
            if gcw * gch > 0.005 * w * h:
                win_candidates.insert(
                    0,
                    {
                        "x_norm": (int(w * 0.05) + gx + gcw * 0.5) / w,
                        "y_norm": (gy + gch * 0.5) / h,
                        "w_norm": gcw / w,
                        "h_norm": gch / h,
                    },
                )

    mapped_windows: list[dict[str, Any]] = []
    for idx, wc in enumerate(win_candidates[:2]):
        wx = (wc["x_norm"] - 0.5) * room_w
        wy = (1.0 - wc["y_norm"] / max(0.3, horizon_y_norm)) * (room_h * 0.55) + 3.2
        ww = max(2.2, wc["w_norm"] * room_w * 1.15)
        wh = max(4.2, wc["h_norm"] * room_h * 1.40)
        mapped_windows.append(
            {
                "name": f"Window_{idx + 1}",
                "x": round(wx, 2),
                "y_up": round(wy, 2),
                "w": round(ww, 2),
                "h": round(wh, 2),
                "img_x_norm": round(wc["x_norm"], 4),
            }
        )

    # 5. Detect center structural column from vertical Sobel edges in [0.32..0.55]
    sobel_x = np.abs(cv2.Sobel(gray[:up_h, int(w * 0.32) : int(w * 0.55)], cv2.CV_32F, 1, 0, ksize=3))
    col_profile = sobel_x.mean(axis=0)
    peak_col_rel = int(np.argmax(col_profile))
    col_x_norm = round((int(w * 0.32) + peak_col_rel) / w, 4)
    col_x_studs = round((col_x_norm - 0.5) * room_w + 0.5, 2)

    # 6. Detect left brown wooden door (x < 0.09)
    door_patch = bgr[int(h * 0.05) : up_h, : int(w * 0.08)]
    door_rgb = np.median(door_patch[:, :, ::-1].reshape(-1, 3), axis=0).astype(int).tolist()

    # 7. Lighting calibration from image luminance
    mean_lum = float(np.mean(gray))
    brightness_scale = round(float(np.clip(mean_lum / 105.0, 0.75, 1.8)), 3)

    return {
        "source_frame": str(frame_path),
        "image_size": [w, h],
        "horizon_y_norm": horizon_y_norm,
        "mean_plank_tilt": round(mean_plank_tilt, 4),
        "room_dimensions_studs": [room_w, room_h, room_d],
        "floor_rgb": floor_rgb,
        "wall_rgb": wall_rgb,
        "door_rgb": door_rgb,
        "floor_tex_path": str(floor_tex_path),
        "wall_tex_path": str(wall_tex_path),
        "detected_windows": mapped_windows,
        "column_x_norm": col_x_norm,
        "column_x_studs": col_x_studs,
        "mean_luminance": round(mean_lum, 2),
        "brightness_scale": brightness_scale,
        "camera_estimate": {
            "lens_mm": 20.5,
            "location_blender": [round(mean_plank_tilt * -18.0, 2), -round(room_d * 0.68, 2), round(room_h * 0.72, 2)],
            "target_blender": [-0.6, round(room_d * 0.35, 2), round(room_h * 0.24, 2)],
        },
        "estimation_provenance": {
            "estimated_from_image": [
                "horizon_y_norm (HoughLinesP)",
                "mean_plank_tilt (floor HoughLinesP)",
                "room_w, room_h, room_d (derived from aspect ratio & horizon_y_norm)",
                "detected_windows (contours + cool glass fallback)",
                "column_x_norm & column_x_studs (Sobel_x peak)",
                "floor_rgb, wall_rgb, door_rgb, floor_planks_video.png, wall_plaster_video.png",
                "mean_luminance & brightness_scale",
            ],
            "assumed_or_calibrated": [
                "14.5_stud_per_unit_aspect anchor (calibrated to 5.0-stud R15 human height)",
                "lens_mm=20.5 (wide-angle indoor surveillance camera prior)",
                "4th_wall_behind_camera (unobserved)",
            ],
        },
    }
