"""Video Analyzer implementation using FFprobe, OpenCV, and Pillow."""

import json
import logging
import math
import subprocess
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from app.models.schemas import FrameInfo, VideoMetadata

logger = logging.getLogger(__name__)


def _parse_fraction(frac_str: str | None) -> float:
    """Parse an FFprobe rational string like '30000/1001' into a float."""
    if not frac_str or frac_str == "0/0":
        return 0.0
    if "/" in frac_str:
        num, den = frac_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f != 0 else 0.0
    return float(frac_str)


def probe_video(video_path: Path) -> VideoMetadata:
    """Inspect video metadata using ffprobe with OpenCV fallback for frame count."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {result.stderr.strip()}")

    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video_stream is None:
        raise ValueError(f"No video stream found in {video_path}")

    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid video dimensions ({width}x{height}) in {video_path}")

    r_fps = _parse_fraction(video_stream.get("r_frame_rate"))
    avg_fps = _parse_fraction(video_stream.get("avg_frame_rate"))
    fps = avg_fps if avg_fps > 0 else r_fps
    is_vfr = r_fps > 0 and avg_fps > 0 and abs(r_fps - avg_fps) / max(r_fps, avg_fps) > 0.02

    duration_sec = float(fmt.get("duration") or video_stream.get("duration") or 0.0)
    nb_frames_raw = video_stream.get("nb_frames")
    total_frames = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else 0

    if total_frames == 0:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if fps <= 0:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            cap.release()

    if duration_sec <= 0 and total_frames > 0 and fps > 0:
        duration_sec = total_frames / fps

    divisor = math.gcd(width, height)
    aspect_ratio = f"{width // divisor}:{height // divisor}"

    meta = VideoMetadata(
        filename=video_path.name,
        format_name=str(fmt.get("format_name", "unknown")),
        duration_sec=round(duration_sec, 4),
        fps=round(fps, 4),
        width=width,
        height=height,
        total_frames=total_frames,
        has_audio=has_audio,
        codec_name=str(video_stream.get("codec_name", "unknown")),
        aspect_ratio=aspect_ratio,
        is_vfr=is_vfr,
    )
    logger.info(
        "Probed video %s: %dx%d, %.3fs, %.2f fps, %d frames (vfr=%s)",
        meta.filename,
        meta.width,
        meta.height,
        meta.duration_sec,
        meta.fps,
        meta.total_frames,
        meta.is_vfr,
    )
    return meta


def get_frame_timestamps_ms(video_path: Path) -> list[float]:
    """Extract per-frame presentation timestamps in milliseconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-select_streams",
        "v:0",
        "-show_entries",
        "frame=best_effort_timestamp_time",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    timestamps_ms: list[float] = []
    if result.returncode == 0:
        for line in result.stdout.splitlines():
            val = line.strip().rstrip(",")
            if val and val != "N/A":
                try:
                    timestamps_ms.append(round(float(val) * 1000.0, 3))
                except ValueError:
                    continue
    return timestamps_ms


def extract_frames(
    video_path: Path,
    output_dir: Path,
    sample_fps: float | None = None,
    max_frames: int = 300,
) -> list[FrameInfo]:
    """
    Extract frames from a video while preserving exact presentation timestamps.

    Saves PNG frames into `output_dir` named `frame_<index:06d>_<pts_ms>ms.png`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = probe_video(video_path)
    pts_list = get_frame_timestamps_ms(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    total = meta.total_frames if meta.total_frames > 0 else int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if sample_fps and meta.fps > 0:
        stride = max(1, int(round(meta.fps / sample_fps)))
    elif total > max_frames > 0:
        stride = max(1, math.ceil(total / max_frames))
    else:
        stride = 1

    extracted: list[FrameInfo] = []
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % stride == 0:
                if frame_idx < len(pts_list):
                    pts_ms = pts_list[frame_idx]
                else:
                    pts_ms = round(float(cap.get(cv2.CAP_PROP_POS_MSEC)), 3)
                    if pts_ms == 0.0 and frame_idx > 0 and meta.fps > 0:
                        pts_ms = round((frame_idx / meta.fps) * 1000.0, 3)

                filename = f"frame_{frame_idx:06d}_{int(round(pts_ms))}ms.png"
                out_path = output_dir / filename
                cv2.imwrite(str(out_path), frame)
                extracted.append(
                    FrameInfo(
                        frame_index=frame_idx,
                        pts_ms=pts_ms,
                        timestamp_sec=round(pts_ms / 1000.0, 4),
                        file_path=str(out_path),
                    )
                )
            frame_idx += 1
    finally:
        cap.release()

    logger.info("Extracted %d sampled frames (stride=%d) to %s", len(extracted), stride, output_dir)
    return extracted


def generate_contact_sheet(
    image_paths: list[Path],
    output_path: Path,
    labels: list[str] | None = None,
    cols: int = 4,
    thumb_width: int = 320,
) -> Path:
    """Generate a dark-themed contact sheet grid with timestamp/frame labels."""
    if not image_paths:
        raise ValueError("Cannot generate contact sheet from an empty image list")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    valid_items: list[tuple[Path, str]] = []
    for idx, img_path in enumerate(image_paths):
        if img_path.exists():
            label = labels[idx] if labels and idx < len(labels) else img_path.stem
            valid_items.append((img_path, label))

    if not valid_items:
        raise ValueError("No existing image files found for contact sheet")

    with Image.open(valid_items[0][0]) as first_img:
        w, h = first_img.size
    thumb_height = max(1, int(round(thumb_width * (h / w))))
    label_height = 24
    padding = 8
    cols = min(cols, len(valid_items))
    rows = math.ceil(len(valid_items) / cols)

    sheet_w = cols * thumb_width + (cols + 1) * padding
    sheet_h = rows * (thumb_height + label_height) + (rows + 1) * padding
    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(15, 23, 42))
    draw = ImageDraw.Draw(sheet)

    for idx, (img_path, label) in enumerate(valid_items):
        r = idx // cols
        c = idx % cols
        x = padding + c * (thumb_width + padding)
        y = padding + r * (thumb_height + label_height + padding)

        with Image.open(img_path) as im:
            thumb = im.convert("RGB").resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
            sheet.paste(thumb, (x, y))

        draw.rectangle(
            [x, y + thumb_height, x + thumb_width, y + thumb_height + label_height],
            fill=(30, 41, 59),
        )
        draw.text((x + 6, y + thumb_height + 5), label[:42], fill=(226, 232, 240))

    sheet.save(output_path, format="PNG")
    logger.info("Generated contact sheet %s (%d tiles)", output_path, len(valid_items))
    return output_path
