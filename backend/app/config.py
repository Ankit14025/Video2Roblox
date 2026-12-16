"""Application configuration for VIDEO2ROBLOX AI."""

import logging
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Runtime settings with Windows-safe path defaults."""

    app_name: str = "VIDEO2ROBLOX AI"
    app_version: str = "0.1.0"
    base_dir: Path = Path(__file__).resolve().parents[2]
    projects_dir: Path = Path(__file__).resolve().parents[2] / "projects"
    models_dir: Path = Path(__file__).resolve().parents[2] / "models"
    allowed_extensions: set[str] = {".mp4", ".mov"}
    max_upload_bytes: int = 500 * 1024 * 1024  # 500 MB
    yolo_model_name: str = "yolov8n.pt"
    yolo_confidence: float = 0.35
    scene_threshold: float = 0.32
    min_scene_duration_sec: float = 0.8
    max_sampled_frames: int = 300
    blender_path: str | None = None

    model_config = {"env_prefix": "V2R_"}


settings = Settings()


def setup_logging(level: int = logging.INFO) -> None:
    """Configure structured console logging."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
