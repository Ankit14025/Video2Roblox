"""CPU-compatible foreground person segmentation using YOLOv8n-seg with GrabCut fallback."""

import logging
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class ForegroundSegmenter:
    """Segments foreground person pixels from background floor/walls on CPU."""

    def __init__(self, model_path: Path, conf: float = 0.25) -> None:
        self.model_path = model_path
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.conf = conf
        logger.info("Loading YOLOv8n-seg model from %s on CPU", self.model_path)
        self._model = YOLO(str(self.model_path))

    def segment_crop(self, bgr_crop: np.ndarray) -> tuple[np.ndarray, str]:
        """
        Return a binary uint8 mask (0 or 255) of the foreground person and the method used.
        """
        h, w = bgr_crop.shape[:2]
        if h < 16 or w < 16:
            return np.full((h, w), 255, dtype=np.uint8), "full_tiny_crop"

        # Pad crop slightly so YOLOv8n-seg has border context
        pad_y = max(12, int(h * 0.15))
        pad_x = max(12, int(w * 0.15))
        padded = cv2.copyMakeBorder(bgr_crop, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)

        results = self._model.predict(source=padded, conf=self.conf, classes=[0], verbose=False)
        if results and results[0].masks is not None and len(results[0].masks.data) > 0:
            masks = results[0].masks.data.cpu().numpy()
            # Choose largest mask overlapping center
            best_mask: np.ndarray | None = None
            best_area = 0.0
            ph, pw = padded.shape[:2]
            for m in masks:
                resized = cv2.resize(m.astype(np.float32), (pw, ph), interpolation=cv2.INTER_LINEAR)
                cropped = resized[pad_y : pad_y + h, pad_x : pad_x + w]
                bin_m = (cropped > 0.5).astype(np.uint8) * 255
                area = float(np.count_nonzero(bin_m))
                if area > best_area and area >= 0.12 * h * w:
                    best_area = area
                    best_mask = bin_m
            if best_mask is not None:
                return best_mask, "yolov8n-seg"

        # Fallback 1: OpenCV GrabCut with centered rectangle
        try:
            gc_mask = np.zeros((h, w), np.uint8)
            rect = (max(1, int(w * 0.10)), max(1, int(h * 0.04)), max(2, int(w * 0.80)), max(2, int(h * 0.92)))
            bgd = np.zeros((1, 65), np.float64)
            fgd = np.zeros((1, 65), np.float64)
            cv2.grabCut(bgr_crop, gc_mask, rect, bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
            bin_gc = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            if np.count_nonzero(bin_gc) >= 0.15 * h * w:
                return bin_gc, "grabcut_fallback"
        except Exception:
            pass

        # Fallback 2: Centered elliptical foreground prior
        ell = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(ell, (w // 2, h // 2), (max(2, int(w * 0.36)), max(2, int(h * 0.44))), 0, 0, 360, 255, -1)
        return ell, "ellipse_fallback"
