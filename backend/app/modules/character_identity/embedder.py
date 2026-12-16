"""CPU-compatible multi-cue visual appearance embedder for person Re-Identification."""

import logging
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

logger = logging.getLogger(__name__)

EMBEDDER_VERSION = "v2_mnetv3large_multicue"


@dataclass
class CropAppearance:
    """Multi-cue visual representation of a detected person crop."""

    deep_embedding: np.ndarray  # 960-d L2-normalized MobileNetV3-Large embedding
    hair_hist: np.ndarray  # L2-normalized head/hair HSV histogram
    upper_hist: np.ndarray  # L2-normalized upper-body HSV histogram
    lower_hist: np.ndarray  # L2-normalized lower-body HSV histogram
    upper_texture: np.ndarray  # L2-normalized upper-body Sobel orientation/magnitude histogram
    lower_texture: np.ndarray  # L2-normalized lower-body Sobel orientation/magnitude histogram
    silhouette_profile: np.ndarray  # 8-d L2-normalized vertical body band profile
    aspect_ratio: float
    dominant_hair_rgb: list[int]
    dominant_upper_rgb: list[int]
    dominant_lower_rgb: list[int]
    face_visible: bool
    face_descriptor: np.ndarray | None = None


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


def _compute_hs_hist(bgr_region: np.ndarray) -> np.ndarray:
    if bgr_region.size == 0:
        return np.zeros(16 * 16, dtype=np.float32)
    hsv = cv2.cvtColor(bgr_region, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256]).flatten()
    return _l2_normalize(hist.astype(np.float32))


def _compute_texture_hist(bgr_region: np.ndarray, bins: int = 12) -> np.ndarray:
    """Compute an L2-normalized Sobel gradient orientation histogram weighted by magnitude."""
    if bgr_region.size == 0 or bgr_region.shape[0] < 4 or bgr_region.shape[1] < 4:
        return np.zeros(bins, dtype=np.float32)
    gray = cv2.cvtColor(bgr_region, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) * (bins / (2.0 * np.pi))
    bin_idx = np.clip(ang.astype(np.int32), 0, bins - 1)
    hist = np.bincount(bin_idx.ravel(), weights=mag.ravel(), minlength=bins).astype(np.float32)
    return _l2_normalize(hist)


def _compute_silhouette_profile(bgr_crop: np.ndarray) -> np.ndarray:
    """Compute an 8-d spatial edge/width profile across 4 vertical body bands."""
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    edges = np.abs(cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3))
    bands = np.array_split(edges, 4, axis=0)
    feats: list[float] = []
    for band in bands:
        col_energy = band.mean(axis=0)
        # Center vs outer energy ratio + mean energy
        center_e = float(col_energy[8:24].mean())
        outer_e = float(np.concatenate([col_energy[:8], col_energy[24:]]).mean())
        feats.extend([center_e, outer_e])
    return _l2_normalize(np.array(feats, dtype=np.float32))


def _dominant_rgb(bgr_region: np.ndarray) -> list[int]:
    if bgr_region.size == 0:
        return [128, 128, 128]
    h, w = bgr_region.shape[:2]
    cy1, cy2 = max(0, int(h * 0.15)), min(h, int(h * 0.85))
    cx1, cx2 = max(0, int(w * 0.2)), min(w, int(w * 0.8))
    patch = bgr_region[cy1:cy2, cx1:cx2]
    if patch.size == 0:
        patch = bgr_region
    mean_bgr = np.median(patch.reshape(-1, 3), axis=0)
    return [int(mean_bgr[2]), int(mean_bgr[1]), int(mean_bgr[0])]


def _rgb_lab_similarity(rgb_a: list[int], rgb_b: list[int]) -> float:
    """Perceptual Lab color similarity in [0, 1] for two RGB triplets."""
    pa = np.uint8([[rgb_a]])
    pb = np.uint8([[rgb_b]])
    la = cv2.cvtColor(pa, cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    lb = cv2.cvtColor(pb, cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    dist = float(np.linalg.norm(la - lb))
    return float(np.clip(1.0 - (dist / 90.0), 0.0, 1.0))


class AppearanceEmbedder:
    """
    Extracts multi-cue appearance embeddings on CPU:
      - MobileNetV3-Large 960-d deep visual embedding
      - Head/hair HSV histogram & Lab color
      - Upper/lower clothing HSV histograms & Sobel texture histograms
      - Body proportions & 4-band silhouette profile
      - Optional frontal-face descriptor when visible
    """

    def __init__(self) -> None:
        logger.info("Initializing MobileNetV3-Large multi-cue appearance embedder on CPU")
        weights = models.MobileNet_V3_Large_Weights.DEFAULT
        backbone = models.mobilenet_v3_large(weights=weights)
        backbone.classifier = torch.nn.Identity()
        backbone.eval()
        self._model = backbone
        self._transform = transforms.Compose(
            [
                transforms.Resize((256, 128)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is not None and hasattr(cv2, "data"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._face_cascade = cascade_cls(cascade_path)
        else:
            self._face_cascade = None

    def extract(self, bgr_crop: np.ndarray) -> CropAppearance:
        """Compute multi-cue appearance features for a BGR person bounding-box crop."""
        h, w = bgr_crop.shape[:2]
        aspect_ratio = round(float(w) / max(1.0, float(h)), 4)

        rgb_crop = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_crop)
        tensor = self._transform(pil_img).unsqueeze(0)

        with torch.no_grad():
            feat = self._model(tensor).squeeze(0).cpu().numpy().astype(np.float32)
        deep_emb = _l2_normalize(feat)

        # Head / hair region (top 2%-22%, center 25%-75% horizontally to avoid background)
        h1, h2 = int(h * 0.02), max(int(h * 0.02) + 2, int(h * 0.22))
        hx1, hx2 = int(w * 0.25), max(int(w * 0.25) + 2, int(w * 0.75))
        hair_region = bgr_crop[h1:h2, hx1:hx2]

        # Upper body (22%-55%) & lower body (55%-92%)
        u1, u2 = int(h * 0.22), max(int(h * 0.22) + 2, int(h * 0.55))
        l1, l2 = int(h * 0.55), max(int(h * 0.55) + 2, int(h * 0.92))
        upper_region = bgr_crop[u1:u2, :]
        lower_region = bgr_crop[l1:l2, :]

        hair_hist = _compute_hs_hist(hair_region)
        upper_hist = _compute_hs_hist(upper_region)
        lower_hist = _compute_hs_hist(lower_region)
        upper_tex = _compute_texture_hist(upper_region)
        lower_tex = _compute_texture_hist(lower_region)
        silhouette = _compute_silhouette_profile(bgr_crop)

        dom_hair = _dominant_rgb(hair_region)
        dom_upper = _dominant_rgb(upper_region)
        dom_lower = _dominant_rgb(lower_region)

        face_visible = False
        face_desc: np.ndarray | None = None
        if min(h, w) >= 48 and self._face_cascade is not None and not self._face_cascade.empty():
            head_region = bgr_crop[: max(24, int(h * 0.35)), :]
            gray_head = cv2.cvtColor(head_region, cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(
                gray_head, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20)
            )
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                face_patch = cv2.resize(gray_head[fy : fy + fh, fx : fx + fw], (24, 24))
                face_desc = _l2_normalize(face_patch.flatten().astype(np.float32))
                face_visible = True

        return CropAppearance(
            deep_embedding=deep_emb,
            hair_hist=hair_hist,
            upper_hist=upper_hist,
            lower_hist=lower_hist,
            upper_texture=upper_tex,
            lower_texture=lower_tex,
            silhouette_profile=silhouette,
            aspect_ratio=aspect_ratio,
            dominant_hair_rgb=dom_hair,
            dominant_upper_rgb=dom_upper,
            dominant_lower_rgb=dom_lower,
            face_visible=face_visible,
            face_descriptor=face_desc,
        )

    @staticmethod
    def compute_similarity_breakdown(a: CropAppearance, b: CropAppearance) -> dict[str, float]:
        """Return per-cue similarity scores and conservative overall similarity in [0, 1]."""
        deep_sim = float(np.clip(np.dot(a.deep_embedding, b.deep_embedding), 0.0, 1.0))

        hair_hist_sim = float(np.clip(np.dot(a.hair_hist, b.hair_hist), 0.0, 1.0))
        hair_lab_sim = _rgb_lab_similarity(a.dominant_hair_rgb, b.dominant_hair_rgb)
        hair_sim = 0.50 * hair_hist_sim + 0.50 * hair_lab_sim

        upper_sim = float(np.clip(np.dot(a.upper_hist, b.upper_hist), 0.0, 1.0))
        lower_sim = float(np.clip(np.dot(a.lower_hist, b.lower_hist), 0.0, 1.0))
        clothing_color_sim = 0.55 * upper_sim + 0.45 * lower_sim

        if np.linalg.norm(a.upper_texture) < 1e-6 and np.linalg.norm(b.upper_texture) < 1e-6:
            tex_u = 1.0
        else:
            tex_u = float(np.clip(np.dot(a.upper_texture, b.upper_texture), 0.0, 1.0))
        if np.linalg.norm(a.lower_texture) < 1e-6 and np.linalg.norm(b.lower_texture) < 1e-6:
            tex_l = 1.0
        else:
            tex_l = float(np.clip(np.dot(a.lower_texture, b.lower_texture), 0.0, 1.0))
        texture_sim = 0.50 * tex_u + 0.50 * tex_l

        ar_ratio = min(a.aspect_ratio, b.aspect_ratio) / max(a.aspect_ratio, b.aspect_ratio, 1e-6)
        sil_sim = float(np.clip(np.dot(a.silhouette_profile, b.silhouette_profile), 0.0, 1.0))
        proportion_sim = 0.50 * ar_ratio + 0.50 * sil_sim

        # Weighted combination: clothing color capped at 0.20 so similar outfits alone never force a merge
        overall = (
            0.35 * deep_sim
            + 0.25 * hair_sim
            + 0.20 * clothing_color_sim
            + 0.10 * texture_sim
            + 0.10 * proportion_sim
        )

        if a.face_visible and b.face_visible and a.face_descriptor is not None and b.face_descriptor is not None:
            face_sim = float(np.clip(np.dot(a.face_descriptor, b.face_descriptor), 0.0, 1.0))
            overall = 0.85 * overall + 0.15 * face_sim

        return {
            "overall_sim": round(float(np.clip(overall, 0.0, 1.0)), 4),
            "deep_sim": round(deep_sim, 4),
            "hair_sim": round(hair_sim, 4),
            "clothing_color_sim": round(clothing_color_sim, 4),
            "texture_sim": round(texture_sim, 4),
            "proportion_sim": round(proportion_sim, 4),
        }

    @classmethod
    def compute_similarity(cls, a: CropAppearance, b: CropAppearance) -> float:
        """Return overall multi-cue similarity in [0, 1]."""
        return cls.compute_similarity_breakdown(a, b)["overall_sim"]

    @staticmethod
    def get_model_info() -> dict[str, Any]:
        return {
            "embedder_version": EMBEDDER_VERSION,
            "appearance_embedder": "torchvision MobileNetV3-Large (ImageNet, BSD-3) + Head/Hair Lab+HSV + Clothing Texture + Silhouette",
            "face_detector": "OpenCV Haar Frontal Face (optional auxiliary cue only)",
            "device": "cpu",
            "limitations": (
                "MobileNetV3-Large is pretrained on ImageNet rather than a dedicated person Re-ID dataset; "
                "overhead camera angles reduce face visibility. Conservative multi-cue gating leaves ambiguous "
                "matches unresolved rather than risking false merges."
            ),
        }
