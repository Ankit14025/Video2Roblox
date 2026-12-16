"""Supplied character-sheet ZIP ingestion and multi-attribute matching."""

import logging
import zipfile
from pathlib import Path

import cv2

from app.models.schemas import SuppliedSheetMatch
from app.modules.character_identity.embedder import AppearanceEmbedder, CropAppearance

logger = logging.getLogger(__name__)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


class SuppliedSheetMatcher:
    """
    Extracts and indexes supplied character-sheet images from a ZIP archive
    and performs conservative multi-attribute matching.
    """

    def __init__(
        self,
        embedder: AppearanceEmbedder,
        min_overall_sim: float = 0.78,
        min_deep_sim: float = 0.70,
        min_hair_sim: float = 0.70,
        min_clothing_sim: float = 0.72,
    ) -> None:
        self.embedder = embedder
        self.min_overall_sim = min_overall_sim
        self.min_deep_sim = min_deep_sim
        self.min_hair_sim = min_hair_sim
        self.min_clothing_sim = min_clothing_sim
        self.sheets: list[tuple[str, Path, CropAppearance]] = []

    def index_zip(self, zip_path: Path | None, extract_dir: Path) -> int:
        """Extract image sheets from `zip_path` into `extract_dir` and compute descriptors."""
        self.sheets.clear()
        extract_dir.mkdir(parents=True, exist_ok=True)
        if zip_path is None or not zip_path.exists():
            logger.info("No supplied character-sheet ZIP found at %s", zip_path)
            return 0

        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir() or "__MACOSX" in member.filename:
                    continue
                p = Path(member.filename)
                if p.suffix.lower() not in _IMAGE_EXTS:
                    continue
                safe_rel = "_".join(part for part in p.parts if part not in ("..", "/", "\\"))
                out_file = extract_dir / safe_rel
                if not out_file.exists():
                    out_file.write_bytes(zf.read(member.filename))

                img = cv2.imread(str(out_file))
                if img is None:
                    continue
                app = self.embedder.extract(img)
                self.sheets.append((p.name, out_file, app))

        logger.info("Indexed %d supplied character sheets from %s", len(self.sheets), zip_path)
        return len(self.sheets)

    def match(self, char_appearance: CropAppearance) -> SuppliedSheetMatch:
        """
        Match a character's appearance against indexed supplied sheets.
        Requires multiple consistent visual attributes; never forces a match.
        """
        if not self.sheets:
            return SuppliedSheetMatch(
                matched=False,
                mismatch_reason="No supplied character sheets were indexed.",
            )

        scored: list[tuple[str, Path, dict[str, float]]] = []
        for name, path, sheet_app in self.sheets:
            bd = self.embedder.compute_similarity_breakdown(char_appearance, sheet_app)
            scored.append((name, path, bd))

        scored.sort(key=lambda x: x[2]["overall_sim"], reverse=True)
        best_name, best_path, best_bd = scored[0]

        failed: list[str] = []
        if best_bd["overall_sim"] < self.min_overall_sim:
            failed.append(f"overall={best_bd['overall_sim']:.3f} < {self.min_overall_sim}")
        if best_bd["deep_sim"] < self.min_deep_sim:
            failed.append(f"deep={best_bd['deep_sim']:.3f} < {self.min_deep_sim}")
        if best_bd["hair_sim"] < self.min_hair_sim:
            failed.append(f"hair/head={best_bd['hair_sim']:.3f} < {self.min_hair_sim}")
        if best_bd["clothing_color_sim"] < self.min_clothing_sim:
            failed.append(f"clothing_color={best_bd['clothing_color_sim']:.3f} < {self.min_clothing_sim}")

        if not failed:
            ev = [
                f"Matched supplied sheet '{best_name}' with multi-attribute agreement: "
                f"overall={best_bd['overall_sim']:.3f}, deep={best_bd['deep_sim']:.3f}, "
                f"hair={best_bd['hair_sim']:.3f}, clothing={best_bd['clothing_color_sim']:.3f}"
            ]
            return SuppliedSheetMatch(
                matched=True,
                sheet_name=best_name,
                sheet_path=str(best_path),
                overall_similarity=best_bd["overall_sim"],
                component_scores=best_bd,
                matching_evidence=ev,
            )

        reason = (
            f"Best candidate sheet '{best_name}' did not meet multi-attribute match criteria: "
            + ", ".join(failed)
            + ". Using video-derived appearance instead."
        )
        return SuppliedSheetMatch(
            matched=False,
            sheet_name=best_name,
            sheet_path=str(best_path),
            overall_similarity=best_bd["overall_sim"],
            component_scores=best_bd,
            mismatch_reason=reason,
        )
