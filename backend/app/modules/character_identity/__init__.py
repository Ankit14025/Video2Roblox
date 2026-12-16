"""Module 3: Character Identity Agent — multi-object tracking and cross-scene Re-ID."""

from .embedder import AppearanceEmbedder, CropAppearance
from .tracker import CharacterIdentityTracker

__all__ = ["AppearanceEmbedder", "CropAppearance", "CharacterIdentityTracker"]
