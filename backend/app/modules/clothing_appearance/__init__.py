"""Module 5: Clothing and Appearance Engine — segmentation, sheet matching, and R15 mapping."""

from .analyzer import AppearanceAnalyzer
from .segmenter import ForegroundSegmenter
from .sheet_matcher import SuppliedSheetMatcher

__all__ = ["AppearanceAnalyzer", "ForegroundSegmenter", "SuppliedSheetMatcher"]
