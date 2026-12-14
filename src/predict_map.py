"""Prospectivity map prediction and classification module."""

from pathlib import Path
from typing import Any
import numpy as np


def predict_prospectivity_raster(
    model: Any,
    feature_raster_path: Path,
    output_prob_path: Path,
) -> Path:
    """Run trained model inference across a full feature stack GeoTIFF.

    Args:
        model: Trained classifier supporting predict_proba.
        feature_raster_path: Path to the multi-band input feature GeoTIFF.
        output_prob_path: Destination path for the continuous probability GeoTIFF.

    Returns:
        Path to the generated prospectivity probability GeoTIFF.
    """
    raise NotImplementedError


def classify_prospectivity_zones(
    prob_array: np.ndarray,
    thresholds: dict[str, tuple[float, float]],
) -> np.ndarray:
    """Classify continuous prospectivity probabilities into discrete potential zones.

    Args:
        prob_array: 2D array of predicted deposit probabilities in [0, 1].
        thresholds: Mapping of zone names ('low', 'medium', 'high') to (min, max) bounds.

    Returns:
        2D integer array encoding Low (1), Medium (2), and High (3) prospectivity zones.
    """
    raise NotImplementedError
