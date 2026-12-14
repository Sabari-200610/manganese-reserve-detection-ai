"""Feature extraction module for spectral mineral indices and terrain derivatives."""

from pathlib import Path
import numpy as np
import pandas as pd


def compute_spectral_indices(
    bands: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Compute mineral alteration and vegetation spectral indices from multispectral bands.

    Expected indices include ferric iron ratio, ferrous iron ratio,
    clay/hydroxyl index, and NDVI.

    Args:
        bands: Mapping of band names (e.g., 'blue', 'green', 'red', 'nir', 'swir1', 'swir2')
            to 2D numpy arrays.

    Returns:
        Dictionary mapping index names to 2D numpy arrays.
    """
    raise NotImplementedError


def compute_terrain_features(
    dem: np.ndarray,
    pixel_size_m: float,
) -> dict[str, np.ndarray]:
    """Derive terrain features (elevation, slope) from a digital elevation model.

    Args:
        dem: 2D array of elevation values in meters.
        pixel_size_m: Spatial resolution of the DEM in meters.

    Returns:
        Dictionary containing 'elevation' and 'slope' 2D numpy arrays.
    """
    raise NotImplementedError


def sample_features_at_points(
    raster_path: Path,
    points_df: pd.DataFrame,
) -> pd.DataFrame:
    """Extract raster feature values at labeled deposit and non-deposit coordinates.

    Args:
        raster_path: Path to the multi-band feature stack GeoTIFF.
        points_df: DataFrame containing 'lon', 'lat', and 'label' columns.

    Returns:
        DataFrame with extracted feature columns merged with point labels.
    """
    raise NotImplementedError
