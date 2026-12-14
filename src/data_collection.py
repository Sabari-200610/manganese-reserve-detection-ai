"""Data collection module for acquiring satellite imagery and elevation data via Google Earth Engine."""

from pathlib import Path
from typing import Any


def initialize_earth_engine(project_id: str | None = None) -> None:
    """Initialize the Google Earth Engine Python API client.

    Args:
        project_id: Optional Google Cloud project ID linked to Earth Engine.
    """
    raise NotImplementedError


def fetch_sentinel2_composite(
    bbox: tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    max_cloud_pct: int = 10,
) -> Any:
    """Build a cloud-masked Sentinel-2 surface reflectance median composite.

    Args:
        bbox: Bounding box as (min_lon, min_lat, max_lon, max_lat) in EPSG:4326.
        start_date: Inclusive start date in YYYY-MM-DD format.
        end_date: Inclusive end date in YYYY-MM-DD format.
        max_cloud_pct: Maximum scene cloud cover percentage to include.

    Returns:
        An Earth Engine Image representing the median composite.
    """
    raise NotImplementedError


def fetch_srtm_dem(bbox: tuple[float, float, float, float]) -> Any:
    """Fetch SRTM digital elevation data clipped to the study area bounding box.

    Args:
        bbox: Bounding box as (min_lon, min_lat, max_lon, max_lat) in EPSG:4326.

    Returns:
        An Earth Engine Image containing elevation in meters.
    """
    raise NotImplementedError


def export_raster_to_local(
    ee_image: Any,
    bbox: tuple[float, float, float, float],
    output_path: Path,
    scale: int = 30,
) -> Path:
    """Export an Earth Engine image to a local GeoTIFF file.

    Args:
        ee_image: Earth Engine Image to export.
        bbox: Bounding box as (min_lon, min_lat, max_lon, max_lat) in EPSG:4326.
        output_path: Destination file path for the GeoTIFF.
        scale: Spatial resolution in meters.

    Returns:
        Path to the saved GeoTIFF file.
    """
    raise NotImplementedError
