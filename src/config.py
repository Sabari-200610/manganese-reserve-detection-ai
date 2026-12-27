"""Configuration constants for the Manganese Reserve Detection AI project."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# Study area: Keonjhar-Sundergarh belt, Odisha, India
# Bounding box [min_lon, min_lat, max_lon, max_lat] in WGS84 (EPSG:4326).
STUDY_AREA_BBOX: tuple[float, float, float, float] = (85.0, 21.5, 85.8, 22.1)
STUDY_AREA: tuple[float, float, float, float] = STUDY_AREA_BBOX

# Coordinate reference systems
WGS84_CRS = "EPSG:4326"
ANALYSIS_CRS = "EPSG:32645"  # UTM Zone 45N (Odisha, India)

# Satellite imagery parameters
SENTINEL2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
SRTM_COLLECTION = "USGS/SRTMGL1_003"
ASTER_COLLECTION = "ASTER/AST_L1T_003"
LANDSAT_COLLECTION = "LANDSAT/LC08/C02/T1_L2"

DEFAULT_START_DATE = "2023-01-01"
DEFAULT_END_DATE = "2023-04-30"
MAX_CLOUD_COVER_PCT = 10

# Sampling and modeling constants
NON_DEPOSIT_MIN_BUFFER_METERS = 2500  # 2-3 km buffer around known deposits
RANDOM_STATE = 42
RANDOM_SEED = 42
NEG_RATIO = 1.0
MIN_NEG_DISTANCE_KM = 3
NEG_WINDOW_DEG = 0.4
DEDUPE_KM = 2
N_SPATIAL_FOLDS = 5

AREA_LEVEL_NAMES: tuple[str, ...] = (
    "Adilabad",
    "Baihar",
    "Barbil",
    "Chaibasa Area",
    "Junewani Mines Area: Junewani Mi",
    "Maharashtra/Mahya Pradesh Area",
    "Orissa Deposits",
    "Orissa State",
)

# Prospectivity classification thresholds (Low / Medium / High)
PROSPECTIVITY_THRESHOLDS: dict[str, tuple[float, float]] = {
    "low": (0.0, 0.33),
    "medium": (0.33, 0.66),
    "high": (0.66, 1.0),
}
