"""Production-vs-demand shortfall analysis module for India's manganese sector."""

from pathlib import Path
import pandas as pd


def load_mineral_statistics(csv_path: Path) -> pd.DataFrame:
    """Load official Indian manganese production, consumption, and import data.

    Args:
        csv_path: Path to the tabular statistics CSV file.

    Returns:
        Cleaned DataFrame indexed or sorted by year.
    """
    raise NotImplementedError


def compute_shortfall_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate annual domestic supply gap, import dependency ratio, and growth rates.

    Args:
        df: DataFrame with production, demand/consumption, and import columns.

    Returns:
        DataFrame augmented with shortfall and dependency metrics.
    """
    raise NotImplementedError


def project_shortfall(
    df: pd.DataFrame,
    horizon_years: int = 5,
) -> pd.DataFrame:
    """Project near-term manganese production-vs-demand shortfall trends.

    Args:
        df: Historical shortfall DataFrame.
        horizon_years: Number of future years to project.

    Returns:
        DataFrame containing projected production, demand, and shortfall values.
    """
    raise NotImplementedError
