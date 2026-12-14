"""Model training and spatial cross-validation module for manganese prospectivity."""

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


def create_spatial_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Assign spatial cross-validation fold indices to prevent spatial autocorrelation leakage.

    Args:
        df: DataFrame containing 'lon' and 'lat' columns.
        n_splits: Number of spatial folds.
        random_state: Random seed for spatial clustering.

    Returns:
        1D array of fold assignments aligned with df rows.
    """
    raise NotImplementedError


def train_random_forest(
    X: pd.DataFrame,
    y: pd.Series,
    folds: np.ndarray,
    random_state: int = 42,
) -> tuple[Any, dict[str, float]]:
    """Train and evaluate a Random Forest classifier using spatial cross-validation.

    Args:
        X: Feature matrix.
        y: Binary target series (1 = deposit, 0 = non-deposit).
        folds: Spatial CV fold assignments.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (fitted model, evaluation metrics dict with precision, recall, f1, auc).
    """
    raise NotImplementedError


def train_xgboost(
    X: pd.DataFrame,
    y: pd.Series,
    folds: np.ndarray,
    random_state: int = 42,
) -> tuple[Any, dict[str, float]]:
    """Train and evaluate an XGBoost classifier using spatial cross-validation.

    Args:
        X: Feature matrix.
        y: Binary target series (1 = deposit, 0 = non-deposit).
        folds: Spatial CV fold assignments.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (fitted model, evaluation metrics dict with precision, recall, f1, auc).
    """
    raise NotImplementedError


def save_model(model: Any, output_path: Path) -> Path:
    """Persist a trained model artifact to disk.

    Args:
        model: Trained scikit-learn or XGBoost estimator.
        output_path: Destination file path.

    Returns:
        Path to the saved model file.
    """
    raise NotImplementedError
