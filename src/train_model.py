"""Train and evaluate baseline prospectivity models with GroupKFold and LOGO CV."""

import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import (
    N_SPATIAL_FOLDS,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RESULTS_DIR,
    STUDY_AREA,
)

MODELS_DIR = PROJECT_ROOT / "models"


def make_model(model_name: str, scale_pos_weight: float = 1.0) -> Any:
    """Instantiate one of the three baseline classifiers."""
    if model_name == "RandomForest":
        return RandomForestClassifier(class_weight="balanced", random_state=RANDOM_SEED)
    if model_name == "XGBoost":
        return XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_SEED,
            eval_metric="logloss",
        )
    if model_name == "LogisticRegression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def load_dataset(labels_path: Path, features_df: pd.DataFrame) -> pd.DataFrame:
    """Merge label CSV with extracted features on rounded (lon, lat)."""
    lbl = pd.read_csv(labels_path).copy()
    lbl["lon_r"] = lbl["lon"].round(7)
    lbl["lat_r"] = lbl["lat"].round(7)

    feat = features_df.copy()
    feat["lon_r"] = feat["lon"].round(7)
    feat["lat_r"] = feat["lat"].round(7)
    feat_cols = [c for c in feat.columns if c.endswith("_r300") or c.endswith("_r1000")]

    merged = lbl.merge(feat[["lon_r", "lat_r"] + feat_cols], on=["lon_r", "lat_r"], how="inner")
    return merged.drop(columns=["lon_r", "lat_r"]).reset_index(drop=True)


def evaluate_group_kfold(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
    n_splits: int = N_SPATIAL_FOLDS,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run GroupKFold CV and return summary metrics plus out-of-fold predictions."""
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)
    groups = df["group_id"].to_numpy()

    gkf = GroupKFold(n_splits=n_splits)
    oof_prob = np.zeros(len(df), dtype=float)
    oof_pred = np.zeros(len(df), dtype=int)

    fold_metrics: list[dict[str, float]] = []
    for train_idx, val_idx in gkf.split(X, y, groups):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        n_pos = int((y_tr == 1).sum())
        n_neg = int((y_tr == 0).sum())
        spw = (n_neg / n_pos) if n_pos > 0 else 1.0

        clf = make_model(model_name, scale_pos_weight=spw)
        clf.fit(X_tr, y_tr)

        prob = clf.predict_proba(X_va)[:, 1]
        pred = clf.predict(X_va)
        oof_prob[val_idx] = prob
        oof_pred[val_idx] = pred

        tn, fp, fn, tp = confusion_matrix(y_va, pred, labels=[0, 1]).ravel()
        auc = roc_auc_score(y_va, prob) if len(np.unique(y_va)) > 1 else np.nan
        fold_metrics.append(
            {
                "precision": precision_score(y_va, pred, zero_division=0),
                "recall": recall_score(y_va, pred, zero_division=0),
                "f1": f1_score(y_va, pred, zero_division=0),
                "roc_auc": auc,
                "tn": float(tn),
                "fp": float(fp),
                "fn": float(fn),
                "tp": float(tp),
            }
        )

    fm_df = pd.DataFrame(fold_metrics)
    summary: dict[str, Any] = {}
    for col in ["precision", "recall", "f1", "roc_auc", "tn", "fp", "fn", "tp"]:
        summary[f"{col}_mean"] = float(fm_df[col].mean())
        summary[f"{col}_std"] = float(fm_df[col].std(ddof=1))
    return summary, oof_prob, oof_pred


def run_logo_evaluation(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_name: str,
) -> pd.DataFrame:
    """Run Leave-One-Group-Out CV and return per-group metrics."""
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)
    groups = df["group_id"].to_numpy()

    min_lon, min_lat, max_lon, max_lat = STUDY_AREA
    in_odisha = (
        (df["label"] == 1)
        & (df["lon"] >= min_lon)
        & (df["lon"] <= max_lon)
        & (df["lat"] >= min_lat)
        & (df["lat"] <= max_lat)
    )

    logo = LeaveOneGroupOut()
    rows: list[dict[str, Any]] = []
    for train_idx, val_idx in logo.split(X, y, groups):
        gid = str(groups[val_idx[0]])
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]

        n_pos_tr = int((y_tr == 1).sum())
        n_neg_tr = int((y_tr == 0).sum())
        spw = (n_neg_tr / n_pos_tr) if n_pos_tr > 0 else 1.0

        clf = make_model(model_name, scale_pos_weight=spw)
        clf.fit(X_tr, y_tr)
        prob = clf.predict_proba(X_va)[:, 1]
        pred = clf.predict(X_va)

        tn, fp, fn, tp = confusion_matrix(y_va, pred, labels=[0, 1]).ravel()
        pos_mask = y_va == 1
        neg_mask = y_va == 0
        rows.append(
            {
                "group_id": gid,
                "model": model_name,
                "n_samples": len(val_idx),
                "n_pos": int(pos_mask.sum()),
                "n_neg": int(neg_mask.sum()),
                "has_odisha_study_pos": bool(in_odisha.iloc[val_idx].any()),
                "mean_prob_pos": float(prob[pos_mask].mean()) if pos_mask.any() else np.nan,
                "mean_prob_neg": float(prob[neg_mask].mean()) if neg_mask.any() else np.nan,
                "precision": float(precision_score(y_va, pred, zero_division=0)),
                "recall": float(recall_score(y_va, pred, zero_division=0)),
                "f1": float(f1_score(y_va, pred, zero_division=0)),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }
        )

    return pd.DataFrame(rows)


def save_plots(
    primary_df: pd.DataFrame,
    primary_oofs: dict[str, tuple[np.ndarray, np.ndarray]],
    best_model_name: str,
    best_estimator: Any,
    feature_cols: list[str],
) -> None:
    """Save confusion_matrix.png, roc_curve.png, and feature_importance.png for primary combo."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    y_true = primary_df["label"].to_numpy(dtype=int)

    # 1. Confusion matrix for best model
    _, best_pred = primary_oofs[best_model_name]
    cm = confusion_matrix(y_true, best_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Non-Deposit (0)", "Deposit (1)"]).plot(ax=ax, cmap="Blues")
    ax.set_title(f"OOF Confusion Matrix: {best_model_name} (strict, r1000)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. ROC curves for all 3 models
    fig, ax = plt.subplots(figsize=(6, 5))
    for m_name, (prob, _) in primary_oofs.items():
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc_val = roc_auc_score(y_true, prob)
        ax.plot(fpr, tpr, label=f"{m_name} (OOF AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("GroupKFold OOF ROC Curves (strict, r1000)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)

    # 3. Feature importance for best model
    if hasattr(best_estimator, "feature_importances_"):
        importances = best_estimator.feature_importances_
    elif hasattr(best_estimator, "named_steps") and hasattr(best_estimator.named_steps["clf"], "coef_"):
        importances = np.abs(best_estimator.named_steps["clf"].coef_[0])
    else:
        importances = np.zeros(len(feature_cols))

    imp_df = pd.DataFrame({"feature": feature_cols, "importance": importances}).sort_values(
        "importance", ascending=True
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp_df["feature"], imp_df["importance"], color="#2b6cb0")
    ax.set_xlabel("Importance")
    ax.set_title(f"Feature Importance: {best_model_name} (strict, r1000)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


def df_to_md(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored markdown table without optional dependencies."""
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, r in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.values]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def write_training_report(
    metrics_df: pd.DataFrame,
    logo_df: pd.DataFrame,
    best_model_name: str,
    n_strict_pos: int,
    n_strict_neg: int,
    n_all_pos: int,
    n_all_neg: int,
) -> None:
    """Write markdown training report with pilot caveats, metrics, and Odisha LOGO summary."""
    odisha_logo = logo_df[logo_df["has_odisha_study_pos"]]
    primary_metrics = metrics_df[
        (metrics_df["dataset"] == "strict") & (metrics_df["radius"] == "r1000")
    ]

    lines = [
        "# Baseline Model Training Report (Pilot)",
        "",
        "## Pilot Caveats & Scope",
        "- **Pilot status**: These numbers are a pilot baseline and should not be treated as production performance.",
        "- **Pooled India-wide training**: Models are trained on pooled deposit points across India with region-matched background negatives.",
        "- **Limited Odisha coverage**: Only **3 Odisha positives** lie inside the Keonjhar–Sundergarh study bbox.",
        "- **Coarse MRDS coordinates**: Most positives come from USGS MRDS with rounded coordinates (`r1000` is used as the primary spatial scale).",
        f"- **Small sample size**: The primary strict set has **{n_strict_pos} positives** and **{n_strict_neg} negatives** (`labels_all` sensitivity set has {n_all_pos} positives / {n_all_neg} negatives).",
        "- **Surface-only sensing**: Sentinel-2 optical/SWIR indices and SRTM terrain capture surface expression only, not subsurface ore bodies.",
        "",
        f"## Best Model (Primary: `strict` + `r1000`): **{best_model_name}**",
        "",
        "## Primary Result (`strict`, `r1000` — 5-Fold GroupKFold)",
        "",
        df_to_md(primary_metrics),
        "",
        "## All Combinations (`(strict, all) x (r300, r1000)`)",
        "",
        df_to_md(metrics_df),
        "",
        f"## Leave-One-Group-Out (LOGO) Summary for Odisha Study Group(s) (`{best_model_name}`)",
        "",
        df_to_md(odisha_logo) if not odisha_logo.empty else "No Odisha study-bbox groups found.",
        "",
    ]
    (RESULTS_DIR / "training_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run GroupKFold evaluation across all combinations, LOGO on primary, and save artifacts."""
    feat_path = PROCESSED_DATA_DIR / "features.csv"
    strict_path = RAW_DATA_DIR / "labels_strict.csv"
    all_path = RAW_DATA_DIR / "labels_all.csv"
    for p in (feat_path, strict_path, all_path):
        if not p.exists():
            print(f"ERROR: Missing required file: {p}", file=sys.stderr)
            sys.exit(1)

    features_df = pd.read_csv(feat_path)
    datasets = {
        "strict": load_dataset(strict_path, features_df),
        "all": load_dataset(all_path, features_df),
    }

    r300_cols = [c for c in features_df.columns if c.endswith("_r300")]
    r1000_cols = [c for c in features_df.columns if c.endswith("_r1000")]
    feature_sets = {"r300": r300_cols, "r1000": r1000_cols}
    model_names = ["RandomForest", "XGBoost", "LogisticRegression"]

    metrics_rows: list[dict[str, Any]] = []
    primary_oofs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for ds_name, df in datasets.items():
        for rad_name, fcols in feature_sets.items():
            for m_name in model_names:
                summary, oof_prob, oof_pred = evaluate_group_kfold(df, fcols, m_name)
                row = {"dataset": ds_name, "radius": rad_name, "model": m_name}
                row.update(summary)
                metrics_rows.append(row)
                if ds_name == "strict" and rad_name == "r1000":
                    primary_oofs[m_name] = (oof_prob, oof_pred)

    metrics_df = pd.DataFrame(metrics_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(RESULTS_DIR / "metrics.csv", index=False)

    # Select best model on primary combination (strict, r1000) by combined AUC & F1
    primary_df_metrics = metrics_df[
        (metrics_df["dataset"] == "strict") & (metrics_df["radius"] == "r1000")
    ].copy()
    primary_df_metrics["score"] = 0.5 * (
        primary_df_metrics["roc_auc_mean"] + primary_df_metrics["f1_mean"]
    )
    best_model_name = str(
        primary_df_metrics.sort_values(["score", "roc_auc_mean", "f1_mean"], ascending=False).iloc[0]["model"]
    )

    # Retrain best model on all primary (strict, r1000) data
    strict_df = datasets["strict"]
    X_full = strict_df[r1000_cols].to_numpy(dtype=float)
    y_full = strict_df["label"].to_numpy(dtype=int)
    spw_full = float((y_full == 0).sum() / max(1, (y_full == 1).sum()))
    best_estimator = make_model(best_model_name, scale_pos_weight=spw_full)
    best_estimator.fit(X_full, y_full)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_estimator,
            "model_name": best_model_name,
            "feature_cols": r1000_cols,
            "dataset": "strict",
            "radius": "r1000",
        },
        MODELS_DIR / "best_model.joblib",
    )

    # LOGO on primary (strict, r1000)
    logo_df = run_logo_evaluation(strict_df, r1000_cols, best_model_name)
    logo_df.to_csv(RESULTS_DIR / "logo_by_group.csv", index=False)

    # Plots & report
    save_plots(strict_df, primary_oofs, best_model_name, best_estimator, r1000_cols)
    all_df = datasets["all"]
    write_training_report(
        metrics_df=metrics_df,
        logo_df=logo_df,
        best_model_name=best_model_name,
        n_strict_pos=int((strict_df["label"] == 1).sum()),
        n_strict_neg=int((strict_df["label"] == 0).sum()),
        n_all_pos=int((all_df["label"] == 1).sum()),
        n_all_neg=int((all_df["label"] == 0).sum()),
    )

    print("=== GROUPKFOLD METRICS ===")
    display_cols = [
        "dataset",
        "radius",
        "model",
        "precision_mean",
        "precision_std",
        "recall_mean",
        "recall_std",
        "f1_mean",
        "f1_std",
        "roc_auc_mean",
        "roc_auc_std",
    ]
    print(metrics_df[display_cols].to_string(index=False))
    print(f"\nBest model (primary strict+r1000): {best_model_name} -> saved to models/best_model.joblib")

    print("\n=== LOGO ODISHA STUDY GROUP(S) ===")
    print(logo_df[logo_df["has_odisha_study_pos"]].to_string(index=False))


if __name__ == "__main__":
    main()
