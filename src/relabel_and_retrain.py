"""Relabel strict positives with manual review pit coordinates, extract new features, and retrain."""

import sys
from pathlib import Path
from typing import Any

import ee
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.build_labels import grid_group_id, sample_negatives
from src.config import (
    MIN_NEG_DISTANCE_KM,
    NEG_WINDOW_DEG,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RESULTS_DIR,
    STUDY_AREA,
)
from src.feature_extraction import EE_PROJECT_ID, extract_batch_with_retry
from src.train_model import evaluate_group_kfold


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted p-values."""
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        prev = min(prev, val)
        adj[i] = prev
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def build_reviewed_labels() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build data/raw/labels_reviewed.csv from results/manual_review.csv and labels_strict.csv."""
    rev = pd.read_csv(RESULTS_DIR / "manual_review.csv")
    strict = pd.read_csv(RAW_DATA_DIR / "labels_strict.csv")
    strict_pos = strict[strict["label"] == 1][["name", "lon", "lat", "confidence"]].copy()
    strict_pos["lon_r"] = strict_pos["lon"].round(6)
    strict_pos["lat_r"] = strict_pos["lat"].round(6)

    parivesh = pd.read_csv(RAW_DATA_DIR / "positives_parivesh.csv")
    parivesh_excl = parivesh[
        parivesh["notes"].fillna("").str.upper().str.contains("EXCLUDE", regex=False)
    ][["lon", "lat"]].copy()

    mrds_mn = pd.read_csv(RAW_DATA_DIR / "mrds_india_mn.csv")[["lon", "lat"]].copy()

    pos_rows: list[dict[str, Any]] = []
    excl_points: list[dict[str, float]] = []
    bucket_counts: dict[str, int] = {}

    for _, row in rev.iterrows():
        orig_lon = float(row["lon"])
        orig_lat = float(row["lat"])
        excl_points.append({"lon": orig_lon, "lat": orig_lat})

        bkt = str(row["bucket"]).strip().upper() if pd.notna(row["bucket"]) and str(row["bucket"]).strip() else "EMPTY"
        bucket_counts[bkt] = bucket_counts.get(bkt, 0) + 1

        if bkt in {"C", "D"}:
            continue

        match = strict_pos[
            (strict_pos["name"] == row["name"])
            & (strict_pos["lon_r"] == round(orig_lon, 6))
            & (strict_pos["lat_r"] == round(orig_lat, 6))
        ]
        conf = str(match.iloc[0]["confidence"]) if not match.empty else "medium"

        if bkt in {"A", "B"}:
            use_lon = float(row["pit_lon"]) if pd.notna(row["pit_lon"]) and str(row["pit_lon"]).strip() else orig_lon
            use_lat = float(row["pit_lat"]) if pd.notna(row["pit_lat"]) and str(row["pit_lat"]).strip() else orig_lat
            excl_points.append({"lon": use_lon, "lat": use_lat})
            r_status = "reviewed"
        else:
            use_lon, use_lat = orig_lon, orig_lat
            r_status = "unreviewed"

        pos_rows.append(
            {
                "lon": use_lon,
                "lat": use_lat,
                "label": 1,
                "source": row["source"],
                "confidence": conf,
                "group_id": grid_group_id(use_lon, use_lat),
                "name": row["name"],
                "DEV_STAT": row["DEV_STAT"],
                "review_status": r_status,
            }
        )

    pos_df = pd.DataFrame(pos_rows)
    excl_df = pd.concat(
        [pd.DataFrame(excl_points), parivesh_excl, mrds_mn],
        ignore_index=True,
    ).drop_duplicates()

    neg_df = sample_negatives(
        positives=pos_df,
        exclusion_sites=excl_df,
        neg_ratio=2.0,
        window_deg=NEG_WINDOW_DEG,
        min_dist_km=MIN_NEG_DISTANCE_KM,
        min_neg_sep_km=1.0,
        seed=RANDOM_SEED,
    )
    neg_df["DEV_STAT"] = "n/a"
    neg_df["review_status"] = "n/a"

    cols = ["lon", "lat", "label", "source", "confidence", "group_id", "name", "DEV_STAT", "review_status"]
    labels_rev = pd.concat([pos_df[cols], neg_df[cols]], ignore_index=True)
    out_path = RAW_DATA_DIR / "labels_reviewed.csv"
    labels_rev.to_csv(out_path, index=False)

    min_lon, min_lat, max_lon, max_lat = STUDY_AREA
    in_odisha = pos_df[
        (pos_df["lon"] >= min_lon)
        & (pos_df["lon"] <= max_lon)
        & (pos_df["lat"] >= min_lat)
        & (pos_df["lat"] <= max_lat)
    ]

    print("=== REVIEWED LABELS SUMMARY ===")
    print(f"Bucket counts: {bucket_counts}")
    print(f"Positives by review_status: {pos_df['review_status'].value_counts().to_dict()}")
    print(f"Positives: {len(pos_df)}, Negatives: {len(neg_df)}, Total: {len(labels_rev)}")
    print(f"Distinct groups: {labels_rev['group_id'].nunique()}")
    print(f"Positives inside Odisha bbox {STUDY_AREA}: {len(in_odisha)}")
    return labels_rev, pos_df


def extract_reviewed_features(labels_rev: pd.DataFrame) -> pd.DataFrame:
    """Reuse unchanged features from features.csv and extract only new/modified points via EE."""
    existing = pd.read_csv(PROCESSED_DATA_DIR / "features.csv").copy()
    existing["lon_r"] = existing["lon"].round(7)
    existing["lat_r"] = existing["lat"].round(7)
    fcols = [c for c in existing.columns if c.endswith("_r300") or c.endswith("_r1000")]

    work = labels_rev.copy()
    work["lon_r"] = work["lon"].round(7)
    work["lat_r"] = work["lat"].round(7)

    merged = work.merge(existing[["lon_r", "lat_r"] + fcols].drop_duplicates(["lon_r", "lat_r"]), on=["lon_r", "lat_r"], how="left")
    need_mask = merged[fcols[0]].isna()
    reused_count = int((~need_mask).sum())
    to_extract = merged.loc[need_mask].copy().reset_index(drop=True)
    print(f"\nReusing {reused_count} existing feature rows; extracting {len(to_extract)} new/updated points from EE...", flush=True)

    if not to_extract.empty:
        ee.Initialize(project=EE_PROJECT_ID)
        to_extract["pt_idx"] = to_extract.index
        extracted_rows: list[dict[str, Any]] = []
        for gid, grp in to_extract.groupby("group_id", sort=True):
            pts = grp[["pt_idx", "lon", "lat", "name"]].to_dict(orient="records")
            print(f"  Extracting group {gid} ({len(pts)} points)...", flush=True)
            extracted_rows.extend(extract_batch_with_retry(pts))

        new_feat = pd.DataFrame(extracted_rows)
        new_merged = to_extract[["pt_idx", "lon_r", "lat_r"]].merge(new_feat, on="pt_idx", how="left").drop(columns=["pt_idx"])
        # Update merged rows
        merged = merged.set_index(["lon_r", "lat_r"])
        new_merged = new_merged.set_index(["lon_r", "lat_r"])
        merged.update(new_merged)
        merged = merged.reset_index()

    missing_mask = merged[fcols].isna().any(axis=1)
    if missing_mask.any():
        dropped = merged.loc[missing_mask, ["name", "lon", "lat", "group_id"]]
        print(f"Dropping {len(dropped)} row(s) with missing feature values:")
        print(dropped.to_string(index=False))
        merged = merged.loc[~missing_mask].reset_index(drop=True)
    else:
        print("No rows with missing feature values.")

    out_cols = ["lon", "lat", "group_id", "name"] + fcols
    out_df = merged[out_cols].drop_duplicates(subset=["lon", "lat"]).reset_index(drop=True)
    out_path = PROCESSED_DATA_DIR / "features_reviewed.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {len(out_df)} rows to {out_path}")
    return merged.drop(columns=["lon_r", "lat_r"]).reset_index(drop=True)


def run_univariate_corrected(df: pd.DataFrame) -> pd.DataFrame:
    """Compute single-feature ROC-AUC, Mann-Whitney p-values, Bonferroni and BH corrections."""
    fcols = [c for c in df.columns if c.endswith("_r300") or c.endswith("_r1000")]
    y = df["label"].to_numpy(dtype=int)

    rows: list[dict[str, Any]] = []
    for col in fcols:
        vals = df[col].to_numpy(dtype=float)
        auc_raw = float(roc_auc_score(y, vals))
        auc_abs = max(auc_raw, 1.0 - auc_raw)
        direction = "+" if auc_raw >= 0.5 else "-"
        _, pval = mannwhitneyu(vals[y == 1], vals[y == 0], alternative="two-sided")
        rows.append(
            {
                "feature": col,
                "roc_auc_raw": auc_raw,
                "roc_auc_abs": auc_abs,
                "direction": direction,
                "mannwhitney_p": float(pval),
                "pos_mean": float(vals[y == 1].mean()),
                "neg_mean": float(vals[y == 0].mean()),
            }
        )

    res = pd.DataFrame(rows)
    res["p_bonferroni"] = np.clip(res["mannwhitney_p"] * len(res), 0.0, 1.0)
    res["p_bh"] = benjamini_hochberg(res["mannwhitney_p"].to_numpy())
    res = res.sort_values("roc_auc_abs", ascending=False).reset_index(drop=True)
    return res


def fmt_md(df: pd.DataFrame) -> str:
    """Format DataFrame as GitHub-flavored markdown table."""
    cols = list(df.columns)
    hdr = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.values) + " |" for _, r in df.iterrows()]
    return "\n".join([hdr, sep, *rows])


def main() -> None:
    """Run relabeling, incremental feature extraction, retraining, and comparison."""
    labels_rev, pos_df = build_reviewed_labels()
    df_rev = extract_reviewed_features(labels_rev)

    r300_cols = [c for c in df_rev.columns if c.endswith("_r300")]
    r1000_cols = [c for c in df_rev.columns if c.endswith("_r1000")]
    feature_sets = {"r300": r300_cols, "r1000": r1000_cols}
    model_names = ["RandomForest", "XGBoost", "LogisticRegression"]

    metrics_rows: list[dict[str, Any]] = []
    reviewed_desc_rows: list[dict[str, Any]] = []

    # Identify the 5 reviewed positives and their matched negatives
    rev_pos_names = set(df_rev.loc[df_rev["review_status"] == "reviewed", "name"])
    rev_neg_indices: list[int] = []
    for idx, r in df_rev.iterrows():
        if r["label"] == 1 and r["review_status"] == "reviewed":
            rev_neg_indices.append(idx)
        elif r["label"] == 0:
            # neg name format: neg_{gid}_{pos_idx}_{k}
            parts = str(r["name"]).split("_")
            # match by group_id of reviewed positives
            if r["group_id"] in set(df_rev.loc[df_rev["review_status"] == "reviewed", "group_id"]):
                rev_neg_indices.append(idx)

    # Exact matched negatives: sample_negatives names them neg_{gid}_{pos_row_idx}_{k}
    rev_pos_indices = set(df_rev.index[df_rev["review_status"] == "reviewed"].tolist())
    matched_mask = df_rev["review_status"] == "reviewed"
    for idx, r in df_rev.iterrows():
        if r["label"] == 0:
            toks = str(r["name"]).split("_")
            try:
                p_idx = int(toks[-2])
                if p_idx in rev_pos_indices:
                    matched_mask.iloc[idx] = True
            except (ValueError, IndexError):
                pass

    for rad_name, fcols in feature_sets.items():
        for m_name in model_names:
            summary, oof_prob, oof_pred = evaluate_group_kfold(df_rev, fcols, m_name)
            row = {"dataset": "reviewed", "radius": rad_name, "model": m_name}
            row.update(summary)
            metrics_rows.append(row)

            # Descriptive OOF check on the 5 reviewed positives + their matched negatives
            sub_y = df_rev.loc[matched_mask, "label"].to_numpy(dtype=int)
            sub_p = oof_prob[matched_mask.to_numpy()]
            sub_pred = oof_pred[matched_mask.to_numpy()]
            reviewed_desc_rows.append(
                {
                    "radius": rad_name,
                    "model": m_name,
                    "n_samples": len(sub_y),
                    "n_pos": int((sub_y == 1).sum()),
                    "n_neg": int((sub_y == 0).sum()),
                    "precision": float(precision_score(sub_y, sub_pred, zero_division=0)),
                    "recall": float(recall_score(sub_y, sub_pred, zero_division=0)),
                    "f1": float(f1_score(sub_y, sub_pred, zero_division=0)),
                    "roc_auc": float(roc_auc_score(sub_y, sub_p)) if len(np.unique(sub_y)) > 1 else np.nan,
                }
            )

    metrics_rev_df = pd.DataFrame(metrics_rows)
    metrics_rev_df.to_csv(RESULTS_DIR / "metrics_reviewed.csv", index=False)

    # Univariate + multiple-testing correction
    uni_df = run_univariate_corrected(df_rev)
    surviving = uni_df[uni_df["p_bh"] < 0.05]
    ndvi_rows = uni_df[uni_df["feature"].isin(["ndvi_r300", "ndvi_r1000"])]

    # Side-by-side comparison with previous strict baseline
    prev_df = pd.read_csv(RESULTS_DIR / "metrics.csv")
    prev_strict = prev_df[prev_df["dataset"] == "strict"][
        ["radius", "model", "precision_mean", "recall_mean", "f1_mean", "roc_auc_mean"]
    ].rename(
        columns={
            "precision_mean": "prev_prec",
            "recall_mean": "prev_rec",
            "f1_mean": "prev_f1",
            "roc_auc_mean": "prev_auc",
        }
    )
    curr_sub = metrics_rev_df[
        ["radius", "model", "precision_mean", "recall_mean", "f1_mean", "roc_auc_mean"]
    ].rename(
        columns={
            "precision_mean": "rev_prec",
            "recall_mean": "rev_rec",
            "f1_mean": "rev_f1",
            "roc_auc_mean": "rev_auc",
        }
    )
    comp_df = prev_strict.merge(curr_sub, on=["radius", "model"])
    comp_df["delta_f1"] = comp_df["rev_f1"] - comp_df["prev_f1"]
    comp_df["delta_auc"] = comp_df["rev_auc"] - comp_df["prev_auc"]

    comp_lines = [
        "# Baseline (`labels_strict`) vs Reviewed (`labels_reviewed`) Comparison",
        "",
        fmt_md(comp_df),
        "",
        "## Descriptive Check on Reviewed Subset Only (5 Reviewed Positives + 10 Matched Negatives)",
        "> **Note:** Descriptive OOF check only — too few samples (n=15) for standalone cross-validation.",
        "",
        fmt_md(pd.DataFrame(reviewed_desc_rows)),
        "",
    ]
    (RESULTS_DIR / "comparison.md").write_text("\n".join(comp_lines), encoding="utf-8")

    # Training report reviewed
    min_lon, min_lat, max_lon, max_lat = STUDY_AREA
    n_odisha_pos = int(
        (
            (pos_df["lon"] >= min_lon)
            & (pos_df["lon"] <= max_lon)
            & (pos_df["lat"] >= min_lat)
            & (pos_df["lat"] <= max_lat)
        ).sum()
    )
    n_odisha_all = int(
        (
            (df_rev["lon"] >= min_lon)
            & (df_rev["lon"] <= max_lon)
            & (df_rev["lat"] >= min_lat)
            & (df_rev["lat"] <= max_lat)
        ).sum()
    )
    report_lines = [
        "# Reviewed Label Retraining Report (Pilot)",
        "",
        "## Caveats & Limitations",
        "- **5 reviewed positives only**: Only 5 positives have visually checked pit coordinates; **20 positives still carry unverified MRDS coordinates**.",
        "- **Estimated pit coordinates**: Reviewed pit positions are estimates from Google Earth screenshots (about **100 m or more error**).",
        f"- **Small Odisha study-area sample**: Only **{n_odisha_pos} positives** ({n_odisha_all} total points including matched negatives) fall inside the Odisha study bbox.",
        "- **Regional spectral differences**: Pit lakes (flooded pits) in Goa differ spectrally from dry open-cast pits in Odisha.",
        "- **Pilot numbers**: Results are exploratory and should not be used for production targeting.",
        "",
        "## 5-Fold GroupKFold Metrics (`labels_reviewed`)",
        fmt_md(metrics_rev_df[["radius", "model", "precision_mean", "precision_std", "recall_mean", "recall_std", "f1_mean", "f1_std", "roc_auc_mean", "roc_auc_std"]]),
        "",
        "## Descriptive Check: 5 Reviewed Positives + 10 Matched Negatives",
        "> Descriptive check only — too few for cross-validation.",
        "",
        fmt_md(pd.DataFrame(reviewed_desc_rows)),
        "",
        "## Univariate Feature Check (Mann-Whitney U + Bonferroni / Benjamini-Hochberg)",
        f"- **Features surviving BH (`p_bh < 0.05`)**: {len(surviving)} ({list(surviving['feature']) if not surviving.empty else 'None'})",
        f"- **Features surviving Bonferroni (`p_bonferroni < 0.05`)**: {int((uni_df['p_bonferroni'] < 0.05).sum())}",
        "",
        "### Top 10 Univariate Features",
        fmt_md(uni_df.head(10)[["feature", "roc_auc_abs", "direction", "mannwhitney_p", "p_bh", "p_bonferroni"]]),
        "",
        "### NDVI Check (Vegetation Confound)",
        fmt_md(ndvi_rows[["feature", "roc_auc_raw", "roc_auc_abs", "direction", "mannwhitney_p", "p_bh", "pos_mean", "neg_mean"]]),
        "",
    ]
    (RESULTS_DIR / "training_report_reviewed.md").write_text("\n".join(report_lines), encoding="utf-8")

    print("\n=== SIDE-BY-SIDE COMPARISON ===")
    print(comp_df.to_string(index=False))
    print("\n=== DESCRIPTIVE CHECK (5 REVIEWED POS + 10 MATCHED NEG) ===")
    print(pd.DataFrame(reviewed_desc_rows).to_string(index=False))
    print("\n=== UNIVARIATE SURVIVING BH (p_bh < 0.05) ===")
    print(surviving[["feature", "roc_auc_abs", "direction", "mannwhitney_p", "p_bh", "p_bonferroni"]].to_string(index=False) if not surviving.empty else "None")
    print("\n=== NDVI VEGETATION CONFOUND CHECK ===")
    print(ndvi_rows[["feature", "roc_auc_raw", "direction", "mannwhitney_p", "p_bh", "pos_mean", "neg_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
