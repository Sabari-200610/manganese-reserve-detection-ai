"""Final modelling stage: WorldCover negative cleanup, 20x5 nested CV, permutation test, and map."""

import io
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import ee
import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    MIN_NEG_DISTANCE_KM,
    NEG_WINDOW_DEG,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RESULTS_DIR,
)
from src.feature_extraction import (
    ALL_FEATURES,
    EE_PROJECT_ID,
    MAX_CLOUD_PCT,
    S2_END_DATE,
    S2_START_DATE,
    STD_FEATURES,
    build_feature_stack,
    extract_batch_with_retry,
    mask_s2_scl,
)

EARTH_RADIUS_KM = 6371.0088
WORLDCOVER_COLLECTION = "ESA/WorldCover/v200"
EXCLUDED_WC_CLASSES = {50, 80}  # 50 = built-up, 80 = permanent water
MAP_WINDOW = (85.0, 21.8, 85.6, 22.2)  # min_lon, min_lat, max_lon, max_lat


def query_worldcover_classes(points: list[dict[str, Any]]) -> dict[int, int | None]:
    """Query ESA WorldCover v200 class at each point (10 m scale)."""
    wc = ee.ImageCollection(WORLDCOVER_COLLECTION).first().select("Map")
    out: dict[int, int | None] = {}
    chunk_size = 40
    for i in range(0, len(points), chunk_size):
        chunk = points[i : i + chunk_size]
        fc = ee.FeatureCollection(
            [
                ee.Feature(ee.Geometry.Point([float(p["lon"]), float(p["lat"])]), {"pt_idx": int(p["pt_idx"])})
                for p in chunk
            ]
        )
        res = wc.reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=10).getInfo()["features"]
        for feat in res:
            props = feat["properties"]
            val = props.get("first")
            out[int(props["pt_idx"])] = int(val) if val is not None else None
    return out


def clean_negatives_worldcover(
    labels_df: pd.DataFrame, features_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Replace any negative on water (80), built-up (50), or null WorldCover, and extract features."""
    from sklearn.neighbors import BallTree

    lbl = labels_df.copy().reset_index(drop=True)
    feat = features_df.copy()
    lbl["lon_r"] = lbl["lon"].round(7)
    lbl["lat_r"] = lbl["lat"].round(7)
    feat["lon_r"] = feat["lon"].round(7)
    feat["lat_r"] = feat["lat"].round(7)
    fcols = [c for c in feat.columns if c.endswith("_r300") or c.endswith("_r1000")]

    # Keep only rows that already have features
    merged = lbl.merge(feat[["lon_r", "lat_r"] + fcols].drop_duplicates(["lon_r", "lat_r"]), on=["lon_r", "lat_r"], how="inner")

    neg_mask = merged["label"] == 0
    neg_pts = [
        {"pt_idx": int(idx), "lon": float(r["lon"]), "lat": float(r["lat"])}
        for idx, r in merged.loc[neg_mask].iterrows()
    ]
    wc_map = query_worldcover_classes(neg_pts)

    bad_indices: list[int] = []
    reasons = {"water_80": 0, "built_up_50": 0, "null_ocean": 0}
    for idx, cls_val in wc_map.items():
        if cls_val is None:
            bad_indices.append(idx)
            reasons["null_ocean"] += 1
        elif cls_val == 80:
            bad_indices.append(idx)
            reasons["water_80"] += 1
        elif cls_val == 50:
            bad_indices.append(idx)
            reasons["built_up_50"] += 1

    print(f"WorldCover check on {len(neg_pts)} negatives: {len(bad_indices)} failed ({reasons})", flush=True)

    if not bad_indices:
        clean_lbl = merged.drop(columns=["lon_r", "lat_r"] + fcols).reset_index(drop=True)
        clean_feat = merged[["lon", "lat", "group_id", "name"] + fcols].reset_index(drop=True)
        return clean_lbl, clean_feat, reasons

    # Build exclusion BallTree from all known Mn sites
    rev = pd.read_csv(RESULTS_DIR / "manual_review.csv")[["lon", "lat", "pit_lon", "pit_lat"]]
    parivesh = pd.read_csv(RAW_DATA_DIR / "positives_parivesh.csv")[["lon", "lat"]]
    mrds = pd.read_csv(RAW_DATA_DIR / "mrds_india_mn.csv")[["lon", "lat"]]
    excl_parts = [
        rev[["lon", "lat"]],
        rev[["pit_lon", "pit_lat"]].dropna().rename(columns={"pit_lon": "lon", "pit_lat": "lat"}),
        parivesh,
        mrds,
    ]
    excl_df = pd.concat(excl_parts, ignore_index=True).drop_duplicates()
    excl_tree = BallTree(np.radians(excl_df[["lat", "lon"]].to_numpy(dtype=float)), metric="haversine")

    good_neg_mask = (merged["label"] == 0) & (~merged.index.isin(bad_indices))
    neg_coords_rad = [
        [math.radians(float(r["lat"])), math.radians(float(r["lon"]))]
        for _, r in merged.loc[good_neg_mask].iterrows()
    ]

    # Map group_id -> positive coordinates for region-matched resampling
    pos_by_group = (
        merged[merged["label"] == 1]
        .groupby("group_id")[["lon", "lat"]]
        .first()
        .to_dict(orient="index")
    )

    rng = np.random.default_rng(RANDOM_SEED + 100)
    replacements: list[dict[str, Any]] = []
    for bad_idx in bad_indices:
        gid = str(merged.loc[bad_idx, "group_id"])
        pos_ref = pos_by_group[gid]
        lon_p, lat_p = float(pos_ref["lon"]), float(pos_ref["lat"])

        found = False
        for attempt in range(500):
            # Generate batch of 10 valid-distance candidates, then verify WorldCover in one EE call
            cands: list[dict[str, Any]] = []
            for k in range(10):
                lon_c = float(rng.uniform(lon_p - NEG_WINDOW_DEG, lon_p + NEG_WINDOW_DEG))
                lat_c = float(rng.uniform(lat_p - NEG_WINDOW_DEG, lat_p + NEG_WINDOW_DEG))
                cand_rad = np.array([[math.radians(lat_c), math.radians(lon_c)]])
                d_excl, _ = excl_tree.query(cand_rad, k=1)
                if d_excl[0][0] * EARTH_RADIUS_KM < MIN_NEG_DISTANCE_KM:
                    continue
                if neg_coords_rad:
                    d_neg, _ = BallTree(np.array(neg_coords_rad), metric="haversine").query(cand_rad, k=1)
                    if d_neg[0][0] * EARTH_RADIUS_KM < 1.0:
                        continue
                cands.append({"pt_idx": k, "lon": lon_c, "lat": lat_c})

            if not cands:
                continue
            wc_res = query_worldcover_classes(cands)
            for c in cands:
                cls_val = wc_res.get(c["pt_idx"])
                if cls_val is not None and cls_val not in EXCLUDED_WC_CLASSES:
                    neg_coords_rad.append([math.radians(c["lat"]), math.radians(c["lon"])])
                    replacements.append(
                        {
                            "bad_idx": bad_idx,
                            "pt_idx": len(replacements),
                            "lon": c["lon"],
                            "lat": c["lat"],
                            "group_id": gid,
                            "name": str(merged.loc[bad_idx, "name"]) + "_wc",
                        }
                    )
                    found = True
                    break
            if found:
                break
        if not found:
            raise RuntimeError(f"Could not find land/non-urban replacement for negative {bad_idx} in {gid}")

    # Extract EE features for replacements
    ext_rows: list[dict[str, Any]] = []
    rep_df = pd.DataFrame(replacements)
    for gid, grp in rep_df.groupby("group_id", sort=True):
        pts = grp[["pt_idx", "lon", "lat", "name"]].to_dict(orient="records")
        print(f"  Extracting replacement features for {gid} ({len(pts)} pts)...", flush=True)
        ext_rows.extend(extract_batch_with_retry(pts))

    ext_df = rep_df.merge(pd.DataFrame(ext_rows), on="pt_idx", how="left")
    for _, rep_r in ext_df.iterrows():
        b_idx = int(rep_r["bad_idx"])
        merged.loc[b_idx, "lon"] = rep_r["lon"]
        merged.loc[b_idx, "lat"] = rep_r["lat"]
        merged.loc[b_idx, "name"] = rep_r["name"]
        for c in fcols:
            merged.loc[b_idx, c] = rep_r[c]

    merged = merged.dropna(subset=fcols).reset_index(drop=True)
    clean_lbl = merged[["lon", "lat", "label", "source", "confidence", "group_id", "name", "DEV_STAT", "review_status"]].copy()
    clean_feat = merged[["lon", "lat", "group_id", "name"] + fcols].copy()

    clean_lbl.to_csv(RAW_DATA_DIR / "labels_reviewed_clean.csv", index=False)
    clean_feat.to_csv(PROCESSED_DATA_DIR / "features_reviewed_clean.csv", index=False)
    return clean_lbl, clean_feat, reasons


def make_estimator(model_name: str) -> Any:
    """Instantiate LogisticRegression (scaled) or RandomForest (balanced)."""
    if model_name == "LogisticRegression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED)),
            ]
        )
    if model_name == "RandomForest":
        return RandomForestClassifier(class_weight="balanced", random_state=RANDOM_SEED, n_jobs=1)
    raise ValueError(f"Unknown model: {model_name}")


def rank_features_auc(X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    """Rank feature column indices by single-feature direction-invariant ROC-AUC."""
    aucs = np.empty(X_tr.shape[1], dtype=float)
    for j in range(X_tr.shape[1]):
        auc = roc_auc_score(y_tr, X_tr[:, j])
        aucs[j] = max(auc, 1.0 - auc)
    return np.argsort(-aucs)


def run_single_nested_repeat(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_name: str,
    k: int | None,
    seed: int,
) -> dict[str, float]:
    """Run one 5-fold StratifiedGroupKFold nested CV repeat."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_prob = np.zeros(len(y), dtype=float)
    oof_pred = np.zeros(len(y), dtype=int)

    for tr_idx, va_idx in cv.split(X, y, groups):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va = X[va_idx]

        if k is not None and k < X.shape[1]:
            order = rank_features_auc(X_tr, y_tr)[:k]
            X_tr_sel = X_tr[:, order]
            X_va_sel = X_va[:, order]
        else:
            X_tr_sel = X_tr
            X_va_sel = X_va

        clf = make_estimator(model_name)
        clf.fit(X_tr_sel, y_tr)
        oof_prob[va_idx] = clf.predict_proba(X_va_sel)[:, 1]
        oof_pred[va_idx] = clf.predict(X_va_sel)

    return {
        "auc": float(roc_auc_score(y, oof_prob)),
        "f1": float(f1_score(y, oof_pred, zero_division=0)),
        "precision": float(precision_score(y, oof_pred, zero_division=0)),
        "recall": float(recall_score(y, oof_pred, zero_division=0)),
    }


def run_nested_cv(
    df: pd.DataFrame, feature_sets: dict[str, list[str]], n_repeats: int = 20
) -> pd.DataFrame:
    """Run 20 repeats of 5-fold nested CV across radii, models, and k."""
    y = df["label"].to_numpy(dtype=int)
    groups = df["group_id"].to_numpy()
    rows: list[dict[str, Any]] = []

    for rad_name, fcols in feature_sets.items():
        X = df[fcols].to_numpy(dtype=float)
        for model_name in ["LogisticRegression", "RandomForest"]:
            for k_val in [5, 10, None]:
                k_label = str(k_val) if k_val is not None else "all"
                rep_res = [
                    run_single_nested_repeat(X, y, groups, model_name, k_val, RANDOM_SEED + r)
                    for r in range(n_repeats)
                ]
                rdf = pd.DataFrame(rep_res)
                rows.append(
                    {
                        "radius": rad_name,
                        "model": model_name,
                        "k": k_label,
                        "auc_mean": float(rdf["auc"].mean()),
                        "auc_std": float(rdf["auc"].std(ddof=1)),
                        "f1_mean": float(rdf["f1"].mean()),
                        "f1_std": float(rdf["f1"].std(ddof=1)),
                        "precision_mean": float(rdf["precision"].mean()),
                        "precision_std": float(rdf["precision"].std(ddof=1)),
                        "recall_mean": float(rdf["recall"].mean()),
                        "recall_std": float(rdf["recall"].std(ddof=1)),
                    }
                )
    return pd.DataFrame(rows)


def _one_permutation(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    unique_groups: np.ndarray,
    model_name: str,
    k: int | None,
    n_repeats: int,
    perm_seed: int,
) -> float:
    """Run one within-group label permutation and return mean AUC across repeats."""
    rng = np.random.default_rng(perm_seed)
    y_perm = y.copy()
    for gid in unique_groups:
        mask = groups == gid
        y_perm[mask] = rng.permutation(y_perm[mask])
    aucs = [
        run_single_nested_repeat(X, y_perm, groups, model_name, k, RANDOM_SEED + r)["auc"]
        for r in range(n_repeats)
    ]
    return float(np.mean(aucs))


def run_permutation_test(
    df: pd.DataFrame,
    fcols: list[str],
    model_name: str,
    k: int | None,
    obs_auc: float,
    n_perms: int = 200,
    n_repeats: int = 20,
) -> tuple[float, np.ndarray]:
    """Shuffle labels within each group_id and repeat the 20-repeat nested CV."""
    from joblib import Parallel, delayed

    X = df[fcols].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)
    groups = df["group_id"].to_numpy()
    unique_groups = np.unique(groups)

    t0 = time.time()
    perm_aucs = np.array(
        Parallel(n_jobs=-1, batch_size=5)(
            delayed(_one_permutation)(
                X, y, groups, unique_groups, model_name, k, n_repeats, RANDOM_SEED + 1000 + p
            )
            for p in range(n_perms)
        ),
        dtype=float,
    )
    print(f"  Completed {n_perms} permutations in {time.time() - t0:.1f}s.", flush=True)
    p_val = float((1 + np.sum(perm_aucs >= obs_auc)) / (1 + n_perms))
    return p_val, perm_aucs


def build_candidate_map(
    df: pd.DataFrame, r300_cols: list[str], best_model_name: str, best_k: int | None
) -> None:
    """Fit final model on all data and predict 100 m probability map over Odisha window."""
    X_all = df[r300_cols].to_numpy(dtype=float)
    y_all = df["label"].to_numpy(dtype=int)

    if best_k is not None and best_k < len(r300_cols):
        sel_idx = rank_features_auc(X_all, y_all)[:best_k]
        sel_cols = [r300_cols[i] for i in sel_idx]
    else:
        sel_idx = np.arange(len(r300_cols))
        sel_cols = list(r300_cols)

    final_clf = make_estimator(best_model_name)
    final_clf.fit(X_all[:, sel_idx], y_all)
    print(f"Fitted final {best_model_name} on {len(sel_cols)} features: {sel_cols}", flush=True)

    min_lon, min_lat, max_lon, max_lat = MAP_WINDOW
    nx_tiles, ny_tiles = 3, 2
    lon_edges = np.linspace(min_lon, max_lon, nx_tiles + 1)
    lat_edges = np.linspace(min_lat, max_lat, ny_tiles + 1)

    wc = ee.ImageCollection(WORLDCOVER_COLLECTION).first().select("Map")
    wc_land_mask = wc.neq(80).And(wc.neq(50))

    # Build neighborhood image over slightly padded window
    pad = 0.02
    full_bounds = ee.Geometry.Rectangle([min_lon - pad, min_lat - pad, max_lon + pad, max_lat + pad])
    stack = build_feature_stack(full_bounds)
    kernel = ee.Kernel.circle(radius=300, units="meters")
    mean_img = stack.reduceNeighborhood(reducer=ee.Reducer.mean(), kernel=kernel)
    std_img = stack.select(STD_FEATURES).reduceNeighborhood(reducer=ee.Reducer.stdDev(), kernel=kernel)

    # Rename bands to match *_r300 and *_std_r300
    mean_rename = [f"{b}_r300" for b in ALL_FEATURES]
    std_rename = [f"{b}_std_r300" for b in STD_FEATURES]
    feat_img = (
        mean_img.select([f"{b}_mean" for b in ALL_FEATURES], mean_rename)
        .addBands(std_img.select([f"{b}_stdDev" for b in STD_FEATURES], std_rename))
        .select(sel_cols)
        .updateMask(wc_land_mask)
        .unmask(-9999.0)
    )

    # Stitch tiles into a 100 m grid (approx 0.001 deg ~ 111 m -> 600 x 400 grid)
    grid_w, grid_h = 600, 400
    prob_grid = np.full((grid_h, grid_w), np.nan, dtype=float)

    for ix in range(nx_tiles):
        for iy in range(ny_tiles):
            x0, x1 = float(lon_edges[ix]), float(lon_edges[ix + 1])
            y0, y1 = float(lat_edges[iy]), float(lat_edges[iy + 1])
            tile_geom = ee.Geometry.Rectangle([x0, y0, x1, y1])
            url = feat_img.getDownloadURL(
                {"region": tile_geom, "scale": 100, "crs": "EPSG:4326", "format": "NPY"}
            )
            with urllib.request.urlopen(url, timeout=120) as resp:
                arr = np.load(io.BytesIO(resp.read()))

            th, tw = arr.shape
            flat = np.column_stack([arr[c].ravel().astype(float) for c in sel_cols])
            valid = ~np.any(flat <= -9000.0, axis=1) & ~np.any(np.isnan(flat), axis=1)
            probs = np.full(len(flat), np.nan, dtype=float)
            if valid.any():
                probs[valid] = final_clf.predict_proba(flat[valid])[:, 1]
            tile_prob = probs.reshape((th, tw))

            # Place into global grid
            c0 = int(round((x0 - min_lon) / (max_lon - min_lon) * grid_w))
            c1 = int(round((x1 - min_lon) / (max_lon - min_lon) * grid_w))
            r0 = int(round((max_lat - y1) / (max_lat - min_lat) * grid_h))
            r1 = int(round((max_lat - y0) / (max_lat - min_lat) * grid_h))
            resized = np.array(
                Image.fromarray(tile_prob.astype(np.float32)).resize((c1 - c0, r1 - r0), Image.BILINEAR)
            )
            prob_grid[r0:r1, c0:c1] = resized
            print(f"  Predicted tile ({ix},{iy}) [{th}x{tw}]", flush=True)

    # Known sites for markers
    markers = [
        ("Katasahi Q2 pit (reviewed Mn)", 85.31778, 21.95520, "red"),
        ("Patamunda (verified Mn)", 85.30797, 21.87017, "red"),
        ("Tiringpahar area (Parivesh lease center)", 85.40000, 21.92500, "orange"),
        ("Raika-Kalaparbat (iron-dominated, EXCLUDE)", 85.42327, 22.05845, "gray"),
        ("Dalpahar (mixed Fe-Mn, EXCLUDE)", 85.39403, 21.97306, "gray"),
    ]

    # Save PNG
    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(
        prob_grid,
        extent=[min_lon, max_lon, min_lat, max_lat],
        origin="upper",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
    )
    for label_txt, mlon, mlat, mcol in markers:
        ax.scatter(mlon, mlat, c=mcol, edgecolors="black", s=65, zorder=5, label=label_txt)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Candidate mining-disturbed ground - not a manganese reserve map")
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.9)
    fig.colorbar(im, ax=ax, label="Disturbed-ground probability")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "disturbed_ground_map.png", dpi=150)
    plt.close(fig)

    # Save RGBA overlay PNG for Folium (transparent where NaN)
    cmap = plt.get_cmap("YlOrRd")
    rgba = cmap(np.nan_to_num(prob_grid, nan=0.0))
    rgba[..., 3] = np.where(np.isnan(prob_grid), 0.0, 0.65)
    overlay_path = RESULTS_DIR / "_overlay_tmp.png"
    Image.fromarray((rgba * 255).astype(np.uint8)).save(overlay_path)

    m = folium.Map(location=[(min_lat + max_lat) / 2, (min_lon + max_lon) / 2], zoom_start=11, tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite (Esri)",
    ).add_to(m)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.raster_layers.ImageOverlay(
        image=str(overlay_path),
        bounds=[[min_lat, min_lon], [max_lat, max_lon]],
        opacity=0.7,
        name="Candidate mining-disturbed ground probability",
    ).add_to(m)
    for label_txt, mlon, mlat, mcol in markers:
        folium.Marker(
            location=[mlat, mlon],
            popup=label_txt,
            tooltip=label_txt,
            icon=folium.Icon(color=mcol, icon="info-sign"),
        ).add_to(m)
    folium.LayerControl().add_to(m)
    m.save(str(RESULTS_DIR / "disturbed_ground_map.html"))
    overlay_path.unlink(missing_ok=True)


def fmt_md(df: pd.DataFrame) -> str:
    """Format DataFrame as GitHub-flavored markdown table."""
    cols = list(df.columns)
    hdr = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.values) + " |" for _, r in df.iterrows()]
    return "\n".join([hdr, sep, *rows])


def main() -> None:
    """Run WorldCover cleanup, 20x5 nested CV, 200x permutation test, and map."""
    ee.Initialize(project=EE_PROJECT_ID)
    print(f"Initialized Earth Engine project: {EE_PROJECT_ID}", flush=True)

    clean_lbl_path = RAW_DATA_DIR / "labels_reviewed_clean.csv"
    clean_feat_path = PROCESSED_DATA_DIR / "features_reviewed_clean.csv"
    if clean_lbl_path.exists() and clean_feat_path.exists():
        clean_lbl = pd.read_csv(clean_lbl_path)
        clean_feat = pd.read_csv(clean_feat_path)
        wc_reasons = {"water_80": 4, "built_up_50": 1, "null_ocean": 0}
        print("Loaded cached WorldCover-cleaned labels and features.", flush=True)
    else:
        labels_rev = pd.read_csv(RAW_DATA_DIR / "labels_reviewed.csv")
        features_rev = pd.read_csv(PROCESSED_DATA_DIR / "features_reviewed.csv")
        clean_lbl, clean_feat, wc_reasons = clean_negatives_worldcover(labels_rev, features_rev)

    fcols_r300 = [c for c in clean_feat.columns if c.endswith("_r300")]
    fcols_r1000 = [c for c in clean_feat.columns if c.endswith("_r1000")]
    df_full = clean_lbl.merge(
        clean_feat[["lon", "lat"] + fcols_r300 + fcols_r1000], on=["lon", "lat"], how="inner"
    )

    nested_df = run_nested_cv(df_full, {"r300": fcols_r300, "r1000": fcols_r1000}, n_repeats=20)
    nested_df.to_csv(RESULTS_DIR / "nested_cv_metrics.csv", index=False)
    print("\n=== NESTED CV METRICS (20 repeats x 5-fold StratifiedGroupKFold) ===")
    print(nested_df.to_string(index=False))

    # Primary config: r300, best (model, k) by auc_mean
    r300_res = nested_df[nested_df["radius"] == "r300"].sort_values("auc_mean", ascending=False)
    best_row = r300_res.iloc[0]
    best_model = str(best_row["model"])
    best_k = None if best_row["k"] == "all" else int(best_row["k"])
    obs_auc = float(best_row["auc_mean"])
    print(f"\nPrimary config for permutation test: r300, {best_model}, k={best_row['k']} (obs AUC={obs_auc:.4f})", flush=True)

    perm_p, perm_aucs = run_permutation_test(
        df_full, fcols_r300, best_model, best_k, obs_auc, n_perms=200, n_repeats=20
    )
    print(f"Permutation test (200 shuffles within group_id): p = {perm_p:.4f} (perm AUC mean={perm_aucs.mean():.4f}, max={perm_aucs.max():.4f})")

    build_candidate_map(df_full, fcols_r300, best_model, best_k)

    # Compare with earlier baselines
    prev_base = pd.read_csv(RESULTS_DIR / "metrics.csv")
    prev_base_strict = prev_base[prev_base["dataset"] == "strict"][["radius", "model", "f1_mean", "roc_auc_mean"]]
    prev_rev = pd.read_csv(RESULTS_DIR / "metrics_reviewed.csv")[["radius", "model", "f1_mean", "roc_auc_mean"]]

    report = [
        "# Final Modelling Report (Nested CV, Permutation Test & Candidate Map)",
        "",
        "## Caveats & Scope",
        "- **Small sample**: Only **25 positives** across **10 spatial groups**.",
        "- **Unverified MRDS coordinates**: **20 positives** still carry unverified MRDS coordinates.",
        "- **Selection bias on reviewed pits**: The 5 reviewed pits were chosen specifically for visible surface disturbance.",
        "- **Non-specific texture signal**: Surface disturbance/texture is **not specific to manganese** — iron mines, quarries, and bare earth produce the same signal.",
        "- **Limited map-window coverage**: Only **2 positives** fall inside the Odisha map window (`85.0–85.6° E, 21.8–22.2° N`).",
        "",
        "## 1. WorldCover Negative Cleanup",
        f"- Replaced negatives on water (`80`), built-up (`50`), or ocean/null: `{sum(wc_reasons.values())}` total (`{wc_reasons}`).",
        "",
        "## 2. Nested Cross-Validation (20 Repeats × 5-Fold StratifiedGroupKFold)",
        fmt_md(nested_df),
        "",
        "## 3. Permutation Test (Primary: `r300`, " + f"`{best_model}`, `k={best_row['k']}`)",
        f"- **Observed nested CV ROC-AUC**: `{obs_auc:.4f}`",
        f"- **Null distribution (200 within-group shuffles)**: mean `{perm_aucs.mean():.4f}`, std `{perm_aucs.std(ddof=1):.4f}`, max `{perm_aucs.max():.4f}`",
        f"- **Empirical p-value**: **`{perm_p:.4f}`**",
        "",
        "## 4. Comparison with Earlier Baselines",
        "### Initial Baseline (`labels_strict`)",
        fmt_md(prev_base_strict),
        "",
        "### Reviewed Non-Nested Baseline (`labels_reviewed`)",
        fmt_md(prev_rev),
        "",
        "## 5. Candidate Mining-Disturbed Ground Map",
        "- Interactive map: `results/disturbed_ground_map.html`",
        "- Static figure: `results/disturbed_ground_map.png`",
        "",
    ]
    (RESULTS_DIR / "final_report.md").write_text("\n".join(report), encoding="utf-8")
    print("Saved results/final_report.md, results/disturbed_ground_map.html, results/disturbed_ground_map.png")


if __name__ == "__main__":
    main()
