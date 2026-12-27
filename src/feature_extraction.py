"""Extract Sentinel-2 spectral indices and SRTM terrain features via Google Earth Engine."""

import sys
import time
from pathlib import Path
from typing import Any

import ee
import pandas as pd

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SENTINEL2_COLLECTION, SRTM_COLLECTION

EE_PROJECT_ID = "manganese-reserve-detection"
S2_START_DATE = "2025-11-01"
S2_END_DATE = "2026-04-01"  # exclusive upper bound -> includes 2026-03-31
MAX_CLOUD_PCT = 20
SCL_MASK_CLASSES = (3, 8, 9, 10, 11)
EXTRACT_SCALE_M = 20

BASE_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
ALL_FEATURES = BASE_BANDS + ["ferric", "ferrous", "clay", "ndvi", "elevation", "slope"]
STD_FEATURES = ["ferric", "clay", "ndvi"]


def mask_s2_scl(image: ee.Image) -> ee.Image:
    """Mask clouds, cloud shadows, cirrus, and snow/ice using the S2 SCL band."""
    scl = image.select("SCL")
    mask = ee.Image(1)
    for cls in SCL_MASK_CLASSES:
        mask = mask.And(scl.neq(cls))
    scaled = image.select(BASE_BANDS).multiply(0.0001)
    return scaled.updateMask(mask)


def build_feature_stack(bounds: ee.Geometry) -> ee.Image:
    """Build 12-band Sentinel-2 median composite + mineral/NDVI indices + SRTM terrain stack."""
    s2 = (
        ee.ImageCollection(SENTINEL2_COLLECTION)
        .filterBounds(bounds)
        .filterDate(S2_START_DATE, S2_END_DATE)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PCT))
        .map(mask_s2_scl)
    )
    comp = s2.median()

    b2 = comp.select("B2")
    b4 = comp.select("B4")
    b8 = comp.select("B8")
    b11 = comp.select("B11")
    b12 = comp.select("B12")

    ferric = b4.divide(b2).rename("ferric")
    ferrous = b11.divide(b8).rename("ferrous")
    clay = b11.divide(b12).rename("clay")
    ndvi = b8.subtract(b4).divide(b8.add(b4)).rename("ndvi")

    srtm = ee.Image(SRTM_COLLECTION).select("elevation")
    slope = ee.Terrain.slope(srtm).rename("slope")

    return comp.addBands([ferric, ferrous, clay, ndvi, srtm, slope])


def extract_buffer_features(
    stack: ee.Image,
    points: list[dict[str, Any]],
    radius_m: int,
) -> list[dict[str, Any]]:
    """Extract mean (all bands) and stdDev (ferric, clay, ndvi) over a circular buffer."""
    features = [
        ee.Feature(
            ee.Geometry.Point([float(p["lon"]), float(p["lat"])]).buffer(radius_m),
            {"pt_idx": int(p["pt_idx"])},
        )
        for p in points
    ]
    fc = ee.FeatureCollection(features)

    reducer = ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True)
    res_fc = stack.reduceRegions(
        collection=fc,
        reducer=reducer,
        scale=EXTRACT_SCALE_M,
        tileScale=2,
    )
    info = res_fc.getInfo()["features"]

    by_idx: dict[int, dict[str, Any]] = {}
    suffix = f"_r{radius_m}"
    for feat in info:
        props = feat["properties"]
        idx = int(props["pt_idx"])
        row = by_idx.setdefault(idx, {"pt_idx": idx})
        for col in ALL_FEATURES:
            row[f"{col}{suffix}"] = props.get(f"{col}_mean")
        for col in STD_FEATURES:
            row[f"{col}_std{suffix}"] = props.get(f"{col}_stdDev")

    return list(by_idx.values())


def extract_batch_with_retry(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract r300 and r1000 features for a batch, splitting into smaller batches on EE failure."""
    lons = [float(p["lon"]) for p in points]
    lats = [float(p["lat"]) for p in points]
    pad = 0.05
    bounds = ee.Geometry.Rectangle([min(lons) - pad, min(lats) - pad, max(lons) + pad, max(lats) + pad])

    try:
        stack = build_feature_stack(bounds)
        r300 = extract_buffer_features(stack, points, 300)
        r1000 = extract_buffer_features(stack, points, 1000)

        merged: dict[int, dict[str, Any]] = {}
        for row in r300:
            merged[row["pt_idx"]] = dict(row)
        for row in r1000:
            merged.setdefault(row["pt_idx"], {"pt_idx": row["pt_idx"]}).update(row)
        return list(merged.values())
    except Exception as exc:
        if len(points) <= 1:
            raise RuntimeError(
                f"Earth Engine failed on single point {points[0]}: {exc}"
            ) from exc
        mid = len(points) // 2
        print(f"  Batch of {len(points)} failed ({exc}); retrying as {mid} + {len(points) - mid}...")
        time.sleep(1.0)
        return extract_batch_with_retry(points[:mid]) + extract_batch_with_retry(points[mid:])


def main() -> None:
    """Load union of strict and all label points, extract EE features, and save features.csv."""
    strict_path = RAW_DATA_DIR / "labels_strict.csv"
    all_path = RAW_DATA_DIR / "labels_all.csv"
    if not strict_path.exists() or not all_path.exists():
        print("ERROR: Missing labels_strict.csv or labels_all.csv in data/raw/.", file=sys.stderr)
        sys.exit(1)

    ee.Initialize(project=EE_PROJECT_ID)
    print(f"Initialized Earth Engine project: {EE_PROJECT_ID}")

    df_strict = pd.read_csv(strict_path)
    df_all = pd.read_csv(all_path)
    union_df = pd.concat([df_strict, df_all], ignore_index=True)
    union_df["lon_r"] = union_df["lon"].round(7)
    union_df["lat_r"] = union_df["lat"].round(7)
    union_df = union_df.drop_duplicates(subset=["lon_r", "lat_r"]).reset_index(drop=True)
    union_df["pt_idx"] = union_df.index

    print(
        f"Union of labels_strict ({len(df_strict)}) and labels_all ({len(df_all)}): "
        f"{len(union_df)} unique points across {union_df['group_id'].nunique()} groups."
    )

    extracted_rows: list[dict[str, Any]] = []
    for gid, grp in union_df.groupby("group_id", sort=True):
        pts = grp[["pt_idx", "lon", "lat", "name"]].to_dict(orient="records")
        print(f"Extracting group {gid} ({len(pts)} points)...", flush=True)
        batch_out = extract_batch_with_retry(pts)
        extracted_rows.extend(batch_out)

    feat_df = pd.DataFrame(extracted_rows)
    out_df = union_df[["pt_idx", "lon", "lat", "group_id", "name"]].merge(feat_df, on="pt_idx", how="left")
    out_df = out_df.drop(columns=["pt_idx"])

    feature_cols = [
        c for c in out_df.columns if c.endswith("_r300") or c.endswith("_r1000")
    ]
    missing_mask = out_df[feature_cols].isna().any(axis=1)
    if missing_mask.any():
        dropped = out_df.loc[missing_mask, ["name", "lon", "lat", "group_id"]]
        print(f"\nDropping {len(dropped)} row(s) with missing feature values:")
        print(dropped.to_string(index=False))
        out_df = out_df.loc[~missing_mask].reset_index(drop=True)
    else:
        print("\nNo rows with missing feature values.")

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DATA_DIR / "features.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {len(out_df)} feature rows ({len(feature_cols)} features) to {out_path}")


if __name__ == "__main__":
    main()
