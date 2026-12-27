"""Univariate, paired within-group, distance-ring, and visual chip diagnostics."""

import io
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import ee
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.metrics import roc_auc_score

from src.config import (
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RESULTS_DIR,
    SENTINEL2_COLLECTION,
)
from src.feature_extraction import (
    EE_PROJECT_ID,
    EXTRACT_SCALE_M,
    MAX_CLOUD_PCT,
    S2_END_DATE,
    S2_START_DATE,
    mask_s2_scl,
)

RINGS = [
    ("0_150m", 0, 150, 75),
    ("150_300m", 150, 300, 225),
    ("300_600m", 300, 600, 450),
    ("600_1000m", 600, 1000, 800),
    ("1000_1500m", 1000, 1500, 1250),
]


def run_univariate_and_paired(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-feature ROC-AUC, Mann-Whitney U p-value, and within-group paired comparisons."""
    feat_cols = [c for c in df.columns if c.endswith("_r300") or c.endswith("_r1000")]
    y = df["label"].to_numpy(dtype=int)

    uni_rows: list[dict[str, Any]] = []
    for col in feat_cols:
        vals = df[col].to_numpy(dtype=float)
        pos_vals = vals[y == 1]
        neg_vals = vals[y == 0]
        auc_raw = float(roc_auc_score(y, vals))
        auc_best = max(auc_raw, 1.0 - auc_raw)
        direction = "+" if auc_raw >= 0.5 else "-"
        _, pval = mannwhitneyu(pos_vals, neg_vals, alternative="two-sided")
        uni_rows.append(
            {
                "feature": col,
                "roc_auc_raw": auc_raw,
                "roc_auc_abs": auc_best,
                "direction": direction,
                "mannwhitney_p": float(pval),
                "pos_mean": float(np.mean(pos_vals)),
                "neg_mean": float(np.mean(neg_vals)),
            }
        )

    uni_df = pd.DataFrame(uni_rows).sort_values("roc_auc_abs", ascending=False).reset_index(drop=True)
    uni_df.to_csv(RESULTS_DIR / "univariate_auc.csv", index=False)

    # Top 15 plot
    top15 = uni_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = ["#c53030" if d == "+" else "#2b6cb0" for d in top15["direction"]]
    ax.barh(top15["feature"], top15["roc_auc_abs"], color=colors)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1)
    ax.set_xlim(0.4, max(0.85, float(top15["roc_auc_abs"].max()) + 0.05))
    ax.set_xlabel("Direction-Invariant ROC-AUC (red = higher in pos, blue = lower in pos)")
    ax.set_title("Top 15 Univariate Features (Strict Set)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "univariate_top.png", dpi=150)
    plt.close(fig)

    # Paired within-group comparison for NDVI, B4, B11, ferric (both r300 and r1000)
    paired_cols = [
        "ndvi_r300", "ndvi_r1000",
        "B4_r300", "B4_r1000",
        "B11_r300", "B11_r1000",
        "ferric_r300", "ferric_r1000",
    ]
    paired_rows: list[dict[str, Any]] = []
    for col in paired_cols:
        diffs: list[float] = []
        pos_means: list[float] = []
        neg_means: list[float] = []
        for _, grp in df.groupby("group_id"):
            p_v = grp.loc[grp["label"] == 1, col]
            n_v = grp.loc[grp["label"] == 0, col]
            if p_v.empty or n_v.empty:
                continue
            pm = float(p_v.mean())
            nm = float(n_v.mean())
            pos_means.append(pm)
            neg_means.append(nm)
            diffs.append(pm - nm)
        _, w_pval = wilcoxon(diffs) if len(diffs) >= 5 else (np.nan, np.nan)
        paired_rows.append(
            {
                "feature": col,
                "n_groups": len(diffs),
                "mean_pos_grp": float(np.mean(pos_means)),
                "mean_neg_grp": float(np.mean(neg_means)),
                "mean_paired_diff": float(np.mean(diffs)),
                "wilcoxon_p": float(w_pval),
            }
        )
    paired_df = pd.DataFrame(paired_rows)
    return uni_df, paired_df


def build_ndvi_b11_image(bounds: ee.Geometry) -> ee.Image:
    """Build Sentinel-2 median composite with NDVI and B11 bands."""
    s2 = (
        ee.ImageCollection(SENTINEL2_COLLECTION)
        .filterBounds(bounds)
        .filterDate(S2_START_DATE, S2_END_DATE)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PCT))
        .map(mask_s2_scl)
    )
    comp = s2.median()
    ndvi = comp.select("B8").subtract(comp.select("B4")).divide(comp.select("B8").add(comp.select("B4"))).rename("ndvi")
    b11 = comp.select("B11").rename("b11")
    return ndvi.addBands(b11)


def extract_rings_batch(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract mean NDVI and B11 in concentric rings for a batch of points."""
    lons = [float(p["lon"]) for p in points]
    lats = [float(p["lat"]) for p in points]
    pad = 0.05
    bounds = ee.Geometry.Rectangle([min(lons) - pad, min(lats) - pad, max(lons) + pad, max(lats) + pad])
    try:
        img = build_ndvi_b11_image(bounds)
        by_idx: dict[int, dict[str, Any]] = {
            int(p["pt_idx"]): {"pt_idx": int(p["pt_idx"])} for p in points
        }
        for ring_name, r_in, r_out, _ in RINGS:
            feats = []
            for p in points:
                pt = ee.Geometry.Point([float(p["lon"]), float(p["lat"])])
                geom = pt.buffer(r_out) if r_in == 0 else pt.buffer(r_out).difference(pt.buffer(r_in))
                feats.append(ee.Feature(geom, {"pt_idx": int(p["pt_idx"])}))
            fc = ee.FeatureCollection(feats)
            res = img.reduceRegions(
                collection=fc,
                reducer=ee.Reducer.mean(),
                scale=EXTRACT_SCALE_M,
                tileScale=2,
            ).getInfo()["features"]
            for feat in res:
                props = feat["properties"]
                idx = int(props["pt_idx"])
                by_idx[idx][f"ndvi_{ring_name}"] = props.get("ndvi")
                by_idx[idx][f"b11_{ring_name}"] = props.get("b11")
        return list(by_idx.values())
    except Exception as exc:
        if len(points) <= 1:
            raise RuntimeError(f"Ring extraction failed on {points[0]}: {exc}") from exc
        mid = len(points) // 2
        print(f"  Ring batch of {len(points)} failed ({exc}); splitting...", flush=True)
        time.sleep(1.0)
        return extract_rings_batch(points[:mid]) + extract_rings_batch(points[mid:])


def run_ring_profiles(strict_df: pd.DataFrame) -> pd.DataFrame:
    """Compute concentric ring NDVI and B11 profiles for all strict positives and negatives."""
    work = strict_df.copy().reset_index(drop=True)
    work["pt_idx"] = work.index
    rows: list[dict[str, Any]] = []
    for gid, grp in work.groupby("group_id", sort=True):
        pts = grp[["pt_idx", "lon", "lat"]].to_dict(orient="records")
        print(f"Extracting rings for group {gid} ({len(pts)} points)...", flush=True)
        rows.extend(extract_rings_batch(pts))

    ring_df = work[["pt_idx", "name", "lon", "lat", "label", "group_id", "DEV_STAT"]].merge(
        pd.DataFrame(rows), on="pt_idx", how="left"
    ).drop(columns=["pt_idx"])
    ring_df.to_csv(RESULTS_DIR / "ring_profiles.csv", index=False)

    # Plot mean ring profiles
    mids = [r[3] for r in RINGS]
    ring_names = [r[0] for r in RINGS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for label_val, lbl_name, color in [(1, "Positives (Strict)", "#c53030"), (0, "Negatives (Strict)", "#2b6cb0")]:
        sub = ring_df[ring_df["label"] == label_val]
        ndvi_means = [float(sub[f"ndvi_{rn}"].mean()) for rn in ring_names]
        ndvi_se = [float(sub[f"ndvi_{rn}"].std(ddof=1) / np.sqrt(sub[f"ndvi_{rn}"].notna().sum())) for rn in ring_names]
        b11_means = [float(sub[f"b11_{rn}"].mean()) for rn in ring_names]
        b11_se = [float(sub[f"b11_{rn}"].std(ddof=1) / np.sqrt(sub[f"b11_{rn}"].notna().sum())) for rn in ring_names]

        axes[0].errorbar(mids, ndvi_means, yerr=ndvi_se, marker="o", label=lbl_name, color=color, capsize=3)
        axes[1].errorbar(mids, b11_means, yerr=b11_se, marker="o", label=lbl_name, color=color, capsize=3)

    axes[0].set_title("Mean NDVI vs Distance Ring")
    axes[0].set_xlabel("Ring Midpoint (m)")
    axes[0].set_ylabel("Mean NDVI")
    axes[0].legend()
    axes[1].set_title("Mean SWIR1 (B11) vs Distance Ring")
    axes[1].set_xlabel("Ring Midpoint (m)")
    axes[1].set_ylabel("Mean B11 Reflectance")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "ring_profiles.png", dpi=150)
    plt.close(fig)
    return ring_df


def export_visual_chips(strict_df: pd.DataFrame) -> pd.DataFrame:
    """Export 2km x 2km Sentinel-2 true-color thumbnails with center crosshair and HTML grid."""
    chips_dir = RESULTS_DIR / "chips"
    chips_dir.mkdir(parents=True, exist_ok=True)

    pos_df = strict_df[strict_df["label"] == 1].copy()
    neg_df = strict_df[strict_df["label"] == 0].sample(n=min(15, int((strict_df["label"] == 0).sum())), random_state=RANDOM_SEED).copy()
    sample_df = pd.concat([pos_df, neg_df], ignore_index=True)

    records: list[dict[str, Any]] = []
    for i, row in sample_df.iterrows():
        lon = float(row["lon"])
        lat = float(row["lat"])
        # 2 km x 2 km box -> +/- 1000 m
        dlat = 1000.0 / 111320.0
        dlon = 1000.0 / (111320.0 * math.cos(math.radians(lat)))
        region = ee.Geometry.Rectangle([lon - dlon, lat - dlat, lon + dlon, lat + dlat])

        s2 = (
            ee.ImageCollection(SENTINEL2_COLLECTION)
            .filterBounds(region)
            .filterDate(S2_START_DATE, S2_END_DATE)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PCT))
            .map(mask_s2_scl)
        )
        rgb = s2.median().select(["B4", "B3", "B2"])
        url = rgb.getThumbURL(
            {
                "region": region.getInfo()["coordinates"],
                "scale": 10,
                "min": 0.02,
                "max": 0.25,
                "format": "png",
            }
        )
        with urllib.request.urlopen(url, timeout=60) as resp:
            img = Image.open(io.BytesIO(resp.read())).convert("RGB")

        draw = ImageDraw.Draw(img)
        cx, cy = img.width // 2, img.height // 2
        arm = 10
        draw.line([(cx - arm, cy), (cx + arm, cy)], fill=(255, 50, 50), width=2)
        draw.line([(cx, cy - arm), (cx, cy + arm)], fill=(255, 50, 50), width=2)

        safe_name = "".join(c if c.isalnum() else "_" for c in str(row["name"]))[:32]
        prefix = "pos" if int(row["label"]) == 1 else "neg"
        fname = f"{i+1:02d}_{prefix}_{safe_name}.png"
        img.save(chips_dir / fname)

        records.append(
            {
                "filename": fname,
                "label": int(row["label"]),
                "name": row["name"],
                "lon": lon,
                "lat": lat,
                "DEV_STAT": row["DEV_STAT"],
                "ndvi_r1000": float(row["ndvi_r1000"]),
                "b11_r1000": float(row["B11_r1000"]),
            }
        )
        print(f"Saved chip {i+1}/{len(sample_df)}: {fname}", flush=True)

    chips_df = pd.DataFrame(records)
    cards = []
    for _, r in chips_df.iterrows():
        badge_color = "#c53030" if r["label"] == 1 else "#2b6cb0"
        badge_text = "POSITIVE" if r["label"] == 1 else "NEGATIVE"
        cards.append(
            f"""
            <div style="border:1px solid #ddd;border-radius:6px;padding:8px;background:#fff;">
              <img src="chips/{r['filename']}" style="width:100%;height:auto;display:block;border-radius:4px;" />
              <div style="margin-top:6px;font-size:12px;">
                <span style="background:{badge_color};color:#fff;padding:1px 6px;border-radius:3px;font-weight:bold;">{badge_text}</span>
                <b>{r['name']}</b><br>
                lon: {r['lon']:.5f}, lat: {r['lat']:.5f}<br>
                DEV_STAT: {r['DEV_STAT']} | NDVI(r1000): {r['ndvi_r1000']:.3f}
              </div>
            </div>
            """
        )

    html = f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><title>Sentinel-2 Chips Review (2km x 2km)</title></head>
<body style="font-family:sans-serif;background:#f7f7f7;padding:16px;">
  <h2>Sentinel-2 True-Color Chips (2 km x 2 km, 10 m scale)</h2>
  <p>Red crosshair marks the recorded coordinate. Showing {len(pos_df)} strict positives and {len(neg_df)} random strict negatives.</p>
  <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px;">
    {''.join(cards)}
  </div>
</body>
</html>
"""
    (RESULTS_DIR / "chips_review.html").write_text(html, encoding="utf-8")
    return chips_df


def write_diagnostics_summary(
    uni_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    ring_df: pd.DataFrame,
    strict_df: pd.DataFrame,
) -> None:
    """Write plain-language diagnostics summary markdown."""
    top10 = uni_df.head(10)[["feature", "roc_auc_abs", "direction", "mannwhitney_p", "pos_mean", "neg_mean"]]
    ring_names = [r[0] for r in RINGS]
    pos_r = ring_df[ring_df["label"] == 1]
    neg_r = ring_df[ring_df["label"] == 0]

    # Simple heuristic for bare/disturbed ground within 1 km:
    # Any ring within 1 km (0-150, 150-300, 300-600, 600-1000) has NDVI < 0.35 and B11 > 0.20,
    # OR r1000 mean has ndvi_r1000 < 0.35 and B11_r1000 > 0.20.
    r1km_rings = ["0_150m", "150_300m", "300_600m", "600_1000m"]
    def heuristic_bare(sub_r: pd.DataFrame) -> int:
        hit = np.zeros(len(sub_r), dtype=bool)
        for rn in r1km_rings:
            hit |= (sub_r[f"ndvi_{rn}"] < 0.35).fillna(False).to_numpy() & (sub_r[f"b11_{rn}"] > 0.20).fillna(False).to_numpy()
        return int(hit.sum())

    pos_bare = heuristic_bare(pos_r)
    neg_bare = heuristic_bare(neg_r)

    def fmt_table(d: pd.DataFrame) -> str:
        cols = list(d.columns)
        hdr = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        rows = ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.values) + " |" for _, r in d.iterrows()]
        return "\n".join([hdr, sep, *rows])

    ndvi_p0 = float(pos_r["ndvi_0_150m"].mean())
    ndvi_p15 = float(pos_r["ndvi_1000_1500m"].mean())
    ndvi_n0 = float(neg_r["ndvi_0_150m"].mean())
    ndvi_n15 = float(neg_r["ndvi_1000_1500m"].mean())

    b11_p0 = float(pos_r["b11_0_150m"].mean())
    b11_p15 = float(pos_r["b11_1000_1500m"].mean())
    b11_n0 = float(neg_r["b11_0_150m"].mean())
    b11_n15 = float(neg_r["b11_1000_1500m"].mean())

    lines = [
        "# Label & Feature Diagnostics Summary",
        "",
        "## 1. Top Features by Univariate ROC-AUC (Strict Set)",
        fmt_table(top10),
        "",
        "## 2. Paired Within-Group Comparison (Positives vs Matched Negatives)",
        fmt_table(paired_df),
        "",
        "## 3. Distance-Ring Profiles (Plain Language)",
        f"- **NDVI**: Positives average `{ndvi_p0:.3f}` in `0–150 m` vs `{ndvi_p15:.3f}` in `1000–1500 m`; negatives average `{ndvi_n0:.3f}` in `0–150 m` vs `{ndvi_n15:.3f}` in `1000–1500 m`.",
        f"- **SWIR1 (B11)**: Positives average `{b11_p0:.3f}` in `0–150 m` vs `{b11_p15:.3f}` in `1000–1500 m`; negatives average `{b11_n0:.3f}` in `0–150 m` vs `{b11_n15:.3f}` in `1000–1500 m`.",
        "- See `results/ring_profiles.png` and `results/ring_profiles.csv` for full concentric ring curves.",
        "",
        "## 4. Heuristic Bare/Disturbed Ground Check (within 1 km)",
        f"- **Strict positives**: `{pos_bare} / {len(pos_r)}` (`{100.0 * pos_bare / max(1, len(pos_r)):.1f}%`) have at least one ring within 1 km with `NDVI < 0.35` and `B11 > 0.20`.",
        f"- **Strict negatives** (for reference): `{neg_bare} / {len(neg_r)}` (`{100.0 * neg_bare / max(1, len(neg_r)):.1f}%`) meet the same threshold.",
        "- **Note**: This is a simple spectral threshold heuristic (`NDVI < 0.35` and `B11 > 0.20`), **not** a visual judgment. Inspect `results/chips_review.html` to visually verify mine pits.",
        "",
    ]
    (RESULTS_DIR / "diagnostics_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run univariate, paired, ring-profile, and chip-export diagnostics on strict set."""
    ee.Initialize(project=EE_PROJECT_ID)
    print(f"Initialized Earth Engine project: {EE_PROJECT_ID}", flush=True)

    strict_lbl = pd.read_csv(RAW_DATA_DIR / "labels_strict.csv")
    feat_df = pd.read_csv(PROCESSED_DATA_DIR / "features.csv")
    strict_lbl["lon_r"] = strict_lbl["lon"].round(7)
    strict_lbl["lat_r"] = strict_lbl["lat"].round(7)
    feat_df["lon_r"] = feat_df["lon"].round(7)
    feat_df["lat_r"] = feat_df["lat"].round(7)
    fcols = [c for c in feat_df.columns if c.endswith("_r300") or c.endswith("_r1000")]
    strict_df = strict_lbl.merge(feat_df[["lon_r", "lat_r"] + fcols], on=["lon_r", "lat_r"], how="inner").drop(columns=["lon_r", "lat_r"])

    print(f"Strict dataset rows with features: {len(strict_df)}", flush=True)
    uni_df, paired_df = run_univariate_and_paired(strict_df)
    print("\nTop 10 univariate features:")
    print(uni_df.head(10).to_string(index=False))
    print("\nPaired within-group comparison:")
    print(paired_df.to_string(index=False))

    ring_df = run_ring_profiles(strict_df)
    export_visual_chips(strict_df)
    write_diagnostics_summary(uni_df, paired_df, ring_df, strict_df)
    print("\nSaved diagnostics_summary.md, univariate_auc.csv, univariate_top.png, ring_profiles.csv, ring_profiles.png, chips_review.html")


if __name__ == "__main__":
    main()
