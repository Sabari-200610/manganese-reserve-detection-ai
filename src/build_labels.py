"""Build pooled India-wide manganese labels (strict & all sets), negatives, and QA outputs."""

import math
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.config import (
    AREA_LEVEL_NAMES,
    DEDUPE_KM,
    MIN_NEG_DISTANCE_KM,
    NEG_WINDOW_DEG,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RESULTS_DIR,
    STUDY_AREA,
)

EARTH_RADIUS_KM = 6371.0088
NE_COUNTRIES_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
    "ne_50m_admin_0_countries.geojson"
)
NE_COUNTRIES_CACHE = RAW_DATA_DIR / "ne_50m_admin_0_countries.geojson"

STATE_AND_COUNTRY_NAMES: set[str] = {
    "india",
    "andhra pradesh",
    "arunachal pradesh",
    "assam",
    "bihar",
    "chhattisgarh",
    "goa",
    "gujarat",
    "haryana",
    "himachal pradesh",
    "jharkhand",
    "karnataka",
    "kerala",
    "madhya pradesh",
    "maharashtra",
    "manipur",
    "meghalaya",
    "mizoram",
    "nagaland",
    "odisha",
    "orissa",
    "punjab",
    "rajasthan",
    "sikkim",
    "tamil nadu",
    "telangana",
    "tripura",
    "uttar pradesh",
    "uttarakhand",
    "west bengal",
    "andaman and nicobar islands",
    "chandigarh",
    "dadra and nagar haveli",
    "daman and diu",
    "delhi",
    "jammu and kashmir",
    "ladakh",
    "lakshadweep",
    "puducherry",
    "pondicherry",
    "mysore",
    "central provinces",
    "madras",
    "bombay",
    "pakistan",
    "nepal",
    "bhutan",
    "bangladesh",
    "sri lanka",
    "china",
    "myanmar",
    "burma",
    "afghanistan",
    "tibet",
}

CONFIDENCE_RANK = {"high": 0, "medium": 1, "low": 2}
STRICT_DEV_STATS = {"Producer", "Past Producer"}
ALL_DEV_STATS = {"Producer", "Past Producer", "Occurrence", "Prospect"}
LABEL_COLUMNS = ["lon", "lat", "label", "source", "confidence", "group_id", "name", "DEV_STAT"]


def normalize_name(name: str) -> str:
    """Collapse internal whitespace and lowercase for robust name matching."""
    return " ".join(str(name).split()).strip().lower()


def to_radians(df: pd.DataFrame) -> np.ndarray:
    """Convert DataFrame lat/lon columns to radians array for BallTree haversine."""
    return np.radians(df[["lat", "lon"]].to_numpy(dtype=float))


def load_india_polygon() -> gpd.GeoDataFrame:
    """Load Natural Earth admin-0 countries (downloading to cache if needed) and return India."""
    if not NE_COUNTRIES_CACHE.exists():
        NE_COUNTRIES_CACHE.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(NE_COUNTRIES_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            NE_COUNTRIES_CACHE.write_bytes(resp.read())

    countries = gpd.read_file(NE_COUNTRIES_CACHE)
    name_col = "ADMIN" if "ADMIN" in countries.columns else "NAME"
    india = countries[countries[name_col] == "India"][[name_col, "geometry"]].copy()
    if india.empty:
        raise RuntimeError("Could not find 'India' polygon in Natural Earth boundaries.")
    return india


def load_parivesh(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load verified Parivesh CSV, splitting into positives and EXCLUDE-only rows."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required verified positives file: {path}. "
            "Please provide data/raw/positives_parivesh.csv with columns: lon, lat, name, source, notes."
        )
    df = pd.read_csv(path)
    required = {"lon", "lat", "name", "source", "notes"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    df = df.copy()
    df["lon"] = pd.to_numeric(df["lon"], errors="raise")
    df["lat"] = pd.to_numeric(df["lat"], errors="raise")
    notes_str = df["notes"].fillna("").astype(str)
    is_exclude = notes_str.str.upper().str.contains("EXCLUDE", regex=False)

    all_parivesh = df[["lon", "lat", "name", "source", "notes"]].copy()
    pos = df.loc[~is_exclude].copy()
    pos["source"] = pos["source"].fillna("parivesh").astype(str).str.strip().replace("", "parivesh")
    pos["name"] = pos["name"].fillna("").astype(str).str.strip()
    pos["confidence"] = "high"
    pos["DEV_STAT"] = "Verified"
    return pos[["lon", "lat", "name", "source", "confidence", "DEV_STAT"]], all_parivesh[["lon", "lat", "name"]]


def load_and_filter_mrds(
    path: Path, india_gdf: gpd.GeoDataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int], list[dict[str, str]]]:
    """Load MRDS India Mn CSV, assign confidence, and drop non-India, generic, and area/town rows."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing MRDS India Mn file: {path}. Run `python -m src.fetch_mrds_india` first."
        )
    df = pd.read_csv(path).copy()
    df["lon"] = pd.to_numeric(df["lon"], errors="raise")
    df["lat"] = pd.to_numeric(df["lat"], errors="raise")
    df["SITE_NAME"] = df["SITE_NAME"].fillna("").astype(str).str.strip()
    df["DEV_STAT"] = df["DEV_STAT"].fillna("Unknown").astype(str).str.strip()
    mn_only_bool = df["mn_only"].astype(str).str.strip().str.lower() == "true"
    df["confidence"] = np.where(mn_only_bool, "medium", "low")
    df["source"] = "mrds_india"
    df["name"] = df["SITE_NAME"]

    all_mrds_coords = df[["lon", "lat", "name"]].copy()

    # Country point-in-polygon check
    gdf_pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326")
    joined = gpd.sjoin(gdf_pts, india_gdf, how="left", predicate="within")
    in_india = joined.groupby(level=0)["ADMIN"].first().notna().to_numpy()

    # Same-name records within 1 km
    same_name_within_1km = np.zeros(len(df), dtype=bool)
    norm_names = df["name"].apply(normalize_name)
    for _, idx in df.groupby(norm_names).groups.items():
        idx_list = list(idx)
        if len(idx_list) < 2:
            continue
        sub_rad = to_radians(df.loc[idx_list])
        tree = BallTree(sub_rad, metric="haversine")
        neighbors = tree.query_radius(sub_rad, r=1.0 / EARTH_RADIUS_KM)
        for pos_i, nbrs in enumerate(neighbors):
            if len(nbrs) > 1:
                same_name_within_1km[idx_list[pos_i]] = True

    area_blocklist = {normalize_name(n) for n in AREA_LEVEL_NAMES}
    filter_counts = {
        "outside_india": 0,
        "state_or_country": 0,
        "same_name_1km": 0,
        "area_or_town": 0,
        "placeholder_coords": 0,
    }
    dropped_logs: list[dict[str, str]] = []
    keep_mask = np.ones(len(df), dtype=bool)
    placeholder_coords: set[tuple[float, float]] = set()

    for pos_i, (_, row) in enumerate(df.iterrows()):
        name_str = row["name"]
        name_norm = normalize_name(name_str)
        reasons: list[str] = []

        if not in_india[pos_i]:
            reasons.append("outside India")
            filter_counts["outside_india"] += 1
        is_state = "state" in name_norm or name_norm in STATE_AND_COUNTRY_NAMES
        if is_state:
            reasons.append("generic/state/country name")
            filter_counts["state_or_country"] += 1
        if same_name_within_1km[pos_i]:
            reasons.append("same SITE_NAME within 1 km")
            filter_counts["same_name_1km"] += 1
        is_area = "area" in name_norm or name_norm in area_blocklist
        if is_area:
            reasons.append("area/town-level name")
            filter_counts["area_or_town"] += 1

        if is_state or is_area:
            placeholder_coords.add((round(float(row["lon"]), 4), round(float(row["lat"]), 4)))

        if reasons:
            keep_mask[pos_i] = False
            dropped_logs.append(
                {
                    "name": name_str or "(blank)",
                    "lon": f"{row['lon']:.5f}",
                    "lat": f"{row['lat']:.5f}",
                    "reason": "; ".join(reasons),
                }
            )

    # Second pass: drop any remaining row sharing 4-decimal coordinates with a dropped area/state record
    placeholder_removed: list[dict[str, str]] = []
    for pos_i, (_, row) in enumerate(df.iterrows()):
        if not keep_mask[pos_i]:
            continue
        coord_4 = (round(float(row["lon"]), 4), round(float(row["lat"]), 4))
        if coord_4 in placeholder_coords:
            keep_mask[pos_i] = False
            filter_counts["placeholder_coords"] += 1
            entry = {
                "name": row["name"] or "(blank)",
                "lon": f"{row['lon']:.5f}",
                "lat": f"{row['lat']:.5f}",
                "reason": "identical 4-decimal coordinates to dropped area/state record",
            }
            dropped_logs.append(entry)
            placeholder_removed.append(entry)

    if placeholder_removed:
        print("Removed MRDS rows sharing 4-decimal coordinates with dropped area/state records:")
        for item in placeholder_removed:
            print(f"  - {item['name']} ({item['lon']}, {item['lat']})")

    filtered = df.loc[keep_mask, ["lon", "lat", "name", "source", "confidence", "DEV_STAT"]].reset_index(drop=True)
    return filtered, all_mrds_coords, filter_counts, dropped_logs


def deduplicate_positives(df: pd.DataFrame, dedupe_km: float) -> tuple[pd.DataFrame, int]:
    """Remove near-duplicates within dedupe_km using BallTree haversine, keeping highest confidence."""
    if df.empty:
        return df.copy(), 0

    work = df.copy()
    work["_rank"] = work["confidence"].map(CONFIDENCE_RANK)
    work = work.sort_values(["_rank", "source", "name", "lon", "lat"], kind="mergesort").reset_index(drop=True)

    coords_rad = to_radians(work)
    tree = BallTree(coords_rad, metric="haversine")
    radius_rad = dedupe_km / EARTH_RADIUS_KM

    kept_indices: list[int] = []
    suppressed = np.zeros(len(work), dtype=bool)
    for i in range(len(work)):
        if suppressed[i]:
            continue
        kept_indices.append(i)
        nbrs = tree.query_radius(coords_rad[i : i + 1], r=radius_rad)[0]
        for j in nbrs:
            if j > i:
                suppressed[j] = True

    dropped_count = len(work) - len(kept_indices)
    deduped = work.loc[kept_indices, ["lon", "lat", "name", "source", "confidence", "DEV_STAT"]].reset_index(drop=True)
    return deduped, dropped_count


def grid_group_id(lon: float, lat: float, cell_deg: float = 0.5) -> str:
    """Assign a deterministic 0.5-degree grid cell group ID."""
    gy = int(math.floor(lat / cell_deg))
    gx = int(math.floor(lon / cell_deg))
    return f"g_{gy}_{gx}"


def sample_negatives(
    positives: pd.DataFrame,
    exclusion_sites: pd.DataFrame,
    neg_ratio: float,
    window_deg: float,
    min_dist_km: float,
    min_neg_sep_km: float,
    seed: int,
) -> pd.DataFrame:
    """Sample region-matched random background negatives around each positive."""
    rng = np.random.default_rng(seed)
    excl_tree = BallTree(to_radians(exclusion_sites), metric="haversine")

    neg_rows: list[dict[str, Any]] = []
    neg_coords_rad: list[list[float]] = []

    for idx, pos in positives.iterrows():
        n_target = int(round(neg_ratio))
        lon_p = float(pos["lon"])
        lat_p = float(pos["lat"])
        gid = pos["group_id"]

        sampled = 0
        attempts = 0
        max_attempts = 10000
        while sampled < n_target and attempts < max_attempts:
            attempts += 1
            lon_c = float(rng.uniform(lon_p - window_deg, lon_p + window_deg))
            lat_c = float(rng.uniform(lat_p - window_deg, lat_p + window_deg))
            cand_rad = np.array([[math.radians(lat_c), math.radians(lon_c)]])

            dist_excl_rad, _ = excl_tree.query(cand_rad, k=1)
            if dist_excl_rad[0][0] * EARTH_RADIUS_KM < min_dist_km:
                continue

            if neg_coords_rad:
                neg_tree = BallTree(np.array(neg_coords_rad), metric="haversine")
                dist_neg_rad, _ = neg_tree.query(cand_rad, k=1)
                if dist_neg_rad[0][0] * EARTH_RADIUS_KM < min_neg_sep_km:
                    continue

            neg_coords_rad.append([math.radians(lat_c), math.radians(lon_c)])
            neg_rows.append(
                {
                    "lon": lon_c,
                    "lat": lat_c,
                    "label": 0,
                    "source": "random_background",
                    "confidence": "n/a",
                    "group_id": gid,
                    "name": f"neg_{gid}_{idx}_{sampled + 1}",
                    "DEV_STAT": "n/a",
                }
            )
            sampled += 1

        if sampled < n_target:
            raise RuntimeError(
                f"Could not sample {n_target} valid negatives around positive '{pos['name']}' "
                f"({lon_p}, {lat_p}) after {max_attempts} attempts."
            )

    return pd.DataFrame(neg_rows)


def build_label_set(
    positives_subset: pd.DataFrame,
    exclusion_sites: pd.DataFrame,
    neg_ratio: float,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign group_id, sample negatives, and compute summary stats for one label set."""
    pos = positives_subset.copy().reset_index(drop=True)
    pos["label"] = 1
    pos["group_id"] = [grid_group_id(float(r["lon"]), float(r["lat"])) for _, r in pos.iterrows()]

    neg = sample_negatives(
        positives=pos,
        exclusion_sites=exclusion_sites,
        neg_ratio=neg_ratio,
        window_deg=NEG_WINDOW_DEG,
        min_dist_km=MIN_NEG_DISTANCE_KM,
        min_neg_sep_km=1.0,
        seed=seed,
    )
    df = pd.concat([pos[LABEL_COLUMNS], neg[LABEL_COLUMNS]], ignore_index=True)

    min_lon, min_lat, max_lon, max_lat = STUDY_AREA
    in_study = pos[
        (pos["lon"] >= min_lon)
        & (pos["lon"] <= max_lon)
        & (pos["lat"] >= min_lat)
        & (pos["lat"] <= max_lat)
    ]
    stats = {
        "positives": len(pos),
        "negatives": len(neg),
        "distinct_groups": int(df["group_id"].nunique()),
        "in_study_bbox": len(in_study),
        "dev_stat_counts": pos["DEV_STAT"].value_counts().to_dict(),
    }
    return df, stats


def build_folium_map(strict_df: pd.DataFrame, output_html: Path) -> None:
    """Create interactive folium map of strict set (positives red, negatives blue, study bbox)."""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    center_lat = float(strict_df["lat"].mean()) if not strict_df.empty else 21.8
    center_lon = float(strict_df["lon"].mean()) if not strict_df.empty else 85.4

    m = folium.Map(location=[center_lat, center_lon], zoom_start=5, tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Satellite (Esri)",
        overlay=False,
        control=True,
    ).add_to(m)
    folium.TileLayer("cartodbpositron", name="CartoDB Positron").add_to(m)

    min_lon, min_lat, max_lon, max_lat = STUDY_AREA
    folium.Rectangle(
        bounds=[[min_lat, min_lon], [max_lat, max_lon]],
        color="#111111",
        weight=2,
        fill=False,
        tooltip="Odisha Study Area BBox",
    ).add_to(m)

    for _, row in strict_df.iterrows():
        is_pos = int(row["label"]) == 1
        color = "red" if is_pos else "blue"
        radius = 6 if is_pos else 4
        popup = (
            f"<b>{row['name']}</b><br>"
            f"label={row['label']} | DEV_STAT={row['DEV_STAT']}<br>"
            f"confidence={row['confidence']} | source={row['source']}<br>"
            f"group={row['group_id']} | lon={row['lon']:.5f}, lat={row['lat']:.5f}"
        )
        folium.CircleMarker(
            location=[float(row["lat"]), float(row["lon"])],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=folium.Popup(popup, max_width=320),
        ).add_to(m)

    folium.LayerControl().add_to(m)
    m.save(str(output_html))


def write_summary_md(
    output_md: Path,
    filter_counts: dict[str, int],
    dedupe_dropped: int,
    low_conf_count: int,
    strict_stats: dict[str, Any],
    all_stats: dict[str, Any],
    strict_pos: pd.DataFrame,
    warnings_list: list[str],
) -> None:
    """Write markdown summary of QA filters, strict & all sets, warnings, and strict positives."""
    output_md.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Label Generation Summary",
        "",
        "## Filters Applied",
        f"- Excluded non-India MRDS points (Natural Earth admin-0): {filter_counts['outside_india']}",
        f"- Excluded generic/state/country-level MRDS names: {filter_counts['state_or_country']}",
        f"- Excluded duplicate same-name MRDS records within 1 km: {filter_counts['same_name_1km']}",
        f"- Excluded area/town-level MRDS names (`*Area*` + `AREA_LEVEL_NAMES`): {filter_counts['area_or_town']}",
        f"- Excluded placeholder-coordinate MRDS rows (4-decimal match to dropped area/state): {filter_counts['placeholder_coords']}",
        f"- Near-duplicates removed within {DEDUPE_KM} km: {dedupe_dropped}",
        f"- Low-confidence mixed-commodity MRDS rows excluded (saved to `positives_low_confidence.csv`): {low_conf_count}",
        "",
        "## Dataset Sets",
        "### Strict Set (`labels_strict.csv` & `labels.csv`, `NEG_RATIO=2.0`)",
        f"- **Positives**: {strict_stats['positives']}",
        f"- **Negatives**: {strict_stats['negatives']}",
        f"- **Distinct spatial groups (`0.5°` grid)**: {strict_stats['distinct_groups']}",
        f"- **Positives inside Odisha study bbox {STUDY_AREA}**: {strict_stats['in_study_bbox']}",
        f"- **DEV_STAT counts**: {strict_stats['dev_stat_counts']}",
        "",
        "### All / Sensitivity Set (`labels_all.csv`, `NEG_RATIO=1.0`)",
        f"- **Positives**: {all_stats['positives']}",
        f"- **Negatives**: {all_stats['negatives']}",
        f"- **Distinct spatial groups (`0.5°` grid)**: {all_stats['distinct_groups']}",
        f"- **Positives inside Odisha study bbox {STUDY_AREA}**: {all_stats['in_study_bbox']}",
        f"- **DEV_STAT counts**: {all_stats['dev_stat_counts']}",
        "",
        "## Warnings",
    ]
    if warnings_list:
        for w in warnings_list:
            lines.append(f"- {w}")
    else:
        lines.append("- None")

    lines.extend(
        [
            "",
            "## Caveats",
            "- Pooled India-wide training with region-matched negatives (`+/- 0.4°` window around each positive).",
            "- USGS MRDS has limited coverage across India compared to national geological surveys.",
            "- Random background negatives could occasionally land on unmapped manganese deposits.",
            "- All points require visual verification against satellite imagery before final modeling.",
            "",
            "## Strict Set Positives",
            "",
            "| # | Name | DEV_STAT | Source | Confidence | Lon | Lat |",
            "|---:|---|---|---|---|---:|---:|",
        ]
    )
    for i, (_, row) in enumerate(strict_pos.iterrows(), start=1):
        lines.append(
            f"| {i} | {row['name']} | {row['DEV_STAT']} | {row['source']} | {row['confidence']} | "
            f"{float(row['lon']):.5f} | {float(row['lat']):.5f} |"
        )

    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run the end-to-end deterministic label-building pipeline."""
    parivesh_path = RAW_DATA_DIR / "positives_parivesh.csv"
    mrds_mn_path = RAW_DATA_DIR / "mrds_india_mn.csv"

    try:
        india_gdf = load_india_polygon()
        verified_pos, all_parivesh_coords = load_parivesh(parivesh_path)
        mrds_filtered, all_mrds_coords, filter_counts, dropped_mrds = load_and_filter_mrds(
            mrds_mn_path, india_gdf
        )
    except (FileNotFoundError, ValueError, RuntimeError, urllib.error.URLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(verified_pos)} verified high-confidence positives from {parivesh_path}")
    print(f"Excluded-for-training Parivesh rows: {len(all_parivesh_coords) - len(verified_pos)}")
    print(f"Loaded {len(mrds_filtered)} India MRDS Mn rows after dropping {len(dropped_mrds)} rows:")
    print(f"  Filter breakdown: {filter_counts}")

    merged = pd.concat([verified_pos, mrds_filtered], ignore_index=True)
    deduped, dedupe_dropped = deduplicate_positives(merged, DEDUPE_KM)
    print(f"Removed {dedupe_dropped} near-duplicate(s) within {DEDUPE_KM} km.")

    low_conf = deduped[deduped["confidence"] == "low"].reset_index(drop=True)
    low_conf_path = RAW_DATA_DIR / "positives_low_confidence.csv"
    low_conf.to_csv(low_conf_path, index=False)
    print(f"Saved {len(low_conf)} low-confidence rows to {low_conf_path}")

    train_pool = deduped[deduped["confidence"].isin(["high", "medium"])].reset_index(drop=True)
    strict_pos = train_pool[
        (train_pool["confidence"] == "high") | (train_pool["DEV_STAT"].isin(STRICT_DEV_STATS))
    ].reset_index(drop=True)
    all_pos = train_pool[
        (train_pool["confidence"] == "high") | (train_pool["DEV_STAT"].isin(ALL_DEV_STATS))
    ].reset_index(drop=True)

    exclusion_sites = pd.concat(
        [all_mrds_coords[["lon", "lat"]], all_parivesh_coords[["lon", "lat"]]],
        ignore_index=True,
    )

    strict_df, strict_stats = build_label_set(strict_pos, exclusion_sites, neg_ratio=2.0, seed=RANDOM_SEED)
    all_df, all_stats = build_label_set(all_pos, exclusion_sites, neg_ratio=1.0, seed=RANDOM_SEED)

    strict_path = RAW_DATA_DIR / "labels_strict.csv"
    all_path = RAW_DATA_DIR / "labels_all.csv"
    labels_path = RAW_DATA_DIR / "labels.csv"

    strict_df.to_csv(strict_path, index=False)
    all_df.to_csv(all_path, index=False)
    shutil.copyfile(strict_path, labels_path)
    print(f"Saved {len(strict_df)} rows to {strict_path} (and copied to {labels_path})")
    print(f"Saved {len(all_df)} rows to {all_path}")

    print("\n=== LABEL SUMMARY ===")
    print(f"Strict set: {strict_stats}")
    print(f"All set:    {all_stats}")

    warnings_list: list[str] = []
    if strict_stats["positives"] < 30:
        warnings_list.append(
            f"WARNING: Strict set has fewer than 30 positives ({strict_stats['positives']})."
        )
    if strict_stats["distinct_groups"] < 10:
        warnings_list.append(
            f"WARNING: Strict set has fewer than 10 spatial groups ({strict_stats['distinct_groups']})."
        )

    if warnings_list:
        print("\n=== WARNINGS ===")
        for w in warnings_list:
            print(w)

    map_path = RESULTS_DIR / "label_check.html"
    build_folium_map(strict_df, map_path)
    print(f"Saved strict-set map to {map_path}")

    summary_path = RESULTS_DIR / "label_summary.md"
    write_summary_md(
        output_md=summary_path,
        filter_counts=filter_counts,
        dedupe_dropped=dedupe_dropped,
        low_conf_count=len(low_conf),
        strict_stats=strict_stats,
        all_stats=all_stats,
        strict_pos=strict_pos,
        warnings_list=warnings_list,
    )
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
