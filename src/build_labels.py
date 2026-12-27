"""Build pooled India-wide manganese labels, region-matched negatives, and QA outputs."""

import math
import sys
from pathlib import Path
from typing import Any

import folium
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from src.config import (
    DEDUPE_KM,
    MIN_NEG_DISTANCE_KM,
    NEG_RATIO,
    NEG_WINDOW_DEG,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RESULTS_DIR,
    STUDY_AREA,
)

EARTH_RADIUS_KM = 6371.0088
INDIA_BBOX = (68.0, 6.0, 98.0, 37.0)  # min_lon, min_lat, max_lon, max_lat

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


def to_radians(df: pd.DataFrame) -> np.ndarray:
    """Convert DataFrame lat/lon columns to radians array for BallTree haversine."""
    return np.radians(df[["lat", "lon"]].to_numpy(dtype=float))


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Compute great-circle distance in km between two WGS84 points."""
    rlat1, rlon1, rlat2, rlon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = rlat2 - rlat1
    dlon = rlon2 - rlon1
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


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
    return pos[["lon", "lat", "name", "source", "confidence"]], all_parivesh[["lon", "lat", "name"]]


def load_and_filter_mrds(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, str]]]:
    """Load MRDS India Mn CSV, assign confidence, and drop generic/state-level rows."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing MRDS India Mn file: {path}. Run `python -m src.fetch_mrds_india` first."
        )
    df = pd.read_csv(path)
    df = df.copy()
    df["lon"] = pd.to_numeric(df["lon"], errors="raise")
    df["lat"] = pd.to_numeric(df["lat"], errors="raise")
    df["SITE_NAME"] = df["SITE_NAME"].fillna("").astype(str).str.strip()
    mn_only_bool = df["mn_only"].astype(str).str.strip().str.lower() == "true"
    df["confidence"] = np.where(mn_only_bool, "medium", "low")
    df["source"] = "mrds_india"
    df["name"] = df["SITE_NAME"]

    all_mrds_coords = df[["lon", "lat", "name"]].copy()

    # Detect same-name records within 1 km
    same_name_within_1km = np.zeros(len(df), dtype=bool)
    norm_names = df["name"].str.lower().str.strip()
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

    dropped_logs: list[dict[str, str]] = []
    keep_mask = np.ones(len(df), dtype=bool)
    for i, row in df.iterrows():
        name_str = row["name"]
        name_low = name_str.lower().strip()
        reasons: list[str] = []
        if "state" in name_low:
            reasons.append("SITE_NAME contains 'State'")
        if name_low in STATE_AND_COUNTRY_NAMES:
            reasons.append("SITE_NAME equals a state or country name")
        if same_name_within_1km[df.index.get_loc(i)]:
            reasons.append("multiple records with same SITE_NAME within 1 km")
        if reasons:
            keep_mask[df.index.get_loc(i)] = False
            dropped_logs.append(
                {
                    "name": name_str or "(blank)",
                    "lon": f"{row['lon']:.5f}",
                    "lat": f"{row['lat']:.5f}",
                    "reason": "; ".join(reasons),
                }
            )

    filtered = df.loc[keep_mask, ["lon", "lat", "name", "source", "confidence"]].reset_index(drop=True)
    return filtered, all_mrds_coords, dropped_logs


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
    deduped = work.loc[kept_indices, ["lon", "lat", "name", "source", "confidence"]].reset_index(drop=True)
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
                }
            )
            sampled += 1

        if sampled < n_target:
            raise RuntimeError(
                f"Could not sample {n_target} valid negatives around positive '{pos['name']}' "
                f"({lon_p}, {lat_p}) after {max_attempts} attempts."
            )

    return pd.DataFrame(neg_rows)


def build_folium_map(labels_df: pd.DataFrame, output_html: Path) -> None:
    """Create interactive folium map of positives, negatives, and study-area bbox."""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    center_lat = float(labels_df["lat"].mean()) if not labels_df.empty else 21.8
    center_lon = float(labels_df["lon"].mean()) if not labels_df.empty else 85.4

    m = folium.Map(location=[center_lat, center_lon], zoom_start=5, tiles="OpenStreetMap")
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite (Esri)",
        overlay=False,
        control=True,
    ).add_to(m)

    min_lon, min_lat, max_lon, max_lat = STUDY_AREA
    folium.Rectangle(
        bounds=[[min_lat, min_lon], [max_lat, max_lon]],
        color="#111111",
        weight=2,
        fill=False,
        tooltip="Odisha Study Area BBox",
    ).add_to(m)

    for _, row in labels_df.iterrows():
        if int(row["label"]) == 1:
            color = "red" if row["confidence"] == "high" else "orange"
            radius = 6 if row["confidence"] == "high" else 5
        else:
            color = "blue"
            radius = 4
        popup = (
            f"<b>{row['name']}</b><br>"
            f"label={row['label']} | confidence={row['confidence']}<br>"
            f"source={row['source']} | group={row['group_id']}<br>"
            f"lon={row['lon']:.5f}, lat={row['lat']:.5f}"
        )
        folium.CircleMarker(
            location=[float(row["lat"]), float(row["lon"])],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=folium.Popup(popup, max_width=300),
        ).add_to(m)

    folium.LayerControl().add_to(m)
    m.save(str(output_html))


def collect_warnings(labels_df: pd.DataFrame) -> list[str]:
    """Check dataset quality conditions and return warning messages."""
    warnings_list: list[str] = []
    pos_df = labels_df[labels_df["label"] == 1]

    if len(pos_df) < 30:
        warnings_list.append(f"WARNING: Total positives ({len(pos_df)}) is below 30 (training will be weak).")

    n_groups = int(labels_df["group_id"].nunique())
    if n_groups < 5:
        warnings_list.append(f"WARNING: Fewer than 5 distinct spatial groups ({n_groups}).")

    min_lon, min_lat, max_lon, max_lat = INDIA_BBOX
    outside = pos_df[
        (pos_df["lon"] < min_lon)
        | (pos_df["lon"] > max_lon)
        | (pos_df["lat"] < min_lat)
        | (pos_df["lat"] > max_lat)
    ]
    if not outside.empty:
        warnings_list.append(
            f"WARNING: {len(outside)} positive(s) fall outside India bounding region {INDIA_BBOX}."
        )

    dup_coords = labels_df[labels_df.duplicated(subset=["lon", "lat"], keep=False)]
    if not dup_coords.empty:
        warnings_list.append(f"WARNING: {len(dup_coords)} row(s) have exact duplicate coordinates.")

    return warnings_list


def write_summary_md(
    output_md: Path,
    positives_df: pd.DataFrame,
    negatives_df: pd.DataFrame,
    low_conf_df: pd.DataFrame,
    dropped_mrds: list[dict[str, str]],
    dedupe_dropped: int,
    in_study_count: int,
    n_groups: int,
    warnings_list: list[str],
) -> None:
    """Write markdown summary of label generation, counts, warnings, caveats, and positives."""
    output_md.parent.mkdir(parents=True, exist_ok=True)
    conf_counts = positives_df["confidence"].value_counts().to_dict()
    src_counts = positives_df["source"].value_counts().to_dict()

    lines: list[str] = [
        "# Label Generation Summary",
        "",
        "## Dataset Counts",
        f"- **Training positives**: {len(positives_df)}",
        f"  - By confidence: {conf_counts}",
        f"  - By source: {src_counts}",
        f"- **Low-confidence MRDS rows (excluded from labels.csv)**: {len(low_conf_df)}",
        f"- **Negatives (`random_background`)**: {len(negatives_df)}",
        f"- **Distinct spatial groups (`0.5°` grid)**: {n_groups}",
        f"- **Training positives inside Odisha study bbox {STUDY_AREA}**: {in_study_count}",
        f"- **MRDS generic/state-level rows dropped**: {len(dropped_mrds)}",
        f"- **Near-duplicates removed within {DEDUPE_KM} km**: {dedupe_dropped}",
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
            "## Training Positives",
            "",
            "| # | Name | Source | Confidence | Lon | Lat |",
            "|---:|---|---|---|---:|---:|",
        ]
    )
    for i, (_, row) in enumerate(positives_df.iterrows(), start=1):
        lines.append(
            f"| {i} | {row['name']} | {row['source']} | {row['confidence']} | "
            f"{float(row['lon']):.5f} | {float(row['lat']):.5f} |"
        )

    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run the end-to-end deterministic label-building pipeline."""
    parivesh_path = RAW_DATA_DIR / "positives_parivesh.csv"
    mrds_mn_path = RAW_DATA_DIR / "mrds_india_mn.csv"

    try:
        verified_pos, all_parivesh_coords = load_parivesh(parivesh_path)
        mrds_filtered, all_mrds_coords, dropped_mrds = load_and_filter_mrds(mrds_mn_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Loaded {len(verified_pos)} verified high-confidence positives from {parivesh_path}")
    print(f"Excluded-for-training Parivesh rows: {len(all_parivesh_coords) - len(verified_pos)}")
    print(f"Loaded {len(mrds_filtered)} MRDS Mn rows after dropping {len(dropped_mrds)} generic/state rows:")
    for d in dropped_mrds:
        print(f"  - Dropped MRDS '{d['name']}' ({d['lon']}, {d['lat']}): {d['reason']}")

    merged = pd.concat([verified_pos, mrds_filtered], ignore_index=True)
    deduped, dedupe_dropped = deduplicate_positives(merged, DEDUPE_KM)
    print(f"Removed {dedupe_dropped} near-duplicate(s) within {DEDUPE_KM} km.")

    low_conf = deduped[deduped["confidence"] == "low"].reset_index(drop=True)
    low_conf_path = RAW_DATA_DIR / "positives_low_confidence.csv"
    low_conf.to_csv(low_conf_path, index=False)
    print(f"Saved {len(low_conf)} low-confidence rows to {low_conf_path}")

    train_pos = deduped[deduped["confidence"].isin(["high", "medium"])].reset_index(drop=True)
    train_pos["label"] = 1
    train_pos["group_id"] = [grid_group_id(float(r["lon"]), float(r["lat"])) for _, r in train_pos.iterrows()]

    exclusion_sites = pd.concat(
        [all_mrds_coords[["lon", "lat"]], all_parivesh_coords[["lon", "lat"]]],
        ignore_index=True,
    )
    negatives = sample_negatives(
        positives=train_pos,
        exclusion_sites=exclusion_sites,
        neg_ratio=NEG_RATIO,
        window_deg=NEG_WINDOW_DEG,
        min_dist_km=MIN_NEG_DISTANCE_KM,
        min_neg_sep_km=1.0,
        seed=RANDOM_SEED,
    )

    cols = ["lon", "lat", "label", "source", "confidence", "group_id", "name"]
    labels_df = pd.concat([train_pos[cols], negatives[cols]], ignore_index=True)
    labels_path = RAW_DATA_DIR / "labels.csv"
    labels_df.to_csv(labels_path, index=False)
    print(f"Saved {len(labels_df)} total rows to {labels_path}")

    min_lon, min_lat, max_lon, max_lat = STUDY_AREA
    in_study = train_pos[
        (train_pos["lon"] >= min_lon)
        & (train_pos["lon"] <= max_lon)
        & (train_pos["lat"] >= min_lat)
        & (train_pos["lat"] <= max_lat)
    ]
    n_groups = int(labels_df["group_id"].nunique())

    print("\n=== LABEL SUMMARY ===")
    print(f"Positives total: {len(train_pos)}")
    print(f"Positives by confidence: {train_pos['confidence'].value_counts().to_dict()}")
    print(f"Positives by source: {train_pos['source'].value_counts().to_dict()}")
    print(f"Negatives count: {len(negatives)}")
    print(f"Distinct spatial groups: {n_groups}")
    print(f"Positives inside Odisha study bbox {STUDY_AREA}: {len(in_study)}")

    warnings_list = collect_warnings(labels_df)
    if warnings_list:
        print("\n=== WARNINGS ===")
        for w in warnings_list:
            print(w)

    map_path = RESULTS_DIR / "label_check.html"
    build_folium_map(labels_df, map_path)
    print(f"Saved map to {map_path}")

    summary_path = RESULTS_DIR / "label_summary.md"
    write_summary_md(
        output_md=summary_path,
        positives_df=train_pos,
        negatives_df=negatives,
        low_conf_df=low_conf,
        dropped_mrds=dropped_mrds,
        dedupe_dropped=dedupe_dropped,
        in_study_count=len(in_study),
        n_groups=n_groups,
        warnings_list=warnings_list,
    )
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
