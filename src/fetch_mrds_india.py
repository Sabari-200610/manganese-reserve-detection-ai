"""Fetch USGS MRDS Compact Version records across India and filter for manganese."""

import csv
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from src.config import RAW_DATA_DIR

INDIA_BBOX: tuple[float, float, float, float] = (68.0, 6.0, 98.0, 37.0)
MRDS_COMPACT_URL = (
    "https://services.arcgis.com/v01gqwM5QqNysAAi/ArcGIS/rest/services/"
    "Mineral_Resources_Data_System_MRDS_Compact_Version/FeatureServer/0"
)


def query_arcgis_layer(
    layer_url: str,
    bbox: tuple[float, float, float, float],
    page_size: int = 1000,
) -> list[dict[str, Any]]:
    """Query an ArcGIS FeatureServer layer within a bounding box with pagination."""
    query_url = f"{layer_url.rstrip('/')}/query"
    envelope = f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}"
    records: list[dict[str, Any]] = []
    offset = 0

    while True:
        params = {
            "where": "1=1",
            "geometry": envelope,
            "geometryType": "esriGeometryEnvelope",
            "spatialRel": "esriSpatialRelIntersects",
            "inSR": "4326",
            "outSR": "4326",
            "outFields": "*",
            "returnGeometry": "true",
            "resultOffset": str(offset),
            "resultRecordCount": str(page_size),
            "f": "json",
        }
        full_url = f"{query_url}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(full_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        if "error" in payload:
            raise RuntimeError(f"ArcGIS error from {layer_url}: {payload['error']}")

        features = payload.get("features", [])
        if not features:
            break

        for feat in features:
            attrs = dict(feat.get("attributes") or {})
            geom = feat.get("geometry") or {}
            attrs["lon"] = geom.get("x")
            attrs["lat"] = geom.get("y")
            records.append(attrs)

        if not payload.get("exceededTransferLimit", False):
            break
        offset += len(features)

    return records


def save_csv(records: list[dict[str, Any]], output_path: Path) -> list[str]:
    """Write a list of dicts to a CSV file and return the ordered fieldnames."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in records:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow(row)
    return fieldnames


def parse_code_list(code_list: Any) -> list[str]:
    """Split CODE_LIST on whitespace into uppercase tokens."""
    if code_list is None:
        return []
    return [tok.strip() for tok in str(code_list).split() if tok.strip()]


def has_valid_coords(row: dict[str, Any]) -> bool:
    """Return True if row has numeric, non-null lon and lat."""
    lon = row.get("lon")
    lat = row.get("lat")
    if lon is None or lat is None or lon == "" or lat == "":
        return False
    try:
        float(lon)
        float(lat)
        return True
    except (TypeError, ValueError):
        return False


def main() -> None:
    """Fetch India-wide MRDS records and export all and Mn-filtered CSVs."""
    print(f"Querying USGS MRDS Compact Version for India bbox {INDIA_BBOX}...")
    try:
        records = query_arcgis_layer(MRDS_COMPACT_URL, INDIA_BBOX)
    except (urllib.error.URLError, urllib.error.HTTPError, RuntimeError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"ERROR: Failed querying MRDS Compact Version: {exc}", file=sys.stderr)
        sys.exit(1)

    if not records:
        print("ERROR: MRDS Compact Version returned 0 records for India bbox.", file=sys.stderr)
        sys.exit(1)

    all_csv = RAW_DATA_DIR / "mrds_india_all.csv"
    fieldnames = save_csv(records, all_csv)
    print(f"Saved {len(records)} total records to {all_csv}")
    print(f"Field names ({len(fieldnames)}): {fieldnames}")

    mn_rows: list[dict[str, Any]] = []
    dropped_missing_coords = 0
    for row in records:
        tokens = parse_code_list(row.get("CODE_LIST"))
        if "MN" not in tokens:
            continue
        if not has_valid_coords(row):
            dropped_missing_coords += 1
            continue
        out_row = dict(row)
        out_row["mn_only"] = len(set(tokens)) == 1 and tokens[0] == "MN"
        mn_rows.append(out_row)

    mn_csv = RAW_DATA_DIR / "mrds_india_mn.csv"
    save_csv(mn_rows, mn_csv)
    mn_only_count = sum(1 for r in mn_rows if r["mn_only"])
    mixed_count = len(mn_rows) - mn_only_count
    print(
        f"Saved {len(mn_rows)} MN records to {mn_csv} "
        f"(mn_only={mn_only_count}, mixed={mixed_count}, dropped_missing_coords={dropped_missing_coords})"
    )


if __name__ == "__main__":
    main()
