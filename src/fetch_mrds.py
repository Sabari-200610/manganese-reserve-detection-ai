"""Fetch USGS MRDS mineral deposit records within the Keonjhar-Sundergarh study area."""

import csv
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from src.config import RAW_DATA_DIR

BBOX: tuple[float, float, float, float] = (85.2, 21.5, 85.8, 22.1)

MRDS_LAYER_URLS: list[str] = [
    "https://energy.usgs.gov/arcgis/rest/services/Hosted/Mineral_Resource_Data_System/FeatureServer/0",
    "https://services.arcgis.com/v01gqwM5QqNysAAi/ArcGIS/rest/services/Mineral_Resources_Data_System_MRDS_Compact_Version/FeatureServer/0",
]


def query_arcgis_layer(
    layer_url: str,
    bbox: tuple[float, float, float, float],
    page_size: int = 1000,
) -> list[dict[str, Any]]:
    """Query an ArcGIS FeatureServer layer within a bounding box with pagination.

    Args:
        layer_url: Base FeatureServer layer URL (without /query).
        bbox: Bounding box as (min_lon, min_lat, max_lon, max_lat) in EPSG:4326.
        page_size: Maximum records to request per page.

    Returns:
        List of flattened feature attribute dicts including 'lon' and 'lat'.
    """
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
        with urllib.request.urlopen(req, timeout=30) as resp:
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

        if not payload.get("exceededTransferLimit", False) and len(features) < page_size:
            break
        offset += len(features)

    return records


def save_csv(records: list[dict[str, Any]], output_path: Path, fieldnames: list[str] | None = None) -> None:
    """Write a list of dicts to a CSV file.

    Args:
        records: Rows to write.
        output_path: Destination CSV path.
        fieldnames: Optional explicit column order.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        seen: set[str] = set()
        for row in records:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        fieldnames = keys

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow(row)


def is_manganese_row(row: dict[str, Any]) -> bool:
    """Return True if any text value contains 'mangan' or CODE_LIST includes token 'MN'."""
    for val in row.values():
        if isinstance(val, str) and "mangan" in val.lower():
            return True
    code_list = row.get("CODE_LIST") or row.get("code_list") or ""
    if isinstance(code_list, str):
        tokens = [t.strip().upper() for t in code_list.replace(",", " ").split()]
        if "MN" in tokens:
            return True
    return False


def main() -> None:
    """Fetch MRDS records in the study box and export all and manganese-filtered CSVs."""
    records: list[dict[str, Any]] = []
    used_url: str | None = None

    for url in MRDS_LAYER_URLS:
        print(f"Querying: {url}")
        try:
            records = query_arcgis_layer(url, BBOX)
            if records:
                used_url = url
                print(f"Retrieved {len(records)} records from {url}")
                break
            print(f"No records returned from {url}")
        except (urllib.error.URLError, urllib.error.HTTPError, RuntimeError, TimeoutError) as exc:
            print(f"Failed querying {url}: {exc}")

    if not records or used_url is None:
        print("ERROR: No records retrieved from any MRDS ArcGIS service.")
        return

    all_csv = RAW_DATA_DIR / "mrds_all_in_box.csv"
    save_csv(records, all_csv)
    print(f"Saved all {len(records)} records to {all_csv}")

    mn_rows = [
        r for r in records
        if is_manganese_row(r) and r.get("lon") is not None and r.get("lat") is not None
    ]
    pos_csv = RAW_DATA_DIR / "positives_mrds.csv"
    save_csv(
        [{"lon": r["lon"], "lat": r["lat"]} for r in mn_rows],
        pos_csv,
        fieldnames=["lon", "lat"],
    )
    print(f"Saved {len(mn_rows)} manganese records to {pos_csv}")

    print("\nManganese rows found:")
    for idx, r in enumerate(mn_rows, start=1):
        name = r.get("SITE_NAME") or r.get("site_name") or r.get("name") or "(unknown)"
        commod = (
            r.get("commod1")
            or r.get("commod2")
            or r.get("commod3")
            or r.get("commodity")
            or r.get("code_list")
            or ""
        )
        # Include any non-empty commodity-like fields
        commod_parts = [
            f"{k}={v}"
            for k, v in r.items()
            if isinstance(v, str) and v.strip() and any(t in k.lower() for t in ("commod", "ore", "code"))
        ]
        commod_str = "; ".join(commod_parts) if commod_parts else str(commod)
        print(f"  {idx}. {name} | lon={r['lon']}, lat={r['lat']} | {commod_str}")


if __name__ == "__main__":
    main()
