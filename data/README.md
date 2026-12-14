# Data Directory Guide

This directory stores raw and processed geospatial/tabular datasets used in the project. Large data files and rasters (`*.tif`, `data/raw/*`, `data/processed/*`) are excluded from version control via `.gitignore`.

## Expected `labels.csv` Format

Once deposit coordinates are collected, place the labeled point dataset at `data/processed/labels.csv` (or `data/raw/labels.csv` prior to preprocessing) with the following columns:

| Column  | Type  | Description |
|---------|-------|-------------|
| `lon`   | float | Longitude in WGS 84 (EPSG:4326) decimal degrees |
| `lat`   | float | Latitude in WGS 84 (EPSG:4326) decimal degrees |
| `label` | int   | `1` for known manganese deposit/occurrence; `0` for non-deposit background point |

### Sampling Guidelines for `label = 0` (Non-Deposit Points)

- Sample background (`0`) points within the Keonjhar–Sundergarh study bounding box.
- Enforce a minimum spatial buffer of **2–3 km** away from all known manganese deposit locations (`1`) to reduce false negatives caused by unmapped extensions of known ore bodies.
- Keep class balance documented (e.g., 1:1 or 1:2 positive-to-negative ratio) and record the exact sampling seed and buffer distance used.

## Where to Obtain Deposit Coordinates

Verified manganese deposit and occurrence coordinates for the Keonjhar–Sundergarh belt (Odisha, India) can be sourced from:

1. **Geological Survey of India (GSI) Bhukosh**: [https://bhukosh.gsi.gov.in/](https://bhukosh.gsi.gov.in/) — Mineral occurrences and geological map layers for Odisha.
2. **Indian Bureau of Mines (IBM)**: Indian Minerals Yearbook (Manganese Ore chapter) and state-wise mine/lease directories.
3. **USGS Mineral Resources Data System (MRDS)**: [https://mrdata.usgs.gov/mrds/](https://mrdata.usgs.gov/mrds/) — Supplementary point records for global and Indian mineral occurrences.

Do not fabricate or estimate coordinates; every `label = 1` record should trace back to an authoritative source.
