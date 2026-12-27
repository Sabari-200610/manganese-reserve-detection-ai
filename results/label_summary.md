# Label Generation Summary

## Filters Applied
- Excluded non-India MRDS points (Natural Earth admin-0): 13
- Excluded generic/state/country-level MRDS names: 6
- Excluded duplicate same-name MRDS records within 1 km: 4
- Excluded area/town-level MRDS names (`*Area*` + `AREA_LEVEL_NAMES`): 9
- Excluded placeholder-coordinate MRDS rows (4-decimal match to dropped area/state): 2
- Near-duplicates removed within 2 km: 24
- Low-confidence mixed-commodity MRDS rows excluded (saved to `positives_low_confidence.csv`): 15

## Dataset Sets
### Strict Set (`labels_strict.csv` & `labels.csv`, `NEG_RATIO=2.0`)
- **Positives**: 29
- **Negatives**: 58
- **Distinct spatial groups (`0.5°` grid)**: 12
- **Positives inside Odisha study bbox (85.0, 21.5, 85.8, 22.1)**: 3
- **DEV_STAT counts**: {'Producer': 16, 'Past Producer': 11, 'Verified': 2}

### All / Sensitivity Set (`labels_all.csv`, `NEG_RATIO=1.0`)
- **Positives**: 72
- **Negatives**: 72
- **Distinct spatial groups (`0.5°` grid)**: 19
- **Positives inside Odisha study bbox (85.0, 21.5, 85.8, 22.1)**: 3
- **DEV_STAT counts**: {'Occurrence': 41, 'Producer': 16, 'Past Producer': 11, 'Verified': 2, 'Prospect': 2}

## Warnings
- WARNING: Strict set has fewer than 30 positives (29).

## Caveats
- Pooled India-wide training with region-matched negatives (`+/- 0.4°` window around each positive).
- USGS MRDS has limited coverage across India compared to national geological surveys.
- Random background negatives could occasionally land on unmapped manganese deposits.
- All points require visual verification against satellite imagery before final modeling.

## Strict Set Positives

| # | Name | DEV_STAT | Source | Confidence | Lon | Lat |
|---:|---|---|---|---|---:|---:|
| 1 | Katasahi Q2 | Verified | IBM MCDR report (UTM 45N converted) | high | 85.32359 | 21.95497 |
| 2 | Patamunda | Verified | SEIAA Odisha EC documents | high | 85.30797 | 21.87017 |
| 3 | Balapur Hamesha Mine | Producer | mrds_india | medium | 76.60043 | 20.80957 |
| 4 | Banjartola | Past Producer | mrds_india | medium | 80.27534 | 21.95779 |
| 5 | Beldongri | Producer | mrds_india | medium | 79.30036 | 21.34951 |
| 6 | Bhandarbori Mine | Producer | mrds_india | medium | 79.45036 | 21.39951 |
| 7 | Bharweli | Past Producer | mrds_india | medium | 80.18367 | 21.81614 |
| 8 | Bhutuda Mine | Producer | mrds_india | medium | 84.50478 | 20.56599 |
| 9 | Cavarem | Producer | mrds_india | medium | 74.14215 | 15.12510 |
| 10 | Ghondi | Past Producer | mrds_india | medium | 80.41700 | 21.91613 |
| 11 | Goguldoho Mines: Western and East | Producer | mrds_india | medium | 79.43036 | 21.40951 |
| 12 | Gumgaon | Producer | mrds_india | medium | 78.98367 | 21.39951 |
| 13 | Janapalacheruvu Deposit | Past Producer | mrds_india | medium | 79.15035 | 15.46006 |
| 14 | Kajlidongri | Past Producer | mrds_india | medium | 74.51716 | 22.94939 |
| 15 | Kalaparbat Mine | Producer | mrds_india | medium | 85.30020 | 22.29942 |
| 16 | Keonjhar Mn Deposits | Producer | mrds_india | medium | 85.41020 | 22.02944 |
| 17 | Laugur | Past Producer | mrds_india | medium | 80.35034 | 21.93279 |
| 18 | Mansar | Producer | mrds_india | medium | 79.26036 | 21.39951 |
| 19 | Mudda Mines | Past Producer | mrds_india | medium | 79.41036 | 21.45950 |
| 20 | Naveli | Producer | mrds_india | medium | 74.16715 | 15.13343 |
| 21 | Netravli | Producer | mrds_india | medium | 74.20881 | 15.08899 |
| 22 | Rivona | Past Producer | mrds_india | medium | 74.10881 | 15.16676 |
| 23 | Salai-Ghoti Belt | Past Producer | mrds_india | medium | 79.43036 | 21.50950 |
| 24 | Salgini | Producer | mrds_india | medium | 74.25048 | 15.00844 |
| 25 | Sanguem | Past Producer | mrds_india | medium | 74.16715 | 15.22509 |
| 26 | Tirodi | Producer | mrds_india | medium | 79.75035 | 21.68278 |
| 27 | Verlem | Producer | mrds_india | medium | 74.25048 | 15.05010 |
| 28 | Viliena | Producer | mrds_india | medium | 74.25048 | 15.16676 |
| 29 | Waregaon Deposit | Past Producer | mrds_india | medium | 79.41036 | 21.32952 |
