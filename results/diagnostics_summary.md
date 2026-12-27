# Label & Feature Diagnostics Summary

## 1. Top Features by Univariate ROC-AUC (Strict Set)
| feature | roc_auc_abs | direction | mannwhitney_p | pos_mean | neg_mean |
| --- | --- | --- | --- | --- | --- |
| clay_std_r300 | 0.6564 | + | 0.0184 | 0.1788 | 0.1424 |
| clay_std_r1000 | 0.6437 | + | 0.0304 | 0.2075 | 0.1811 |
| ferric_std_r300 | 0.6376 | + | 0.0381 | 0.2061 | 0.1657 |
| ndvi_r300 | 0.6328 | + | 0.0454 | 0.5511 | 0.4664 |
| ndvi_r1000 | 0.6267 | + | 0.0562 | 0.5537 | 0.4838 |
| clay_r300 | 0.6044 | + | 0.1161 | 1.7157 | 1.6363 |
| slope_r1000 | 0.6007 | + | 0.1294 | 6.1560 | 4.8330 |
| B3_r1000 | 0.6007 | - | 0.1294 | 0.0655 | 0.0709 |
| ferric_std_r1000 | 0.6007 | + | 0.1294 | 0.2264 | 0.2016 |
| clay_r1000 | 0.5995 | + | 0.1341 | 1.7334 | 1.6612 |

## 2. Paired Within-Group Comparison (Positives vs Matched Negatives)
| feature | n_groups | mean_pos_grp | mean_neg_grp | mean_paired_diff | wilcoxon_p |
| --- | --- | --- | --- | --- | --- |
| ndvi_r300 | 12 | 0.5220 | 0.4409 | 0.0812 | 0.0640 |
| ndvi_r1000 | 12 | 0.5106 | 0.4583 | 0.0523 | 0.1763 |
| B4_r300 | 12 | 0.0745 | 0.0884 | -0.0139 | 0.0923 |
| B4_r1000 | 12 | 0.0763 | 0.0864 | -0.0101 | 0.1294 |
| B11_r300 | 12 | 0.2111 | 0.2209 | -0.0098 | 0.5186 |
| B11_r1000 | 12 | 0.2138 | 0.2191 | -0.0053 | 0.7334 |
| ferric_r300 | 12 | 1.5350 | 1.5389 | -0.0039 | 0.7910 |
| ferric_r1000 | 12 | 1.5342 | 1.5255 | 0.0087 | 0.6772 |

## 3. Distance-Ring Profiles (Plain Language)
- **NDVI**: Positives average `0.552` in `0–150 m` vs `0.571` in `1000–1500 m`; negatives average `0.466` in `0–150 m` vs `0.492` in `1000–1500 m`.
- **SWIR1 (B11)**: Positives average `0.204` in `0–150 m` vs `0.197` in `1000–1500 m`; negatives average `0.209` in `0–150 m` vs `0.200` in `1000–1500 m`.
- See `results/ring_profiles.png` and `results/ring_profiles.csv` for full concentric ring curves.

## 4. Heuristic Bare/Disturbed Ground Check (within 1 km)
- **Strict positives**: `2 / 29` (`6.9%`) have at least one ring within 1 km with `NDVI < 0.35` and `B11 > 0.20`.
- **Strict negatives** (for reference): `12 / 57` (`21.1%`) meet the same threshold.
- **Note**: This is a simple spectral threshold heuristic (`NDVI < 0.35` and `B11 > 0.20`), **not** a visual judgment. Inspect `results/chips_review.html` to visually verify mine pits.
