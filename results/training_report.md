# Baseline Model Training Report (Pilot)

## Pilot Caveats & Scope
- **Pilot status**: These numbers are a pilot baseline and should not be treated as production performance.
- **Pooled India-wide training**: Models are trained on pooled deposit points across India with region-matched background negatives.
- **Limited Odisha coverage**: Only **3 Odisha positives** lie inside the Keonjhar–Sundergarh study bbox.
- **Coarse MRDS coordinates**: Most positives come from USGS MRDS with rounded coordinates (`r1000` is used as the primary spatial scale).
- **Small sample size**: The primary strict set has **29 positives** and **57 negatives** (`labels_all` sensitivity set has 72 positives / 72 negatives).
- **Surface-only sensing**: Sentinel-2 optical/SWIR indices and SRTM terrain capture surface expression only, not subsurface ore bodies.

## Best Model (Primary: `strict` + `r1000`): **LogisticRegression**

## Primary Result (`strict`, `r1000` — 5-Fold GroupKFold)

| dataset | radius | model | precision_mean | precision_std | recall_mean | recall_std | f1_mean | f1_std | roc_auc_mean | roc_auc_std | tn_mean | tn_std | fp_mean | fp_std | fn_mean | fn_std | tp_mean | tp_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict | r1000 | RandomForest | 0.1894 | 0.1778 | 0.3200 | 0.4147 | 0.2238 | 0.2321 | 0.4755 | 0.0867 | 7.0000 | 3.9370 | 4.4000 | 5.5946 | 3.6000 | 2.3022 | 2.2000 | 3.3466 |
| strict | r1000 | XGBoost | 0.2600 | 0.2408 | 0.3200 | 0.4147 | 0.2514 | 0.2510 | 0.4089 | 0.1519 | 7.2000 | 2.6833 | 4.2000 | 4.4385 | 3.6000 | 2.3022 | 2.2000 | 3.3466 |
| strict | r1000 | LogisticRegression | 0.3562 | 0.2066 | 0.4800 | 0.3633 | 0.3883 | 0.2266 | 0.5552 | 0.1351 | 6.8000 | 2.9496 | 4.6000 | 4.7223 | 2.8000 | 2.1679 | 3.0000 | 3.0000 |

## All Combinations (`(strict, all) x (r300, r1000)`)

| dataset | radius | model | precision_mean | precision_std | recall_mean | recall_std | f1_mean | f1_std | roc_auc_mean | roc_auc_std | tn_mean | tn_std | fp_mean | fp_std | fn_mean | fn_std | tp_mean | tp_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict | r300 | RandomForest | 0.3800 | 0.4147 | 0.3600 | 0.4336 | 0.2900 | 0.2804 | 0.6274 | 0.0651 | 7.2000 | 2.9496 | 4.2000 | 4.6043 | 3.4000 | 2.4083 | 2.4000 | 3.3615 |
| strict | r300 | XGBoost | 0.3367 | 0.2329 | 0.2683 | 0.2282 | 0.2816 | 0.2148 | 0.5771 | 0.1085 | 8.0000 | 1.5811 | 3.4000 | 3.2094 | 4.2000 | 1.3038 | 1.6000 | 1.3416 |
| strict | r300 | LogisticRegression | 0.3400 | 0.2408 | 0.4000 | 0.4000 | 0.3314 | 0.2544 | 0.5547 | 0.1738 | 7.4000 | 3.0496 | 4.0000 | 4.6368 | 3.2000 | 2.2804 | 2.6000 | 3.2094 |
| strict | r1000 | RandomForest | 0.1894 | 0.1778 | 0.3200 | 0.4147 | 0.2238 | 0.2321 | 0.4755 | 0.0867 | 7.0000 | 3.9370 | 4.4000 | 5.5946 | 3.6000 | 2.3022 | 2.2000 | 3.3466 |
| strict | r1000 | XGBoost | 0.2600 | 0.2408 | 0.3200 | 0.4147 | 0.2514 | 0.2510 | 0.4089 | 0.1519 | 7.2000 | 2.6833 | 4.2000 | 4.4385 | 3.6000 | 2.3022 | 2.2000 | 3.3466 |
| strict | r1000 | LogisticRegression | 0.3562 | 0.2066 | 0.4800 | 0.3633 | 0.3883 | 0.2266 | 0.5552 | 0.1351 | 6.8000 | 2.9496 | 4.6000 | 4.7223 | 2.8000 | 2.1679 | 3.0000 | 3.0000 |
| all | r300 | RandomForest | 0.4443 | 0.2785 | 0.3571 | 0.2204 | 0.3919 | 0.2375 | 0.5645 | 0.1837 | 9.8000 | 9.6799 | 4.6000 | 2.3022 | 8.6000 | 5.5946 | 5.8000 | 6.5345 |
| all | r300 | XGBoost | 0.5097 | 0.1100 | 0.3822 | 0.1644 | 0.4302 | 0.1581 | 0.5494 | 0.0952 | 9.4000 | 7.0569 | 5.0000 | 4.5277 | 8.8000 | 6.9785 | 5.6000 | 4.9295 |
| all | r300 | LogisticRegression | 0.5972 | 0.1539 | 0.4838 | 0.1518 | 0.5227 | 0.1410 | 0.5901 | 0.1859 | 9.0000 | 6.4420 | 5.4000 | 5.6833 | 7.4000 | 6.0663 | 7.0000 | 5.7879 |
| all | r1000 | RandomForest | 0.5526 | 0.1637 | 0.3286 | 0.0803 | 0.4085 | 0.0994 | 0.4981 | 0.1049 | 10.4000 | 8.7920 | 4.0000 | 3.1623 | 9.6000 | 7.5366 | 4.8000 | 4.0866 |
| all | r1000 | XGBoost | 0.4898 | 0.0675 | 0.3816 | 0.1721 | 0.4185 | 0.1258 | 0.5403 | 0.1734 | 9.2000 | 8.3187 | 5.2000 | 3.4205 | 9.4000 | 8.8487 | 5.0000 | 3.1623 |
| all | r1000 | LogisticRegression | 0.5270 | 0.1205 | 0.4359 | 0.1862 | 0.4674 | 0.1713 | 0.5747 | 0.1315 | 9.2000 | 7.2595 | 5.2000 | 4.4944 | 8.0000 | 6.3640 | 6.4000 | 5.6391 |

## Leave-One-Group-Out (LOGO) Summary for Odisha Study Group(s) (`LogisticRegression`)

| group_id | model | n_samples | n_pos | n_neg | has_odisha_study_pos | mean_prob_pos | mean_prob_neg | precision | recall | f1 | tp | fp | fn | tn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g_43_170 | LogisticRegression | 6 | 2 | 4 | True | 0.1623 | 0.3079 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 2 | 4 |
| g_44_170 | LogisticRegression | 6 | 2 | 4 | True | 0.5042 | 0.4214 | 0.5000 | 0.5000 | 0.5000 | 1 | 1 | 1 | 3 |
