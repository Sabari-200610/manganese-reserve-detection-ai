# Reviewed Label Retraining Report (Pilot)

## Caveats & Limitations
- **5 reviewed positives only**: Only 5 positives have visually checked pit coordinates; **20 positives still carry unverified MRDS coordinates**.
- **Estimated pit coordinates**: Reviewed pit positions are estimates from Google Earth screenshots (about **100 m or more error**).
- **Small Odisha study-area sample**: Only **2 positives** (4 total points including matched negatives) fall inside the Odisha study bbox.
- **Regional spectral differences**: Pit lakes (flooded pits) in Goa differ spectrally from dry open-cast pits in Odisha.
- **Pilot numbers**: Results are exploratory and should not be used for production targeting.

## 5-Fold GroupKFold Metrics (`labels_reviewed`)
| radius | model | precision_mean | precision_std | recall_mean | recall_std | f1_mean | f1_std | roc_auc_mean | roc_auc_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r300 | RandomForest | 0.4833 | 0.3651 | 0.3833 | 0.3891 | 0.3718 | 0.2789 | 0.6221 | 0.2276 |
| r300 | XGBoost | 0.2744 | 0.2621 | 0.3500 | 0.4183 | 0.2971 | 0.3083 | 0.6137 | 0.2443 |
| r300 | LogisticRegression | 0.3967 | 0.2594 | 0.5000 | 0.3536 | 0.4305 | 0.2739 | 0.5787 | 0.2523 |
| r1000 | RandomForest | 0.2667 | 0.2528 | 0.2714 | 0.3505 | 0.2501 | 0.2640 | 0.4834 | 0.1505 |
| r1000 | XGBoost | 0.2439 | 0.2651 | 0.2833 | 0.4150 | 0.2500 | 0.3179 | 0.4099 | 0.2201 |
| r1000 | LogisticRegression | 0.2376 | 0.1699 | 0.2929 | 0.2593 | 0.2571 | 0.1990 | 0.4279 | 0.1406 |

## Descriptive Check: 5 Reviewed Positives + 10 Matched Negatives
> Descriptive check only — too few for cross-validation.

| radius | model | n_samples | n_pos | n_neg | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r300 | RandomForest | 14 | 5 | 9 | 0.6250 | 1.0000 | 0.7692 | 0.9333 |
| r300 | XGBoost | 14 | 5 | 9 | 0.5556 | 1.0000 | 0.7143 | 1.0000 |
| r300 | LogisticRegression | 14 | 5 | 9 | 0.5714 | 0.8000 | 0.6667 | 0.8667 |
| r1000 | RandomForest | 14 | 5 | 9 | 0.5000 | 0.8000 | 0.6154 | 0.6667 |
| r1000 | XGBoost | 14 | 5 | 9 | 0.5714 | 0.8000 | 0.6667 | 0.6333 |
| r1000 | LogisticRegression | 14 | 5 | 9 | 0.4286 | 0.6000 | 0.5000 | 0.6444 |

## Univariate Feature Check (Mann-Whitney U + Bonferroni / Benjamini-Hochberg)
- **Features surviving BH (`p_bh < 0.05`)**: 5 (['clay_std_r300', 'ferric_std_r300', 'ndvi_std_r300', 'clay_std_r1000', 'ferric_std_r1000'])
- **Features surviving Bonferroni (`p_bonferroni < 0.05`)**: 3

### Top 10 Univariate Features
| feature | roc_auc_abs | direction | mannwhitney_p | p_bh | p_bonferroni |
| --- | --- | --- | --- | --- | --- |
| clay_std_r300 | 0.7733 | + | 0.0001 | 0.0042 | 0.0042 |
| ferric_std_r300 | 0.7450 | + | 0.0006 | 0.0097 | 0.0194 |
| ndvi_std_r300 | 0.7275 | + | 0.0015 | 0.0154 | 0.0461 |
| clay_std_r1000 | 0.6933 | + | 0.0071 | 0.0442 | 0.2136 |
| ferric_std_r1000 | 0.6925 | + | 0.0074 | 0.0442 | 0.2212 |
| ndvi_r1000 | 0.6408 | + | 0.0501 | 0.2507 | 1.0000 |
| slope_r1000 | 0.6342 | + | 0.0621 | 0.2592 | 1.0000 |
| clay_r1000 | 0.6267 | + | 0.0782 | 0.2592 | 1.0000 |
| ndvi_std_r1000 | 0.6250 | + | 0.0822 | 0.2592 | 1.0000 |
| ferric_r300 | 0.6233 | + | 0.0864 | 0.2592 | 1.0000 |

### NDVI Check (Vegetation Confound)
| feature | roc_auc_raw | roc_auc_abs | direction | mannwhitney_p | p_bh | pos_mean | neg_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ndvi_r1000 | 0.6408 | 0.6408 | + | 0.0501 | 0.2507 | 0.5421 | 0.4389 |
| ndvi_r300 | 0.5717 | 0.5717 | + | 0.3203 | 0.5957 | 0.5079 | 0.4372 |
