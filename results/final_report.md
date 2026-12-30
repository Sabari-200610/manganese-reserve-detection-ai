# Final Modelling Report (Nested CV, Permutation Test & Candidate Map)

## Caveats & Scope
- **Small sample**: Only **25 positives** across **10 spatial groups**.
- **Unverified MRDS coordinates**: **20 positives** still carry unverified MRDS coordinates.
- **Selection bias on reviewed pits**: The 5 reviewed pits were chosen specifically for visible surface disturbance.
- **Non-specific texture signal**: Surface disturbance/texture is **not specific to manganese** — iron mines, quarries, and bare earth produce the same signal.
- **Limited map-window coverage**: Only **2 positives** fall inside the Odisha map window (`85.0–85.6° E, 21.8–22.2° N`).

## 1. WorldCover Negative Cleanup
- Replaced negatives on water (`80`), built-up (`50`), or ocean/null: `5` total (`{'water_80': 4, 'built_up_50': 1, 'null_ocean': 0}`).

## 2. Nested Cross-Validation (20 Repeats × 5-Fold StratifiedGroupKFold)
| radius | model | k | auc_mean | auc_std | f1_mean | f1_std | precision_mean | precision_std | recall_mean | recall_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r300 | LogisticRegression | 5 | 0.5765 | 0.0052 | 0.4228 | 0.0132 | 0.3927 | 0.0094 | 0.4580 | 0.0204 |
| r300 | LogisticRegression | 10 | 0.5385 | 0.0101 | 0.4409 | 0.0213 | 0.4188 | 0.0145 | 0.4660 | 0.0325 |
| r300 | LogisticRegression | all | 0.5425 | 0.0085 | 0.4244 | 0.0191 | 0.4231 | 0.0220 | 0.4260 | 0.0196 |
| r300 | RandomForest | 5 | 0.5109 | 0.0171 | 0.3556 | 0.0192 | 0.3346 | 0.0167 | 0.3800 | 0.0275 |
| r300 | RandomForest | 10 | 0.5569 | 0.0112 | 0.3880 | 0.0298 | 0.3581 | 0.0219 | 0.4240 | 0.0419 |
| r300 | RandomForest | all | 0.6155 | 0.0190 | 0.4114 | 0.0235 | 0.3947 | 0.0225 | 0.4300 | 0.0287 |
| r1000 | LogisticRegression | 5 | 0.5464 | 0.0123 | 0.3938 | 0.0287 | 0.4005 | 0.0229 | 0.3880 | 0.0369 |
| r1000 | LogisticRegression | 10 | 0.4704 | 0.0144 | 0.2666 | 0.0211 | 0.2762 | 0.0236 | 0.2580 | 0.0204 |
| r1000 | LogisticRegression | all | 0.4408 | 0.0119 | 0.3033 | 0.0167 | 0.3092 | 0.0157 | 0.2980 | 0.0204 |
| r1000 | RandomForest | 5 | 0.5370 | 0.0261 | 0.4092 | 0.0121 | 0.3921 | 0.0238 | 0.4300 | 0.0255 |
| r1000 | RandomForest | 10 | 0.5032 | 0.0225 | 0.3950 | 0.0243 | 0.4212 | 0.0303 | 0.3740 | 0.0350 |
| r1000 | RandomForest | all | 0.4838 | 0.0196 | 0.3788 | 0.0240 | 0.4170 | 0.0266 | 0.3480 | 0.0293 |

## 3. Permutation Test (Primary: `r300`, `RandomForest`, `k=all`)
- **Observed nested CV ROC-AUC**: `0.6155`
- **Null distribution (200 within-group shuffles)**: mean `0.4931`, std `0.0849`, max `0.7293`
- **Empirical p-value**: **`0.0746`**

## 4. Comparison with Earlier Baselines
### Initial Baseline (`labels_strict`)
| radius | model | f1_mean | roc_auc_mean |
| --- | --- | --- | --- |
| r300 | RandomForest | 0.2900 | 0.6274 |
| r300 | XGBoost | 0.2816 | 0.5771 |
| r300 | LogisticRegression | 0.3314 | 0.5547 |
| r1000 | RandomForest | 0.2238 | 0.4755 |
| r1000 | XGBoost | 0.2514 | 0.4089 |
| r1000 | LogisticRegression | 0.3883 | 0.5552 |

### Reviewed Non-Nested Baseline (`labels_reviewed`)
| radius | model | f1_mean | roc_auc_mean |
| --- | --- | --- | --- |
| r300 | RandomForest | 0.3718 | 0.6221 |
| r300 | XGBoost | 0.2971 | 0.6137 |
| r300 | LogisticRegression | 0.4305 | 0.5787 |
| r1000 | RandomForest | 0.2501 | 0.4834 |
| r1000 | XGBoost | 0.2500 | 0.4099 |
| r1000 | LogisticRegression | 0.2571 | 0.4279 |

## 5. Candidate Mining-Disturbed Ground Map
- Interactive map: `results/disturbed_ground_map.html`
- Static figure: `results/disturbed_ground_map.png`
