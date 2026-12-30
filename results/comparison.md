# Baseline (`labels_strict`) vs Reviewed (`labels_reviewed`) Comparison

| radius | model | prev_prec | prev_rec | prev_f1 | prev_auc | rev_prec | rev_rec | rev_f1 | rev_auc | delta_f1 | delta_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r300 | RandomForest | 0.3800 | 0.3600 | 0.2900 | 0.6274 | 0.4833 | 0.3833 | 0.3718 | 0.6221 | 0.0818 | -0.0053 |
| r300 | XGBoost | 0.3367 | 0.2683 | 0.2816 | 0.5771 | 0.2744 | 0.3500 | 0.2971 | 0.6137 | 0.0156 | 0.0366 |
| r300 | LogisticRegression | 0.3400 | 0.4000 | 0.3314 | 0.5547 | 0.3967 | 0.5000 | 0.4305 | 0.5787 | 0.0991 | 0.0240 |
| r1000 | RandomForest | 0.1894 | 0.3200 | 0.2238 | 0.4755 | 0.2667 | 0.2714 | 0.2501 | 0.4834 | 0.0263 | 0.0079 |
| r1000 | XGBoost | 0.2600 | 0.3200 | 0.2514 | 0.4089 | 0.2439 | 0.2833 | 0.2500 | 0.4099 | -0.0014 | 0.0010 |
| r1000 | LogisticRegression | 0.3562 | 0.4800 | 0.3883 | 0.5552 | 0.2376 | 0.2929 | 0.2571 | 0.4279 | -0.1312 | -0.1273 |

## Descriptive Check on Reviewed Subset Only (5 Reviewed Positives + 10 Matched Negatives)
> **Note:** Descriptive OOF check only — too few samples (n=15) for standalone cross-validation.

| radius | model | n_samples | n_pos | n_neg | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r300 | RandomForest | 14 | 5 | 9 | 0.6250 | 1.0000 | 0.7692 | 0.9333 |
| r300 | XGBoost | 14 | 5 | 9 | 0.5556 | 1.0000 | 0.7143 | 1.0000 |
| r300 | LogisticRegression | 14 | 5 | 9 | 0.5714 | 0.8000 | 0.6667 | 0.8667 |
| r1000 | RandomForest | 14 | 5 | 9 | 0.5000 | 0.8000 | 0.6154 | 0.6667 |
| r1000 | XGBoost | 14 | 5 | 9 | 0.5714 | 0.8000 | 0.6667 | 0.6333 |
| r1000 | LogisticRegression | 14 | 5 | 9 | 0.4286 | 0.6000 | 0.5000 | 0.6444 |
