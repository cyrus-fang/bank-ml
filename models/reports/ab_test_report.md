# A/B Test Report

- Model A (baseline): LightGBM
- Model B (challenger): Random Forest

## Metrics

| Metric | A | B |
|---|---:|---:|
| accuracy | 0.8800 | 1.0000 |
| precision | 0.0000 | 1.0000 |
| recall | 0.0000 | 1.0000 |
| f1 | 0.0000 | 1.0000 |
| roc_auc | 1.0000 | 1.0000 |

## Bootstrap CI (B - A on ROC-AUC)

- 95% CI: [0.0000, 0.0000]
- Statistically significant: **No**
- Winner: **RandomForest (B)**