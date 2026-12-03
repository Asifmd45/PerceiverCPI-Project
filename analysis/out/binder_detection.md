### Binder Detection: ROC-AUC & Average Precision (Protein-Cluster Bootstrap 95% CIs)

| threshold | n_pos | base_rate | metric | baseline_point | baseline_ci95_low | baseline_ci95_high | esm2_point | esm2_ci95_low | esm2_ci95_high | diff_point | diff_ci95_low | diff_ci95_high | frac_esm2_better |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| label > 7.0 | 53 | 0.0462 | ROC-AUC | 0.6542 | 0.5923 | 0.7142 | 0.7383 | 0.6678 | 0.8015 | 0.0841 | -0.0064 | 0.1657 | 0.9650 |
| label > 7.0 | 53 | 0.0462 | Average Precision | 0.0712 | 0.0483 | 0.1055 | 0.1309 | 0.0689 | 0.2329 | 0.0597 | 0.0017 | 0.1513 | 0.9800 |
| label >= 6.0 | 131 | 0.1141 | ROC-AUC | 0.6449 | 0.5989 | 0.6938 | 0.6522 | 0.6043 | 0.7000 | 0.0073 | -0.0611 | 0.0755 | 0.5670 |
| label >= 6.0 | 131 | 0.1141 | Average Precision | 0.1890 | 0.1451 | 0.2529 | 0.2068 | 0.1536 | 0.2795 | 0.0179 | -0.0466 | 0.0839 | 0.6940 |

### Binder Detection: Precision@k vs Base Rate

| threshold | n_pos | base_rate | k | baseline_precision_at_k | esm2_precision_at_k | diff_esm2_minus_base |
| --- | --- | --- | --- | --- | --- | --- |
| label > 7.0 | 53 | 0.0462 | 25 | 0.0400 | 0.2000 | 0.1600 |
| label > 7.0 | 53 | 0.0462 | 50 | 0.0600 | 0.2000 | 0.1400 |
| label > 7.0 | 53 | 0.0462 | 100 | 0.0600 | 0.1200 | 0.0600 |
| label >= 6.0 | 131 | 0.1141 | 25 | 0.2800 | 0.2800 | 0.0000 |
| label >= 6.0 | 131 | 0.1141 | 50 | 0.2600 | 0.3400 | 0.0800 |
| label >= 6.0 | 131 | 0.1141 | 100 | 0.2200 | 0.2700 | 0.0500 |
