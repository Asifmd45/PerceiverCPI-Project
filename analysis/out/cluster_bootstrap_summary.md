Bootstrap over 2000 resamples (seed=42).
Cluster schemes (protein_cluster, compound_cluster, two_way_cluster) are the MAIN result;
the pair-level row ignores 82x14 grid dependence. All reflect test-set sampling noise only, NOT training-seed variance.

| scheme | metric | better_direction | baseline_mean | baseline_ci95_low | baseline_ci95_high | esm2_mean | esm2_ci95_low | esm2_ci95_high | diff_esm2_minus_base_mean | diff_ci95_low | diff_ci95_high | frac_esm2_better |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| protein_cluster (n=82) | MSE | lower | 0.4359 | 0.3467 | 0.5346 | 0.4963 | 0.4075 | 0.6019 | 0.0604 | -0.0069 | 0.1487 | 0.0440 |
| protein_cluster (n=82) | CI | higher | 0.6124 | 0.5766 | 0.6497 | 0.6403 | 0.6066 | 0.6738 | 0.0280 | -0.0198 | 0.0745 | 0.8740 |
| protein_cluster (n=82) | Spearman | higher | 0.1732 | 0.1193 | 0.2288 | 0.2153 | 0.1623 | 0.2655 | 0.0421 | -0.0308 | 0.1138 | 0.8715 |
| protein_cluster (n=82) | Pearson | higher | 0.1611 | 0.1051 | 0.2205 | 0.1947 | 0.1245 | 0.2697 | 0.0335 | -0.0620 | 0.1279 | 0.7495 |
| compound_cluster (n=14) | MSE | lower | 0.4368 | 0.2554 | 0.6526 | 0.4983 | 0.3063 | 0.7184 | 0.0615 | 0.0158 | 0.1072 | 0.0035 |
| compound_cluster (n=14) | CI | higher | 0.6003 | 0.4821 | 0.6845 | 0.6408 | 0.5637 | 0.7195 | 0.0405 | -0.0279 | 0.1559 | 0.8385 |
| compound_cluster (n=14) | Spearman | higher | 0.1566 | -0.0230 | 0.2952 | 0.2126 | 0.0905 | 0.3152 | 0.0560 | -0.0448 | 0.1878 | 0.8250 |
| compound_cluster (n=14) | Pearson | higher | 0.1439 | -0.0121 | 0.2494 | 0.1850 | 0.0842 | 0.2716 | 0.0411 | -0.0389 | 0.1445 | 0.8150 |
| two_way_cluster (82x14) | MSE | lower | 0.4328 | 0.2296 | 0.6835 | 0.4924 | 0.2777 | 0.7550 | 0.0596 | -0.0195 | 0.1733 | 0.0775 |
| two_way_cluster (82x14) | CI | higher | 0.5994 | 0.4727 | 0.6973 | 0.6396 | 0.5506 | 0.7314 | 0.0402 | -0.0527 | 0.1632 | 0.7735 |
| two_way_cluster (82x14) | Spearman | higher | 0.1547 | -0.0367 | 0.3124 | 0.2105 | 0.0693 | 0.3369 | 0.0558 | -0.0811 | 0.2166 | 0.7645 |
| two_way_cluster (82x14) | Pearson | higher | 0.1447 | -0.0225 | 0.2775 | 0.1862 | 0.0618 | 0.3187 | 0.0415 | -0.0979 | 0.1749 | 0.7290 |
| pair-level, ignores dependence | MSE | lower | 0.4359 | 0.3551 | 0.5233 | 0.4969 | 0.4163 | 0.5783 | 0.0610 | 0.0188 | 0.1057 | 0.0030 |
| pair-level, ignores dependence | CI | higher | 0.6114 | 0.5754 | 0.6481 | 0.6408 | 0.6014 | 0.6786 | 0.0293 | -0.0148 | 0.0734 | 0.9095 |
| pair-level, ignores dependence | Spearman | higher | 0.1719 | 0.1160 | 0.2273 | 0.2159 | 0.1556 | 0.2738 | 0.0440 | -0.0239 | 0.1125 | 0.9055 |
| pair-level, ignores dependence | Pearson | higher | 0.1601 | 0.1063 | 0.2137 | 0.1926 | 0.1234 | 0.2606 | 0.0325 | -0.0349 | 0.1015 | 0.8110 |
