Paired bootstrap over 2000 test-pair resamples (seed=42).
NOTE: This reflects test-set sampling noise only, NOT training-seed variance.

| metric | better_direction | baseline_mean | baseline_ci95_low | baseline_ci95_high | esm2_mean | esm2_ci95_low | esm2_ci95_high | diff_esm2_minus_base_mean | diff_ci95_low | diff_ci95_high | frac_esm2_better |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MSE | lower | 0.4359 | 0.3551 | 0.5233 | 0.4969 | 0.4163 | 0.5783 | 0.0610 | 0.0188 | 0.1057 | 0.0030 |
| CI | higher | 0.6114 | 0.5754 | 0.6481 | 0.6408 | 0.6014 | 0.6786 | 0.0293 | -0.0148 | 0.0734 | 0.9095 |
| Spearman | higher | 0.1719 | 0.1160 | 0.2273 | 0.2159 | 0.1556 | 0.2738 | 0.0440 | -0.0239 | 0.1125 | 0.9055 |
