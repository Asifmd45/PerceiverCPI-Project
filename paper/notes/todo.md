# Paper TODOs and Unverified Items

Every `\TODO{...}` marker in `paper/main.tex` and `paper/sections/*.tex` and every `UNVERIFIED` item from `docs/PAPER_FACTS.md` is listed below.

## 1. Affiliation & Venue Placeholders (`paper/main.tex`)
- `\TODO{Department, Institution, City, Country; Emails}`
- `\TODO{Confirm target venue and page limit (VENUE, PAGES).}`

## 2. Unverified Experimental Details (`paper/sections/04_setup.tex`)
- `\TODO{Davis baseline elapsed time is UNVERIFIED}` — `model/results/davis_np_fold0/verbose.log` ends at `Epoch 47` (line 699) without an `Elapsed time` line.
- `\TODO{Specific GPU model name is UNVERIFIED; logs record cuda only}` — training logs record `Moving model to cuda` without the GPU model string.
- `\TODO{Validation CI and Spearman are not recorded in verbose.log}` — logs record only `Validation mse = ...` per epoch; test-set CI and Spearman are computed on `test_preds.csv`.

## 3. Build Note
- `latexmk` / `pdflatex` / `bibtex` are not installed on this Windows machine, so PDF compilation must be run in an environment with TeX Live or MiKTeX (or Overleaf).
