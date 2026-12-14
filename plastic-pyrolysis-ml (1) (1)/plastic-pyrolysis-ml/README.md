# Plastic pyrolysis liquid-oil yield prediction: beyond the 0.74 R² "ceiling"

Code, data and results for predicting **liquid-oil yield (wt.%) of waste-plastic pyrolysis** from feedstock composition and process conditions. The benchmark is the leakage-free result printed by Romero et al. (2026).

## Headline result

Same protocol as Romero et al. (2026): a random 80/20 train/test split, with the test set used only for final scoring. We report mean ± sd over **50 different random splits**. A single split can be lucky or unlucky, so the multi-split mean is the more reliable number.

| | Test R² | MAE (wt.%) | RMSE (wt.%) |
|---|---|---|---|
| Romero et al. 2026, best printed (Random Forest, Table 3.1) | 0.740 | 11.92 | 15.25 |
| Romero et al. 2026, CatBoost (printed) | 0.704 | 12.82 | 16.26 |
| Romero et al. 2026, XGBoost (printed) | 0.700 | 12.64 | 16.38 |
| **TabPFN v2 (ours), 50 splits** | **0.831 ± 0.030** | **7.88 ± 0.65** | **11.99 ± 1.13** |
| Average of TabPFN/CatBoost/XGBoost/ExtraTrees (ours) | 0.825 ± 0.030 | 8.06 ± 0.63 | 12.23 ± 1.08 |
| CatBoost (ours) | 0.817 ± 0.030 | 8.45 ± 0.58 | 12.49 ± 1.05 |

TabPFN exceeds the printed 0.740 on **all 50 splits**; its worst split scored 0.762. The full table is in `results/summary.txt` and per-split metrics are in `results/per_seed_metrics.csv`.

**Dataset note:** Romero et al. built their 754-record dataset from the same two public compilations, Cheng et al. (2023) and Belden et al. (2023). Their final table is only available on request, so we rebuilt it from the public files following their described curation, deduplicated against each other. That gives 755 records; see `data/SOURCES.md`.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/run_eval.py --seeds 0 50          # ~35 s per seed on CPU -> results/per_seed_metrics.csv
python src/summarize.py results/per_seed_metrics.csv
python src/analysis.py                       # tables + figures used in the paper
python src/importance.py --seeds 0 10 --repeats 3   # grouped permutation importance (slow)
```

Or open `notebooks/plastic_pyrolysis_romero_benchmark.ipynb`, which is self-contained and runs on Kaggle (enable Internet so TabPFN can download its weights, and add `data/merged_plastic_liquid.csv` as a dataset). Set `N_SEEDS` at the top.

To rebuild the dataset from the original files (download them into `raw/`):

```bash
python src/build_dataset.py --romero-xlsx raw/mmc1.xlsx --belden-csv raw/plastic325_raw.csv --out data/merged_plastic_liquid.csv
```

The rebuild is byte-identical to the shipped CSV, and `run_eval.py` reproduces the shipped per-seed metrics exactly (checked on seeds 0–1).

## Method

- **Features:** 12 polymer mass fractions; particle size (min/mean/max/range flag); temperature; feed amount; feed rate; heating rate; one-hot reactor type; catalyst flag. Missing values are left as NaN for TabPFN, CatBoost and XGBoost. ExtraTrees uses median imputation computed from the training split only.
- **Models:** TabPFN v2.0.9 (16 estimators); CatBoost (1200 iterations, lr 0.04, depth 6); XGBoost (400 trees, lr 0.04, depth 5); ExtraTrees (500 trees). Hyperparameters are fixed in advance, with no tuning on test data.
- **Evaluation:** `train_test_split(test_size=0.2, random_state=seed)` for seeds 0–49, scored with R², MAE and RMSE on the held-out 20%.

## Layout

```
data/       merged_plastic_liquid.csv, SOURCES.md
src/        build_dataset.py, models.py, run_eval.py, summarize.py, analysis.py, importance.py
results/    per_seed_metrics.csv (50 seeds x 5 models), test_predictions.csv, summary.txt, table_*.csv, permutation_importance.csv
figures/    fig1-fig4 (PNG, 300 dpi)
notebooks/  plastic_pyrolysis_romero_benchmark.ipynb
```

## References

- Romero et al. (2026). *Cleaner Engineering and Technology* 31, 101198.
- Cheng et al. (2023). Literature compilation of plastic pyrolysis yields (source of the Romero supplementary rows).
- Belden E.R. et al. (2023). Machine learning predictions of oil yields obtained by plastic pyrolysis and application to thermodynamic analysis. *ACS Engineering Au* 3(2), 91–101.
- Hollmann N. et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature* 637, 319–326 (TabPFN v2).
