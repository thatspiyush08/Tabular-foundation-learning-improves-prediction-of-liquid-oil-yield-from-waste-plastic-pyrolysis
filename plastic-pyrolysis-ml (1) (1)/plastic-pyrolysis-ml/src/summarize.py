"""Compare our multi-seed test metrics against the numbers printed in Romero et al. (2026), Table 3.1.

usage: python src/summarize.py results/per_seed_metrics.csv
"""
import sys, pandas as pd
PRINTED = pd.DataFrame([('RF', .740, 11.92, 15.25), ('CatBoost', .704, 12.82, 16.26), ('XGBoost', .700, 12.64, 16.38)],
                       columns=['model', 'R2', 'MAE', 'RMSE'])   # leakage-free test set, single split
NAMES = {'TPF': 'TabPFN (ours)', 'AVG': 'Average of 4 (ours)', 'CAT': 'CatBoost (ours)', 'XGB': 'XGBoost (ours)', 'ET': 'ExtraTrees (ours)'}
D = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'results/per_seed_metrics.csv')
S = D.groupby('model')[['R2', 'MAE', 'RMSE']].agg(['mean', 'std'])
S.columns = [f'{a}_{b}' for a, b in S.columns]
S['R2_min'] = D.groupby('model').R2.min(); S['frac_seeds_R2_gt_0.740'] = D.assign(w=D.R2 > .740).groupby('model').w.mean()
S['n_seeds'] = D.groupby('model').seed.nunique()
S = S.loc[[m for m in NAMES if m in S.index]].rename(index=NAMES)
print('Romero et al. 2026, printed (Table 3.1):'); print(PRINTED.to_string(index=False))
print(f'\nOurs, mean ± sd over {int(S.n_seeds.max())} random 80/20 splits:'); print(S.round(3).to_string())
