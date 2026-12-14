"""Descriptive statistics, error breakdowns and figures for the paper, from the saved test predictions.

usage: python src/analysis.py   (reads data/ and results/, writes results/*.csv and figures/*.png)
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
POLY = ['HDPE', 'LDPE', 'LLDPE', 'PP', 'PS', 'PVC', 'PET', 'HIPS', 'ABS', 'PMMA', 'PU', 'PA']
M = pd.read_csv('data/merged_plastic_liquid.csv')
P = pd.read_csv('results/test_predictions.csv').merge(M[['src']], left_on='row', right_index=True)
S = pd.read_csv('results/per_seed_metrics.csv')
plt.rcParams.update({'font.family': 'serif', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

# ---- Table: dataset description ----
def desc(D, name):
    single = (D[POLY] > 0.999).any(axis=1)
    return dict(subset=name, records=len(D), studies=D.study.nunique(), y_mean=D.y.mean(), y_sd=D.y.std(), y_min=D.y.min(), y_max=D.y.max(),
                T_mean=D.T_mean.mean(), T_min=D.T_mean.min(), T_max=D.T_mean.max(), single_polymer_frac=single.mean(), catalytic=int(D.catalyst.sum()))
T1 = pd.DataFrame([desc(M[M.src == 'cheng'], 'Cheng-derived'), desc(M[M.src == 'belden'], 'Belden'), desc(M, 'Combined')])
T1.round(2).to_csv('results/table_dataset.csv', index=False)
feat = [c for c in M.columns if c not in ('y', 'src', 'study')]
miss = M[feat].isna().mean().rename('missing_frac').to_frame(); miss['missing_frac_cheng'] = M[M.src == 'cheng'][feat].isna().mean(); miss['missing_frac_belden'] = M[M.src == 'belden'][feat].isna().mean()
miss.round(3).to_csv('results/table_missingness.csv')
M.reactor.value_counts().to_csv('results/table_reactor_counts.csv')

# ---- Table: TabPFN errors by data source and by yield range (pooled over all 50 test sets) ----
def err(D, m='TPF'): return pd.Series(dict(n_predictions=len(D), MAE=mean_absolute_error(D.y, D[m]), RMSE=mean_squared_error(D.y, D[m]) ** .5, bias=(D[m] - D.y).mean()))
by_src = P.groupby('src').apply(err); by_src.round(3).to_csv('results/table_error_by_source.csv')
P['y_bin'] = pd.cut(P.y, [-0.1, 40, 60, 80, 105], labels=['<40', '40-60', '60-80', '>80'])
by_bin = P.groupby('y_bin', observed=True).apply(err); by_bin.round(3).to_csv('results/table_error_by_yield.csv')

# ---- Fig. 1: test R2 over 50 splits vs the printed benchmark ----
order = [('TPF', 'TabPFN'), ('AVG', 'Average'), ('CAT', 'CatBoost'), ('XGB', 'XGBoost'), ('ET', 'ExtraTrees')]
fig, ax = plt.subplots(figsize=(6.3, 3.4))
data = [S[S.model == k].R2.values for k, _ in order]
ax.boxplot(data, widths=.5, showfliers=False, medianprops=dict(color='k'))
for i, d in enumerate(data, 1): ax.scatter(np.random.default_rng(i).normal(i, .06, len(d)), d, s=9, alpha=.55, color='#4C72B0', lw=0)
ax.axhline(.740, ls='--', color='#C44E52', lw=1.4); ax.text(.55, .735, 'Romero et al. (2026), best printed (RF) = 0.740', color='#C44E52', ha='left', va='top', fontsize=8)
ax.set_xticks(range(1, 6), [n for _, n in order]); ax.set_ylabel('Test $R^2$'); ax.set_ylim(.6, .92)
plt.tight_layout(); plt.savefig('figures/fig1_r2_distribution.png', dpi=300); plt.close()

# ---- Fig. 2: parity plot, TabPFN, split with median test R2 ----
t = S[S.model == 'TPF'].sort_values('R2').reset_index(drop=True); sd = int(t.seed[len(t) // 2])
D = P[P.seed == sd]
fig, ax = plt.subplots(figsize=(3.6, 3.5))
for s, c, lab in [('cheng', '#4C72B0', 'Cheng-derived'), ('belden', '#DD8452', 'Belden')]:
    d = D[D.src == s]; ax.scatter(d.y, d.TPF, s=14, alpha=.75, color=c, lw=0, label=lab)
ax.plot([0, 100], [0, 100], 'k-', lw=.8); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
ax.set_xlabel('Measured liquid yield (wt.%)'); ax.set_ylabel('Predicted liquid yield (wt.%)')
ax.text(52, 6, f'split {sd}: $R^2$ = {r2_score(D.y, D.TPF):.3f}\nRMSE = {mean_squared_error(D.y, D.TPF) ** .5:.1f} wt.%', fontsize=8, va='bottom')
ax.legend(frameon=False, fontsize=8, loc='upper left'); plt.tight_layout(); plt.savefig('figures/fig2_parity_tabpfn.png', dpi=300); plt.close()

# ---- Fig. 3: absolute error by measured-yield range ----
fig, ax = plt.subplots(figsize=(4.2, 3.2))
bins = list(by_bin.index); ax.boxplot([(P[P.y_bin == b].TPF - P[P.y_bin == b].y).abs() for b in bins], showfliers=False, medianprops=dict(color='k'))
ax.set_xticks(range(1, len(bins) + 1), [f'{b}\n(n={int(by_bin.n_predictions[b])})' for b in bins], fontsize=8)
ax.set_xlabel('Measured liquid yield (wt.%)'); ax.set_ylabel('|error| (wt.%)'); plt.tight_layout(); plt.savefig('figures/fig3_error_by_yield.png', dpi=300); plt.close()
print(T1.round(2).to_string()); print(by_src.round(2)); print(by_bin.round(2)); print('median split', sd)

# ---- Fig. 4: grouped permutation importance (from src/importance.py) ----
import os
if os.path.exists('results/permutation_importance.csv'):
    I = pd.read_csv('results/permutation_importance.csv').groupby(['group', 'seed']).drop_R2.mean().groupby('group').agg(['mean', 'std']).sort_values('mean')
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.barh(I.index, I['mean'], xerr=I['std'], color='#4C72B0', alpha=.85, ecolor='k', capsize=2)
    ax.set_xlabel('Drop in test $R^2$ when group is permuted'); plt.tight_layout(); plt.savefig('figures/fig4_permutation_importance.png', dpi=300); plt.close()
    I.round(3).to_csv('results/table_permutation_importance.csv'); print(I.round(3))
