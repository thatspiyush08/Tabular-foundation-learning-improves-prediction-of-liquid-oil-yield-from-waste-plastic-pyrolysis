"""Grouped permutation importance (CatBoost; TabPFN is too slow on CPU for repeated permutation) on held-out test sets (drop in test R2 when a feature group is shuffled).

usage: python src/importance.py --seeds 0 10 --repeats 5
"""
import argparse
from models import *
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
ap = argparse.ArgumentParser(); ap.add_argument('--seeds', nargs=2, type=int, default=[0, 10]); ap.add_argument('--repeats', type=int, default=5)
ap.add_argument('--data', default='data/merged_plastic_liquid.csv'); ap.add_argument('--out', default='results/permutation_importance.csv'); a = ap.parse_args()
X, y = load(a.data); cols = list(X.columns); Xv = X.values.astype(float)
GROUPS = {'Polymer composition': ['HDPE', 'LDPE', 'LLDPE', 'PP', 'PS', 'PVC', 'PET', 'HIPS', 'ABS', 'PMMA', 'PU', 'PA'],
          'Temperature': ['T_mean', 'T_min', 'T_max', 'T_isrange'], 'Particle size': ['size_min', 'size_mean', 'size_max', 'size_isrange'],
          'Feed amount': ['feed_g'], 'Feed rate': ['feed_rate_kgh'], 'Heating rate': ['heat_rate'],
          'Reactor type': [c for c in cols if c.startswith('rx_')], 'Catalyst': ['catalyst']}
rows = []
for sd in range(*a.seeds):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=sd)
    m = make('CAT', sd).fit(Xv[tr], y[tr]); base = r2_score(y[te], m.predict(Xv[te])); rng = np.random.default_rng(sd)
    for g, cs in GROUPS.items():
        idx = [cols.index(c) for c in cs]
        for r in range(a.repeats):
            B = Xv[te].copy(); B[:, idx] = B[rng.permutation(len(te))][:, idx]   # shuffle the group jointly (rows kept together)
            rows.append(dict(seed=sd, group=g, repeat=r, base_R2=base, drop_R2=base - r2_score(y[te], m.predict(B))))
    pd.DataFrame(rows).to_csv(a.out, index=False); print(sd, round(base, 3), flush=True)
D = pd.DataFrame(rows); print(D.groupby('group').drop_R2.agg(['mean', 'std']).sort_values('mean', ascending=False).round(3))
