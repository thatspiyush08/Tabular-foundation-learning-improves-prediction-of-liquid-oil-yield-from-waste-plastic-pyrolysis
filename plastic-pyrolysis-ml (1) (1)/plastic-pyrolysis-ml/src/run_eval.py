"""Romero et al. (2026) evaluation protocol: random 80/20 train/test split, test set touched only for final scoring.
Repeated over many split seeds; writes per-seed test metrics.

usage: python src/run_eval.py --seeds 0 50 --data data/merged_plastic_liquid.csv --out results/per_seed_metrics.csv --pred-out results/test_predictions.csv
"""
import argparse, time
from models import *
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

def metrics(yt, yp): return dict(R2=r2_score(yt, yp), MAE=mean_absolute_error(yt, yp), RMSE=mean_squared_error(yt, yp) ** .5)

def run(Xv, y, sd):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=sd)
    P = {nm: fitpred(nm, Xv[tr], y[tr], Xv[te], sd) for nm in MODELS}
    P['AVG'] = np.mean([P[nm] for nm in MODELS], 0)
    pred = pd.DataFrame({'seed': sd, 'row': te, 'y': y[te], **P})
    return pred, [dict(seed=sd, model=k, n_train=len(tr), n_test=len(te), **metrics(y[te], p)) for k, p in P.items()]

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', nargs=2, type=int, default=[0, 50])
    ap.add_argument('--data', default='data/merged_plastic_liquid.csv'); ap.add_argument('--out', default='results/per_seed_metrics.csv')
    ap.add_argument('--pred-out', default='results/test_predictions.csv'); a = ap.parse_args()
    X, y = load(a.data); Xv = X.values.astype(float); rows, preds = [], []
    for sd in range(*a.seeds):
        t0 = time.time(); pr, rw = run(Xv, y, sd); rows += rw; preds.append(pr)
        pd.DataFrame(rows).to_csv(a.out, index=False); pd.concat(preds).round(4).to_csv(a.pred_out, index=False)
        print(sd, f'{time.time()-t0:.0f}s', {r['model']: round(r['R2'], 3) for r in rows[-5:]}, flush=True)
