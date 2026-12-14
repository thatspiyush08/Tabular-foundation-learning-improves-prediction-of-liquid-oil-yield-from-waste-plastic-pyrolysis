"""Model definitions. Import order matters on macOS: boosting libs, then torch (single thread), then sklearn/tabpfn."""
import sys, os, warnings
import xgboost, lightgbm, catboost
import torch
if sys.platform == 'darwin': torch.set_num_threads(1)
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from tabpfn import TabPFNRegressor
NT = int(os.environ.get('NT', '6'))
MODELS = ['TPF', 'ET', 'XGB', 'CAT']

def make(name, seed=0):
    if name == 'TPF': return TabPFNRegressor(device='cpu', n_estimators=16, random_state=seed, ignore_pretraining_limits=True)
    if name == 'ET': return ExtraTreesRegressor(500, max_features=0.8, n_jobs=NT, random_state=seed)
    if name == 'CAT': return CatBoostRegressor(iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=3, verbose=0, random_seed=seed, thread_count=NT, allow_writing_files=False)
    if name == 'XGB': return XGBRegressor(n_estimators=400, learning_rate=0.04, max_depth=5, subsample=0.8, colsample_bytree=0.8, min_child_weight=2, n_jobs=NT, random_state=seed)
    raise KeyError(name)

def fitpred(name, Xtr, ytr, Xte, seed=0):
    """Fit on train, predict test. ET needs imputation: median of the TRAIN split only."""
    if name == 'ET':
        med = np.nanmedian(Xtr, 0); med = np.where(np.isnan(med), 0, med)
        Xtr, Xte = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
    return make(name, seed).fit(Xtr, ytr).predict(Xte)

def load(path):
    """Feature matrix: all columns except target/bookkeeping, reactor type one-hot encoded."""
    M = pd.read_csv(path)
    cont = [c for c in M.columns if c not in ('y', 'src', 'study', 'reactor')]
    X = pd.concat([M[cont], pd.get_dummies(M.reactor, prefix='rx').astype(float)], axis=1)
    return X, M.y.values
