"""Build the deduplicated plastic-pyrolysis liquid-yield dataset (Cheng-derived rows from the Romero et al. 2026
supplementary sheet + Belden et al. 2023 records) -> data/merged_plastic_liquid.csv.

usage: python src/build_dataset.py --romero-xlsx mmc1.xlsx --belden-csv plastic325_raw.csv --out data/merged_plastic_liquid.csv
"""
import argparse
import numpy as np, pandas as pd, re
def num(s):
    def f(v):
        if isinstance(v,(int,float,np.number)): return float(v)
        if v is None or (isinstance(v,float) and np.isnan(v)): return np.nan
        t=str(v).replace(',','.'); m=re.findall(r'\d+\.?\d*|\.\d+',t)
        if not m: return np.nan
        x=[float(a) for a in m]
        if t.strip().startswith('<'): return x[0]/2
        if len(x)>1 and re.search(r'\d\s*[-\u2013~]\s*\d',t): return (x[0]+x[1])/2
        return x[0]
    return s.map(f)
from collections import Counter
POLY=['HDPE','LDPE','LLDPE','PP','PS','PVC','PET','HIPS','ABS','PMMA','PU','PA']
def rng(v):
    """-> (min,mean,max,is_range)"""
    if v is None or (isinstance(v,float) and np.isnan(v)): return (np.nan,)*3+(0,)
    if isinstance(v,(int,float,np.number)): return (float(v),)*3+(0,)
    t=str(v).replace(',','.').strip()
    x=[float(a) for a in re.findall(r'\d+\.?\d*|\.\d+',t)]
    if not x: return (np.nan,)*3+(0,)
    if t.startswith('<'): return (0.0,x[0]/2,x[0],1)
    if t.startswith('>'): return (x[0],x[0],x[0],0)
    if len(x)>1 and re.search(r'\d\s*[-–~]\s*\d',t): return (min(x[:2]),np.mean(x[:2]),max(x[:2]),1)
    return (x[0],)*3+(0,)
def rtype(s):
    s=str(s).lower()
    if 'fluid' in s or 'spouted' in s or 'cone' in s: return 'fluidized'
    if 'fixed' in s: return 'fixed'
    if 'batch' in s or 'csbr' in s or 'autoclave' in s: return 'batch'
    if 'cstr' in s or 'stirred' in s: return 'cstr'
    if 'auger' in s or 'screw' in s or 'extrud' in s or 'tube' in s or 'continuous' in s or 'kiln' in s or 'free fall' in s: return 'continuous_other'
    return 'other'
def build(romero_xlsx, belden_csv):
    from collections import Counter
    raw=pd.read_excel(romero_xlsx,'Non-Cat & Continuous',header=None)
    g=raw.iloc[0].ffill(); s=raw.iloc[1]; cols=[]; seen=Counter()
    for j in range(raw.shape[1]):
        a=str(g[j]).strip(); b=str(s[j]).strip() if pd.notna(s[j]) else ''
        c=f'{a}|{b}' if b else a; seen[c]+=1; cols.append(c if seen[c]==1 else f'{c}#{seen[c]}')
    d=raw.iloc[2:].copy(); d.columns=cols; d=d[d['Article#2'].notna()].reset_index(drop=True)   # Cheng-derived rows
    C=pd.DataFrame(index=d.index)
    for p in POLY: C[p]=num(d[f'Type Distribution|{p} (w%)']).clip(lower=0)
    sz=d['Size (mm)'].map(rng); C['size_min']=[a[0] for a in sz]; C['size_mean']=[a[1] for a in sz]; C['size_max']=[a[2] for a in sz]; C['size_isrange']=[a[3] for a in sz]
    C['T_mean']=num(d['Main reactor|Reaction temperature (℃)']); C['T_min']=C.T_mean; C['T_max']=C.T_mean; C['T_isrange']=0
    C['feed_g']=num(d['Feeding|Total feed input (kg)'])*1000; C['feed_rate_kgh']=num(d['Feeding|Feed intake (kg/h)'])
    hr=d['Main reactor|Heating rate (℃/min)'].map(lambda v: rng(v)[1] if isinstance(v,(int,float,np.number)) else np.nan); C['heat_rate']=hr
    C['reactor']=d['Main reactor|Type'].map(rtype); C['catalyst']=0
    C['y']=num(d['Yield (w%)|Liquid (w%)']); C['src']='cheng'; C['study']=d['Article#2'].astype(str)
    C=C[C.y.notna()].reset_index(drop=True)
    B=pd.read_csv(belden_csv)
    Bn=pd.DataFrame(index=B.index)
    for p in POLY: Bn[p]=B[p+'_wt'] if p+'_wt' in B else 0.0
    ps=B.ParticleSize_mm.map(rng); Bn['size_min']=[a[0] for a in ps]; Bn['size_mean']=[a[1] for a in ps]; Bn['size_max']=[a[2] for a in ps]; Bn['size_isrange']=[a[3] for a in ps]
    Bn['T_mean']=B.Temperature_C; Bn['T_min']=B.Temperature_C; Bn['T_max']=B.Temperature_C; Bn['T_isrange']=0
    Bn['feed_g']=B.FeedSize_g.map(lambda v: rng(v)[1]); Bn['feed_rate_kgh']=np.nan; Bn['heat_rate']=B.HeatingRate_Cmin.map(lambda v: rng(v)[1])
    Bn['reactor']=B.ReactorType.map(rtype); Bn['catalyst']=(B.Catalyst=='Yes').astype(int); Bn['y']=B.OilYield_wt; Bn['src']='belden'; Bn['study']='B'+B.Source.astype(str)
    # --- dedup ---
    stats={'cheng_rows_with_liquid':len(C),'belden_rows':len(Bn)}
    fk=[*POLY,'size_mean','T_mean','heat_rate','feed_g','reactor','catalyst','y']
    dupB=Bn.duplicated(subset=fk,keep='first'); stats['belden_internal_exact_dups']=int(dupB.sum()); Bn=Bn[~dupB].reset_index(drop=True)
    Cp=C[POLY].values; Cn=Cp/np.maximum(Cp.sum(1,keepdims=True),1e-9)*100
    drop=[]
    for i,r in Bn.iterrows():
        if r.catalyst==1: continue
        v=np.array([r[p] for p in POLY]); v=v/max(v.sum(),1e-9)*100
        m=(np.abs(Cn-v).sum(1)<=2)&(np.abs(C.T_mean-r.T_mean)<=1.0)&(np.abs(C.y-r.y)<=1.0)
        if m.any(): drop.append(i)
    stats['belden_rows_matching_cheng_removed']=len(drop); Bn=Bn.drop(index=drop).reset_index(drop=True)
    cd=C.duplicated(subset=fk,keep='first'); stats['cheng_internal_exact_dups']=int(cd.sum()); C=C[~cd].reset_index(drop=True)
    M=pd.concat([C,Bn],ignore_index=True); stats['merged']=len(M); stats['merged_catalytic']=int(M.catalyst.sum())
    tot=M[POLY].sum(1).replace(0,np.nan)
    for p in POLY: M[p]=M[p]/tot   # normalised mass fractions
    M[POLY]=M[POLY].fillna(0)
    return M,stats
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--romero-xlsx',required=True); ap.add_argument('--belden-csv',required=True)
    ap.add_argument('--out',default='data/merged_plastic_liquid.csv'); a=ap.parse_args()
    M,st=build(a.romero_xlsx,a.belden_csv); print(st); print(M.groupby('src').size()); M.to_csv(a.out,index=False)
