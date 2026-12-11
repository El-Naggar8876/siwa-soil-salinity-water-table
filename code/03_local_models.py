"""Leave-one-profile-out comparison: oasis mean, IDW, global map + local calibration,
Sentinel-2 + terrain covariates, AlphaEarth embeddings (2025). Profile-level targets."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.cross_decomposition import PLSRegression

M = pd.read_csv('merged.csv'); P = pd.read_csv('profiles.csv')
M = M[[c for c in M.columns if not any(c.startswith(v + '_') for v in ['clay','sand','silt','pH','CEC','soc','AK','AP','EC'])]]
D = M.merge(P[['pid','x','y','EC_0_30','EC_30_100','EC_0_100','CaCO3_0_30','OM_0_30','sand_0_30','clay_0_30','CEC_0_30','pH_0_30','gyp_0_30','AK_0_30']], on='pid')
D = D.sort_values('pid').reset_index(drop=True)
lat0 = np.deg2rad(29.2); X = (D.x - D.x.mean()) * 111.32 * np.cos(lat0); Y = (D.y - D.y.mean()) * 110.9
DIST = np.sqrt((X.values[:, None] - X.values[None]) ** 2 + (Y.values[:, None] - Y.values[None]) ** 2)
AE = np.sign(D[[f'q{k:02d}' for k in range(64)]].values) * (D[[f'q{k:02d}' for k in range(64)]].values / 127.5) ** 2
S2T = D[['s2_B2','s2_B3','s2_B4','s2_B5','s2_B6','s2_B7','s2_B8','s2_B8A','s2_B11','s2_B12','s2_NDVI','s2_NDSIswir','s2_SI1','dem','dist_water_m','h_above_lake_m']].values
sg03 = lambda v: (D[f'sg_{v}_0_5cm_mean']*5 + D[f'sg_{v}_5_15cm_mean']*10 + D[f'sg_{v}_15_30cm_mean']*15) / 30 / 10
TARGETS = {'log10 ECe 0-30': np.log10(D.EC_0_30), 'log10 ECe 0-100': np.log10(D.EC_0_100), 'sand 0-30': D.sand_0_30,
           'clay 0-30': D.clay_0_30, 'CaCO3 0-30': D.CaCO3_0_30, 'OM 0-30': D.OM_0_30, 'CEC 0-30': D.CEC_0_30, 'pH 0-30': D.pH_0_30}
SGMAP = {'sand 0-30': sg03('sand'), 'clay 0-30': sg03('clay'), 'CEC 0-30': sg03('cec'), 'pH 0-30': sg03('phh2o'), 'OM 0-30': sg03('soc') * 1.724 / 10}

def ridge(): return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 30)))
def rf(): return RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.33, random_state=1, n_jobs=-1)

def loo(y, how, Xf=None):
    y = np.asarray(y, float); n = len(y); p = np.zeros(n)
    for i in range(n):
        m = np.ones(n, bool); m[i] = False
        if how == 'mean': p[i] = y[m].mean()
        elif how == 'idw':
            d = DIST[i, m]; k = np.argsort(d)[:8]; w = 1 / d[k] ** 2; p[i] = (w * y[m][k]).sum() / w.sum()
        elif how == 'cal':   # global map + local linear calibration
            A = np.c_[np.ones(n - 1), Xf[m]]; b = np.linalg.lstsq(A, y[m], rcond=None)[0]; p[i] = b @ [1, Xf[i]]
        elif how == 'knn_ae':  # nearest neighbours in embedding space (cosine)
            s = (Xf[m] @ Xf[i]) / (np.linalg.norm(Xf[m], axis=1) * np.linalg.norm(Xf[i])); k = np.argsort(-s)[:5]; p[i] = y[m][k].mean()
        else:
            mdl = {'ridge': ridge, 'rf': rf}[how](); mdl.fit(Xf[m], y[m]); p[i] = mdl.predict(Xf[i:i+1])[0]
    return p

def score(y, p):
    y = np.asarray(y, float); sse = ((y - p) ** 2).sum()
    ccc = 2 * np.cov(y, p, bias=True)[0, 1] / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)
    return np.sqrt(sse / len(y)), 1 - sse / ((y - y.mean()) ** 2).sum(), ccc

rows = []
for t, y in TARGETS.items():
    cands = {'oasis mean': ('mean', None), 'IDW': ('idw', None),
             'S2+terrain ridge': ('ridge', S2T), 'S2+terrain RF': ('rf', S2T),
             'AlphaEarth ridge': ('ridge', AE), 'AlphaEarth RF': ('rf', AE), 'AlphaEarth kNN': ('knn_ae', AE)}
    if t in SGMAP:
        rows.append(dict(target=t, method='SoilGrids as is', **dict(zip(['RMSE','MEF','CCC'], score(y, SGMAP[t].values)))))
        cands['SoilGrids + local calibration'] = ('cal', SGMAP[t].values)
    for name, (how, Xf) in cands.items():
        p = loo(y, how, Xf); rows.append(dict(target=t, method=name, **dict(zip(['RMSE','MEF','CCC'], score(y, p)))))
R = pd.DataFrame(rows); R.to_csv('local_models_loo.csv', index=False)
pd.set_option('display.width', 200)
print(R.pivot(index='method', columns='target', values='MEF').round(2).to_string())
print(); print(R.pivot(index='method', columns='target', values='CCC').round(2).to_string())
