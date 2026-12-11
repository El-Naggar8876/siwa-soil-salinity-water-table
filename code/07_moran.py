"""Moran's I (5 nearest neighbours, row-standardised weights, 999 permutations) for profile-level properties."""
import numpy as np, pandas as pd
P = pd.read_csv('profiles.csv'); rng = np.random.default_rng(1)
x = (P.x - P.x.mean()) * 111.32 * np.cos(np.radians(29.2)); y = (P.y - P.y.mean()) * 110.9
d = np.hypot(x.values[:, None] - x.values, y.values[:, None] - y.values); idx = np.argsort(np.where(d > 0, d, np.inf), axis=1)[:, :5]; W = np.zeros_like(d)
for i in range(len(d)): W[i, idx[i]] = 1 / 5
def moran(z):
    z = z - z.mean(); return len(z) / W.sum() * (z @ W @ z) / (z @ z)
nn = np.sort(np.where(d > 0, d, np.inf), axis=1)[:, 0]
print('median nearest-neighbour spacing %.1f km' % np.median(nn))
for v in ['EC_0_30', 'EC_0_100', 'sand_0_30', 'clay_0_30', 'CaCO3_0_30', 'OM_0_30', 'CEC_0_30', 'pH_0_30', 'gw']:
    z = np.log10(P[v].values) if v.startswith('EC') else P[v].values.astype(float)
    I = moran(z); perm = np.array([moran(rng.permutation(z)) for _ in range(999)])
    print('%-10s I=%.2f  p=%.3f' % (v, I, (np.sum(perm >= I) + 1) / 1000))
