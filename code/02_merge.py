"""Measured values at the depth intervals of each global product, joined to the Earth Engine extraction.
Makes merged.csv (one row per profile). SOC (g/kg) = OM (%) x 10 / 1.724."""
import numpy as np, pandas as pd
H = pd.read_csv('soil_clean.csv'); G = pd.read_csv('gee_values.csv')
H['soc'] = H.OM * 10 / 1.724
def wavg(g, v, a, b):
    t = np.clip(np.minimum(g.bot, b) - np.maximum(g.top, a), 0, None)
    return (g[v] * t).sum() / t.sum() if t.sum() > 0 else np.nan
rows = []
for pid, g in H.groupby('pid'):
    r = {'pid': pid}
    for v in ['clay', 'sand', 'silt', 'pH', 'CEC', 'soc', 'AK', 'AP', 'EC']:
        for a, b in [(0, 20), (20, 50), (0, 30), (30, 100)]:
            r[f'{v}_{a}_{b}'] = wavg(g, v, a, b)
    rows.append(r)
pd.DataFrame(rows).merge(G, on='pid').to_csv('merged.csv', index=False)
print('merged.csv', len(rows))
