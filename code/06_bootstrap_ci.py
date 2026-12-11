"""Bootstrap 95 % confidence intervals (profiles resampled, 5000 draws) for ME, RMSE and CCC of the global maps,
and for the key consequence numbers."""
import numpy as np, pandas as pd
M = pd.read_csv('merged.csv'); P = pd.read_csv('profiles.csv'); A = pd.read_csv('awc_measured_vs_soilgrids.csv')
H = pd.read_csv('soil_clean.csv')
def wv(g, v, a, b):
    t = np.clip(np.minimum(g.bot, b) - np.maximum(g.top, a), 0, None); return (g[v]*t).sum()/t.sum()
H['soc'] = H.OM / 1.724 * 10
obs = H.groupby('pid').apply(lambda g: pd.Series({f'{v}_{a}_{b}': wv(g, v, a, b) for v in ['sand','clay','silt','pH','CEC','soc'] for a, b in [(0,20),(20,50),(0,30),(30,100)]})).reset_index()
D = obs.merge(M[['pid'] + [c for c in M.columns if c.startswith(('sg_','isda_'))]], on='pid').sort_values('pid')
sg = lambda v, lay: ((D[f'sg_{v}_0_5cm_mean']*5 + D[f'sg_{v}_5_15cm_mean']*10 + D[f'sg_{v}_15_30cm_mean']*15)/30 if lay == '0_30'
                     else (D[f'sg_{v}_30_60cm_mean']*30 + D[f'sg_{v}_60_100cm_mean']*40)/70).values / 10
isda = {'sand': lambda x: x, 'clay': lambda x: x, 'silt': lambda x: x, 'pH': lambda x: x/10, 'soc': lambda x: np.expm1(x/10), 'CEC': lambda x: np.expm1(x/10)}
iname = {'sand':'sand_content','clay':'clay_content','silt':'silt_content','pH':'ph','soc':'carbon_organic','CEC':'cation_exchange_capacity'}
rng = np.random.default_rng(7)
def metr(o, p):
    me = (p - o).mean(); rmse = np.sqrt(((p - o)**2).mean())
    ccc = 2*np.cov(o, p, bias=True)[0,1] / (o.var() + p.var() + (o.mean() - p.mean())**2); return me, rmse, ccc
def ci(o, p, B=5000):
    m = ~(np.isnan(o) | np.isnan(p)); o, p = o[m], p[m]; n = len(o)
    bs = np.array([metr(o[i], p[i]) for i in (rng.integers(0, n, n) for _ in range(B))])
    est = metr(o, p); lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    return n, est, lo, hi
rows = []
for v, sgv in [('sand','sand'),('clay','clay'),('silt','silt'),('pH','phh2o'),('CEC','cec'),('soc','soc')]:
    for lay in ['0_30','30_100']:
        n, e, lo, hi = ci(D[f'{v}_{lay}'].values, sg(sgv, lay))
        rows.append(['SoilGrids 2.0', v, lay.replace('_','–') + ' cm', n] + [f'{e[k]:.2f} ({lo[k]:.2f} to {hi[k]:.2f})' for k in range(3)])
    for lay in ['0_20','20_50']:
        n, e, lo, hi = ci(D[f'{v}_{lay}'].values, isda[v](D[f'isda_{iname[v]}_{lay}'].values.astype(float)))
        rows.append(['iSDAsoil', v, lay.replace('_','–') + ' cm', n] + [f'{e[k]:.2f} ({lo[k]:.2f} to {hi[k]:.2f})' for k in range(3)])
T = pd.DataFrame(rows, columns=['product','property','depth','n','ME (95% CI)','RMSE (95% CI)','CCC (95% CI)'])
T.to_csv('table_benchmark_ci.csv', index=False); pd.set_option('display.width', 220); print(T.to_string(index=False))
d = A.awc_soilgrids_mm_m - A.awc_meas_mm_m
bs = [d.values[rng.integers(0, 30, 30)].mean() for _ in range(5000)]
print('\nAWC bias SoilGrids-measured: %.0f mm/m (95%% CI %.0f to %.0f)' % (d.mean(), *np.percentile(bs, [2.5, 97.5])))
