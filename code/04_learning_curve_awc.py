"""(1) How many local profiles does the plain local mean need to beat SoilGrids 2.0?
(2) What the SoilGrids texture error means for available water (Saxton & Rawls 2006)."""
import numpy as np, pandas as pd
M = pd.read_csv('merged.csv'); P = pd.read_csv('profiles.csv')
D = P.merge(M[['pid'] + [c for c in M.columns if c.startswith('sg_')]], on='pid').sort_values('pid').reset_index(drop=True)
sg03 = lambda v, f=0.1: ((D[f'sg_{v}_0_5cm_mean']*5 + D[f'sg_{v}_5_15cm_mean']*10 + D[f'sg_{v}_15_30cm_mean']*15) / 30 * f).values
sg100 = lambda v, f=0.1: ((D[f'sg_{v}_0_5cm_mean']*5 + D[f'sg_{v}_5_15cm_mean']*10 + D[f'sg_{v}_15_30cm_mean']*15
                           + D[f'sg_{v}_30_60cm_mean']*30 + D[f'sg_{v}_60_100cm_mean']*40) / 100 * f).values
pairs = {'sand 0-30 (%)': (D.sand_0_30.values, sg03('sand')), 'clay 0-30 (%)': (D.clay_0_30.values, sg03('clay')),
         'pH 0-30': (D.pH_0_30.values, sg03('phh2o')), 'CEC 0-30 (cmol/kg)': (D.CEC_0_30.values, sg03('cec')),
         'OM 0-30 (%)': (D.OM_0_30.values, sg03('soc') * 1.724 / 10)}
rng = np.random.default_rng(42); rows = []
for name, (obs, sg) in pairs.items():
    for n in range(1, 16):
        win = []
        for _ in range(2000):
            idx = rng.permutation(30); tr, te = idx[:n], idx[n:]
            r_local = np.sqrt(((obs[te] - obs[tr].mean()) ** 2).mean()); r_sg = np.sqrt(((obs[te] - sg[te]) ** 2).mean())
            win.append(r_local < r_sg)
        rows.append(dict(property=name, n_profiles=n, p_local_mean_beats_SoilGrids=np.mean(win)))
L = pd.DataFrame(rows); L.to_csv('learning_curve_mean_vs_soilgrids.csv', index=False)
print(L.pivot(index='n_profiles', columns='property', values='p_local_mean_beats_SoilGrids').round(2).head(6).to_string())

def saxton_rawls(sand, clay, om):
    s, c = sand / 100, clay / 100
    w = -0.024*s + 0.487*c + 0.006*om + 0.005*s*om - 0.013*c*om + 0.068*s*c + 0.031; wp = w + 0.14*w - 0.02
    f = -0.251*s + 0.195*c + 0.011*om + 0.006*s*om - 0.027*c*om + 0.452*s*c + 0.299; fc = f + 1.283*f**2 - 0.374*f - 0.015
    return (fc - wp) * 1000   # mm per m
H = pd.read_csv('soil_clean.csv')
def wv(g, v, a, b):
    t = np.clip(np.minimum(g.bot, b) - np.maximum(g.top, a), 0, None); return (g[v]*t).sum()/t.sum()
meas = H.groupby('pid').apply(lambda g: pd.Series({'sand': wv(g,'sand',0,100), 'clay': wv(g,'clay',0,100), 'OM': wv(g,'OM',0,100)})).reset_index()
awc_meas = saxton_rawls(meas.sand.values, meas.clay.values, meas.OM.values)
awc_sg = saxton_rawls(sg100('sand'), sg100('clay'), np.clip(sg100('soc') * 1.724 / 10, 0, 8))
d = awc_sg - awc_meas
print('\nAWC 0-100 cm (mm/m): measured mean %.0f (range %.0f-%.0f); SoilGrids mean %.0f (range %.0f-%.0f)' % (awc_meas.mean(), awc_meas.min(), awc_meas.max(), awc_sg.mean(), awc_sg.min(), awc_sg.max()))
print('SoilGrids minus measured: mean %+.0f mm/m, %d of 30 profiles overestimated, median relative error %+.0f %%' % (d.mean(), (d > 0).sum(), np.median(d / awc_meas * 100)))
# readily available water for date palm (root zone 1.0 m, p = 0.5, FAO-56 Table 22) and interval at peak ETc
ETc = 8.0  # mm/day, summer date palm in Siwa, ASSUMPTION to replace with WaPOR/station value
raw_meas, raw_sg = 0.5 * awc_meas, 0.5 * awc_sg
print('Irrigation interval at ETc %.0f mm/d: measured soils %.1f d (range %.1f-%.1f), SoilGrids %.1f d' % (ETc, (raw_meas/ETc).mean(), (raw_meas/ETc).min(), (raw_meas/ETc).max(), (raw_sg/ETc).mean()))
pd.DataFrame({'pid': D.pid, 'awc_meas_mm_m': awc_meas, 'awc_soilgrids_mm_m': awc_sg}).to_csv('awc_measured_vs_soilgrids.csv', index=False)
