"""Robustness and fitness-for-use analyses added for the submitted version (26 Nov 2026).
Reads profiles.csv, soil_clean.csv, merged.csv, merged_salinity_water.csv; writes robustness_*.csv and prints a log."""
import numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr, mannwhitneyu, kruskal
warnings.filterwarnings('ignore')
P = pd.read_csv('profiles.csv'); H = pd.read_csv('soil_clean.csv'); M = pd.read_csv('merged.csv'); D = pd.read_csv('merged_salinity_water.csv')
rng = np.random.default_rng(42)
D['logEC'] = np.log10(D.EC_0_100)

def loo_lm(X, y):
    X = np.column_stack([np.ones(len(y)), X]); pred = np.empty(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        b = np.linalg.lstsq(X[m], y[m], rcond=None)[0]; pred[i] = X[i] @ b
    return pred
def mec(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
def rmse(y, p): return float(np.sqrt(((y - p) ** 2).mean()))

print('== A. Water-table model for root-zone salinity (log10 ECe 0-100 cm)')
y = D.logEC.values
b = np.polyfit(D.gw, y, 1); print('  fit: log10 ECe = %.3f %+.4f x gw(cm); R2 %.2f' % (b[1], b[0], np.corrcoef(D.gw, y)[0, 1] ** 2))
print('  ECe change per 10 cm shallower water table: x%.2f (+%.0f %%)' % (10 ** (-10 * b[0]), (10 ** (-10 * b[0]) - 1) * 100))
rows = []
for lab, cols in [('water table depth', ['gw']), ('water table depth + gypsum', ['gw', 'gyp_0_100']), ('height above lake', ['h_above_lake_m']),
                  ('water table + height above lake', ['gw', 'h_above_lake_m'])]:
    p = loo_lm(D[cols].values, y); rows.append((lab, mec(y, p), rmse(y, p))); print('  LOO %-32s MEC %.2f RMSE %.3f' % rows[-1])
p0 = np.array([np.delete(y, i).mean() for i in range(30)]); print('  LOO oasis mean                        MEC %.2f RMSE %.3f' % (mec(y, p0), rmse(y, p0)))
pd.DataFrame(rows, columns=['model', 'MEC_LOO', 'RMSE_LOO']).to_csv('robustness_gw_models.csv', index=False)
bs = [spearmanr(D.gw.values[i], D.EC_0_100.values[i])[0] for i in (rng.integers(0, 30, 30) for _ in range(5000))]
print('  Spearman rho gw-ECe %.2f, bootstrap 95 %% CI %.2f to %.2f' % (spearmanr(D.gw, D.EC_0_100)[0], *np.nanpercentile(bs, [2.5, 97.5])))
cu = D[D.cultivated]; print('  cultivated profiles only (n=%d): rho %.2f p %.4f' % (len(cu), *spearmanr(cu.gw, cu.EC_0_100)))
D['gwclass'] = pd.cut(D.gw, [0, 50, 80, 100, 200], labels=['<=50', '51-80', '81-100', '>100'])
t = D.groupby('gwclass').agg(n=('pid', 'size'), ECe_median=('EC_0_100', 'median'), ECe_min=('EC_0_100', 'min'), ECe_max=('EC_0_100', 'max'),
                             ESP_median=('ESP_0_100', 'median'), cultivated=('cultivated', 'sum')).round(1)
print(t); t.to_csv('robustness_gw_classes.csv')
print('  topsoil/subsoil ECe ratio vs gw: rho %.2f p %.3f' % spearmanr(D.gw, D.ECratio))
print('  ECe 0-30 vs gw: rho %.2f p %.4f ; ECe 30-100 vs gw: rho %.2f p %.4f' % (*spearmanr(D.gw, D.EC_0_30), *spearmanr(D.gw, D.EC_30_100)))
# Holm correction for the set of correlations with root-zone ECe
tests = ['gw', 'h_above_lake_m', 'dist_water_m', 'gyp_0_100', 'ESP_0_100', 'clay_0_100', 'sand_0_100', 'SBD_0_100', 'CaCO3_0_100', 'OM_0_100', 'AETI_2025_mm']
res = sorted([(v, *spearmanr(D[v], D.EC_0_100)) for v in tests], key=lambda r: r[2]); k = len(res); run = 0; out = []
for i, (v, r, p) in enumerate(res):
    run = max(run, min(1, p * (k - i))); out.append((v, round(r, 2), p, run))
C = pd.DataFrame(out, columns=['variable', 'rho', 'p', 'p_holm']); print(C.to_string(index=False)); C.to_csv('robustness_ECe_correlations.csv', index=False)

print('\n== B. Sodicity (Richards 1954 classes, 0-100 cm means)')
cls = np.where((D.EC_0_100 >= 4) & (D.ESP_0_100 >= 15), 'saline-sodic', np.where(D.EC_0_100 >= 4, 'saline', np.where(D.ESP_0_100 >= 15, 'sodic', 'non-saline')))
print(pd.Series(cls).value_counts().to_dict()); print('  horizons:', H.salsod.value_counts().to_dict())

print('\n== C. Global salinity map, all years (classes 0-4)')
sc = [c for c in D.columns if c.startswith('sal_')]
print('  max class over', sc, ':', D[sc].max(axis=1).value_counts().to_dict())
for c in sc: print('  %s: class0 %d class1 %d' % (c, (D[c] == 0).sum(), (D[c] == 1).sum()))
print('  profiles never above class 0 in any year: %d; of these measured ECe 0-30 >= 4: %d' % ((D[sc].max(axis=1) == 0).sum(), ((D[sc].max(axis=1) == 0) & (D.EC_0_30 >= 4)).sum()))

print('\n== D. Texture class (USDA) from SoilGrids vs measured, 0-30 cm')
def usda(sand, silt, clay):
    if silt + 1.5 * clay < 15: return 'sand'
    if silt + 2 * clay < 30: return 'loamy sand'
    if (7 <= clay < 20 and sand > 52) or (clay < 7 and silt < 50): return 'sandy loam'
    if 7 <= clay < 27 and 28 <= silt < 50 and sand <= 52: return 'loam'
    if (silt >= 50 and 12 <= clay < 27) or (50 <= silt < 80 and clay < 12): return 'silt loam'
    if silt >= 80 and clay < 12: return 'silt'
    if 20 <= clay < 35 and silt < 28 and sand > 45: return 'sandy clay loam'
    if 27 <= clay < 40 and 20 < sand <= 45: return 'clay loam'
    if 27 <= clay < 40 and sand <= 20: return 'silty clay loam'
    if clay >= 35 and sand > 45: return 'sandy clay'
    if clay >= 40 and silt >= 40: return 'silty clay'
    if clay >= 40: return 'clay'
    return '?'
def sg(v, a, b):
    lay = [(0, 5), (5, 15), (15, 30), (30, 60), (60, 100)]; num = 0; den = 0
    for t0, t1 in lay:
        w = max(0, min(t1, b) - max(t0, a)); num = num + w * M[f'sg_{v}_{t0}_{t1}cm_mean'] / 10; den += w
    return num / den
sgs, sgc, sgsi = sg('sand', 0, 30), sg('clay', 0, 30), sg('silt', 0, 30); tot = sgs + sgc + sgsi
cs = [usda(a, b_, c) for a, b_, c in zip(sgs / tot * 100, sgsi / tot * 100, sgc / tot * 100)]
cm = [usda(a, b_, c) for a, b_, c in zip(M.sand_0_30, M.silt_0_30, M.clay_0_30)]
print('  SoilGrids classes:', pd.Series(cs).value_counts().to_dict()); print('  measured classes:', pd.Series(cm).value_counts().to_dict())
print('  same class at %d of 30 profiles' % sum(a == b_ for a, b_ in zip(cs, cm)))
print('  SD across profiles: sand SG %.1f vs measured %.1f; clay SG %.1f vs %.1f; soc SG %.1f vs %.1f g/kg' % (sgs.std(), M.sand_0_30.std(), sgc.std(), M.clay_0_30.std(), sg('soc', 0, 30).std(), M.soc_0_30.std()))
print('  ranges 0-30: SG sand %.0f-%.0f, clay %.0f-%.0f; measured sand %.0f-%.0f, clay %.0f-%.0f' % (sgs.min(), sgs.max(), sgc.min(), sgc.max(), M.sand_0_30.min(), M.sand_0_30.max(), M.clay_0_30.min(), M.clay_0_30.max()))
print('  SOC 0-30 g/kg: measured mean %.1f, SG mean %.1f, ratio %.1f' % (M.soc_0_30.mean(), sg('soc', 0, 30).mean(), sg('soc', 0, 30).mean() / M.soc_0_30.mean()))

print('\n== E. Strata: bias of SoilGrids sand (0-30 cm) by land use / unit; field strata as predictors')
e = sgs - M.sand_0_30; D['e_sand'] = e.values; D['phys2'] = np.where(D.phys.str.startswith('Aeolian'), 'Aeolian plain', 'Pediplain')
for g in ['cultivated', 'phys2', 'order']:
    print('  ' + g + ': ' + ', '.join('%s ME %.1f (n%d)' % (k, v.e_sand.mean(), len(v)) for k, v in D.groupby(g)), '| KW p %.3f' % kruskal(*[v.e_sand for _, v in D.groupby(g)]).pvalue)
for v in ['sand_0_30', 'clay_0_30']:
    print('  %s by unit: ' % v + ', '.join('%s median %.0f' % (k, x[v].median()) for k, x in D.groupby('phys2')), '| MW p %.3f' % mannwhitneyu(*[x[v] for _, x in D.groupby('phys2')]).pvalue)
    for strat in ['phys2', 'greatgroup']:
        yv = D[v].values; pred = np.empty(30)
        for i in range(30):
            m = (D[strat] == D[strat].iloc[i]).values.copy(); m[i] = False
            pred[i] = yv[m].mean() if m.sum() > 0 else np.delete(yv, i).mean()
        print('    LOO stratum mean (%s): MEC %.2f RMSE %.1f' % (strat, mec(yv, pred), rmse(yv, pred)))
isna = M.isda_sand_content_0_20.isna().values
print('  iSDAsoil no-data profiles: %s; crops: %s' % (D.pid[isna].tolist(), D.crop[isna].value_counts().to_dict()))
deep = D.depth >= 100
print('  SoilGrids sand ME 30-100 cm, profiles >= 100 cm deep only (n=%d): %.1f; all: %.1f' % (deep.sum(), (sg('sand', 30, 100) - M.sand_30_100)[deep.values].mean(), (sg('sand', 30, 100) - M.sand_30_100).mean()))

print('\n== F. Available water capacity: second pedotransfer function (Rawls et al. 1982)')
def rawls82(sand, clay, om): return ((0.2576 - 0.0020 * sand + 0.0036 * clay + 0.0299 * om) - (0.0260 + 0.0050 * clay + 0.0158 * om)) * 1000
def wv(g, v, a, b_):
    t_ = np.clip(np.minimum(g.bot, b_) - np.maximum(g.top, a), 0, None); return (g[v] * t_).sum() / t_.sum()
ms = H.groupby('pid').apply(lambda g: pd.Series({'sand': wv(g, 'sand', 0, 100), 'clay': wv(g, 'clay', 0, 100), 'OM': wv(g, 'OM', 0, 100)})).reset_index()
om_sg = np.clip(sg('soc', 0, 100) * 1.724 / 10, 0, 8)
a_m, a_s = rawls82(ms.sand.values, ms.clay.values, ms.OM.values), rawls82(sg('sand', 0, 100).values, sg('clay', 0, 100).values, om_sg.values)
print('  Rawls 1982: measured mean %.0f (%.0f-%.0f), SoilGrids mean %.0f (%.0f-%.0f); bias %+.0f mm/m; overestimated at %d of 30; median ratio %.2f'
      % (a_m.mean(), a_m.min(), a_m.max(), a_s.mean(), a_s.min(), a_s.max(), (a_s - a_m).mean(), (a_s > a_m).sum(), np.median(a_s / a_m)))
# share of the Saxton-Rawls difference due to texture vs organic matter: SoilGrids texture with measured OM
def saxton(sand, clay, om):
    s, c = sand / 100, clay / 100
    w = -0.024*s + 0.487*c + 0.006*om + 0.005*s*om - 0.013*c*om + 0.068*s*c + 0.031; wp = w + 0.14*w - 0.02
    f = -0.251*s + 0.195*c + 0.011*om + 0.006*s*om - 0.027*c*om + 0.452*s*c + 0.299; fc = f + 1.283*f**2 - 0.374*f - 0.015
    return (fc - wp) * 1000
sx_m = saxton(ms.sand.values, ms.clay.values, ms.OM.values); sx_s = saxton(sg('sand', 0, 100).values, sg('clay', 0, 100).values, om_sg.values)
sx_tex = saxton(sg('sand', 0, 100).values, sg('clay', 0, 100).values, ms.OM.values)
print('  Saxton-Rawls: bias all inputs %+.0f; SoilGrids texture with measured OM %+.0f mm/m (texture share %.0f %%)' % ((sx_s - sx_m).mean(), (sx_tex - sx_m).mean(), (sx_tex - sx_m).mean() / (sx_s - sx_m).mean() * 100))
print('  measured OM 0-100 mean %.2f %%, SoilGrids-derived OM %.2f %%' % (ms.OM.mean(), om_sg.mean()))

print('\n== G. Fitness for use: does the map lead to the same decision?')
D['ratio'] = D.awc_soilgrids_mm_m / D.awc_meas_mm_m
for lab, s in [('all 30', D), ('cultivated 24', D[D.cultivated]), ('date palm 10', D[D.crop == 'Date Palm'])]:
    print('  %-14s interval from SoilGrids within +-20 %% of measured: %d of %d; median ratio %.2f; depletion at the SoilGrids interval (%% of TAW): median %.0f'
          % (lab, ((s.ratio - 1).abs() <= 0.2).sum(), len(s), s.ratio.median(), 50 * s.ratio.median()))
dp = D[D.crop == 'Date Palm']; et = 0.95 * dp.RET_jul_mm_d
print('  date palm: net depth per irrigation (0.5 TAW, 1 m): measured %.0f mm vs SoilGrids %.0f mm' % ((0.5 * dp.awc_meas_mm_m).median(), (0.5 * dp.awc_soilgrids_mm_m).median()))
print('  date palm: profiles where the SoilGrids interval would exhaust all available water (ratio >= 2): %d of 10' % (dp.ratio >= 2).sum())
own = D[D.crop.isin(['Date Palm', 'Berseem'])]
print('  yield potential < 90 %% for the crop grown (date palm, berseem; n=%d): measured %d; < 75 %%: %d; from the salinity map (classes 0-1, ECe < 4): date palm 0 of 10' % (len(own), (own.Yr_own < 90).sum(), (own.Yr_own < 75).sum()))
print('  berseem at the map class upper limits: ECe 2 -> %.0f %%, ECe 4 -> %.0f %%' % (100 - 100 / 17.5 * 0.5, 100 - 100 / 17.5 * 2.5))
ol = D[D.crop == 'Olive']; print('  olive (n=7): ECe median %.1f; > 6: %d; > 8.7 (ECe50 yield, Aragues et al. 2010): %d' % (ol.EC_0_100.median(), (ol.EC_0_100 > 6).sum(), (ol.EC_0_100 > 8.7).sum()))
mapcls = D.sal_2016; meas = pd.cut(D.EC_0_30, [0, 2, 4, 8, 16, 1e9], labels=False)
print('  salinity class: map lower than measured at %d, equal %d, higher %d; by >= 2 classes lower: %d' % ((mapcls < meas).sum(), (mapcls == meas).sum(), (mapcls > meas).sum(), (meas - mapcls >= 2).sum()))

print('\n== H. WaPOR AETI by land use (mm/yr)')
a24 = [c for c in D.columns if c.startswith('aeti_2024')]; D['AETI_2024_mm'] = D[a24].sum(axis=1) * 0.1
print(D.groupby('crop')[['AETI_2024_mm', 'AETI_2025_mm']].median().round(0)); print('  ratio AETI/RET 2025 by crop:', (D.AETI_2025_mm / D.RET_2025_mm).groupby(D.crop).median().round(2).to_dict())
print('  NDVI by crop:', D.groupby('crop').s2_NDVI.median().round(2).to_dict())
D.to_csv('merged_all_v1.csv', index=False)
