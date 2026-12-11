"""Version 2 (25 Nov 2026, Dr Manal's site data): salinity controls incl. groundwater depth, field land use vs WaPOR,
global salinity map vs measured ECe, irrigation interval and leaching for the crops actually grown."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, kruskal
W = pd.read_csv('gee_wapor_salinity.csv'); P = pd.read_csv('profiles.csv'); G = pd.read_csv('gee_values.csv'); A = pd.read_csv('awc_measured_vs_soilgrids.csv')
D = P.merge(W, on='pid').merge(G[['pid', 'dem', 'dist_water_m', 'h_above_lake_m', 's2_NDVI']], on='pid').merge(A, on='pid')
ac = [c for c in W.columns if c.startswith('aeti_2025')]; rc = [c for c in W.columns if c.startswith('ret_2025')]
D['AETI_2025_mm'] = D[ac].sum(axis=1) * 0.1; D['RET_2025_mm'] = D[rc].sum(axis=1) * 0.1
D['AETI_peak_mm_d'] = D[ac].max(axis=1) * 0.1 / 31; D['RET_jul_mm_d'] = D['ret_2025_07'] * 0.1 / 31
D['irrigated'] = D.AETI_2025_mm > 300            # WaPOR-based flag used in version 1
D['logEC'] = np.log10(D.EC_0_100)

print('== Land use: field record (Dr Manal) vs WaPOR AETI 2025 > 300 mm/yr')
print(pd.crosstab(D.crop, D.irrigated, margins=True))
print(D.groupby('crop').AETI_2025_mm.describe()[['count', 'min', '50%', 'max']].round(0))
print('AETI cultivated vs not: p = %.3f' % mannwhitneyu(D.AETI_2025_mm[D.cultivated], D.AETI_2025_mm[~D.cultivated]).pvalue)

print('\n== Groundwater')
print('Water table depth: median %.0f cm, range %.0f-%.0f; profiles stopped at the water table: %d of 30'
      % (D.gw.median(), D.gw.min(), D.gw.max(), (D.depth == D.gw).sum()))
print('Water table <= 100 cm: %d profiles' % (D.gw <= 100).sum())

print('\n== Controls on root-zone ECe (0-100 cm), Spearman, n = 30')
for x in ['gw', 'h_above_lake_m', 'dist_water_m', 'gyp_0_100', 'ESP_0_100', 'SBD_0_100', 'clay_0_100', 'sand_0_100', 'AETI_2025_mm']:
    print('  ECe vs %-15s rho=%+.2f p=%.3f' % (x, *spearmanr(D[x], D.EC_0_100)))
print('  gw vs h_above_lake rho=%+.2f p=%.3f' % spearmanr(D.gw, D.h_above_lake_m))
import statsmodels.formula.api as smf
for f in ['logEC ~ gw', 'logEC ~ h_above_lake_m', 'logEC ~ gw + h_above_lake_m', 'logEC ~ gw + gyp_0_100']:
    m = smf.ols(f, D).fit(); print('  OLS %-28s R2 %.2f  ' % (f, m.rsquared) + '  '.join('%s %.3f (p %.3f)' % (k, m.params[k], m.pvalues[k]) for k in m.params.index[1:]))
for grp in ['drain', 'phys', 'crop', 'subgroup']:
    g = [v.EC_0_100.values for _, v in D.groupby(grp)]
    print('  by %-9s Kruskal p=%.3f | ' % (grp, kruskal(*g).pvalue) + ', '.join('%s %.1f (n%d)' % (k, v.EC_0_100.median(), len(v)) for k, v in D.groupby(grp)))
a, b = D.EC_0_100[D.cultivated], D.EC_0_100[~D.cultivated]
print('  cultivated median %.1f (n%d) vs not cultivated %.1f (n%d), p=%.3f' % (a.median(), len(a), b.median(), len(b), mannwhitneyu(a, b).pvalue))
print('  ESP_0_100 median %.1f, > 15 at %d profiles; saline-sodic horizons: %d' % (D.ESP_0_100.median(), (D.ESP_0_100 > 15).sum(), 0))

print('\n== Global salinity map (Ivushkin et al. 2019, 2016), classes confirmed from its Table 1: 0 <2, 1 2-4, 2 4-8, 3 8-16, 4 >16 dS/m')
cls = pd.cut(D.EC_0_30, [0, 2, 4, 8, 16, 1e9], labels=False)
print(pd.crosstab(cls.rename('measured class 0-30 cm'), D.sal_2016.rename('map class')))
print('Exact agreement %.0f %%; Spearman rho %.2f (p=%.2f)' % ((cls == D.sal_2016).mean() * 100, *spearmanr(cls, D.sal_2016)))
sal = D.EC_0_30 >= 2
print('Saline profiles (ECe>=2, 0-30): %d; map says non-saline at %d of them; of the %d profiles >= 8 dS/m map non-saline at %d'
      % (sal.sum(), (sal & (D.sal_2016 == 0)).sum(), (D.EC_0_30 >= 8).sum(), ((D.EC_0_30 >= 8) & (D.sal_2016 == 0)).sum()))

print('\n== Irrigation interval = p x TAW / ETc, same depth for both soils (1 m), cultivated profiles')
D['ratio_sg'] = D.awc_soilgrids_mm_m / D.awc_meas_mm_m
cu = D[D.cultivated]
print('SoilGrids / measured AWC at cultivated profiles: median %.2f (n=%d)' % (cu.ratio_sg.median(), len(cu)))
dp = D[D.crop == 'Date Palm']; et = 0.95 * dp.RET_jul_mm_d    # FAO-56 Table 12, date palm Kc mid 0.95, p 0.5
im, isg = 0.5 * dp.awc_meas_mm_m / et, 0.5 * dp.awc_soilgrids_mm_m / et
print('Date palm profiles (n=%d): ETc %.1f mm/d; interval measured %.1f d (%.1f-%.1f), SoilGrids %.1f d, +%.0f %%'
      % (len(dp), et.median(), im.median(), im.min(), im.max(), isg.median(), ((isg / im).median() - 1) * 100))
# rooting depth limited by the water table: TAW to min(gw, 100 cm)
dp_taw = dp.awc_meas_mm_m * np.minimum(dp.gw, 100) / 100
print('Date palm, root zone limited by the water table: TAW median %.0f mm vs %.0f mm assumed from SoilGrids over 1 m; interval %.1f d'
      % (dp_taw.median(), dp.awc_soilgrids_mm_m.median(), (0.5 * dp_taw / et).median()))

print('\n== Yield potential of the crop actually grown (FAO-29)')
for c, col in [('Date Palm', 'Yr_date palm'), ('Berseem', 'Yr_berseem')]:
    s = D[D.crop == c][col]; print('%-10s n=%d median %.0f %%, range %.0f-%.0f, below 50 %%: %d' % (c, len(s), s.median(), s.min(), s.max(), (s < 50).sum()))
s = D[D.crop == 'Olive']; print('Olive      n=%d root-zone ECe median %.1f, above 6 dS/m (moderately tolerant band): %d' % (len(s), s.EC_0_100.median(), (s.EC_0_100 > 6).sum()))
print('Not cultivated n=%d root-zone ECe median %.1f (range %.1f-%.1f)' % ((~D.cultivated).sum(), D.EC_0_100[~D.cultivated].median(), D.EC_0_100[~D.cultivated].min(), D.EC_0_100[~D.cultivated].max()))

print('\n== Leaching requirement, LR = ECw / (5 ECe_t - ECw) (FAO-29); ECw scenarios until Dr Nasser\'s well data arrive')
for ecw in [1.5, 3.0, 4.5]:
    print('ECw %.1f dS/m: LR date palm %.2f, berseem %.2f' % (ecw, ecw / (5 * 4.0 - ecw), ecw / (5 * 1.5 - ecw)))
D.to_csv('merged_salinity_water.csv', index=False)
