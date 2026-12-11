# -*- coding: utf-8 -*-
"""Well-water quality (35 wells; file Aquifers_SIWA_2.xlsx from Dr Manal, 1 Dec 2026; sampled November 2025) and its relation to root-zone
salinity at the 30 profiles. Writes wells_clean.csv, profiles_wells.csv and wells.log."""
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
W = pd.read_excel('Aquifers_SIWA_2.xlsx'); W.columns = ['well', 'x', 'y', 'TDS', 'Cl', 'SAR']
W['group'] = np.where(W.TDS < 1000, 'fresh', 'saline')          # the data have a gap between 565 and 2134 mg/L
W['aquifer'] = np.where(W.well <= 17, 'carbonate', 'Nubian sandstone')   # M.A. Alnaimy, 1 Dec 2026: wells 1-17 carbonate, 18-35 Nubian sandstone
assert ((W.aquifer == 'carbonate') == (W.group == 'saline')).all()
W['ECw'] = W.TDS / 640                                          # dS/m; ratio of the paired limits 450 mg/L and 0.7 dS/m (Ayers and Westcot, 1985)
W['Cl_meq'] = W.Cl / 35.45
def infil(r):                                                   # infiltration classes of Ayers and Westcot (1985), Table 1
    lim = [(3, 0.7, 0.2), (6, 1.2, 0.3), (12, 1.9, 0.5), (20, 2.9, 1.3), (40, 5.0, 2.9)]
    for s, a, b in lim:
        if r.SAR <= s: return 'none' if r.ECw > a else ('slight to moderate' if r.ECw >= b else 'severe')
W['infiltration'] = W.apply(infil, axis=1)
W.round({'x': 5, 'y': 5, 'ECw': 2, 'Cl_meq': 1, 'SAR': 2}).to_csv('wells_clean.csv', index=False)
D = pd.read_csv('merged_all_v1.csv')[['pid', 'x', 'y', 'crop', 'cultivated', 'gw', 'EC_0_30', 'EC_0_100']].copy()

def dist(x1, y1, x2, y2):
    p = np.pi / 180
    return 2 * 6371 * np.arcsin(np.sqrt(np.sin((y2 - y1) * p / 2) ** 2 + np.cos(y1 * p) * np.cos(y2 * p) * np.sin((x2 - x1) * p / 2) ** 2))
M = np.array([[dist(a.x, a.y, b.x, b.y) for b in W.itertuples()] for a in D.itertuples()])
fr, sa = (W.group == 'fresh').values, (W.group == 'saline').values
D['well_dist_km'] = M.min(1); D['well_id'] = W.well.values[M.argmin(1)]; D['well_group'] = W.group.values[M.argmin(1)]; D['well_TDS'] = W.TDS.values[M.argmin(1)]
w = 1 / np.maximum(M[:, sa], 0.05) ** 2; D['TDS_saline_idw'] = 10 ** ((w * np.log10(W.TDS.values[sa])).sum(1) / w.sum(1))
D['fresh_near'] = (D.well_group == 'fresh').astype(int); D['logTDSn'] = np.log10(D.well_TDS); D['logTDSs'] = np.log10(D.TDS_saline_idw)
D['ECe_steady'] = 1.5 * D.well_TDS / 640                         # ECe = 1.5 ECw at a leaching fraction of 0.15-0.20
D.round(3).to_csv('profiles_wells.csv', index=False)
out = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)

P('== Wells by group ==')
for g, q in W.groupby('group'):
    P(g, 'n', len(q), '| longitude %.2f-%.2f' % (q.x.min(), q.x.max()), '| west of 25.52 E:', int((q.x < 25.52).sum()))
    for v in ['TDS', 'ECw', 'Cl', 'Cl_meq', 'SAR']:
        P('   %-7s median %.2f  range %.2f-%.2f  mean %.2f' % (v, q[v].median(), q[v].min(), q[v].max(), q[v].mean()))
    P('   salinity class (TDS <450 / 450-2000 / >2000 mg/L):', int((q.TDS < 450).sum()), int(((q.TDS >= 450) & (q.TDS <= 2000)).sum()), int((q.TDS > 2000).sum()))
    P('   chloride class (<4 / 4-10 / >10 meq/L):', int((q.Cl_meq < 4).sum()), int(((q.Cl_meq >= 4) & (q.Cl_meq <= 10)).sum()), int((q.Cl_meq > 10).sum()))
    P('   infiltration class:', q.infiltration.value_counts().to_dict())
    for crop, thr in [('date palm', 4.0), ('berseem', 1.5)]:
        lr = q.ECw / (5 * thr - q.ECw); bad = (lr > 0.5) | (lr < 0)
        P('   leaching requirement %s (threshold %.1f): range of feasible values %.2f-%.2f; above 0.5 or not attainable at %d wells' % (crop, thr, lr[~bad].min() if (~bad).any() else np.nan, lr[~bad].max() if (~bad).any() else np.nan, bad.sum()))
P('Mann-Whitney fresh vs saline: SAR p = %.5f' % stats.mannwhitneyu(W.SAR[fr], W.SAR[sa]).pvalue)
Mw = np.array([[dist(a.x, a.y, b.x, b.y) for b in W[sa].itertuples()] for a in W[fr].itertuples()])
P('fresh wells with a saline well within 2 km:', int((Mw.min(1) <= 2).sum()), 'of', int(fr.sum()), '| smallest distance %.2f km' % Mw.min())

P('\n== Profiles and their nearest well ==')
P('distance to the nearest well, km: median %.1f, range %.1f-%.1f; within 2 km at %d of 30' % (D.well_dist_km.median(), D.well_dist_km.min(), D.well_dist_km.max(), (D.well_dist_km <= 2).sum()))
C = D[D.cultivated == 1]
for lab, q in [('ALL', D), ('CULTIVATED', C)]:
    a, b = q[q.fresh_near == 1], q[q.fresh_near == 0]
    P('%s: nearest well fresh n=%d, ECe median %.1f (%.1f-%.1f), water table median %.0f | saline n=%d, ECe median %.1f (%.1f-%.1f), water table median %.0f | Mann-Whitney ECe p=%.2f, water table p=%.2f' % (
        lab, len(a), a.EC_0_100.median(), a.EC_0_100.min(), a.EC_0_100.max(), a.gw.median(), len(b), b.EC_0_100.median(), b.EC_0_100.min(), b.EC_0_100.max(), b.gw.median(),
        stats.mannwhitneyu(a.EC_0_100, b.EC_0_100).pvalue, stats.mannwhitneyu(a.gw, b.gw).pvalue))
    for v, l in [('well_TDS', 'TDS of nearest well'), ('TDS_saline_idw', 'TDS of saline wells, IDW')]:
        P('   Spearman root-zone ECe ~ %-26s rho %.2f (p %.2f) | 0-30 cm rho %.2f (p %.2f)' % ((l,) + tuple(stats.spearmanr(q[v], q.EC_0_100)) + tuple(stats.spearmanr(q[v], q.EC_0_30))))
    for g_, s in q.groupby('fresh_near'):
        P('   nearest well %s: Spearman ECe ~ water table depth rho %.2f (p %.3f, n %d)' % (('fresh' if g_ else 'saline',) + tuple(stats.spearmanr(s.gw, s.EC_0_100)) + (len(s),)))
    base = sm.OLS(np.log10(q.EC_0_100), sm.add_constant(q[['gw']])).fit(); ps = []
    P('   log10 ECe ~ water table depth: R2 %.2f' % base.rsquared)
    for v, l in [('fresh_near', 'nearest well fresh (0/1)'), ('logTDSn', 'log10 TDS of nearest well'), ('logTDSs', 'log10 TDS of saline wells, IDW')]:
        m = sm.OLS(np.log10(q.EC_0_100), sm.add_constant(q[['gw', v]])).fit(); ps.append(m.pvalues[v])
        P('   + %-32s R2 %.2f | coefficient %.3f (p %.3f) | slope of water table %.4f (p %.4f)' % (l, m.rsquared, m.params[v], m.pvalues[v], m.params['gw'], m.pvalues['gw']))
    P('   Holm-adjusted p of the three well descriptors:', ' '.join('%.3f' % x for x in multipletests(ps, method='holm')[1]))

P('\n== Measured ECe against the steady-state expectation (ECe = 1.5 ECw; Ayers and Westcot, 1985) ==')
for g, q in W.groupby('group'):
    P('%s wells: expected ECe median %.1f (%.1f-%.1f) dS/m' % (g, 1.5 * q.ECw.median(), 1.5 * q.ECw.min(), 1.5 * q.ECw.max()))
cf, cs = C[C.fresh_near == 1], C[C.fresh_near == 0]
r = cf.EC_0_100 / cf.ECe_steady
P('cultivated, nearest well fresh (n=%d): ECe >= 4 dS/m at %d; measured / expected ECe median %.0f, range %.0f-%.0f; above expected at %d' % (len(cf), (cf.EC_0_100 >= 4).sum(), r.median(), r.min(), r.max(), (r > 1).sum()))
for k in (640, 667):
    e = cs.well_TDS / k; r = cs.EC_0_100 / e
    P('cultivated, nearest well saline (n=%d), %d mg/L per dS/m: measured ECe / ECw median %.2f, range %.2f-%.2f; ECe below ECw at %d; below 1.5 ECw at %d' % (len(cs), k, r.median(), r.min(), r.max(), (r < 1).sum(), (r < 1.5).sum()))
P('land use by group of the nearest well:\n' + pd.crosstab(D.crop, D.well_group).to_string())
open('wells.log', 'w', encoding='utf-8').write('\n'.join(out))
