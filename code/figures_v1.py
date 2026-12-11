"""Figures 2-6 of the submitted manuscript (Fig. 1 is fig_studyarea.py). Vector PDF and 600 dpi PNG, 190 mm wide."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator
from scipy.stats import spearmanr
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 8,
                     'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})
OI = {'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73', 'verm': '#D55E00', 'purple': '#CC79A7', 'sky': '#56B4E9', 'grey': '#7f7f7f'}
M = pd.read_csv('merged.csv'); D = pd.read_csv('merged_all_v1.csv'); L = pd.read_csv('learning_curve_mean_vs_soilgrids.csv'); H = pd.read_csv('soil_clean.csv')
sg03 = lambda v: (M[f'sg_{v}_0_5cm_mean'] * 5 + M[f'sg_{v}_5_15cm_mean'] * 10 + M[f'sg_{v}_15_30cm_mean'] * 15) / 300
def save(fig, name):
    fig.savefig(name + '.pdf'); fig.savefig(name + '.png', dpi=600); plt.close(fig)
def tag(ax, t, x=-0.2, y=1.04): ax.text(x, y, t, transform=ax.transAxes, fontweight='bold', fontsize=9, va='bottom')
def logy(ax):
    ax.set_yscale('log'); ax.set_ylim(1.2, 70); ax.set_yticks([2, 4, 8, 16, 32, 64]); ax.set_yticklabels(['2', '4', '8', '16', '32', '64'])
    ax.yaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_formatter(NullFormatter())


# ---------------------------------------------------------------- Fig. 2: root-zone salinity, water table and nearest well
PW = pd.read_csv('profiles_wells.csv')
fig, (b, c2) = plt.subplots(1, 2, figsize=(174 / 25.4, 76 / 25.4), gridspec_kw=dict(left=0.085, right=0.985, top=0.93, bottom=0.155, wspace=0.27))
for cu, c, lab in [(True, OI['green'], 'cultivated'), (False, OI['purple'], 'not cultivated')]:
    s_ = D[D.cultivated == cu]; b.scatter(s_.gw, s_.EC_0_100, s=20, c=c, edgecolor='k', lw=0.3, label=lab, zorder=3)
co = np.polyfit(D.gw, np.log10(D.EC_0_100), 1); xx = np.array([38, 132]); b.plot(xx, 10 ** np.polyval(co, xx), color='k', lw=0.8, zorder=2, label='Eq. 6')
logy(b); b.set_xlim(30, 140); b.set_xlabel('Depth to the water table (cm)'); b.set_ylabel('Root-zone EC$_\\mathrm{e}$ (dS m$^{-1}$)')
b.legend(frameon=False, fontsize=7, loc='lower left', handletextpad=0.4, borderaxespad=0.3); tag(b, '(a)', x=-0.17)
tt = np.array([120, 16000]); c2.plot(tt, 1.5 * tt / 640, color=OI['grey'], lw=0.8, ls='--', zorder=1, label='EC$_\\mathrm{e}$ = 1.5 EC$_\\mathrm{w}$')
for cu, c in [(True, OI['green']), (False, OI['purple'])]:
    s_ = PW[PW.cultivated == cu]; c2.scatter(s_.well_TDS, s_.EC_0_100, s=20, c=c, edgecolor='k', lw=0.3, zorder=3)
c2.set_xscale('log'); c2.set_xlim(120, 16000); c2.set_xticks([200, 500, 2000, 5000, 10000]); c2.set_xticklabels(['200', '500', '2000', '5000', '10 000'])
c2.xaxis.set_minor_locator(NullLocator()); c2.xaxis.set_minor_formatter(NullFormatter())
c2.set_yscale('log'); c2.set_ylim(0.3, 70); c2.set_yticks([0.5, 1, 2, 4, 8, 16, 32, 64]); c2.set_yticklabels(['0.5', '1', '2', '4', '8', '16', '32', '64'])
c2.yaxis.set_minor_locator(NullLocator()); c2.yaxis.set_minor_formatter(NullFormatter())
c2.axvspan(565, 2134, color='0.93', zorder=0)
c2.set_xlabel('TDS of the nearest well (mg L$^{-1}$)'); c2.set_ylabel('Root-zone EC$_\\mathrm{e}$ (dS m$^{-1}$)')
c2.legend(frameon=False, fontsize=7, loc='lower right', handletextpad=0.4, borderaxespad=0.3); tag(c2, '(b)', x=-0.17)
save(fig, 'Fig2')

# ---------------------------------------------------------------- Fig. 3: salinity depth distribution by water-table class
fig, ax = plt.subplots(1, 4, figsize=(190 / 25.4, 72 / 25.4), sharey=True, gridspec_kw=dict(wspace=0.1, left=0.065, right=0.99, top=0.88, bottom=0.17))
classes = [('≤ 50 cm', 0, 50), ('51–80 cm', 50, 80), ('81–100 cm', 80, 100), ('> 100 cm', 100, 200)]
gw = D.set_index('pid').gw; cult = D.set_index('pid').cultivated
from matplotlib.lines import Line2D
for a, (lab, lo, hi) in zip(ax, classes):
    ids = gw[(gw > lo) & (gw <= hi)].index; grid = np.full((len(ids), 135), np.nan)
    for j, pid in enumerate(ids):
        g = H[H.pid == pid].sort_values('top'); xs = []; ys = []
        for _, r in g.iterrows():
            xs += [r.EC, r.EC]; ys += [r.top, r.bot]; grid[j, int(r.top):int(r.bot)] = r.EC
        a.plot(xs, ys, color=OI['green'] if cult[pid] else OI['purple'], lw=0.7, alpha=0.55)
        a.plot([xs[-1] * 0.85, xs[-1] * 1.18], [ys[-1], ys[-1]], color=OI['blue'], lw=1.0, alpha=0.8)
    nn = np.sum(~np.isnan(grid), axis=0); med = np.nanmedian(grid, axis=0); ok = nn >= max(2, len(ids) // 2)
    a.plot(med[ok], np.arange(135)[ok] + 0.5, color='k', lw=1.6, zorder=5)
    a.set_xscale('log'); a.set_xlim(1.2, 70); a.set_xticks([2, 4, 8, 16, 32, 64]); a.set_xticklabels(['2', '4', '8', '16', '32', '64'])
    a.xaxis.set_minor_locator(NullLocator()); a.xaxis.set_minor_formatter(NullFormatter())
    a.set_title('Water table %s (n = %d)' % (lab, len(ids)), fontsize=7.5, pad=4); a.set_xlabel('EC$_\\mathrm{e}$ (dS m$^{-1}$)')
    a.axvline(4, color=OI['grey'], lw=0.5, ls=':')
ax[0].set_ylim(135, 0); ax[0].set_ylabel('Depth (cm)')
ax[0].legend(handles=[Line2D([], [], color='k', lw=1.6, label='median'), Line2D([], [], color=OI['green'], lw=1, label='cultivated'), Line2D([], [], color=OI['purple'], lw=1, label='not cultivated'),
                      Line2D([], [], color=OI['blue'], lw=1.2, label='water table')], frameon=False, fontsize=6.5, loc='lower left', handlelength=1.4)
save(fig, 'Fig3')
# ---------------------------------------------------------------- Fig. 4: maps vs measured, learning curve
fig, ax = plt.subplots(2, 2, figsize=(140 / 25.4, 128 / 25.4), gridspec_kw=dict(wspace=0.36, hspace=0.42, left=0.105, right=0.985, top=0.95, bottom=0.085))
m = M.isda_sand_content_0_20.notna()
for a, v, iv, lim, lab in [(ax[0, 0], 'sand', 'isda_sand_content_0_20', 100, 'Sand (%)'), (ax[0, 1], 'clay', 'isda_clay_content_0_20', 60, 'Clay (%)')]:
    a.plot([0, lim], [0, lim], color=OI['grey'], lw=0.6, ls='--', zorder=1)
    a.scatter(M[f'{v}_0_30'], sg03(v), s=16, c=OI['blue'], edgecolor='k', lw=0.3, label='SoilGrids 2.0 (0–30 cm)', zorder=3)
    a.scatter(M[f'{v}_0_20'][m], M[iv][m], s=16, marker='^', c=OI['orange'], edgecolor='k', lw=0.3, label='iSDAsoil (0–20 cm)', zorder=2)
    a.set_xlim(0, lim); a.set_ylim(0, lim); a.set_aspect('equal'); a.set_xlabel('Measured ' + lab.lower()); a.set_ylabel('Mapped ' + lab.lower())
ax[0, 0].legend(frameon=False, fontsize=6.5, loc='upper left', handletextpad=0.2, borderaxespad=0.2)
a = ax[1, 0]; a.plot([0, 40], [0, 40], color=OI['grey'], lw=0.6, ls='--', zorder=1)
soc_isda = np.exp(M.isda_carbon_organic_0_20 / 10) - 1
a.scatter(M.soc_0_30, sg03('soc'), s=16, c=OI['blue'], edgecolor='k', lw=0.3, zorder=3)
a.scatter(M.soc_0_20[m], soc_isda[m], s=16, marker='^', c=OI['orange'], edgecolor='k', lw=0.3, zorder=2)
a.set_xlim(0, 40); a.set_ylim(0, 40); a.set_aspect('equal'); a.set_xlabel('Measured organic carbon (g kg$^{-1}$)'); a.set_ylabel('Mapped organic carbon (g kg$^{-1}$)')
b = ax[1, 1]
cols = {'sand 0-30 (%)': (OI['blue'], 'Sand'), 'clay 0-30 (%)': (OI['orange'], 'Clay'), 'pH 0-30': (OI['green'], 'pH'),
        'OM 0-30 (%)': (OI['purple'], 'Organic matter'), 'CEC 0-30 (cmol/kg)': (OI['verm'], 'CEC')}
for k, (c, lab) in cols.items():
    s = L[L.property == k]; b.plot(s.n_profiles, s.p_local_mean_beats_SoilGrids * 100, '-o', ms=2.5, lw=1, color=c, label=lab)
b.axhline(50, color=OI['grey'], lw=0.6, ls='--'); b.set_xlim(0.5, 10.5); b.set_ylim(0, 103); b.set_xticks(range(1, 11))
b.set_xlabel('Number of local profiles averaged'); b.set_ylabel('Draws in which the local mean\nwas more accurate than SoilGrids (%)')
b.legend(frameon=False, fontsize=6.5, loc='lower right', handletextpad=0.3, borderaxespad=0.2)
for a, t in zip(ax.ravel(), ['(a)', '(b)', '(c)', '(d)']): tag(a, t, x=-0.24)
save(fig, 'Fig4')


# ---------------------------------------------------------------- Fig. 5: salinity map and yield potential
fig, ax = plt.subplots(1, 2, figsize=(190 / 25.4, 80 / 25.4), gridspec_kw=dict(wspace=0.3, left=0.075, right=0.985, top=0.9, bottom=0.215, width_ratios=[1.25, 1]))
a = ax[0]; rng = np.random.default_rng(2)
for lo, hi, lab in [(0, 2, 'non-saline'), (2, 4, 'slightly saline'), (4, 8, 'moderately saline'), (8, 16, 'highly saline'), (16, 80, 'extremely saline')]:
    a.axhspan(lo, hi, color='0.93' if lab[:3] in ('sli', 'hig') else 'white', zorder=0)
    a.text(1.58, np.sqrt(max(lo, 1.25) * hi) if hi < 80 else 32, lab, fontsize=6.5, va='center', ha='right', color='0.35')
for v, c in [(0, OI['blue']), (1, OI['orange'])]:
    s_ = D[D.sal_2016 == v]; a.scatter(v + rng.uniform(-0.12, 0.12, len(s_)), s_.EC_0_30, s=18, c=c, edgecolor='k', lw=0.3, zorder=3)
logy(a); a.set_xlim(-0.5, 1.6); a.set_xticks([0, 1]); a.set_xticklabels(['non-saline\n(< 2 dS m$^{-1}$)', 'slightly saline\n(2–4 dS m$^{-1}$)'])
a.set_xlabel('Class of the global salinity map, 2016'); a.set_ylabel('Measured EC$_\\mathrm{e}$, 0–30 cm (dS m$^{-1}$)')
c = ax[1]; own = D[D.crop.isin(['Date Palm', 'Berseem'])]; rng = np.random.default_rng(4)
for j, (crop, col) in enumerate([('Date Palm', OI['green']), ('Berseem', OI['orange'])]):
    s_ = own[own.crop == crop]; c.scatter(j + rng.uniform(-0.13, 0.13, len(s_)), s_.Yr_own, s=18, c=col, edgecolor='k', lw=0.3, zorder=3)
    c.plot([j - 0.25, j + 0.25], [s_.Yr_own.median()] * 2, color='k', lw=1, zorder=2)
c.plot([-0.3, 0.3], [100, 100], color=OI['blue'], lw=2, solid_capstyle='butt'); c.fill_between([0.7, 1.3], 85.7, 100, color=OI['blue'], alpha=0.35, lw=0)
c.set_xlim(-0.5, 1.5); c.set_xticks([0, 1]); c.set_xticklabels(['Date palm\n(n = 10)', 'Berseem clover\n(n = 7)']); c.set_ylim(0, 105); c.set_ylabel('Yield potential (%)')
tag(ax[0], '(a)', x=-0.11); tag(ax[1], '(b)', x=-0.16)
save(fig, 'Fig5')

# ---------------------------------------------------------------- Fig. 6: available water capacity
OM_ = pd.read_csv('awc_oasis_mean_loo.csv'); D = D.merge(OM_, on='pid')
fig, ax = plt.subplots(1, 2, figsize=(190 / 25.4, 82 / 25.4), gridspec_kw=dict(wspace=0.28, left=0.075, right=0.985, top=0.9, bottom=0.17, width_ratios=[1, 1.25]))
a = ax[0]; a.plot([30, 150], [30, 150], color=OI['grey'], lw=0.6, ls='--')
a.scatter(D.awc_meas_mm_m, D.awc_soilgrids_mm_m, s=18, c=OI['blue'], edgecolor='k', lw=0.3, label='SoilGrids 2.0', zorder=3)
a.scatter(D.awc_meas_mm_m, D.awc_oasis, s=18, facecolor='w', edgecolor='k', lw=0.6, label='oasis mean', zorder=2)
a.set_xlim(30, 150); a.set_ylim(30, 150); a.set_aspect('equal'); a.set_xlabel('AWC from the measured soil (mm m$^{-1}$)'); a.set_ylabel('AWC from the map or the oasis mean (mm m$^{-1}$)')
a.legend(frameon=False, fontsize=7, loc='lower right', handletextpad=0.2)
b = ax[1]; rng = np.random.default_rng(7); b.axhspan(0.8, 1.2, color='0.9', zorder=0); b.axhline(1, color=OI['grey'], lw=0.6, ls='--')
for j, crop in enumerate(['Date Palm', 'Olive', 'Berseem', 'Not Cultivated']):
    s_ = D[D.crop == crop]; jit = rng.uniform(-0.09, 0.09, len(s_))
    b.scatter(j - 0.17 + jit, s_.awc_soilgrids_mm_m / s_.awc_meas_mm_m, s=18, c=OI['blue'], edgecolor='k', lw=0.3, zorder=3, label='SoilGrids 2.0' if j == 0 else None)
    b.scatter(j + 0.17 + jit, s_.awc_oasis / s_.awc_meas_mm_m, s=18, facecolor='w', edgecolor='k', lw=0.6, zorder=3, label='oasis mean' if j == 0 else None)
b.set_xticks(range(4)); b.set_xticklabels(['Date palm\n(n = 10)', 'Olive\n(n = 7)', 'Berseem clover\n(n = 7)', 'Not cultivated\n(n = 6)'])
b.set_ylabel('Ratio of estimated to measured AWC'); b.set_ylim(0.4, 3.4); b.set_xlim(-0.5, 3.5)
b.legend(frameon=False, fontsize=7, loc='upper right', handletextpad=0.2)
tag(ax[0], '(a)', x=-0.2); tag(ax[1], '(b)', x=-0.12)
save(fig, 'Fig6')
print('figures saved')
