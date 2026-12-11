"""Fig. 1: study area. Context layers were vectorised in Google Earth Engine on 2 Dec 2026 and simplified (siwa_context_v2.txt):
w = open water (JRC Global Surface Water, occurrence > 50 %), v = vegetated land (Sentinel-2 NDVI > 0.25, median of June-September 2025),
z = land below sea level (Copernicus DEM GLO-30 < 0 m, clipped to the map frame). Each line: layer, first vertex, then vertex-to-vertex steps,
all in 0.0001 degree offsets from 25 E, 29 N; the last field (#) is a checksum.
Egypt outline: USDOS LSIB simple 2017, simplified to about 0.1 deg (inset only). 174 mm wide."""
import numpy as np, pandas as pd, matplotlib
import matplotlib.patheffects as pe
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 8,
                     'axes.linewidth': 0.6, 'pdf.fonttype': 42})
D = pd.read_csv('merged_all_v1.csv'); W = pd.read_csv('wells_clean.csv')
polys = []
for line in open('siwa_context_v2.txt'):
    p = line.split(); v = np.array(p[1:-1], dtype=int).reshape(-1, 2); assert v.sum() == int(p[-1][1:])
    xy = np.cumsum(v, axis=0) / 1e4 + np.array([25, 29]); polys.append((p[0], xy))
EGY = [[25,27.7],[25,22],[31.3,22],[31.5,22.2],[31.4,22],[34.1,22],[34.1,22.2],[34.7,22.3],[34.9,22.9],[35.2,22.8],[35.6,23.1],
       [35.5,23.9],[35.8,23.9],[35.1,24.5],[33.9,26.7],[33.8,27.2],[33.5,27.6],[33.6,27.8],[32.6,29],[32.6,29.3],[32.3,29.6],
       [32.6,30],[32.3,30.3],[32.3,31.3],[31.9,31.5],[30.4,31.5],[30.5,31.3],[30.4,31.5],[29,30.8],[27.3,31.4],[25.9,31.6],
       [25.3,31.5],[25.1,31.7],[24.9,31.4],[25,30.8],[24.7,30.2],[25,29.3],[25,27.7]]
SINAI = [[32.6,31.1],[32.3,31.2],[32.3,30.6],[32.6,30.2],[32.7,29.4],[33.2,29],[33.2,28.6],[34.3,27.7],[34.9,29.5],[34.2,31.3],[32.6,31.1]]

fig = plt.figure(figsize=(174 / 25.4, 100 / 25.4))
ax = fig.add_axes([0.075, 0.30, 0.91, 0.69])
STY = {'z': dict(fc='#f4efe3', ec='#b9ae95', lw=0.4, zorder=1), 'v': dict(fc='#b7d8a0', ec='none', lw=0, zorder=2), 'w': dict(fc='#9ecae1', ec='#3b7fb6', lw=0.4, zorder=2.5)}
for k, xy in polys:
    ax.add_patch(Polygon(xy, closed=True, **STY[k]))
classes = [(0, 4, '< 4', '#ffffb2'), (4, 8, '4–8', '#fecc5c'), (8, 16, '8–16', '#fd8d3c'), (16, 999, '> 16', '#bd0026')]
for lo, hi, lab, col in classes:
    for irr, mk in [(True, 'o'), (False, '^')]:
        s = D[(D.EC_0_100 >= lo) & (D.EC_0_100 < hi) & (D.cultivated == irr)]
        ax.scatter(s.x, s.y, s=34 if mk == 'o' else 40, marker=mk, c=col, edgecolor='k', lw=0.5, zorder=4)
for g_, fc_ in [('fresh', 'w'), ('saline', '0.25')]:
    s = W[W.group == g_]; ax.scatter(s.x, s.y, s=13, marker='D', c=fc_, edgecolor='#08519c' if g_ == 'fresh' else 'k', lw=0.6, zorder=3)
off = {6: (-9, 3), 25: (1, -10), 11: (-11, 4), 12: (-12, -9), 29: (-13, 2), 16: (-3, 6.5), 14: (-11, -8)}
for _, r in D.iterrows():
    ax.annotate(str(int(r.pid)), (r.x, r.y), xytext=off.get(int(r.pid), (3.5, 3)), textcoords='offset points', fontsize=6, zorder=5, path_effects=[pe.withStroke(linewidth=1.4, foreground='w')])
lat0 = 29.2
ax.set_xlim(25.27, 25.84); ax.set_ylim(29.09, 29.31); ax.set_aspect(1 / np.cos(np.radians(lat0)))
ax.set_xticks(np.arange(25.3, 25.85, 0.1)); ax.set_yticks([29.1, 29.15, 29.2, 29.25, 29.3])
ax.set_xticklabels([f'{v:.1f}° E' for v in ax.get_xticks()]); ax.set_yticklabels([f'{v:.2f}° N' for v in ax.get_yticks()])
ax.tick_params(labelsize=7, length=2.5)
# scale bar (5 km) and north arrow
km = 1 / (111.32 * np.cos(np.radians(lat0)))
x0, y0 = 25.70, 29.1
ax.plot([x0, x0 + 5 * km], [y0, y0], color='k', lw=2, solid_capstyle='butt', zorder=6)
ax.plot([x0, x0 + 2.5 * km], [y0, y0], color='w', lw=1.2, solid_capstyle='butt', zorder=7)
for xx, t in [(x0, '0'), (x0 + 2.5 * km, '2.5'), (x0 + 5 * km, '5 km')]:
    ax.text(xx, y0 + 0.004, t, ha='center', va='bottom', fontsize=6.5)
ax.annotate('N', xy=(25.815, 29.300), xytext=(25.815, 29.278), ha='center', va='center', fontsize=8, fontweight='bold',
            arrowprops=dict(arrowstyle='-|>', lw=0.8, color='k'))
# legend
h = [Line2D([], [], ls='', marker='s', ms=7, mfc=c, mec='k', mew=0.5, label=f'EC$_\\mathrm{{e}}$ {lab} dS m$^{{-1}}$') for _, _, lab, c in classes]
h += [Line2D([], [], ls='', marker='o', ms=5, mfc='w', mec='k', mew=0.5, label='cultivated'),
      Line2D([], [], ls='', marker='^', ms=5.5, mfc='w', mec='k', mew=0.5, label='not cultivated'),
      Line2D([], [], ls='', marker='D', ms=3.6, mfc='w', mec='#08519c', mew=0.6, label='well, TDS < 600 mg L$^{-1}$'),
      Line2D([], [], ls='', marker='D', ms=3.6, mfc='0.25', mec='k', mew=0.6, label='well, TDS > 2000 mg L$^{-1}$'),
      Line2D([], [], ls='', marker='s', ms=7, mfc='#9ecae1', mec='#3b7fb6', mew=0.5, label='lake'),
      Line2D([], [], ls='', marker='s', ms=7, mfc='#b7d8a0', mec='none', label='vegetated land'),
      Line2D([], [], ls='', marker='s', ms=7, mfc='#f4efe3', mec='#b9ae95', mew=0.5, label='land below sea level')]
fig.legend(handles=h, loc='lower left', frameon=False, fontsize=6.5, ncol=3,
           handletextpad=0.3, columnspacing=1.5, bbox_to_anchor=(0.27, 0.01))
# inset: Egypt
ia = fig.add_axes([0.075, 0.015, 0.17, 0.205])
for P in (EGY, SINAI):
    ia.add_patch(Polygon(P, closed=True, fc='0.88', ec='0.3', lw=0.5))
ia.add_patch(plt.Rectangle((25.27, 29.09), 0.57, 0.22, fc='none', ec='#bd0026', lw=1.0))
ia.plot(25.55, 29.2, marker='s', ms=4, mfc='none', mec='#bd0026', mew=1)
ia.text(28.5, 26.2, 'Egypt', fontsize=6.5, ha='center'); ia.text(26.2, 28.9, 'Siwa', fontsize=6, ha='left', va='top', color='#bd0026')
ia.set_xlim(24.5, 36.2); ia.set_ylim(21.6, 32.0); ia.set_aspect(1 / np.cos(np.radians(27)))
ia.set_xticks([]); ia.set_yticks([])
for s in ia.spines.values(): s.set_linewidth(0.5)
ia.set_facecolor('#eaf3fa')
fig.savefig('Fig1.png', dpi=600); fig.savefig('Fig1.pdf')
print('saved')
