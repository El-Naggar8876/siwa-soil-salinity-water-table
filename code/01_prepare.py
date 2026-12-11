"""Siwa soil profiles (Dr Manal Alnaimy, 2025): cleaning, checks and first derived values.

Run:  python 01_prepare.py Soil_Data_Siwa_2_Final.xlsx
Makes: soil_clean.csv   one row per horizon, with depth limits and checks
       profiles.csv     one row per profile, values averaged by depth for 0-30, 30-100 and 0-100 cm
       qc_report.txt    points checked with the data provider
Nothing in the original file is changed.
"""
import re
import sys

import numpy as np
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "01_Soil_Data_Siwa_2_Final_v3_2026-11-25.xlsx"
df = pd.read_excel(src)
# Version 3 of the sheet (Dr Manal, 25 Nov 2026; duplicate EC column removed, orders of profiles 26 and 29 corrected): groundwater depth, bulk density, ESP, classification and crop added.
df.columns = ["pid", "x", "y", "hz", "gw", "pH", "EC", "OM", "gyp", "cs", "fs", "silt", "clay",
              "tex", "CaCO3", "CEC", "AN", "AP", "AK", "SBD", "ESP", "salsod", "phys", "drain",
              "order", "suborder", "greatgroup", "subgroup", "family", "crop"]
SITE = ["gw", "phys", "drain", "order", "suborder", "greatgroup", "subgroup", "family", "crop"]
df[["pid", "x", "y"] + SITE] = df[["pid", "x", "y"] + SITE].ffill()
for c in ["phys", "drain", "order", "suborder", "greatgroup", "subgroup", "family", "crop", "salsod"]:
    df[c] = df[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
df["pid"] = df.pid.astype(int)
df[["top", "bot"]] = [tuple(float(v) for v in re.split(r"\s*-\s*", h.strip())) for h in df.hz]
df["sand"] = df.cs + df.fs


def usda(sand, silt, clay):
    """USDA texture class from the three fractions (%)."""
    if silt + 1.5 * clay < 15: return "sand"
    if silt + 2 * clay < 30: return "loamy sand"
    if (7 <= clay < 20 and sand > 52) or (clay < 7 and silt < 50): return "sandy loam"
    if 7 <= clay < 27 and 28 <= silt < 50 and sand <= 52: return "loam"
    if (silt >= 50 and 12 <= clay < 27) or (50 <= silt < 80 and clay < 12): return "silt loam"
    if silt >= 80 and clay < 12: return "silt"
    if 20 <= clay < 35 and silt < 28 and sand > 45: return "sandy clay loam"
    if 27 <= clay < 40 and 20 < sand <= 45: return "clay loam"
    if 27 <= clay < 40 and sand <= 20: return "silty clay loam"
    if clay >= 35 and sand > 45: return "sandy clay"
    if clay >= 40 and silt >= 40: return "silty clay"
    if clay >= 40: return "clay"
    return "?"


df["tex_calc"] = [usda(s, si, c) for s, si, c in zip(df.sand, df.silt, df.clay)]
df["tex_ok"] = df.tex.str.strip().str.lower() == df.tex_calc


def saxton_rawls(sand, clay, om):
    """Field capacity and wilting point (m3/m3), Saxton & Rawls 2006. Inputs in %."""
    s, c = sand / 100, clay / 100
    w = -0.024 * s + 0.487 * c + 0.006 * om + 0.005 * s * om - 0.013 * c * om + 0.068 * s * c + 0.031
    wp = w + 0.14 * w - 0.02
    f = -0.251 * s + 0.195 * c + 0.011 * om + 0.006 * s * om - 0.027 * c * om + 0.452 * s * c + 0.299
    fc = f + 1.283 * f ** 2 - 0.374 * f - 0.015
    return fc, wp


fc, wp = saxton_rawls(df.sand, df.clay, df.OM)
df["awc_mm_m"] = (fc - wp) * 1000
df.to_csv("soil_clean.csv", index=False)

VARS = ["pH", "EC", "OM", "gyp", "cs", "fs", "sand", "silt", "clay", "CaCO3", "CEC", "AN", "AP", "AK", "awc_mm_m", "SBD", "ESP"]


def wavg(g, var, a, b):
    t = np.clip(np.minimum(g.bot, b) - np.maximum(g.top, a), 0, None)
    return (g[var] * t).sum() / t.sum() if t.sum() > 0 else np.nan


rows = []
for pid, g in df.groupby("pid"):
    r = {"pid": pid, "x": g.x.iloc[0], "y": g.y.iloc[0], "depth": g.bot.max(), "n_horizons": len(g)}
    r.update({c: g[c].iloc[0] for c in SITE})
    for v in VARS:
        for a, b in [(0, 30), (30, 100), (0, 100)]:
            r[f"{v}_{a}_{b}"] = wavg(g, v, a, b)
    r["taw_mm"] = r["awc_mm_m_0_100"] * min(r["depth"], 100) / 100
    rows.append(r)
P = pd.DataFrame(rows)
P["ECratio"] = P.EC_0_30 / P.EC_30_100          # > 1: salt accumulates at the surface

# Yield potential (%) at the measured root-zone ECe: 100 - slope * (ECe - threshold).
# FAO-29 (Ayers & Westcot 1985) Table 4, checked 20 Nov 2026 at https://www.fao.org/3/t0234e/T0234E03.htm
#   date palm ECe 100 % = 4.0, 0 % = 32 dS/m  -> slope 3.6 % per dS/m
#   alfalfa   ECe 100 % = 2.0, 0 % = 16 dS/m  -> slope 7.1 % per dS/m
# Olive has no numbers in FAO-29, only the rating "moderately tolerant" (Table 5; band 3-6 dS/m ECe, Fig. 10),
# so olive is reported as the share of profiles above 6 dS/m, not as a yield value.
#   berseem   ECe 100 % = 1.5, 0 % = 19 dS/m  -> slope 5.7 % per dS/m (Clover, berseem, Trifolium alexandrinum)
MH = {"date palm": (4.0, 32.0), "alfalfa": (2.0, 16.0), "berseem": (1.5, 19.0)}
for crop, (thr, ece0) in MH.items():
    slope = 100 / (ece0 - thr)
    P["Yr_" + crop] = np.clip(100 - slope * (P.EC_0_100 - thr), 0, 100)
P["olive_above_MT_band"] = P.EC_0_100 > 6.0
# yield potential of the crop actually grown (olive: no FAO-29 numbers, see above)
P["Yr_own"] = [r["Yr_date palm"] if r.crop == "Date Palm" else r["Yr_berseem"] if r.crop == "Berseem" else np.nan for _, r in P.iterrows()]
P["cultivated"] = P.crop != "Not Cultivated"
P.to_csv("profiles.csv", index=False)

with open("qc_report.txt", "w", encoding="utf-8") as f:
    f.write(f"Profiles: {P.shape[0]}, horizons: {df.shape[0]} (2 horizons: {(P.n_horizons == 2).sum()}, 3: {(P.n_horizons == 3).sum()})\n")
    f.write(f"Sand+silt+clay = 100 in all rows: {bool(((df.sand + df.silt + df.clay - 100).abs() < 0.05).all())}\n\n")
    dup = df[df.duplicated(["cs", "fs", "silt", "clay"], keep=False)]
    f.write("Identical particle-size values in different profiles (confirm):\n" + dup[["pid", "hz", "cs", "fs", "silt", "clay"]].to_string(index=False) + "\n\n")
    bad = df[~df.tex_ok]
    f.write(f"Texture label differs from the USDA class of the fractions in {len(bad)} of {len(df)} horizons:\n")
    f.write(bad[["pid", "hz", "sand", "silt", "clay", "tex", "tex_calc"]].round(1).to_string(index=False) + "\n\n")
    f.write("Profile bottom depth (cm), shallow profiles first (why did they stop: water table, hard layer?):\n")
    f.write(P.sort_values("depth")[["pid", "depth"]].head(8).to_string(index=False) + "\n")
print(open("qc_report.txt", encoding="utf-8").read())
print(P[["EC_0_30", "EC_30_100", "EC_0_100", "sand_0_30", "clay_0_30", "taw_mm", "Yr_date palm", "Yr_alfalfa"]].describe().round(1).T)
