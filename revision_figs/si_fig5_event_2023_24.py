# Supplementary Fig. 5, final. The 2023-24 event versus the El Nino composite. Five panels on a 3x2 grid.
# (a) obs tropical-mean SST + Nino3.4 curves, 2023-24 / comp n=11 / comp n=12
# (b) same for tropical-mean LTT
# (c) composite total coupling contribution bars, BASE - (C1&C2=0), n=11 vs n=12
# (d) per-event developing-phase total coupling contribution, May(0)-Oct(0) mean,
#     sorted descending, 2023-24 highlighted
# (e) basin-mean SST heatmap, composite n=11 vs 2023-24, spanning both columns
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, ".."))
FIGS = os.environ.get("XRO_FIG_DIR", HERE)
os.environ.setdefault("XRO_DATA_DIR", os.path.normpath(os.path.join(PKG, "data")))
os.environ.setdefault("XRO_CACHE_DIR", os.path.normpath(os.path.join(PKG, "outputs_cache")))

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams["font.size"] = 17.0

nbj = json.load(open(os.path.join(PKG, "Full_code_reproduce_v1.ipynb")))
_code = [c for c in nbj["cells"] if c["cell_type"] == "code"]
_stop = next(i for i, c in enumerate(_code) if "CELL TT" in "".join(c["source"]))
for _c in _code[:_stop + 1]:
    _src = "".join(_c["source"])
    if _src.lstrip().startswith("!"):
        continue
    exec(_src, globals())

def ser1(da):
    return pd.Series(np.asarray(da.values, float),
                     index=pd.DatetimeIndex(da.time.values).to_period("M").to_timestamp())

def sm3(s):
    return s.rolling(3, center=True, min_periods=2).mean()

n34 = ser1(get_nino34_series(ds_idx))
n34s = sm3(n34)
sst_obs = sm3(ser1(SST_1d_obs))
ltt_obs = sm3(ser1(TT_1d_obs))
dC2 = sm3(ser1(SST_1d_base) - ser1(SST_1d_c2))   # ENSO -> modes contribution
dC1 = sm3(ser1(SST_1d_base) - ser1(SST_1d_c1))   # modes -> ENSO contribution

YEARS12 = [1982, 1987, 1991, 1994, 1997, 2002, 2004, 2006, 2009, 2015, 2019, 2023]
NM = 27  # Jan(0) .. Mar(+2)

def aligned(s, yv):
    tt = pd.date_range(pd.Timestamp(yv, 1, 1), periods=NM, freq="MS")
    return s.reindex(tt).values

def comp(s, years):
    return np.nanmean([aligned(s, yv) for yv in years], axis=0)

LABS = []
for k in range(NM):
    mn = pd.Timestamp(2000, 1, 1) + pd.DateOffset(months=k)
    rel = mn.year - 2000
    LABS.append(f"{mn:%b}({'0' if rel == 0 else f'{rel:+d}'})")
XD = np.arange(NM)

GROUPS = [("2023-24", [2023], "#cb181d"),
          ("composite n=11", YEARS12[:-1], "k"),
          ("composite n=12", YEARS12, "0.55")]

def basinmean(lo0, lo1):
    import xarray as xr
    parts = []
    for a, b in ([(lo0, lo1)] if lo0 < lo1 else [(lo0, 359.9), (0, lo1)]):
        parts.append(SST_obs_dt.sel(lon=slice(a, b)))
    sub = xr.concat(parts, dim="lon") if len(parts) > 1 else parts[0]
    w = np.cos(np.deg2rad(sub.lat))
    return sm3(ser1(sub.weighted(w).mean(("lat", "lon"), skipna=True)))

BAS = {"Indian": basinmean(30, 120), "Pacific": basinmean(120, 290),
       "Atlantic": basinmean(290, 20)}

# ---------------- figure ----------------
fig = plt.figure(figsize=(15.5, 15.2))
gs = fig.add_gridspec(3, 2, left=0.095, right=0.95, top=0.92, bottom=0.05,
                      hspace=0.62, wspace=0.3)
axa = fig.add_subplot(gs[0, 0])
axb = fig.add_subplot(gs[0, 1])
axc = fig.add_subplot(gs[1, 0])
axd = fig.add_subplot(gs[1, 1])
axe = fig.add_subplot(gs[2, :])

# (a, b) observed curves, SST and LTT
VLO = min(np.nanmin(comp(s, yrs)) for s in (sst_obs, ltt_obs)
          for _, yrs, _ in GROUPS) - 0.06
VHI = max(np.nanmax(comp(s, yrs)) for s in (sst_obs, ltt_obs)
          for _, yrs, _ in GROUPS) + 0.08

def obs_panel(ax, sobs, vname, letter, leg):
    ax2 = ax.twinx()
    for lab, yrs, col in GROUPS:
        ys = comp(sobs, yrs)
        yn = comp(n34s, yrs)
        ax.plot(XD, ys, color=col, lw=2.3, label=lab)
        ax2.plot(XD, yn, color=col, lw=1.4, ls="--", alpha=0.85)
        kn = int(np.nanargmax(yn))
        ks = int(np.nanargmax(ys))
        ax.axvline(kn, color=col, lw=1.0, ls=":", alpha=0.9)
        ax.axvline(ks, color=col, lw=1.3, ls="-.", alpha=0.9)
        print(f"({letter}) {vname} {lab}: N34 peak {LABS[kn]}, peak {LABS[ks]} "
              f"({ks - kn:+d} m), max {np.nanmax(ys):+.3f} K")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_ylim(VLO - 0.34, VHI)
    ax2.set_ylim(-2.6, 2.6)
    ax2.set_ylabel("Nino3.4 (K)", fontsize=15.5, labelpad=1)
    ax2.tick_params(labelsize=15.5)
    ax.set_ylabel(f"tropical-mean {vname}, 30S-30N (K)")
    if leg:
        hh = [Line2D([], [], color=col, lw=2.3, label=lab)
              for lab, _, col in GROUPS]
        hh.append(Line2D([], [], color="0.3", lw=1.3, ls="-.",
                         label="SST or LTT peak month"))
        hh += [Line2D([], [], color=col, lw=1.4, ls="--",
                      label=f"Nino3.4, {lab}")
               for lab, _, col in GROUPS]
        hh.append(Line2D([], [], color="0.3", lw=1.0, ls=":",
                         label="Nino3.4 peak month"))
        ax.legend(handles=hh, fontsize=12.6, loc="lower left", ncol=2,
                  framealpha=0.95, columnspacing=0.8, labelspacing=0.32,
                  handlelength=1.4, borderpad=0.3, handletextpad=0.5)
    ax.set_title(f"({letter}) observed tropical-mean {vname} and Nino3.4",
                 loc="left", fontsize=19.5)
    ax.grid(alpha=0.2, lw=0.5)

obs_panel(axa, sst_obs, "SST", "a", True)
obs_panel(axb, ltt_obs, "LTT", "b", False)
for vname, sobs in [("SST", sst_obs), ("LTT", ltt_obs)]:
    p11 = np.nanmax(comp(sobs, YEARS12[:-1]))
    p12 = np.nanmax(comp(sobs, YEARS12))
    print(f"{vname} comp peaks: n=12 {p12:+.3f} K, n=11 {p11:+.3f} K, "
          f"change {(p11 - p12) / p12 * 100:+.1f} %")

# (c) monthly bars: total coupling contribution, n=11 vs n=12
dC12 = sm3(ser1(SST_1d_base) - ser1(SST_1d_c12))
W = 0.4
for lab, yrs, col, off in [("without 2023-24 (n=11)", YEARS12[:-1], "#e08214", -0.5),
                           ("with 2023-24 (n=12)", YEARS12, "#f3cf9f", 0.5)]:
    axc.bar(XD + off * W, comp(dC12, yrs), W, color=col, label=lab)
d11c = comp(dC12, YEARS12[:-1])
d12c = comp(dC12, YEARS12)
print(f"(c) max |n=11 - n=12| total coupling: "
      f"{np.nanmax(np.abs(d11c - d12c)):.4f} K, peaks "
      f"{np.nanmax(d11c):+.4f} / {np.nanmax(d12c):+.4f} K")
axc.axhline(0, color="0.3", lw=0.8)
kvl = int(np.nanargmax(comp(n34s, YEARS12)))
axc.axvline(kvl, color="0.4", lw=1.0, ls=":")
axc.set_ylabel("$\\Delta$ tropical-mean SST (K)")
axc.set_ylim(-0.035, 0.125)
axc.legend(fontsize=14.5, loc="upper left", framealpha=0.9, labelspacing=0.35)
axc.grid(axis="y", alpha=0.25, lw=0.5)
axc.set_axisbelow(True)
axc.set_title("(c) composite coupling contribution\n"
              "BASE $-$ ($C_1$&$C_2$=0), monthly mean\n"
              "with (n=12) and without (n=11) 2023-24",
              loc="left", fontsize=19.5)

# (d) per-event developing-phase total coupling contribution, sorted
def devmean(s, yv):
    tt = pd.date_range(pd.Timestamp(yv, 5, 1), periods=6, freq="MS")
    return float(s.reindex(tt).mean())
dvals = {yv: devmean(dC12, yv) for yv in YEARS12}
order = sorted(YEARS12, key=lambda yv: -dvals[yv])
dcols = ["#cb181d" if yv == 2023 else "#e08214" for yv in order]
axd.bar(np.arange(12), [dvals[yv] for yv in order], 0.62, color=dcols)
axd.axhline(0, color="0.3", lw=0.8)
axd.set_xticks(np.arange(12), [f"{yv}-{str(yv + 1)[2:]}" for yv in order],
               rotation=45, fontsize=13, ha="right")
for _t, yv in zip(axd.get_xticklabels(), order):
    if yv == 2023:
        _t.set_fontweight("bold")
        _t.set_color("#cb181d")
axd.set_ylabel("$\\Delta$ tropical-mean SST (K)")
axd.grid(axis="y", alpha=0.25, lw=0.5)
axd.set_axisbelow(True)
axd.set_title("(d) developing-phase coupling contribution\n"
              "BASE $-$ ($C_1$&$C_2$=0), May(0)-Oct(0) mean\n"
              "per event, sorted", loc="left", fontsize=19.5)
for yv in order:
    print(f"(d) {yv}: {dvals[yv]:+.4f} K")

# (e) heatmap spanning both columns: 6 rows (3 basins x {comp n=11, 2023-24})
ROWS = []
ROWLAB = []
for bn, s in BAS.items():
    ROWS.append(comp(s, YEARS12[:-1]))
    ROWLAB.append(f"{bn}\ncomp n=11")
    ROWS.append(aligned(s, 2023))
    ROWLAB.append(f"{bn}\n2023-24")
M = np.array(ROWS)
vmax = 0.85
pc = axe.pcolormesh(np.arange(NM + 1) - 0.5, np.arange(7) - 0.5, M,
                    cmap="RdBu_r", vmin=-vmax, vmax=vmax)
THR = 0.10
for rr in range(6):
    kpk = int(np.nanargmax(M[rr]))
    axe.scatter(kpk, rr, s=55, color="k", zorder=5)
    axe.annotate(f"{M[rr, kpk]:+.2f} K", xy=(kpk, rr), xytext=(6, 0),
                 textcoords="offset points", va="center", fontsize=14.5,
                 color="k")
    kon = next((k for k in range(NM - 2)
                if np.all(M[rr, k:k + 3] >= THR)), None)
    if kon is not None:
        axe.scatter(kon, rr, s=80, marker="v", facecolor="none",
                    edgecolor="k", lw=1.6, zorder=5)
    print(f"(e) {ROWLAB[rr].replace(chr(10), ' ')}: peak {LABS[kpk]} "
          f"{M[rr, kpk]:+.3f} K, onset "
          f"{LABS[kon] if kon is not None else 'none'}")
for yy in (1.5, 3.5):
    axe.axhline(yy, color="w", lw=2.5)
axe.axvline(int(np.nanargmax(comp(n34s, YEARS12[:-1]))), color="k", lw=1.0,
            ls=":")
axe.set_yticks(range(6), ROWLAB, fontsize=15.5)
axe.set_ylim(5.5, -0.5)
cb = plt.colorbar(pc, ax=axe, pad=0.012, aspect=18)
cb.set_label("basin-mean SST, 30S-30N sector (K)", fontsize=15.5)
cb.ax.tick_params(labelsize=13.5)
axe.set_title("(e) basin-mean SST, composite n=11 vs 2023-24\n"
              "dots, peak; triangles, onset (3 months $\\geq$ +0.1 K); "
              "dotted vline, comp Nino3.4 peak", loc="left", fontsize=19)
axe.grid(alpha=0.2, lw=0.5)

for ax in (axa, axb, axc, axe):
    ax.set_xlim(-0.6, NM - 0.4)
    ax.set_xticks(XD[::3], LABS[::3], rotation=45, fontsize=14)

fig.suptitle("The 2023-24 event versus the El Nino composite",
             fontsize=26, fontweight="bold", y=0.965)
out = os.path.join(FIGS, "FigS5_event_2023-24.png")
fig.savefig(out, dpi=300)
print("saved", out)
