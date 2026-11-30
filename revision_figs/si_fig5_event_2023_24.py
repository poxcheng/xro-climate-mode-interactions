# Supplementary Fig. 5, final. The 2023-24 event versus the El Nino composite. Five panels on a 3x2 grid.
# (a) obs tropical-mean SST + Nino3.4 curves, 2023-24 / comp n=11 / comp n=12
# (b) same for tropical-mean LTT
# (c) composite coupling contribution bars, n=11 vs n=12
# (d) per-event scatter, Nino3.4 peak vs tropical-mean SST peak,
#     colored by tropical-mean LTT peak, 2023 year label in bold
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

# (c) monthly bars: composite coupling contributions, n=11 vs n=12
W = 0.2
BARSETS = [("modes$\\rightarrow$ENSO, n=11", dC1, YEARS12[:-1], "#e15759", -1.5),
           ("modes$\\rightarrow$ENSO, n=12", dC1, YEARS12, "#f2b0ae", -0.5),
           ("ENSO$\\rightarrow$modes, n=11", dC2, YEARS12[:-1], "#2a7f78", 0.5),
           ("ENSO$\\rightarrow$modes, n=12", dC2, YEARS12, "#a8d4d0", 1.5)]
dmax = 0.0
for lab, dat, yrs, col, off in BARSETS:
    axc.bar(XD + off * W, comp(dat, yrs), W, color=col, label=lab)
for dat in (dC1, dC2):
    dmax = max(dmax, np.nanmax(np.abs(comp(dat, YEARS12[:-1]) -
                                      comp(dat, YEARS12))))
print(f"(c) max |n=11 - n=12| coupling contribution: {dmax:.4f} K")
axc.axhline(0, color="0.3", lw=0.8)
kvl = int(np.nanargmax(comp(n34s, YEARS12)))
axc.axvline(kvl, color="0.4", lw=1.0, ls=":")
axc.set_ylabel("$\\Delta$ tropical-mean SST (K)")
axc.legend(fontsize=14.5, loc="upper left", ncol=2, framealpha=0.9,
           columnspacing=1.0, labelspacing=0.35, handlelength=1.6)
axc.set_ylim(top=0.112)
axc.grid(axis="y", alpha=0.25, lw=0.5)
axc.set_axisbelow(True)
axc.set_title("(c) composite coupling contributions\n"
              "BASE $-$ ($C_1$=0) and BASE $-$ ($C_2$=0)\n"
              "with (n=12) and without (n=11) 2023-24",
              loc="left", fontsize=19.5)

# (d) per-event scatter, Nino3.4 peak vs tropical-mean SST peak,
#     colored by tropical-mean LTT peak
pk = {v: {yv: float(np.nanmax(aligned(s, yv))) for yv in YEARS12}
      for v, s in [("n34", n34s), ("SST", sst_obs), ("LTT", ltt_obs)]}
x = np.array([pk["n34"][y] for y in YEARS12[:-1]])
y = np.array([pk["SST"][y] for y in YEARS12[:-1]])
c = np.array([pk["LTT"][y] for y in YEARS12[:-1]])
x23, y23, c23 = pk["n34"][2023], pk["SST"][2023], pk["LTT"][2023]
r = np.corrcoef(x, y)[0, 1]
b, a = np.polyfit(x, y, 1)
xx = np.linspace(0.5, 2.9, 10)
axd.plot(xx, a + b * xx, color="0.55", lw=1.2, ls="--", zorder=1)
CKW = dict(cmap="viridis", vmin=0.0, vmax=0.56)
sc = axd.scatter(x, y, s=70, c=c, edgecolor="0.25", lw=0.6, zorder=3, **CKW)
axd.scatter([x23], [y23], s=70, c=[c23], edgecolor="0.25", lw=0.6,
            zorder=3, **CKW)
for yv in YEARS12:
    axd.annotate(str(yv), (pk["n34"][yv], pk["SST"][yv]),
                 xytext=(5, 4),
                 textcoords="offset points", fontsize=13, color="0.35",
                 fontweight="bold" if yv == 2023 else "normal")
res = y - (a + b * x)
dep = y23 - (a + b * x23)
sig = res.std(ddof=1)
axd.annotate(f"r = {r:.2f} (n=11)\n2023-24 departure "
             f"{dep:+.2f} K ({dep / sig:.1f}$\\sigma$)",
             xy=(0.97, 0.03), xycoords="axes fraction", va="bottom",
             ha="right", fontsize=15.5, color="0.25")
cbf = plt.colorbar(sc, ax=axd, pad=0.015, aspect=24)
cbf.set_label("tropical-mean LTT peak (K)", fontsize=15.5)
cbf.ax.tick_params(labelsize=13.5)
axd.set_ylim(top=0.56)
axd.set_xlabel("Nino3.4 peak (K)")
axd.set_ylabel("tropical-mean SST peak (K)")
axd.grid(alpha=0.25, lw=0.5)
axd.set_axisbelow(True)
axd.set_title("(d) per-event peaks, Nino3.4 vs SST\n"
              "color, tropical-mean LTT peak\n"
              "dashed line, fit to the other 11 events",
              loc="left", fontsize=19.5)
print(f"(d) SST: r={r:.3f}, 2023 departure {dep:+.3f} K "
      f"({dep / sig:.1f} sigma)")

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
