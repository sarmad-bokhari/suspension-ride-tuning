"""The design question: which spring and damper give the best ride, and what does that
cost in road holding and suspension travel?

Comfort is the ISO 2631-1 Wk-weighted RMS body acceleration; road holding is the RMS dynamic
tyre load as a fraction of static wheel load; travel must fit the available rattle space.
    python tuning_study.py                         (~10 s)
    python tuning_study.py --road "D (poor)" --speed 60
"""
import argparse, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ride import QuarterCar, ROAD_CLASSES, ride_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--road", default="C (average)", choices=list(ROAD_CLASSES))
ap.add_argument("--speed", type=float, default=80.0, help="km/h")
ap.add_argument("--min-body-freq", type=float, default=1.0,
                help="softest allowed spring, as body natural frequency in Hz (sets static sag)")
ap.add_argument("--travel-limit", type=float, default=25.0, help="max RMS suspension travel, mm")
args = ap.parse_args()
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 160, "figure.facecolor": "white"})
gd0 = ROAD_CLASSES[args.road]; V = args.speed / 3.6

KS = np.linspace(10e3, 40e3, 31)
CS = np.linspace(300, 6000, 58)
grid = {k: np.zeros((KS.size, CS.size)) for k in ("comfort", "grip", "travel_mm")}
for i, ks in enumerate(KS):
    for j, cs in enumerate(CS):
        m = ride_metrics(QuarterCar(ks=ks, cs=cs), gd0, V)
        for k in grid: grid[k][i, j] = m[k]
freq_body = np.array([QuarterCar(ks=k).natural_frequencies()[0] for k in KS])
ok = (grid["travel_mm"] <= args.travel_limit) & (freq_body[:, None] >= args.min_body_freq)
base = ride_metrics(QuarterCar(), gd0, V)
ic, jc = np.unravel_index(np.where(ok, grid["comfort"], np.inf).argmin(), ok.shape)
ig, jg = np.unravel_index(np.where(ok, grid["grip"], np.inf).argmin(), ok.shape)
def pick(i, j):
    return dict(ks_N_per_m=float(KS[i]), cs_Ns_per_m=float(CS[j]), comfort=float(grid["comfort"][i, j]),
                grip=float(grid["grip"][i, j]), travel_mm=float(grid["travel_mm"][i, j]),
                zeta=float(CS[j] / (2 * np.sqrt(KS[i] * 300))))
# balanced: best comfort with grip no worse than 10 % above its best feasible value
bal_mask = ok & (grid["grip"] <= 1.10 * grid["grip"][ig, jg])
ib, jb = np.unravel_index(np.where(bal_mask, grid["comfort"], np.inf).argmin(), ok.shape)
summary = dict(road=args.road, speed_kmh=args.speed, travel_limit_mm=args.travel_limit,
               min_body_freq_Hz=args.min_body_freq, softest_spring_N_per_m=float(KS[freq_body >= args.min_body_freq][0]),
               baseline=dict(ks_N_per_m=20e3, cs_Ns_per_m=1500, **{k: float(base[k]) for k in ("comfort", "grip", "travel_mm")}),
               best_comfort=pick(ic, jc), best_grip=pick(ig, jg), balanced=pick(ib, jb))
print(json.dumps(summary, indent=2))
tag = args.road.split()[0] + f"_{args.speed:g}kmh"
json.dump(summary, open(f"figures/tuning_{tag}.json", "w"), indent=2)

fig, axs = plt.subplots(1, 3, figsize=(13, 4))
for a, key, title, cmap in ((axs[0], "comfort", "Comfort: Wk-weighted RMS accel. (m/s²)", "viridis_r"),
                            (axs[1], "grip", "Road holding: RMS tyre load / static", "magma_r")):
    cf = a.contourf(CS, KS / 1e3, grid[key], 24, cmap=cmap)
    a.contour(CS, KS / 1e3, grid["travel_mm"], [args.travel_limit], colors="w", linewidths=1.5, linestyles="--")
    a.axhspan(KS[0] / 1e3, summary["softest_spring_N_per_m"] / 1e3, color="w", alpha=0.55, lw=0)
    fig.colorbar(cf, ax=a, shrink=0.85)
    a.plot(CS[jc], KS[ic] / 1e3, "o", mfc="none", mec="w", ms=10, mew=2)
    a.plot(CS[jg], KS[ig] / 1e3, "s", mfc="none", mec="w", ms=10, mew=2)
    a.plot(CS[jb], KS[ib] / 1e3, "*", color="w", ms=13)
    a.set_xlabel("Damper c (N·s/m)"); a.set_ylabel("Spring k (kN/m)"); a.set_title(title, fontsize=9.5)
axs[0].text(CS[-1] * 0.97, KS[0] / 1e3 + 1, "pale band: spring too soft; dashes: travel limit\n○ best comfort  □ best grip  ★ balanced",
            color="w", fontsize=7.5, ha="right")
a = axs[2]
for i, col in ((0, "#0b6e8a"), (10, "#7b8794"), (30, "#c2410c")):
    m = ok[i]
    a.plot(grid["grip"][i], grid["comfort"][i], color=col, lw=1, alpha=.35)
    a.plot(grid["grip"][i][m], grid["comfort"][i][m], color=col, lw=2.2, label=f"k = {KS[i]/1e3:.0f} kN/m")
a.plot(base["grip"], base["comfort"], "k^", ms=8, label="Baseline car")
a.plot(summary["balanced"]["grip"], summary["balanced"]["comfort"], "*", color="#c2410c", ms=14, label="Balanced tune")
a.set_xlabel("Road holding (lower is better)"); a.set_ylabel("Comfort (lower is better)")
a.set_title(f"Trade-off, class {args.road[0]} road at {args.speed:g} km/h"); a.grid(alpha=.4); a.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"figures/tuning_{tag}.png")
