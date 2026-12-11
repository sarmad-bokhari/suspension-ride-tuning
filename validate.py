"""Three independent checks:
  1. eigen-solver natural frequencies vs decoupled hand calculation
  2. synthesised road profile has the ISO 8608 target PSD (Welch estimate)
  3. RMS responses from a time-domain simulation on that road equal the
     frequency-domain (random vibration) result
    python validate.py      (~20 s)
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
from ride import QuarterCar, synth_road, iso8608_psd, ROAD_CLASSES, wk_weighting
from ride.road import temporal_psd

plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 160, "figure.facecolor": "white"})
BLUE, ORANGE = "#0b6e8a", "#c2410c"
car = QuarterCar(); gd0 = ROAD_CLASSES["C (average)"]; V = 80 / 3.6
out = {"natural_frequencies_Hz": car.natural_frequencies().round(4).tolist(),
       "hand_calculation_Hz": car.approx_frequencies().round(4).tolist()}

# 2. road synthesis
x, z = synth_road(gd0, length=4000.0, dx=0.05, seed=1)
n_w, G_w = signal.welch(z, fs=1 / 0.05, nperseg=8192)

# 3. time domain on that road (linear state space, exact zero-order-hold steps)
A = np.array([[0, 0, 1, 0], [0, 0, 0, 1],
              [-car.ks / car.ms, car.ks / car.ms, -car.cs / car.ms, car.cs / car.ms],
              [car.ks / car.mu, -(car.ks + car.kt) / car.mu, car.cs / car.mu, -car.cs / car.mu]])
Bm = np.array([[0], [0], [0], [car.kt / car.mu]])
C = np.array([A[2], [1, -1, 0, 0], [0, -car.kt, 0, 0]]); D = np.array([[0], [0], [car.kt]])
t = x / V
_, y, _ = signal.lsim(signal.StateSpace(A, Bm, C, D), z, t)
skip = t > 5.0                       # drop start-up transient
td = dict(body_acc=y[skip, 0].std(), travel=y[skip, 1].std(), tyre_force=y[skip, 2].std())

# frequency domain over the same band the road contains
f = np.linspace(0.011 * V, 2.83 * V, 20000)
H = car.frf(f); S = temporal_psd(f, gd0, V)
fd = {k: float(np.sqrt(np.trapezoid(np.abs(H[k]) ** 2 * S, f))) for k in td}
out["rms_check_class_C_80kmh"] = {k: dict(time_domain=round(float(td[k]), 5), frequency_domain=round(fd[k], 5),
                                          diff_pct=round(100 * (td[k] - fd[k]) / fd[k], 2)) for k in td}
print(json.dumps(out, indent=2))
json.dump(out, open("figures/validation.json", "w"), indent=2)

fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
a = axs[0]; ff = np.logspace(-1, 1.7, 500)
for cs, col in ((500, "#9aa5b1"), (1500, BLUE), (4000, ORANGE)):
    c = QuarterCar(cs=cs); a.loglog(ff, np.abs(c.frf(ff)["xs"]), color=col, lw=1.6, label=f"c = {cs} N·s/m")
for fn in car.natural_frequencies(): a.axvline(fn, ls=":", color="#7b8794")
a.set_xlabel("Frequency (Hz)"); a.set_ylabel("Body / road displacement"); a.set_title("Transmissibility and modes"); a.grid(alpha=.4, which="both"); a.legend(frameon=False, fontsize=8)
a = axs[1]
a.loglog(n_w[1:], G_w[1:], color=BLUE, lw=1, label="Synthesised road (Welch)")
nn = np.logspace(-2, 0.45, 50); a.loglog(nn, iso8608_psd(nn, gd0), "--", color=ORANGE, lw=2, label="ISO 8608 class C")
a.set_xlim(0.01, 3); a.set_xlabel("Spatial frequency (cycles/m)"); a.set_ylabel("Gd (m³)"); a.set_title("Road profile PSD"); a.grid(alpha=.4, which="both"); a.legend(frameon=False, fontsize=8)
a = axs[2]; keys = ["body_acc", "travel", "tyre_force"]; labels = ["Body accel.", "Susp. travel", "Tyre force"]
xx = np.arange(3)
a.bar(xx - 0.18, [1.0] * 3, 0.36, color=ORANGE, label="Frequency domain")
a.bar(xx + 0.18, [td[k] / fd[k] for k in keys], 0.36, color=BLUE, label="Time domain")
for i, k in enumerate(keys): a.text(i + 0.18, td[k] / fd[k] + 0.02, f"{100*(td[k]-fd[k])/fd[k]:+.1f}%", ha="center", fontsize=8)
a.set_xticks(xx, labels); a.set_ylim(0, 1.25); a.set_ylabel("RMS (normalised)"); a.set_title("Two methods, same answer"); a.legend(frameon=False, fontsize=8, loc="lower center")
fig.tight_layout(); fig.savefig("figures/validation.png")
