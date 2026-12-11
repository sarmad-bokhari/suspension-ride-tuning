"""Random road profiles to ISO 8608.

Displacement PSD:  Gd(n) = Gd(n0) (n / n0)^-2,  n in cycles/m, n0 = 0.1 cycles/m.
Gd(n0) in 1e-6 m^3 (geometric mean of each class).
"""
import numpy as np

N0 = 0.1
ROAD_CLASSES = {"A (very good)": 16e-6, "B (good)": 64e-6, "C (average)": 256e-6, "D (poor)": 1024e-6}


def iso8608_psd(n, gd0):
    return gd0 * (np.asarray(n) / N0) ** -2


def temporal_psd(f, gd0, speed):
    """One-sided road displacement PSD in time (m^2/Hz) at vehicle speed (m/s)."""
    return iso8608_psd(np.asarray(f) / speed, gd0) / speed


def synth_road(gd0, length=1000.0, dx=0.05, n_min=0.011, n_max=2.83, seed=0):
    """Road height profile by summing cosines with random phases (standard ISO 8608 method).
    Returns x (m) and z (m)."""
    rng = np.random.default_rng(seed)
    x = np.arange(0, length, dx)
    dn = 1.0 / length
    n = np.arange(n_min, n_max, dn)
    amp = np.sqrt(2 * iso8608_psd(n, gd0) * dn)
    phase = rng.uniform(0, 2 * np.pi, n.size)
    z = np.zeros_like(x)
    for chunk in range(0, n.size, 500):        # keeps memory small
        sl = slice(chunk, chunk + 500)
        z += (amp[sl, None] * np.cos(2 * np.pi * n[sl, None] * x[None, :] + phase[sl, None])).sum(0)
    return x, z
