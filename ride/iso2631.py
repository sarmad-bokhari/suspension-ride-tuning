"""ISO 2631-1 (1997) frequency weighting Wk for vertical whole-body vibration (seated),
built from the standard's band-limiting, acceleration-velocity transition and upward-step
filters."""
import numpy as np

_P = dict(f1=0.4, f2=100.0, f3=12.5, f4=12.5, Q4=0.63, f5=2.37, Q5=0.91, f6=3.35, Q6=0.91)


def wk_weighting(f):
    s = 2j * np.pi * np.asarray(f, float)
    w = {k: 2 * np.pi * v for k, v in _P.items() if k.startswith("f")}
    p = _P
    hh = 1 / (1 + np.sqrt(2) * w["f1"] / s + (w["f1"] / s) ** 2)          # high-pass
    hl = 1 / (1 + np.sqrt(2) * s / w["f2"] + (s / w["f2"]) ** 2)          # low-pass
    ht = (1 + s / w["f3"]) / (1 + s / (p["Q4"] * w["f4"]) + (s / w["f4"]) ** 2)
    hs = (1 + s / (p["Q5"] * w["f5"]) + (s / w["f5"]) ** 2) / (1 + s / (p["Q6"] * w["f6"]) + (s / w["f6"]) ** 2) \
        * (w["f5"] / w["f6"]) ** 2
    return np.abs(hh * hl * ht * hs)
