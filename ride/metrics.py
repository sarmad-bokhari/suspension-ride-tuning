"""Ride metrics from the frequency-domain (random vibration) solution:
RMS of a response = sqrt( integral |H(f)|^2 S_road(f) df )."""
import numpy as np
from .road import temporal_psd
from .iso2631 import wk_weighting

F = np.logspace(np.log10(0.05), np.log10(80), 4000)


def _rms(h2, s):
    return float(np.sqrt(np.trapezoid(h2 * s, F)))


def ride_metrics(car, gd0, speed):
    """comfort: ISO 2631 Wk-weighted RMS body acceleration (m/s^2)
    grip: RMS dynamic tyre load / static wheel load (lower = better road holding)
    travel: RMS suspension travel (mm)"""
    S = temporal_psd(F, gd0, speed)
    H = car.frf(F)
    static = (car.ms + car.mu) * 9.81
    return dict(comfort=_rms(np.abs(H["body_acc"] * wk_weighting(F)) ** 2, S),
                body_acc_rms=_rms(np.abs(H["body_acc"]) ** 2, S),
                grip=_rms(np.abs(H["tyre_force"]) ** 2, S) / static,
                travel_mm=1e3 * _rms(np.abs(H["travel"]) ** 2, S))
