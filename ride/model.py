"""Linear 2-DOF quarter-car model.

    ms xs'' = -ks (xs - xu) - cs (xs' - xu')
    mu xu'' =  ks (xs - xu) + cs (xs' - xu') - kt (xu - zr)
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh


@dataclass
class QuarterCar:
    ms: float = 300.0      # sprung mass (quarter of the body), kg
    mu: float = 40.0       # unsprung mass (wheel, hub, brake), kg
    ks: float = 20e3       # suspension spring, N/m
    cs: float = 1500.0     # damper, N s/m
    kt: float = 200e3      # tyre vertical stiffness, N/m

    def natural_frequencies(self):
        M = np.diag([self.ms, self.mu]); K = np.array([[self.ks, -self.ks], [-self.ks, self.ks + self.kt]])
        return np.sqrt(eigh(K, M, eigvals_only=True)) / (2 * np.pi)

    def approx_frequencies(self):
        """Textbook decoupled estimates: body on (ks in series with kt), wheel on (ks + kt)."""
        k_ride = self.ks * self.kt / (self.ks + self.kt)
        return np.array([np.sqrt(k_ride / self.ms), np.sqrt((self.ks + self.kt) / self.mu)]) / (2 * np.pi)

    def damping_ratio_body(self):
        return self.cs / (2 * np.sqrt(self.ks * self.ms))

    def frf(self, f):
        """Complex responses per unit road displacement at frequency f (Hz).
        Returns dict: body_acc (m/s^2 per m), travel (m/m), tyre_force (N/m)."""
        w = 2 * np.pi * np.asarray(f, float); s = 1j * w
        a11 = self.ms * s**2 + self.cs * s + self.ks
        a12 = -(self.cs * s + self.ks)
        a22 = self.mu * s**2 + self.cs * s + self.ks + self.kt
        det = a11 * a22 - a12**2
        xs = -a12 * self.kt / det
        xu = a11 * self.kt / det
        return dict(body_acc=s**2 * xs, travel=xs - xu, tyre_force=self.kt * (xu - 1.0), xs=xs, xu=xu)

    def rhs(self, t, y, zr):
        xs, xu, vs, vu = y; z = zr(t)
        fs = self.ks * (xs - xu) + self.cs * (vs - vu)
        return [vs, vu, -fs / self.ms, (fs - self.kt * (xu - z)) / self.mu]
