"""
One Euro Filter (Casiez et al., CHI 2012) vectorizado para los 17 keypoints.

Uso:
    smoother = SkeletonSmoother()
    kpts_suaves = smoother(kpts, t)   # kpts (17, 3) en pixeles, t en segundos

Ajuste (procedimiento de los autores): beta = 0 y min_cutoff ~1 Hz; con el
cuerpo quieto baja min_cutoff hasta que no tiemble; luego muevete rapido y sube
beta hasta que no haya retraso. beta depende de la unidad: estos valores son
para pixeles de un cuadro de 1280x720.
"""
from __future__ import annotations

import math

import numpy as np


def _alpha(cutoff, dt):
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.005, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    def reset(self):
        self.x_prev = self.dx_prev = self.t_prev = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t_prev, 1e-6)
        dx = (x - self.x_prev) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        tau = 1.0 / (2 * np.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class SkeletonSmoother:
    """Suaviza (x, y) de 17 keypoints de UNA persona.

    - Un punto que pasa a no visible (nan) reinicia solo su propio filtro.
    - Si la persona desaparece mas de reset_after segundos, todo se reinicia.
    Para varias personas, crea un SkeletonSmoother por id de seguimiento.
    """

    def __init__(self, n_kpts=17, min_cutoff=1.0, beta=0.005, d_cutoff=1.0,
                 reset_after=0.5):
        self.filters = [OneEuroFilter(min_cutoff, beta, d_cutoff)
                        for _ in range(n_kpts)]
        self.reset_after = reset_after
        self.last_t = None

    def __call__(self, kpts: np.ndarray, t: float) -> np.ndarray:
        if self.last_t is not None and t - self.last_t > self.reset_after:
            for f in self.filters:
                f.reset()
        self.last_t = t
        out = kpts.copy()
        for i, f in enumerate(self.filters):
            if np.isnan(kpts[i, 0]):
                f.reset()
                continue
            out[i, :2] = f(kpts[i, :2], t)
        return out
