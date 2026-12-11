# -*- coding: utf-8 -*-
"""Two-dimensional periodic Gaussian beam-overlap exposure field (2D-EO)
evaluated via 32-order Gauss-Hermite quadrature.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.hermite import hermgauss
import pandas as pd

P_W = 5.3333
W0_UM = 4.0
GH_ORDER = 32
GH_NODES, _GH_W = hermgauss(GH_ORDER)
GH_WEIGHTS = _GH_W / np.sqrt(np.pi)
GH_WEIGHTS_2D = np.outer(GH_WEIGHTS, GH_WEIGHTS)


def _axis_sum(pitch: np.ndarray, w: float) -> np.ndarray:
    """Periodic Gaussian lattice sum evaluated at Gauss-Hermite quadrature nodes."""
    pitch = np.asarray(pitch, dtype=float)
    ratio = w / pitch
    x = w * GH_NODES / np.sqrt(2.0)
    result = np.empty((len(pitch), GH_ORDER))

    sparse = ratio < 0.35
    if sparse.any():
        p = pitch[sparse, None]
        remainder = (x[None, :] + 0.5 * p) % p - 0.5 * p
        offsets = np.arange(-2, 3)
        result[sparse] = np.exp(
            -2.0 * (remainder[..., None] - p[..., None] * offsets) ** 2 / w**2
        ).sum(axis=-1)

    dense = ~sparse
    if dense.any():
        p = pitch[dense]
        r = ratio[dense]
        k_max = int(np.ceil(np.sqrt(64.0) / (np.pi * r.min())))
        k = np.arange(1, k_max + 1)
        amplitudes = np.exp(-0.5 * (np.pi * r[:, None] * k[None, :]) ** 2)
        phase = 2.0 * np.pi * x[None, :, None] * k[None, None, :] / p[:, None, None]
        result[dense] = np.sqrt(np.pi / 2.0) * r[:, None] * (
            1.0 + 2.0 * (amplitudes[:, None, :] * np.cos(phase)).sum(axis=-1)
        )
    return result


def periodic_field(df: pd.DataFrame, power_W: float = P_W, w_um: float = W0_UM) -> np.ndarray:
    """Compute the 2D periodic cumulative Gaussian raster exposure field."""
    f_kHz = df["f_kHz"].to_numpy(float)
    v_mm_s = df["v_mm_s"].to_numpy(float)
    h_um = df["h_um"].to_numpy(float)
    n_pass = df["N"].to_numpy(int)
    dx_um = v_mm_s / f_kHz
    phi0 = 2.0 * power_W * 1e5 / (np.pi * w_um**2 * f_kHz)
    sx = _axis_sum(dx_um, w_um)
    sy = _axis_sum(h_um, w_um)
    return n_pass[:, None, None] * phi0[:, None, None] * sx[:, :, None] * sy[:, None, :]
