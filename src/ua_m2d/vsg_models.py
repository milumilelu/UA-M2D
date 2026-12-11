# -*- coding: utf-8 -*-
"""Core design container, sparse Nystrom RBF-GP surrogate, analytical laser
closures, and MLP ensemble member used by UA-M2D.
"""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import least_squares, minimize
from scipy.spatial.distance import cdist
from scipy.stats import qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

LGBMRegressor = None


def sobol(d: int, exponent: int, seed: int) -> np.ndarray:
    """Scrambled Sobol low-discrepancy design of size 2**exponent in [0, 1]^d."""
    return qmc.Sobol(d, scramble=True, seed=seed).random_base2(exponent)


def kernel(x: np.ndarray, z: np.ndarray, length: np.ndarray, amplitude: float = 1.0) -> np.ndarray:
    """Anisotropic squared-exponential (ARD-RBF) kernel."""
    return amplitude * np.exp(-0.5 * cdist(x / length, z / length, "sqeuclidean"))


def group_weights(g: np.ndarray) -> np.ndarray:
    """Condition-balanced observation weights (equal total mass per unique group)."""
    _, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv]
    return w / w.mean()


class GP:
    """Nystrom ARD-RBF Gaussian process supporting weighted virtual data and mean offsets."""

    def __init__(self, x: np.ndarray, y: np.ndarray, seed: int):
        self.offset = y.mean()
        self.scale = max(y.std(), 1e-6)
        normalized = (y - self.offset) / self.scale
        d = x.shape[1]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp = GaussianProcessRegressor(
                kernel=(
                    ConstantKernel(1.0, (0.03, 20.0))
                    * RBF(np.full(d, 0.32), (0.055, 3.0))
                    + WhiteKernel(0.06, (0.005, 0.65))
                ),
                alpha=1e-8,
            ).fit(x, normalized)

        self.length = gp.kernel_.k1.k2.length_scale
        self.amplitude = float(gp.kernel_.k1.k1.constant_value)
        self.noise = float(gp.kernel_.k2.noise_level)
        self.inducing = np.linspace(0, 1, 64)[:, None] if d == 1 else sobol(d, 7, seed)
        kzz = kernel(self.inducing, self.inducing, self.length, self.amplitude)
        self.chol = cholesky(kzz + 1e-8 * np.eye(len(kzz)), lower=True)
        self.x = x
        self.y = normalized
        self.phi = self.features(x)
        self.base_precision = np.eye(len(kzz)) + (self.phi.T @ self.phi) / self.noise
        self.base_linear = (self.phi.T @ self.y) / self.noise
        self.base = self.posterior()

    def features(self, x: np.ndarray) -> np.ndarray:
        k = kernel(self.inducing, x, self.length, self.amplitude)
        return np.ascontiguousarray(solve_triangular(self.chol, k, lower=True).T)

    def posterior(
        self,
        vx: np.ndarray | None = None,
        vy: np.ndarray | None = None,
        weight: np.ndarray | float | None = None,
        pairs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        strength: float = 0.0,
        offset=None,
        gain: float = 1.0,
    ):
        p = self.base_precision.copy()
        b = self.base_linear.copy()
        if offset is not None:
            baseline = (offset(self.x) - self.offset) / self.scale
            b = (self.phi.T @ (self.y - baseline)) / (self.noise * gain)

        if vx is not None and len(vx):
            vp = self.features(vx)
            target = (vy - self.offset) / self.scale
            precision = len(self.x) * weight / self.noise
            weighted = vp.T * precision
            p += weighted @ vp
            b += weighted @ target

        decomposition = cho_factor(p)
        beta = cho_solve(decomposition, b)

        if pairs is not None and len(pairs[0]):
            a, z, sign = pairs
            diff = sign[:, None] * (self.features(z) - self.features(a))
            w = len(self.x) * strength / (len(a) * self.noise)

            def objective(coefs):
                negative = np.minimum(diff @ coefs, 0.0)
                pc = p @ coefs
                val = 0.5 * (coefs @ pc) - (b @ coefs) + 0.5 * w * (negative @ negative)
                grad = pc - b + w * (diff.T @ negative)
                return val, grad

            beta = minimize(
                objective, beta, jac=True, method="L-BFGS-B",
                options={"maxiter": 240, "maxcor": 15},
            ).x
            active = diff[diff @ beta < 0]
            decomposition = cho_factor(p + w * (active.T @ active))

        def predict(x: np.ndarray, latent: bool = False):
            ph = self.features(x)
            if offset is None:
                mean = self.offset + self.scale * (ph @ beta)
            else:
                mean = offset(x) + self.scale * gain * (ph @ beta)
            covered = np.sum(ph * cho_solve(decomposition, ph.T).T, axis=1)
            remainder = np.maximum(self.amplitude - np.sum(ph ** 2, axis=1), 0.0)
            sd = self.scale * abs(gain) * np.sqrt(
                np.maximum(covered + remainder + (0.0 if latent else self.noise), 1e-12)
            )
            return mean, sd

        return predict


def laser_response(x: np.ndarray, fluor, params, complex_model: bool) -> np.ndarray:
    """Reduced-order 0D Beer-Lambert (2-param) or 6-param incubation/saturation laser closure."""
    fluence, h, v, n, repetition = fluor(x)
    a, threshold = params[:2]
    nominal = np.log(np.maximum(fluence / threshold, 1.0))
    if not complex_model:
        return a * nominal * (repetition / v / h) * n

    incubation, length, middle, width = params[2:]
    effective = threshold * (1.0 - incubation * (1.0 - np.exp(-n / length)))
    saturation = n - width * (
        np.logaddexp(0.0, (n - middle) / width) - np.logaddexp(0.0, -middle / width)
    )
    return a * np.log(np.maximum(fluence / effective, 1.0)) * (repetition / v / h) * saturation


@dataclass
class Design:
    """Specification of a synthetic or physical process-modeling task."""
    name: str
    d: int
    f: object
    kind: str
    fluor: object = None
    noise: float = 0.0
    signs: tuple = ()
    threshold: float | None = None
    pass_step: float = 0.07


def fit_mechanism(design: Design, x: np.ndarray, y: np.ndarray, g: np.ndarray,
                  gp: GP, grid: np.ndarray, level: str):
    """Two-stage decoupled calibration of an analytical physical closure."""
    dense_mean, dense_sd = gp.base(grid, latent=True)
    use = dense_sd <= np.quantile(dense_sd, 0.3)
    z, zmean = grid[use], dense_mean[use]
    scaled = 1.0 / np.maximum(dense_sd[use], gp.scale * 0.05)
    w = group_weights(g)
    task = design.kind

    if task == "simple_machine":
        transform = lambda q: 0.2 + 5.8 * q[:, 0]
        basis = lambda q: transform(q) + (0.0 if level == "L4" else 0.55) * (transform(q) ** 2)
        coef = np.dot(zmean * scaled, basis(z) * scaled) / np.dot(basis(z) * scaled, basis(z) * scaled)
        theta = np.array([coef])
        raw = lambda q: coef * basis(q)
    elif task == "forrester":
        def raw(q):
            t = q[:, 0]
            if design.name == "1B-linear":
                return 0.5 * design.f(q) + 10.0 * (t - 0.5) - 5.0 + (0.0 if level == "L4" else 20.0 * (t ** 3))
            return np.sin(8.0 * np.pi * t) + (0.0 if level == "L4" else 2.0 * t)
        theta = np.array([])
    else:
        fluence = design.fluor(z)[0]
        lo = max(0.06 * np.min(fluence), 1e-6)
        hi = max(0.88 * np.quantile(fluence, 0.6), lo * 1.05)
        t0 = np.sqrt(lo * hi)
        term = lambda q, p: laser_response(q, design.fluor, p, level == "L5")
        unit = term(z, [1.0, t0, 0.32, 5.0, 12.0, 3.0])
        a0 = max(np.dot(unit, np.maximum(zmean, 0.0)) / max(unit @ unit, 1e-12), 1e-5)
        if level == "L4":
            x0, lower, upper = [a0, t0], [0.0, lo], [a0 * 60.0 + 1.0, hi]
        else:
            x0 = [a0, t0, 0.32, 5.0, 12.0, 3.0]
            lower = [0.0, lo, 0.01, 0.4, 1.0, 0.3]
            upper = [a0 * 60.0 + 1.0, hi, 0.8, 45.0, 42.0, 15.0]
        fit = least_squares(
            lambda p: (term(z, p) - zmean) * scaled,
            x0, bounds=(lower, upper), max_nfev=140, ftol=3e-5,
        )
        theta = fit.x
        raw = lambda q: term(q, theta)

    raw_x = raw(x)
    affine = np.linalg.lstsq(
        np.column_stack((raw_x, np.ones(len(x)))) * np.sqrt(w)[:, None],
        y * np.sqrt(w),
        rcond=None,
    )[0]
    predict = lambda q: affine[0] * raw(q) + affine[1]
    residual = y - predict(x)
    tau2 = float(np.average(residual ** 2, weights=w))
    return predict, theta, tau2


def generate(design: Design, x: np.ndarray, y: np.ndarray, g: np.ndarray,
             gp: GP, candidates: np.ndarray, level: str,
             pool: np.ndarray | None = None, gap_cut: float | None = None) -> dict:
    """Candidate virtual sample pool generator (used by diagnostic and baseline scripts)."""
    grid = candidates[:768] if pool is None else pool
    predict, theta, tau2 = fit_mechanism(design, x, y, g, gp, grid, level)
    _, sd = gp.base(candidates, latent=True)
    variance = sd ** 2
    if gap_cut is None:
        gap_cut = np.min(variance) + 0.43 * np.ptp(variance)
    gap = variance > gap_cut
    dark = predict(candidates)
    xy = np.column_stack((x, (y - gp.offset) / gp.scale))
    pseudo = np.column_stack((candidates, (dark - gp.offset) / gp.scale))
    center = xy.mean(axis=0)
    scatter = np.sum((xy - center) ** 2) / len(x)
    distant = np.sum((pseudo - center) ** 2, axis=1) > 0.05 * scatter
    admissible = dark >= 0 if design.kind == "laser" else np.ones(len(dark), dtype=bool)
    eligible = gap & distant & admissible
    trust = variance / (variance + tau2 + (0.05 * gp.scale) ** 2)
    return dict(
        x=candidates[eligible], y=dark[eligible], w=trust[eligible],
        g=predict, theta=theta, tau2=tau2, gap=gap, gap_cut=gap_cut,
        distant=distant, admissible=admissible, trust=trust,
        variance=variance, labels=dark,
    )


def mlp_member(x: np.ndarray, y: np.ndarray, w: np.ndarray, gp: GP,
               rng: np.random.Generator, hints=None, strength: float = 0.0):
    """Single two-hidden-layer tanh MLP member trained via L-BFGS-B for the MLP-5 ensemble."""
    d, h = x.shape[1], 18
    xx = (x - 0.5) * 2.0
    yy = (y - gp.offset) / gp.scale
    sizes = (d * h, h, h * h, h, h, 1)
    cuts = np.cumsum(sizes[:-1])
    start = np.concatenate((
        rng.normal(0, np.sqrt(1.0 / d), d * h), np.zeros(h),
        rng.normal(0, np.sqrt(1.0 / h), h * h), np.zeros(h),
        rng.normal(0, np.sqrt(1.0 / h), h), [0.0],
    ))
    target_count = len(x)
    nh, sign = 0, None
    if hints is not None:
        a, b, sign = hints
        xx = np.vstack((xx, (a - 0.5) * 2.0, (b - 0.5) * 2.0))
        nh = len(a)

    def forward(z, p):
        w1, b1, w2, b2, w3, b3 = np.split(p, cuts)
        w1 = w1.reshape(d, h)
        w2 = w2.reshape(h, h)
        a1 = np.tanh(z @ w1 + b1)
        a2 = np.tanh(a1 @ w2 + b2)
        return a2 @ w3 + b3, a1, a2, w2, w3

    def objective(p):
        f, a1, a2, w2, w3 = forward(xx, p)
        r = f[:target_count] - yy
        val = np.dot(w * r, r)
        g = np.zeros(len(xx))
        g[:target_count] = 2.0 * w * r
        if hints is not None:
            v = np.minimum(sign * (f[target_count + nh:] - f[target_count:target_count + nh]), 0.0)
            val += strength * np.mean(v ** 2)
            gd = (2.0 * strength / nh) * v * sign
            g[target_count + nh:] = gd
            g[target_count:target_count + nh] = -gd
        g2 = (g[:, None] * w3) * (1.0 - a2 ** 2)
        g1 = (g2 @ w2.T) * (1.0 - a1 ** 2)
        grad = np.concatenate((
            (xx.T @ g1).ravel(), g1.sum(axis=0),
            (a1.T @ g2).ravel(), g2.sum(axis=0),
            a2.T @ g, [g.sum()],
        ))
        return val + 0.00045 * (p @ p), grad + 0.0009 * p

    theta = minimize(
        objective, start, jac=True, method="L-BFGS-B",
        options={"maxiter": 110, "ftol": 2e-6},
    ).x
    return lambda z: forward((z - 0.5) * 2.0, theta)[0] * gp.scale + gp.offset
