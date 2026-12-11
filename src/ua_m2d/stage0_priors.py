"""Fold-local mechanism contexts for the Stage 0v3 verification gate."""

import sys as _sys
from pathlib import Path as _Path
_PKG_DIR = str(_Path(__file__).resolve().parent)
if _PKG_DIR not in _sys.path:
    _sys.path.insert(0, _PKG_DIR)
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from experiment_models import GP, bootstrap_calibration, calibrate, group_weights, lbo


@dataclass(frozen=True)
class MechanismContext:
    x: np.ndarray
    y: np.ndarray
    trust: np.ndarray
    discrepancy_var: np.ndarray
    noise_var: float


def _fit_discrepancy(design, x, residual, groups, noise_var):
    if design.f is None:
        # Real residuals are averaged over the complete condition, including its slots.
        _, codes, counts = np.unique(groups, return_inverse=True, return_counts=True)
        x = np.column_stack([
            np.bincount(codes, weights=coordinate) / counts for coordinate in x.T
        ])
        residual = np.bincount(codes, weights=residual) / counts
        scale = max(residual.std(), 1e-6)
        noise_floor = np.clip(noise_var / scale**2, 1e-3, 1.0)
        alpha = np.maximum(noise_floor / counts, 1e-6)
    else:
        scale = max(residual.std(), 1e-6)
        noise_floor = np.clip(noise_var / scale**2, 1e-3, 1.0)
        alpha = 1e-6
    kernel = ConstantKernel(1.0, (0.05, 5.0)) * Matern(
        length_scale=np.full(x.shape[1], 0.8),
        length_scale_bounds=(0.50, 5.0),
        nu=2.5,
    ) + WhiteKernel(noise_floor, (max(0.5 * noise_floor, 1e-4), 1.5))
    model = GaussianProcessRegressor(kernel=kernel, alpha=alpha, normalize_y=False)
    return model.fit(x, residual / scale), scale


def _latent_discrepancy(model, scale, query):
    # WhiteKernel and alpha enter the training Cholesky only.
    latent_kernel = model.kernel_.k1
    cross = latent_kernel(query, model.X_train_)
    projected = solve_triangular(model.L_, cross.T, lower=True)
    variance = latent_kernel.diag(query) - np.sum(projected**2, axis=0)
    return scale * (cross @ model.alpha_), scale**2 * np.maximum(variance, 0.0)


def _physical_labels(design, x, y):
    if design.threshold is not None:
        fluence = design.fluor(x)[0]
        y = np.where(fluence <= design.threshold, 0.0, y)
    if design.kind == "laser":
        y = np.maximum(y, 0.0)
    return y


def _held_losses(fold, grid, level):
    x, y, groups = fold.x, fold.y, fold.groups
    if fold.folds is None:
        fold.folds = [
            (train, held, GP(x[train], y[train], fold.seed))
            for train, held in lbo(x, groups, fold.seed)
        ]
    raw_errors = np.empty(len(y))
    anchored_errors = np.empty(len(y))
    for train, held, probe in fold.folds:
        xt, yt, gt = x[train], y[train], groups[train]
        mechanism = calibrate(fold.design, probe, xt, yt, gt, grid, level)
        bias, scale = _fit_discrepancy(
            fold.design, xt, yt - mechanism(xt), gt, probe.noise * probe.scale**2
        )
        raw_mean = mechanism(x[held])
        anchored_mean = _physical_labels(
            fold.design, x[held], raw_mean + scale * bias.predict(x[held])
        )
        raw_errors[held] = (raw_mean - y[held])**2
        anchored_errors[held] = (anchored_mean - y[held])**2
    weights = group_weights(groups)
    return np.average(raw_errors, weights=weights), np.average(anchored_errors, weights=weights)


def _maximin(candidates, train_distance, weights):
    min_dist = train_distance.copy()
    selected = np.empty(min(100, len(candidates)), dtype=int)
    for step in range(len(selected)):
        scores = weights * min_dist
        scores[selected[:step]] = -np.inf
        index = int(np.argmax(scores))
        selected[step] = index
        distance = np.linalg.norm(candidates - candidates[index], axis=1)
        np.minimum(min_dist, distance, out=min_dist)
    return selected


def build_contexts(fold, level):
    """Return the calibrated mechanism and both spatially filled contexts."""
    x, y, groups = fold.x, fold.y, fold.groups
    gp, design = fold.gp, fold.design
    candidates = fold.candidates
    grid = candidates[:768]
    mechanism = calibrate(design, gp, x, y, groups, grid, level)
    residual = y - mechanism(x)
    noise_var = gp.noise * gp.scale**2
    bias, scale = _fit_discrepancy(design, x, residual, groups, noise_var)
    raw_lbo, anchored_lbo = _held_losses(fold, grid, level)
    raw_train = np.average(residual**2, weights=group_weights(groups))
    raw_structure = max(raw_lbo - noise_var, raw_train - noise_var, 0.0)
    anchored_structure = max(anchored_lbo - noise_var, 0.0)

    bias_mean, bias_var = _latent_discrepancy(
        bias, scale, np.vstack((candidates, fold.query))
    )
    candidate_count = len(candidates)
    noise_floor = 0.05 * noise_var
    raw_discrepancy = raw_structure + noise_floor
    anchored_discrepancy = anchored_structure + bias_var + noise_floor

    candidate_epi = fold.epi_gap
    train_distance = cdist(candidates, x).min(axis=1)
    raw_indices = _maximin(
        candidates, train_distance, candidate_epi / (candidate_epi + raw_discrepancy)
    )
    anchored_indices = _maximin(
        candidates, train_distance,
        candidate_epi / (candidate_epi + anchored_discrepancy[:candidate_count]),
    )
    raw_x = candidates[raw_indices]
    anchored_x = candidates[anchored_indices]
    cal_points = np.vstack((raw_x, anchored_x, fold.query))
    cal = bootstrap_calibration(design, gp, x, y, groups, grid, cal_points, level, fold.seed)
    query_cal = cal[len(raw_x) + len(anchored_x):]

    def context(virtual_x, labels, query_var):
        trust = fold.epi_query / (fold.epi_query + query_var)
        return MechanismContext(virtual_x, labels, trust, query_var, noise_var)

    anchored_labels = _physical_labels(
        design, anchored_x, mechanism(anchored_x) + bias_mean[anchored_indices]
    )
    return (
        mechanism,
        context(raw_x, mechanism(raw_x), raw_discrepancy + query_cal),
        context(anchored_x, anchored_labels, anchored_discrepancy[candidate_count:] + query_cal),
    )
