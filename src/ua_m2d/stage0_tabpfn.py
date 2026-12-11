"""Stage 0c TabPFN v2 dual-context evaluation on the two synthetic regimes."""
import sys as _sys
from pathlib import Path as _Path
_PKG_DIR = str(_Path(__file__).resolve().parent)
if _PKG_DIR not in _sys.path:
    _sys.path.insert(0, _PKG_DIR)
import argparse
from copy import copy
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
try:
    import torch
except ImportError:
    torch = None
try:
    from tabpfn import TabPFNRegressor
except ImportError:
    TabPFNRegressor = None

HERE = Path(__file__).resolve().parent
from run import cv_splits, region, sample, synthetic_fluor
from vsg_models import Design, GP, fit_mechanism, generate, laser_response, sobol

SEED = 20261130
BOOTSTRAPS = 12
N_ESTIMATORS = 4
COVERAGE_POINTS = 100
ETA_GRID = np.linspace(0, 1, 6)
CANDIDATES = sobol(4, 12, SEED)


def dose(x):
    fluence, hatch, speed, passes, _ = synthetic_fluor(x)
    return fluence * passes / (speed * hatch)


DOSE_REFERENCE = np.quantile(dose(CANDIDATES), 0.85)


def misspec_truth(x):
    fluence, hatch, speed, passes, repetition = synthetic_fluor(x)
    log_fluence = np.log(np.maximum(fluence / 8.0, 1))
    ablation = 3.2 * log_fluence**1.15 * repetition * passes / (speed * hatch)
    screen = 1 + 0.22 * (dose(x) / DOSE_REFERENCE)**0.70
    onset = 1 - np.exp(-(np.maximum(fluence - 8.0, 0) / 4)**2)
    recast = 2.0 * onset * np.sin(2*np.pi*(x[:, 1] + 0.35*x[:, 2])) * (0.4+0.6*x[:, 3])
    return np.maximum(ablation / screen + recast, 0)


def regime_shift_truth(x):
    fluence = synthetic_fluor(x)[0]
    ablation = laser_response(x, synthetic_fluor, [3.7, 11, 0.32, 5, 14, 3], True)
    screen = 1 + 0.35 * (dose(x) / 180)**1.4
    onset = 1 - np.exp(-(np.maximum(fluence - 11*(1-0.32), 0) / 4)**2)
    recast = (1.2 * onset * np.sin(2*np.pi*(x[:, 1] + 0.25*x[:, 3]))
              * np.exp(-((x[:, 3]-0.55)/0.24)**2))
    return np.maximum(ablation / screen + recast, 0)


MISSPEC = Design("1C-misspec", 4, misspec_truth, "laser", synthetic_fluor,
                 noise=2.0, threshold=8.0)
REGIME_SHIFT = Design("1C-regime-shift", 4, regime_shift_truth, "laser", synthetic_fluor,
                      noise=2.0, threshold=11*(1-0.32))


@dataclass
class FoldPrior:
    mechanism: Callable
    x: np.ndarray
    y: np.ndarray
    probabilities: np.ndarray
    noise_var: float
    discrepancy_var: np.ndarray
    trust: np.ndarray


@dataclass
class Prediction:
    mean: np.ndarray
    variance: np.ndarray
    low: np.ndarray
    high: np.ndarray
    forward_seconds: float


def calibration_variance(design, gp, x, y, groups, grid, query):
    fits = []
    rng = np.random.default_rng(SEED)
    # Each 1C point is an independent group. Keep the fitted kernel fixed.
    for _ in range(BOOTSTRAPS):
        rows = rng.integers(len(x), size=len(x))
        boot = copy(gp)
        boot.phi, boot.y = gp.phi[rows], gp.y[rows]
        boot.base_precision = np.eye(gp.phi.shape[1]) + boot.phi.T @ boot.phi / gp.noise
        boot.base_linear = boot.phi.T @ boot.y / gp.noise
        boot.base = boot.posterior()
        g, _, _ = fit_mechanism(design, x[rows], y[rows], groups, boot, grid, "L4")
        fits.append(g(query))
    return np.var(fits, axis=0, ddof=1)


def prior_for_fold(design, x, y, groups, query):
    gp = GP(x, y, SEED)
    generated = generate(design, x, y, groups, gp, CANDIDATES, "L4")
    noise_var = gp.noise * gp.scale**2
    held_errors = []
    grid = CANDIDATES[:768]
    for train, held in cv_splits(x, groups, SEED, "block"):
        fold_gp = GP(x[train], y[train], SEED)
        g, _, _ = fit_mechanism(design, x[train], y[train], groups[train], fold_gp, grid, "L4")
        held_errors.extend((g(x[held]) - y[held])**2)
    structural = max(np.mean(held_errors)-noise_var, generated["tau2"]-noise_var, 0)
    floor = structural + 0.05*noise_var

    zeros = synthetic_fluor(CANDIDATES)[0] <= design.threshold
    labels = np.where(zeros, 0, generated["labels"])
    real_xy = np.column_stack((x, (y-gp.offset)/gp.scale))
    pseudo_xy = np.column_stack((CANDIDATES, (labels-gp.offset)/gp.scale))
    center = real_xy.mean(axis=0)
    scatter = np.mean(np.sum((real_xy-center)**2, axis=1))
    distant = np.sum((pseudo_xy-center)**2, axis=1) > 0.05*scatter
    use = generated["gap"] & distant & (labels >= 0)
    vx, vy = CANDIDATES[use], labels[use]
    cal = calibration_variance(design, gp, x, y, groups, grid, np.vstack((vx, query)))
    discrepancy_gap = floor + cal[:len(vx)]
    discrepancy_query = floor + cal[len(vx):]
    epi_gap = generated["variance"][use]
    trust_gap = epi_gap / (epi_gap + discrepancy_gap)
    weights = trust_gap / trust_gap.sum() if len(vx) else trust_gap
    epi_query = gp.base(query, latent=True)[1]**2
    trust_query = epi_query / (epi_query + discrepancy_query)
    return FoldPrior(generated["g"], vx, vy, weights, noise_var, discrepancy_query, trust_query)


def run_tabpfn(checkpoint, device, x, y, query, seed=SEED):
    model = TabPFNRegressor(model_path=checkpoint, device=device,
                            n_estimators=N_ESTIMATORS, random_state=seed)
    model.fit(x, y)
    started = perf_counter()
    result = model.predict(query, output_type="full", quantiles=[0.025, 0.975])
    elapsed = perf_counter() - started
    variance = result["criterion"].variance(result["logits"]).detach().cpu().numpy()
    low, high = result["quantiles"]
    return Prediction(result["mean"], variance, low, high, elapsed)


def dual_context(forward, x, y, query, prior, seed=SEED, pure=None):
    pure = forward(x, y, query) if pure is None else pure
    count = min(COVERAGE_POINTS, len(prior.x))
    if not count:
        return pure, pure, count
    indices = np.random.default_rng(seed).choice(
        len(prior.x), size=count, replace=False, p=prior.probabilities)
    aug = forward(np.vstack((x, prior.x[indices])), np.r_[y, prior.y[indices]], query)
    return pure, aug, count


def select_eta(forward, design, x, y, groups):
    errors_by_fold = []
    for train, held in cv_splits(x, groups, SEED, "block"):
        query = x[held]
        prior = prior_for_fold(design, x[train], y[train], groups[train], query)
        pure, aug, _ = dual_context(forward, x[train], y[train], query, prior)
        adjustment = prior.trust * (aug.mean-pure.mean)
        means = pure.mean[None, :] + ETA_GRID[:, None] * adjustment
        errors_by_fold.append(np.mean((means-y[held])**2, axis=1))
    losses = np.mean(errors_by_fold, axis=0)
    return ETA_GRID[np.argmin(losses)], losses


def pool_predictions(pure, aug, prior, eta):
    if eta == 0 or not len(prior.x):
        return pure, pure

    gamma = eta * prior.trust
    mean = (1-gamma)*pure.mean + gamma*aug.mean
    base_epi = np.maximum(pure.variance-prior.noise_var, 0)
    aug_epi = np.maximum(aug.variance-prior.noise_var, 0)
    alpha_aug = np.clip(1-aug_epi/np.maximum(base_epi, 1e-12), 0, 1)
    naive_var = ((1-gamma)*np.sqrt(base_epi)+gamma*np.sqrt(aug_epi))**2 + prior.noise_var
    safe_var = naive_var + (gamma*alpha_aug)**2 * prior.discrepancy_var

    def interval(variance):
        delta = 1.959964 * np.sqrt(variance)
        return Prediction(mean, variance, mean-delta, mean+delta,
                          pure.forward_seconds+aug.forward_seconds)

    return interval(naive_var), interval(safe_var)


def run_trial(forward, design, n):
    x, y, groups = sample(design, n, SEED)
    test = sobol(design.d, 10, SEED+1)
    query = test[region(design, test) == "extrap"]
    actual = design.f(query)
    noise = np.random.default_rng(SEED+2).normal(0, design.noise, len(query))
    obs = np.maximum(actual+noise, 0)

    started = perf_counter()
    eta, cv_losses = select_eta(forward, design, x, y, groups)
    cv_seconds = perf_counter()-started
    test_started = perf_counter()
    prior = prior_for_fold(design, x, y, groups, query)
    pure, gap_aug, count = dual_context(forward, x, y, query, prior)
    naive_var, safe_var = pool_predictions(pure, gap_aug, prior, eta)
    test_seconds = perf_counter()-test_started
    total_seconds = perf_counter()-started
    extra = CANDIDATES[:200]
    naive_aug = forward(np.vstack((x, extra)), np.r_[y, prior.mechanism(extra)], query)

    rows = []
    predictions = [("Pure-TabPFN", pure, 0), ("GapAug-TabPFN", gap_aug, count),
                   ("NaiveAug-TabPFN (m=200)", naive_aug, len(extra)),
                   ("UA-M2D-TabPFN (Naive Var)", naive_var, count),
                   ("UA-M2D-TabPFN (Safe Var)", safe_var, count)]
    gain = safe_var.variance-naive_var.variance
    for name, pred, virtual_points in predictions:
        rows.append(dict(benchmark=design.name, n=n, n_extrap=len(query), seed=SEED,
                         method=name, n_virtual=virtual_points, m_cov=count, eta_cv=eta,
                         gamma_mean=np.mean(eta*prior.trust),
                         extrap_rmse=np.sqrt(np.mean((actual-pred.mean)**2)),
                         extrap_picp95=np.mean((obs >= pred.low) & (obs <= pred.high)),
                         extrap_mean_interval_width=np.mean(pred.high-pred.low),
                         forward_seconds=pred.forward_seconds,
                         ua_two_pass_forward_seconds=pure.forward_seconds+gap_aug.forward_seconds,
                         ua_cv_seconds=cv_seconds, ua_test_seconds=test_seconds,
                         ua_total_seconds=total_seconds,
                         min_safe_minus_naive_var=gain.min(),
                         mean_safe_minus_naive_var=gain.mean(),
                         **{f"cv_mse_eta_{candidate:.1f}": loss
                            for candidate, loss in zip(ETA_GRID, cv_losses)}))
    print(f"{design.name} n={n}: m_cov={count}, eta={eta:.1f}, "
          f"UA total={total_seconds:.3f}s", flush=True)
    return rows


def main(checkpoint):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    print(f"Stage 0c: {device}, PyTorch {torch.__version__}, TabPFN 2.0.9", flush=True)

    def forward(x, y, query):
        return run_tabpfn(checkpoint, device, x, y, query)

    rows = []
    for design, n in ((MISSPEC, 30), (MISSPEC, 60), (REGIME_SHIFT, 60)):
        rows.extend(run_trial(forward, design, n))
    output = HERE.parents[1] / "results" / "summary_tables" / "stage0c_tabpfn_dual_context.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table["device"], table["tabpfn_version"], table["torch_version"] = device, "2.0.9", str(torch.__version__)
    table.to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    main(parser.parse_args().checkpoint)
