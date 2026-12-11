"""Fold-local mechanism calibration, loss weighting, and predictive distributions."""
import sys as _sys
from pathlib import Path as _Path
_PKG_DIR = str(_Path(__file__).resolve().parent)
if _PKG_DIR not in _sys.path:
    _sys.path.insert(0, _PKG_DIR)
from copy import copy
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, minimize
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingRegressor

from stage0_tabpfn import (BOOTSTRAPS, COVERAGE_POINTS, ETA_GRID, Prediction,
                           dual_context, pool_predictions, run_tabpfn)
from run import cv_splits
from vsg_models import GP, fit_mechanism, group_weights, mlp_member

Z95 = 1.959963984540054
REGIONS = ("dense", "void", "extrap")
MODELS = ("ARD-GP", "MLP-5", "HistGBDT", "TabPFN-v2")
UNBOUNDED = np.array([0, 0.03, 0.1, 0.3, 1, 3])
FRACTIONS = np.r_[0, np.geomspace(0.05, 1, 8)]


@dataclass
class Prior:
    mechanism: object
    x: np.ndarray
    y: np.ndarray
    probabilities: np.ndarray
    discrepancy_var: np.ndarray
    trust: np.ndarray
    noise_var: float
    rho_max: float
    d_gap: float
    tau2: float
    calibration_var: float
    structural_var: float


def interval(mean, variance):
    if variance is None:
        return Prediction(mean, None, None, None, 0)
    delta = Z95 * np.sqrt(np.maximum(variance, 1e-12))
    return Prediction(mean, variance, mean-delta, mean+delta, 0)


def calibrate(design, gp, x, y, groups, grid, level):
    if level != "L4-2D":
        return fit_mechanism(design, x, y, groups, gp, grid, level)[0]

    mean, sd = gp.base(grid, latent=True)
    use = sd <= np.quantile(sd, 0.30)
    target = mean[use]
    inv_sd = 1/np.maximum(sd[use], gp.scale*0.05)
    field, measure = design.geometry(grid)
    log_field = np.log(np.maximum(field[use], 1e-12))
    weights = measure[use]

    def shape(log_threshold):
        return np.sum(weights*np.maximum(log_field-log_threshold, 0), axis=1)

    def profile(log_threshold, result=False):
        z = shape(log_threshold[0])
        a = max(0, np.dot(z*inv_sd, target*inv_sd)/max(np.dot(z*inv_sd, z*inv_sd), 1e-12))
        return a if result else (a*z-target)*inv_sd

    low = np.log(max(np.quantile(field[use], 0.05)*0.02, 1e-9))
    high = np.log(np.quantile(field[use], 0.98))
    fit = least_squares(profile, [(low+high)/2], bounds=([low], [high]), max_nfev=70)
    threshold = fit.x[0]
    amplitude = profile(fit.x, result=True)

    def physical(q):
        f, m = design.geometry(q)
        return amplitude*np.sum(m*np.maximum(np.log(np.maximum(f, 1e-12))-threshold, 0), axis=1)

    raw = physical(x)
    w = np.sqrt(group_weights(groups))
    a, b = np.linalg.lstsq(np.column_stack((raw, np.ones(len(x))))*w[:, None], y*w, rcond=None)[0]
    return lambda q: a*physical(q)+b


def weighted_gp(gp, vx, vy, weights, hints=None, tau2=None, offset=None):
    """Fixed-kernel posterior and the section 1.3(1) sandwich on the same mean."""
    p, b = gp.base_precision.copy(), gp.base_linear.copy()
    if offset is not None:
        baseline = (offset(gp.x)-gp.offset)/gp.scale
        b = gp.phi.T @ (gp.y-baseline)/gp.noise
    vpt = np.zeros_like(p)
    if len(vx):
        ph = gp.features(vx)
        precision = len(gp.x)*weights/gp.noise
        vpt = (ph.T*precision) @ ph
        p += vpt
        b += (ph.T*precision) @ ((vy-gp.offset)/gp.scale)

    cf = cho_factor(p)
    beta = cho_solve(cf, b)
    vmono = np.zeros_like(p)
    if hints is not None and len(hints[0]):
        x0, x1, sign = hints
        differences = sign[:, None]*(gp.features(x1)-gp.features(x0))
        multiplier = 3*len(gp.x)/(len(sign)*gp.noise)

        def objective(coef):
            negative = np.minimum(differences@coef, 0)
            pc = p@coef
            return (0.5*coef@pc-b@coef+0.5*multiplier*(negative@negative),
                    pc-b+multiplier*differences.T@negative)

        beta = minimize(objective, beta, jac=True, method="L-BFGS-B",
                        options={"maxiter": 240}).x
        active = differences[differences@beta < 0]
        vmono = multiplier*(active.T@active)
        cf = cho_factor(p+vmono)

    middle = None if tau2 is None else (
        p+vmono+(tau2/gp.scale**2/gp.amplitude)*(vpt@vpt))

    def predict(query):
        ph = gp.features(query)
        mean = (offset(query) if offset is not None else gp.offset) + gp.scale*(ph@beta)
        u = cho_solve(cf, ph.T).T
        remainder = np.maximum(gp.amplitude-np.sum(ph**2, axis=1), 0)
        naive = gp.scale**2*(np.sum(ph*u, axis=1)+remainder+gp.noise)
        safe = naive if middle is None else gp.scale**2*(
            np.sum(u*(u@middle), axis=1)+remainder+gp.noise)
        return interval(mean, naive), interval(mean, safe)

    return predict


def lbo(x, groups, seed):
    return cv_splits(x, groups, seed, "block")


def bootstrap_calibration(design, gp, x, y, groups, grid, sites, level, seed):
    rng = np.random.default_rng(seed)
    keys, group_idx = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(group_idx == i) for i in range(len(keys))]
    predictions = []
    for _ in range(BOOTSTRAPS):
        sampled = [members[i] for i in rng.integers(len(keys), size=len(keys))]
        take = np.concatenate(sampled)
        draws = np.repeat(np.arange(len(sampled)), [len(i) for i in sampled])
        boot = copy(gp)
        boot.phi, boot.y = gp.phi[take], gp.y[take]
        boot.base_precision = np.eye(boot.phi.shape[1]) + boot.phi.T@boot.phi/boot.noise
        boot.base_linear = boot.phi.T@boot.y/boot.noise
        boot.base = boot.posterior()
        generator = calibrate(design, boot, x[take], y[take], draws, grid, level)
        predictions.append(generator(sites))
    return np.var(predictions, axis=0, ddof=1)


class Fold:
    """Share real-data GP geometry and nonparametric predictions across mechanisms."""

    def __init__(self, design, x, y, groups, candidates, query, seed):
        self.design, self.x, self.y, self.groups = design, x, y, groups
        self.candidates, self.query, self.seed = candidates, query, seed
        self.gp = GP(x, y, seed)
        self.epi_gap = np.concatenate([self.gp.base(candidates[i:i+8192], latent=True)[1]**2
                                       for i in range(0,len(candidates),8192)])
        self.epi_query = self.gp.base(query,latent=True)[1]**2
        self.gap = self.epi_gap > np.min(self.epi_gap)+0.43*np.ptp(self.epi_gap)
        self.folds = None

    def prior(self, level, filters="S1+S2"):
        x, y, groups = self.x, self.y, self.groups
        if self.folds is None:
            self.folds = [(i, j, GP(x[i], y[i], self.seed)) for i, j in lbo(x, groups, self.seed)]
        gp, design = self.gp, self.design
        grid = self.candidates[:768]
        mech = calibrate(design, gp, x, y, groups, grid, level)
        errors, held_groups = [], []
        for i, j, probe in self.folds:
            g = calibrate(design, probe, x[i], y[i], groups[i], grid, level)
            errors.extend((g(x[j])-y[j])**2)
            held_groups.extend(groups[j])
        noise = gp.noise*gp.scale**2
        train_mse = np.average((mech(x)-y)**2, weights=group_weights(groups))
        fold_mse = np.average(errors, weights=group_weights(held_groups))
        structural = max(fold_mse-noise, train_mse-noise, 0)

        candidates = self.candidates
        labels = mech(candidates)
        if design.threshold is not None:
            labels = np.where(design.fluor(candidates)[0] <= design.threshold, 0, labels)
        real = np.column_stack((x, (y-gp.offset)/gp.scale))
        cand = np.column_stack((candidates, (labels-gp.offset)/gp.scale))
        center = real.mean(axis=0)
        s1 = np.sum((cand-center)**2, axis=1) > 0.05*np.mean(np.sum((real-center)**2, axis=1))
        s2 = labels >= 0 if design.kind == "laser" else np.ones(len(labels), dtype=bool)
        use = self.gap.copy()
        if "S1" in filters:
            use &= s1
        if "S2" in filters:
            use &= s2
        vx = candidates[use]
        sites = np.vstack((vx, self.query))
        cal = bootstrap_calibration(design, gp, x, y, groups, grid, sites, level, self.seed)
        tau = structural + 0.05*noise + cal
        tau_gap, tau_query = tau[:len(vx)], tau[len(vx):]
        epi = self.epi_gap[use]
        trust_gap = epi/(epi+tau_gap)
        trust_query = self.epi_query/(self.epi_query+tau_query)
        if not len(vx):
            return Prior(mech, vx, labels[use], trust_gap, tau_query, trust_query,
                         noise, 0, 0, float(np.median(tau_query)), float("nan"), structural)
        w = trust_gap/trust_gap.sum()
        phi = gp.features(vx)
        q = (phi.T*w)@phi
        rank = np.trace(q)**2/np.sum(q**2)
        representative = np.median(tau_gap)
        return Prior(mech, vx, labels[use], w, tau_query, trust_query, noise,
                     rank*noise/representative/len(x), rank, representative,
                     float(np.median(cal[:len(vx)])), structural)


def inner_folds(fold):
    return [Fold(fold.design, fold.x[tr], fold.y[tr], fold.groups[tr],
                 fold.candidates, fold.x[held], fold.seed)
            for tr, held in lbo(fold.x, fold.groups, fold.seed)]


def select_rhos(inner, priors, outer, c_values):
    losses = {c: [] for c in c_values}
    # Match each validation query to the outer training response by the original split.
    for (_, held), fold, prior in zip(lbo(outer.x, outer.groups, outer.seed), inner, priors):
        y = outer.y[held]
        w = group_weights(outer.groups[held])
        for c in c_values:
            grid = UNBOUNDED if c is None else c*prior.rho_max*FRACTIONS
            scores = []
            for rho in grid:
                predictor = fold.gp.posterior(prior.x, prior.y, rho*prior.probabilities)
                scores.append(np.average((predictor(fold.query)[0]-y)**2, weights=w))
            losses[c].append(scores)
    return {c: int(np.argmin(np.mean(losses[c], axis=0))) for c in c_values}


def block_eta(forward, inner, priors, outer, pure_folds):
    errors = []
    for (_, held), fold, prior, base in zip(lbo(outer.x, outer.groups, outer.seed), inner, priors, pure_folds):
        pred = lambda x, y, q: forward(x, y, q, fold.seed)
        pure, aug, _ = dual_context(pred, fold.x, fold.y, fold.query, prior, seed=fold.seed, pure=base)
        diff = prior.trust*(aug.mean-pure.mean)
        mu = pure.mean[None, :] + ETA_GRID[:, None]*diff
        errors.append(np.average((mu-outer.y[held])**2, axis=1,
                                 weights=group_weights(outer.groups[held])))
    return ETA_GRID[np.argmin(np.mean(errors, axis=0))]


def point_model(model, fold, vx, vy, vw, query, hints=None, monotonic=None,
                offset=None, feature=None, tau2=None, pure=None, mean_only=False):
    x, y, gp = fold.x, fold.y, fold.gp

    def augment(z):
        return np.column_stack((z, (feature(z)-f_min)/f_range))

    if feature is not None:
        real_feature = feature(x)
        f_min, f_range = real_feature.min(), max(np.ptp(real_feature), 1e-8)
        x, query = augment(x), augment(query)
        if model == "ARD-GP":
            gp = GP(x, y, fold.seed)

    if model == "ARD-GP":
        return weighted_gp(gp, vx, vy, vw, hints, tau2, offset)(query)

    x_train, y_train = (np.vstack((x, vx)), np.r_[y, vy]) if len(vx) else (x, y)
    weights = np.r_[np.full(len(x), 1/len(x)), vw]
    if offset is not None:
        y_train = y_train-offset(x_train)
    if model == "MLP-5":
        rng = np.random.default_rng(fold.seed)
        if offset is not None:
            gp = copy(gp)
            gp.offset, gp.scale = y_train.mean(), max(y_train.std(), 1e-6)
        fitted = [mlp_member(x_train, y_train, weights, gp, rng, hints, 3) for _ in range(5)]
        outputs = np.asarray([predict(query) for predict in fitted])
        mean = outputs.mean(axis=0)+(offset(query) if offset is not None else 0)
        noise = fold.gp.noise*fold.gp.scale**2
        epi = outputs.var(axis=0)
        raw = interval(mean, epi+noise)
        if tau2 is None:
            return raw, raw
        base = np.maximum(pure.variance-noise, 0)
        alpha = np.clip(1-epi/np.maximum(base, 1e-12), 0, 1)
        return raw, interval(mean, raw.variance+alpha**2*tau2)

    config = dict(max_iter=120, learning_rate=0.06, max_leaf_nodes=12,
                  min_samples_leaf=5, monotonic_cst=monotonic,
                  early_stopping=False, random_state=fold.seed)
    mean = HistGradientBoostingRegressor(**config).fit(
        x_train, y_train, sample_weight=weights*len(x)).predict(query)
    if mean_only:
        pred = interval(mean, None)
        return pred, pred
    low, high = [HistGradientBoostingRegressor(loss="quantile", quantile=q, **config).fit(
        x_train, y_train, sample_weight=weights*len(x)).predict(query) for q in (0.025, 0.975)]
    shift = offset(query) if offset is not None else 0
    lo, hi = np.minimum(low, high)+shift, np.maximum(low, high)+shift
    pred = Prediction(mean+shift, ((hi-lo)/(2*Z95))**2, lo, hi, 0)
    return pred, pred


def scores(truth, observed, pred, region, groups=None):
    rows = []
    for name in REGIONS:
        take = region == name
        if not take.any():
            continue
        w = None if groups is None else group_weights(groups[take])
        row = {"region": name, "n_test": int(take.sum()),
               "RMSE": np.sqrt(np.average((truth[take]-pred.mean[take])**2, weights=w))}
        if pred.variance is not None:
            sd = np.sqrt(np.maximum(pred.variance[take], 1e-12))
            z = (observed[take]-pred.mean[take])/sd
            low, high = pred.low[take], pred.high[take]
            row.update(PICP=np.average((observed[take] >= low)&(observed[take] <= high), weights=w),
                       NLL=np.average(np.log(sd*np.sqrt(2*np.pi))+z*z/2, weights=w),
                       CRPS=np.average(sd*(z*(2*ndtr(z)-1)+2*np.exp(-z*z/2)/np.sqrt(2*np.pi)
                                            -1/np.sqrt(np.pi)), weights=w),
                       MPIW=np.average(high-low, weights=w))
        rows.append(row)
    if rows:
        summary = {k: np.mean([row[k] for row in rows]) for k in rows[0] if k not in ("region", "n_test")}
        rows.append(dict(summary, region="macro", n_test=sum(r["n_test"] for r in rows)))
    return rows


def points_and_signs(design, x, axes, window=None):
    pairs = []
    for axis, sign in axes:
        step = design.pass_step if axis == 2 else 0.07
        use = x[:, axis] <= 1-step
        if window is not None and axis != 2:
            use &= (x[:, 0] >= window[0]) & (x[:, 0] <= window[1])
        a = x[use]
        b = a.copy()
        b[:, axis] += step
        pairs.append((a, b, np.full(len(a), sign), np.flatnonzero(use)))
    return pairs


def training_hints(fold, mode, axes=None):
    design = fold.design
    if axes is None:
        axes = getattr(design, "all_axes", design.signs)
    window = (fold.x[:, 0].min(), fold.x[:, 0].max()) if mode == "windowed" else None
    pairs = points_and_signs(design, fold.candidates[:320], axes, window)
    a, b, s = [np.concatenate([p[i] for p in pairs], axis=0) for i in range(3)]
    order = np.argsort(s*(fold.gp.base(b)[0]-fold.gp.base(a)[0]))[:128]
    return a[order], b[order], s[order]


def prediction_slice(pred, index):
    return replace(pred, mean=pred.mean[index],
                   variance=None if pred.variance is None else pred.variance[index],
                   low=None if pred.low is None else pred.low[index],
                   high=None if pred.high is None else pred.high[index])

REAL_HINT_MODES = ("none", "pass_only", "windowed_all")


def laser_point_model(model, fold, prior, rho, mode, pure=None, mean_only=False):
    """Enable the point loss and shape loss independently."""
    take = slice(None) if rho > 0 else slice(0)
    if rho == 0 and mode == "none" and pure is not None:
        return pure, pure
    hints = monotonic = None
    if mode != "none":
        if model == "HistGBDT":
            monotonic = np.zeros(fold.x.shape[1], dtype=int)
            monotonic[2] = 1
        else:
            axes = ((2, 1),) if mode == "pass_only" else None
            window = "windowed" if mode == "windowed_all" else "global"
            hints = training_hints(fold, window, axes=axes)
    tau2 = None if mean_only else prior.tau2 if model == "ARD-GP" else prior.discrepancy_var
    return point_model(
        model, fold, prior.x[take], prior.y[take], rho*prior.probabilities[take],
        fold.query, hints, monotonic, tau2=tau2, pure=pure, mean_only=mean_only)


def select_laser_hints(model, outer, inner, priors, rho_index):
    modes = REAL_HINT_MODES[:2] if model == "HistGBDT" else REAL_HINT_MODES
    fold_losses = []
    for (_, held), fold, prior in zip(lbo(outer.x, outer.groups, outer.seed), inner, priors):
        rho = prior.rho_max*FRACTIONS[rho_index]
        y = outer.y[held]
        w = group_weights(outer.groups[held])
        losses = []
        for mode in modes:
            pred, _ = laser_point_model(model, fold, prior, rho, mode, mean_only=True)
            losses.append(np.average((pred.mean-y)**2, weights=w))
        fold_losses.append(losses)
    mean_losses = np.mean(fold_losses, axis=0)
    return modes[int(np.argmin(mean_losses))], {
        f"hints_cv_mse_{mode}": loss for mode, loss in zip(modes, mean_losses)
    }


def variance_delta_by_region(naive, safe, regions):
    delta = safe.variance[:len(regions)]-naive.variance[:len(regions)]
    return {
        name: float(np.min(delta if name == "macro" else delta[regions == name]))
        for name in (*REGIONS, "macro")
    }

