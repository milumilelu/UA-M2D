"""Controlled JMS revision ablations on the original synthetic and laser splits."""
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[1]
for _d in (str(_REPO / "src" / "ua_m2d"), str(_REPO / "scripts")):
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

import stage0_v3 as v3
import stage0_priors as prior
import experiment_models as models
import vsg_baselines as classic
import deep_vsg_baselines as deep
from experiments import SEEDS, evaluation_sites
from laser_experiment import attach_geometry
from laser_experiments import scarce_train
from rev_postprocess import AUTO, LOCKED, OUT, PURE, main as update_postprocess
from run import laser_design, load_real, material_split, sample
from stage0_tabpfn import ETA_GRID, MISSPEC, pool_predictions, run_tabpfn
from synthetic_experiments import test_design
from vsg_models import sobol

LEARNERS = models.MODELS
MEASURES = ("RMSE", "PICP", "NLL", "CRPS", "MPIW", "gamma_mean", "eta_cv",
            "m_cov", "calibration_sec", "calibration_var_repeat_cv",
            "tau_lbo_mean", "delta_var_mean", "cal_var_mean", "tau0")
DECOMPOSITIONS = ("Full-Additive", "No-LBO", "No-DeltaVar", "Max-Decomp")
LASER_LEVELS = (("L4", "0D"), ("L4-2D", "2D"))
GENERATORS = (*classic.METHODS, *deep.DEEP_METHODS)


@dataclass(frozen=True)
class Settings:
    m: int = 100
    ell: float = .5
    boot: int = 12
    wn: float = .5
    tau0: float = .05
    eta_step: float = .2
    decomposition: str = "Full-Additive"


DEFAULT = Settings()


def set_threads(threads):
    torch.set_num_threads(threads)


def fit_discrepancy(design, x, residual, groups, noise_var, ell, wn):
    if (ell, wn) == (.5, .5):
        return prior._fit_discrepancy(design, x, residual, groups, noise_var)
    if design.f is None:
        _, codes, counts = np.unique(groups, return_inverse=True, return_counts=True)
        x = np.column_stack([np.bincount(codes, weights=axis) / counts for axis in x.T])
        residual = np.bincount(codes, weights=residual) / counts
    scale = max(residual.std(), 1e-6)
    floor = np.clip(noise_var / scale**2, 1e-3, 1.)
    alpha = np.maximum(floor / counts, 1e-6) if design.f is None else 1e-6
    kernel = prior.ConstantKernel(1., (.05, 5.)) * prior.Matern(
        length_scale=np.full(x.shape[1], max(.8, ell)), length_scale_bounds=(ell, 5.), nu=2.5
    ) + prior.WhiteKernel(floor, (max(wn * floor, 1e-4), 1.5))
    estimator = prior.GaussianProcessRegressor(kernel=kernel, alpha=alpha, normalize_y=False)
    return estimator.fit(x, residual / scale), scale


def maximin(candidates, distance, weights, count):
    if count == 100:
        return prior._maximin(candidates, distance, weights)
    selected = np.empty(min(count, len(candidates)), dtype=int)
    distance = distance.copy()
    for step in range(len(selected)):
        score = weights * distance
        score[selected[:step]] = -np.inf
        index = int(np.argmax(score))
        selected[step] = index
        np.minimum(distance, np.linalg.norm(candidates - candidates[index], axis=1), out=distance)
    return selected


def combine_components(lbo_var, delta_var, decomposition):
    if decomposition == "No-LBO":
        return delta_var
    if decomposition == "No-DeltaVar":
        return np.broadcast_to(lbo_var, delta_var.shape)
    if decomposition == "Max-Decomp":
        return np.maximum(lbo_var, delta_var)
    return lbo_var + delta_var


class Contexts:
    """Reuse unchanged fold-local fits across one-factor ablations."""

    def __init__(self, calibrator=models.calibrate, snap=None):
        self.calibrate = calibrator
        self.snap = snap
        self.physical = {}
        self.discrepancy = {}
        self.bootstraps = {}
        self.distances = {}

    def cached_mechanism(self, design, gp, x, y, groups, grid, level):
        key = gp, level
        if key not in self.physical:
            self.physical[key] = self.calibrate(design, gp, x, y, groups, grid, level)
        return self.physical[key]

    def prepared(self, fold, level, ell, wn):
        key = fold, level, ell, wn
        if key not in self.discrepancy:
            x, y, groups, gp = fold.x, fold.y, fold.groups, fold.gp
            design, grid = fold.design, fold.candidates[:768]
            mechanism = self.cached_mechanism(design, gp, x, y, groups, grid, level)
            residual = y - mechanism(x)
            noise = gp.noise * gp.scale**2
            bias, scale = fit_discrepancy(design, x, residual, groups, noise, ell, wn)
            if fold.folds is None:
                fold.folds = [(tr, te, prior.GP(x[tr], y[tr], fold.seed))
                              for tr, te in models.lbo(x, groups, fold.seed)]
            raw_errors, anchored_errors = np.empty(len(y)), np.empty(len(y))
            for train, held, probe in fold.folds:
                xt, yt, gt = x[train], y[train], groups[train]
                inner_grid = grid if self.snap is None else self.snap(xt)[:768]
                g = self.cached_mechanism(design, probe, xt, yt, gt, inner_grid, level)
                delta, dscale = fit_discrepancy(design, xt, yt - g(xt), gt,
                                               probe.noise * probe.scale**2, ell, wn)
                raw = g(x[held])
                anchored = prior._physical_labels(design, x[held], raw + dscale*delta.predict(x[held]))
                raw_errors[held] = (raw - y[held])**2
                anchored_errors[held] = (anchored - y[held])**2
            w = prior.group_weights(groups)
            raw_structure = max(np.average(raw_errors, weights=w) - noise,
                                np.average(residual**2, weights=w) - noise, 0.)
            anchored_structure = max(np.average(anchored_errors, weights=w) - noise, 0.)
            mean, var = prior._latent_discrepancy(bias, scale, np.vstack((fold.candidates, fold.query)))
            self.discrepancy[key] = mechanism, raw_structure, anchored_structure, mean, var, noise
        return self.discrepancy[key]

    def calibration(self, fold, level, count, repeats):
        # Query calibration is independent of where m_cov virtual sites are selected.
        key = fold, level, count, repeats
        if key not in self.bootstraps:
            start = perf_counter()
            with patch.object(models, "BOOTSTRAPS", count), patch.object(models, "calibrate", self.calibrate):
                estimates = np.array([models.bootstrap_calibration(
                    fold.design, fold.gp, fold.x, fold.y, fold.groups, fold.candidates[:768],
                    fold.query, level, fold.seed + r * 10000) for r in range(repeats)])
            elapsed = (perf_counter() - start) / repeats
            mean = estimates.mean(axis=0)
            use = mean > 0
            cv = np.mean(estimates.std(axis=0, ddof=1)[use] / mean[use]) if repeats > 1 else np.nan
            self.bootstraps[key] = estimates[0], elapsed, cv
        return self.bootstraps[key]

    def build(self, fold, level, settings=DEFAULT, modes=("Raw", "Anchored"), repeats=1):
        g, raw_structure, anch_structure, bias_mean, bias_var, noise = self.prepared(
            fold, level, settings.ell, settings.wn)
        tau0 = settings.tau0 * noise
        c = len(fold.candidates)
        delta_var = combine_components(anch_structure, bias_var, settings.decomposition)
        if fold not in self.distances:
            self.distances[fold] = cdist(fold.candidates, fold.x).min(axis=1)
        cal, elapsed, repeat_cv = self.calibration(fold, level, settings.boot, repeats)
        contexts = {}
        for mode in modes:
            discrepancy = (np.full(len(bias_var), raw_structure) if mode == "Raw" else delta_var) + tau0
            epi = fold.epi_gap
            take = maximin(fold.candidates, self.distances[fold], epi / (epi + discrepancy[:c]), settings.m)
            vx = fold.candidates[take]
            vy = g(vx)
            if mode == "Anchored":
                vy = prior._physical_labels(fold.design, vx, vy + bias_mean[take])
            query_var = discrepancy[c:] + cal
            trust = fold.epi_query / (fold.epi_query + query_var)
            contexts[mode] = prior.MechanismContext(vx, vy, trust, query_var, noise)
        info = dict(calibration_sec=elapsed, calibration_var_repeat_cv=repeat_cv,
                    tau_lbo_mean=anch_structure, delta_var_mean=bias_var[c:].mean(),
                    cal_var_mean=cal.mean(), tau0=tau0)
        return g, contexts, info


def split_folds(outer, snap=None):
    splits = models.lbo(outer.x, outer.groups, outer.seed)
    if snap is None:
        parts = models.inner_folds(outer)
    else:
        parts = [models.Fold(outer.design, outer.x[train], outer.y[train], outer.groups[train],
                             snap(outer.x[train]), outer.x[held], outer.seed)
                 for train, held in splits]
    outer.folds = [(tr, held, part.gp) for (tr, held), part in zip(splits, parts)]
    return parts, [held for _, held in splits]


def tab_forward(checkpoint, device, seed):
    return partial(run_tabpfn, checkpoint, device, seed=seed)


def branch(model, fold, vx, vy, forward):
    if model == "MLP-5":
        weights = np.full(len(vx), 1 / len(fold.y))
        return models.point_model(model, fold, vx, vy, weights, fold.query)[0]
    return v3.predict(model, fold, vx, vy, forward)


def generated(method, fold, checkpoint, device, count, axes=()):
    if method in classic.METHODS:
        generator = classic.mtd_samples if method == "MTD-VSG" else classic.gmm_samples
        with patch.object(classic, "N_VIRTUAL", count):
            vx, vy, _ = generator(fold)
    else:
        with patch.object(deep, "DEEP_SAMPLE_COUNT", count):
            vx, vy = deep.generate_joint(method, fold.x, fold.y, checkpoint, device, fold.seed)
        vx = np.clip(vx, 0., 1.)
    if fold.design.kind == "laser":
        vy = np.maximum(vy, 0.)
    return snap_axes(vx, axes) if method in deep.DEEP_METHODS else vx, vy


def snap_axes(sites, axes):
    sites = sites.copy()
    for axis, levels, log_range in axes:
        x = sites[:, axis, None]
        if log_range:
            d = np.abs(np.exp(log_range*x) - np.exp(log_range*levels))
        else:
            d = np.abs(x - levels)
        sites[:, axis] = levels[np.argmin(d, axis=1)]
    return sites


def choose_eta(outer, held, pure_cv, aug_cv, contexts, step, global_weight=False):
    grid = ETA_GRID if step == .2 else np.linspace(0., 1., 11)
    scores = []
    for idx, base, aug, context in zip(held, pure_cv, aug_cv, contexts):
        diff = aug.mean - base.mean
        if not global_weight:
            diff = diff * context.trust
        errors = (base.mean[None, :] + grid[:, None] * diff - outer.y[idx])**2
        scores.append(np.average(errors, axis=1, weights=prior.group_weights(outer.groups[idx])))
    loss = np.mean(scores, axis=0)
    choice = loss.argmin()
    return float(grid[choice]), float(loss[choice])


class DualContext:
    """Keep observational and augmentation predictions common across ablation variants."""

    def __init__(self, outer, forward, builder=None, learners=LEARNERS):
        self.outer, self.forward, self.learners = outer, forward, learners
        self.builder = Contexts() if builder is None else builder
        self.parts, self.held = split_folds(outer, self.builder.snap)
        self.pure = {m: v3.real_only(m, outer, forward) for m in learners}
        self.pure_cv = {
            m: [v3.real_only(m, part, forward, cv=True) for part in self.parts]
            for m in learners}
        self.cache = {}

    def augmented(self, learner, fold, context, cv=False):
        key = learner, fold, context.x.tobytes(), context.y.tobytes(), cv
        if key not in self.cache:
            self.cache[key] = v3.predict(learner, fold, context.x, context.y, self.forward, cv=cv)
        return self.cache[key]

    def fit(self, levels, settings=DEFAULT, modes=("Raw", "Anchored"),
            global_stacking=False, calibration_repeats=1):
        arms, stacking = {}, {}
        for level, name in levels:
            _, contexts, info = self.builder.build(self.outer, level, settings, modes, calibration_repeats)
            nested = [self.builder.build(fold, level, settings, modes)[1] for fold in self.parts]
            for mode, context in contexts.items():
                priors = [part[mode] for part in nested]
                for learner in self.learners:
                    preds = [self.augmented(learner, fold, p, cv=True)
                             for fold, p in zip(self.parts, priors)]
                    eta, mse = choose_eta(self.outer, self.held, self.pure_cv[learner], preds, priors,
                                          settings.eta_step)
                    base = self.pure[learner]
                    aug = self.augmented(learner, self.outer, context)
                    naive, safe = pool_predictions(base, aug, context, eta)
                    meta = dict(info, eta_cv=eta, cv_mse=mse, m_cov=len(context.x))
                    arms[learner, f"UA-M2D ({mode})", name] = safe, naive, eta * context.trust, meta
                    if global_stacking and mode == "Anchored":
                        w, loss = choose_eta(self.outer, self.held, self.pure_cv[learner],
                                             preds, priors, settings.eta_step, global_weight=True)
                        # Hold the non-shrinking variance formula fixed for this spatial-weight ablation.
                        constant = replace(context, trust=np.ones_like(context.trust))
                        naive_w, safe_w = pool_predictions(base, aug, constant, w)
                        stack_info = dict(meta, eta_cv=w, cv_mse=loss)
                        stacking[learner, "Global-Stacking", name] = safe_w, naive_w, w * constant.trust, stack_info
        return arms, stacking


def auto_arms(arms, method="UA-M2D (Anchored)", output="UA-M2D (Auto)"):
    result = {}
    for learner in LEARNERS:
        choice = min(("0D", "2D"), key=lambda kind: arms[learner, method, kind][3]["cv_mse"])
        pred, naive, gamma, meta = arms[learner, method, choice]
        result[learner, output, "Auto"] = pred, naive, gamma, dict(meta, selected_mechanism=choice)
    return result


def plain_arms(pure):
    return {(learner, PURE, "none"): (pred, None, None, {}) for learner, pred in pure.items()}


def synth_fold(n, seed):
    sites, evaluation = test_design(MISSPEC)
    x, y, groups = sample(MISSPEC, n, seed)
    return models.Fold(MISSPEC, x, y, groups, sobol(MISSPEC.d, 12, seed), sites, seed), evaluation


def laser_fold(material, frame, seed, fraction, snap=False):
    frame = frame.reset_index(drop=True)
    design, x = laser_design(frame)
    geometry = attach_geometry(design, frame)
    y, groups = frame.depth_um.to_numpy(), frame.cond_id.to_numpy()
    roles = material_split(frame, x, seed)
    full = roles == "train"
    test = ~full
    train = full if fraction == 1. else scarce_train(frame, full, seed)
    query, truth = x[test], y[test]
    sites, pairs = evaluation_sites(design, query)
    candidates = sobol(design.d, 11, seed)
    pulse_range = np.ptp(np.log(frame.tau_fs.to_numpy()))

    def training_snap(xt):
        axes = ((2, np.unique(xt[:, 2]), 0.0), (4, np.unique(xt[:, 4]), pulse_range))
        return snap_axes(candidates, axes)

    if snap:
        pool = training_snap(x[train])
    else:
        pool = candidates.copy()
        for axis in (2, 4):
            values = np.unique(x[:, axis])
            pool[:, axis] = values[(pool[:, axis] * len(values)).astype(int)]
    fold = models.Fold(design, x[train], y[train], groups[train], pool, sites, seed)
    targets = frame.loc[test, ["block", "cond_id"]].assign(region=roles[test])
    meta = dict(benchmark="laser", material=material, seed=seed, train_fraction=fraction,
                n=int(train.sum()), n_train_conditions=len(np.unique(groups[train])))
    return fold, (query, truth, truth, targets, pairs, groups[test]), meta, geometry, (
        training_snap if snap else None), deep.laser_axes(frame, x, train)


def laser_scores(arms, meta, evaluation, blocks=("design", "ladder")):
    query, truth, obs, targets, pairs, groups = evaluation
    return [r for block in blocks for r in v3.evaluate_arms(
        arms, dict(meta, block=block), query, truth, obs,
        np.where(targets.block.eq(block), targets.region, "excluded"), pairs, groups)]


def condition_losses(arms, meta, evaluation):
    _, truth, _, targets, _, _ = evaluation
    records = []
    for (learner, method, level), (pred, _, _, _) in arms.items():
        records.append(targets.assign(material=meta["material"], seed=meta["seed"],
                                      train_fraction=meta["train_fraction"], model=learner,
                                      method=method, mechanism=level,
                                      squared=(truth-pred.mean[:len(truth)])**2))
    return pd.concat(records, ignore_index=True)


def summarize(rows, keys, filename, measures=MEASURES):
    frame = pd.DataFrame(rows)
    groups = frame.groupby(keys, sort=True, dropna=False)
    summary = groups[[k for k in measures if k in frame]].agg(["mean", "std"])
    summary.columns = ["_".join(name) for name in summary.columns]
    summary["n_seeds"] = groups.seed.nunique()
    table = summary.reset_index()
    if filename:
        table.to_csv(OUT / filename, index=False)
    return table


SCAN = {
    "ell_min": ("ell", (.05, .25, .5, 1.)),
    "B_boot": ("boot", (12, 50, 100)),
    "c_wn": ("wn", (.25, .5, 1.)),
    "tau0_over_noise": ("tau0", (.01, .05, .1)),
    "eta_step": ("eta_step", (.2, .1)),
}


def run_synthetic_ablations(seed, checkpoint, device):
    fold, evaluation = synth_fold(60, seed)
    forward = tab_forward(checkpoint, device, seed)
    dual = DualContext(fold, forward)
    meta = dict(benchmark=MISSPEC.name, n=60, seed=seed)
    rows = {name: [] for name in ("mcov", "baselines_m100", "variance_components", "hyperparams")}
    levels = (("L4", "L4"),)
    for m in (25, 50, 100, 200):
        arms, _ = dual.fit(levels, replace(DEFAULT, m=m))
        rows["mcov"].extend(v3.evaluate_arms(arms, dict(meta, m=m), *evaluation))

    arms = {}
    g = dual.builder.prepared(fold, "L4", .5, .5)[0]
    for method in (*GENERATORS, "Naive-Aug"):
        if method == "Naive-Aug":
            vx = fold.candidates[:100]
            vy = g(vx)
        else:
            vx, vy = generated(method, fold, checkpoint, device, 100)
        for learner in LEARNERS:
            pred = branch(learner, fold, vx, vy, forward) if method != "Naive-Aug" else v3.predict(
                learner, fold, vx, vy, forward)
            arms[learner, method, "L4"] = pred, None, None, {}
    rows["baselines_m100"].extend(v3.evaluate_arms(arms, dict(meta, m=100), *evaluation))

    for component in DECOMPOSITIONS:
        arms, _ = dual.fit(levels, replace(DEFAULT, decomposition=component), ("Anchored",))
        rows["variance_components"].extend(v3.evaluate_arms(
            arms, dict(meta, variant=component, material="synthetic", block="synthetic", train_fraction=1.),
            *evaluation))
    for parameter, (option, values) in SCAN.items():
        for value in values:
            settings = replace(DEFAULT, **{option: value})
            arms, _ = dual.fit(levels, settings, ("Anchored",),
                               calibration_repeats=3 if parameter == "B_boot" else 1)
            rows["hyperparams"].extend(v3.evaluate_arms(
                arms, dict(meta, parameter=parameter, value=value, is_default=value == getattr(DEFAULT, option)),
                *evaluation))
    print(f"Module 2 synthetic {seed} finished", flush=True)
    return rows, None, None


def run_laser_ablations(material, frame, seed, fraction, checkpoint, device):
    forward = tab_forward(checkpoint, device, seed)
    fold, evaluation, meta, geometry, _, _ = laser_fold(material, frame, seed, fraction)
    dual = DualContext(fold, forward)
    full, _ = dual.fit(LASER_LEVELS, modes=("Anchored",))
    native = auto_arms(full, output=AUTO)
    native_losses = condition_losses(native, meta, evaluation)
    rows = {"variance_components": [], "laser_snap_symmetry": []}
    if fraction == 1.:
        for variant in DECOMPOSITIONS:
            if variant == "Full-Additive":
                arms = full
            else:
                arms, _ = dual.fit(LASER_LEVELS, replace(DEFAULT, decomposition=variant), ("Anchored",))
            rows["variance_components"].extend(laser_scores(
                auto_arms(arms), dict(meta, variant=variant), evaluation, ("design",)))
    geometry.cache_clear()
    fold, evaluation, meta, geometry, snap, _ = laser_fold(material, frame, seed, fraction, snap=True)
    dual = DualContext(fold, forward, Contexts(snap=snap))
    snapped, _ = dual.fit(LASER_LEVELS, modes=("Anchored",))
    arms = auto_arms(snapped, output="UA-M2D (Auto, train snap)")
    snapped_losses = condition_losses(arms, meta, evaluation)
    rows["laser_snap_symmetry"].extend(laser_scores(arms, meta, evaluation))
    geometry.cache_clear()
    print(f"Module 2 laser {material} {seed} {fraction:.0%} finished", flush=True)
    return rows, native_losses, snapped_losses


def run_task(task, checkpoint, device):
    with threadpool_limits(limits=1):
        if isinstance(task, int):
            return run_synthetic_ablations(task, checkpoint, device)
        return run_laser_ablations(*task, checkpoint, device)


def baseline_200(table):
    old = pd.read_csv(LOCKED / "exp4.csv")
    use = old.benchmark.eq(MISSPEC.name) & old.n.eq(60) & old.mechanism.eq("L4")
    old = old[use].copy()
    old.method = old.method.replace({"Naive-Aug (m=200)": "Naive-Aug"})
    keys = ["benchmark", "n", "model", "method", "mechanism", "region"]
    metrics = [f"{m}_mean" for m in ("RMSE", "PICP", "NLL", "MPIW")]
    if old[old.method.eq("MTD-VSG")].empty:
        classic_rows = pd.read_csv(LOCKED / "exp4_runs.csv")
        use = (classic_rows.benchmark.eq(MISSPEC.name) & classic_rows.n.eq(60)
               & classic_rows.method.isin(GENERATORS) & ~classic_rows.mechanism.eq("L5"))
        classic_rows = classic_rows[use].assign(mechanism="L4")
        old = pd.concat([old, summarize(classic_rows, keys, None)])
    compare = old[keys + metrics].rename(columns={m: m.replace("_mean", "_m200_mean") for m in metrics})
    return table.merge(compare, on=keys, how="left")


def snap_comparison(rows, native, snapped):
    keys = ["material", "block", "train_fraction", "model", "region"]
    scores = summarize(rows, ["benchmark", *keys, "method", "mechanism"], None)
    scores = scores[scores.region.isin(("void", "extrap"))]
    locked = pd.read_csv(LOCKED / "exp5_laser.csv")
    full = locked[locked.method.eq(AUTO)]
    reference = full[keys + [m + "_mean" for m in ("RMSE", "PICP", "NLL")]]
    reference = reference.rename(columns={m + "_mean": "machine_grid_" + m for m in ("RMSE", "PICP", "NLL")})
    pure = pd.read_csv(LOCKED / "exp5_pure_condition_losses.csv")
    all_losses = pd.concat([pure, native, snapped], ignore_index=True)
    all_losses = all_losses[all_losses.region.isin(("void", "extrap"))]
    grouped = all_losses.groupby(keys + ["cond_id", "seed", "method"]).squared.mean().unstack("method")
    method = "UA-M2D (Auto, train snap)"
    records = []
    for idx, strata in grouped.groupby(level=keys):
        values = strata.dropna().groupby("cond_id").mean()
        rng = np.random.default_rng(SEEDS[0])
        picks = rng.integers(len(values), size=(2000, len(values)))
        rmse = np.sqrt(values.to_numpy()[picks].mean(axis=1))
        point = np.sqrt(values.mean(axis=0))
        differences = dict(zip(keys, idx), n_pairs=len(values))
        for label, reference_name in (("vs_pure", PURE), ("vs_machine_grid", AUTO)):
            diff = rmse[:, values.columns.get_loc(method)] - rmse[:, values.columns.get_loc(reference_name)]
            lower, upper = np.quantile(diff, [.025, .975])
            differences.update({f"delta_rmse_{label}": point[method] - point[reference_name],
                                f"lower_95_{label}": lower, f"upper_95_{label}": upper})
        records.append(differences)
    return scores.merge(reference, on=keys).merge(pd.DataFrame(records), on=keys)


def main(checkpoint, workers):
    start = perf_counter()
    checkpoint = checkpoint.resolve()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = list(load_real().groupby("material", sort=True))
    tasks = [*SEEDS, *((material, frame, seed, fraction)
                        for material, frame in data for seed in SEEDS for fraction in (.3, 1.))]
    grouped = {}
    native, snapped = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=set_threads, initargs=(2,)) as pool:
        for rows, a, b in pool.map(partial(run_task, checkpoint=checkpoint, device=device), tasks):
            for name, details in rows.items():
                grouped.setdefault(name, []).extend(details)
            if a is not None:
                native.append(a)
                snapped.append(b)
    common = ["benchmark", "model", "method", "mechanism", "region"]
    summarize(grouped["mcov"], common + ["n", "m"], "rev_ablation_mcov.csv")
    m100 = summarize(grouped["baselines_m100"], common + ["n", "m"], None)
    baseline_200(m100).to_csv(OUT / "rev_ablation_baselines_m100.csv", index=False)
    summarize(grouped["variance_components"], common + ["material", "block", "train_fraction", "variant"],
              "rev_ablation_variance_components.csv")
    summarize(grouped["hyperparams"], common + ["n", "parameter", "value", "is_default"],
              "rev_ablation_hyperparams.csv")
    native, snapped = pd.concat(native, ignore_index=True), pd.concat(snapped, ignore_index=True)
    snap_comparison(grouped["laser_snap_symmetry"], native, snapped).to_csv(
        OUT / "rev_ablation_laser_snap_symmetry.csv", index=False)
    # Full-Additive runs also supply Auto losses omitted from the original exports.
    with TemporaryDirectory(dir=OUT) as temporary:
        path = Path(temporary) / "auto.csv"
        native.to_csv(path, index=False)
        update_postprocess(path)
    print(f"Module 2 elapsed {perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.checkpoint, args.workers)
