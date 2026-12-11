"""Run the five-seed synthetic UA-M2D v3 experiments from §3."""
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[1]
for _d in (str(_REPO / "src" / "ua_m2d"), str(_REPO / "scripts")):
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

# Import the Stage 0v3b entry point before its v2 dependencies are used.
from stage0_v3 import (MODE_NAMES, TABLES, augmented, count_virtual_regions,
                       evaluate_arms, predict, real_only, select_eta)
from stage0_priors import build_contexts
from stage0_tabpfn import MISSPEC, REGIME_SHIFT, pool_predictions, run_tabpfn
from experiments import SEEDS, evaluation_sites, observation, record
from experiment_models import (FRACTIONS, MODELS, UNBOUNDED, Fold, inner_folds,
                               lbo, point_model, select_rhos, weighted_gp)
from run import region, sample
from vsg_baselines import predictions_for_fold
from vsg_models import sobol

PURE = "Pure-Data"
NAIVE = "Naive-Aug (m=200)"
V3 = tuple(f"UA-M2D v3 {name}" for name in MODE_NAMES)
KEYS = ("benchmark", "n", "model", "method", "mechanism", "region")


def summarize(rows, name, keys=KEYS):
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / f"{name}_runs.csv", index=False)
    metrics = [column for column in frame.select_dtypes("number").columns
               if column not in (*keys, "seed")]
    groups = frame.groupby(list(keys), sort=False, dropna=False)
    summary = groups[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_seeds"] = groups.seed.nunique()
    summary.reset_index().to_csv(TABLES / f"{name}.csv", index=False)


def test_design(design):
    design.signs = ((1, -1), (2, 1), (3, -1))
    design.pass_step = 1 / 29
    query = sobol(design.d, 9, SEEDS[0] + 1)
    truth, labels = design.f(query), region(design, query)
    sites, pairs = evaluation_sites(design, query, labels)
    return sites, (query, truth, observation(design, truth), labels, pairs)


def dual_context_arms(fold, parts, held, level, models, pure, pure_cv, forward):
    mechanism, *contexts = build_contexts(fold, level)
    contexts_cv = [build_contexts(part, level)[1:] for part in parts]
    arms = {}
    for index, (method, context) in enumerate(zip(V3, contexts)):
        priors = [pair[index] for pair in contexts_cv]
        counts = count_virtual_regions(region(fold.design, context.x))
        for model in models:
            eta, cv_mse = select_eta(model, fold, parts, held, priors, pure_cv[model], forward)
            aug, count = augmented(model, fold, context, forward, pure[model])
            naive, safe = pool_predictions(pure[model], aug, context, eta)
            info = dict(eta_cv=eta, cv_mse=cv_mse, m_cov=count,
                        virtual_counts={"synthetic": counts})
            arms[(model, method, level)] = (safe, naive, eta * context.trust, info)
    return mechanism, arms


def unbounded_and_gated(fold, parts):
    prior = fold.prior("L4")
    inner = [part.prior("L4") for part in parts]
    choice = select_rhos(parts, inner, fold, (None, 1))
    methods = (
        ("Unbounded LBO-CV (Loss)", UNBOUNDED[choice[None]], np.inf),
        ("v2 Gated Loss (c0=1)", prior.rho_max * FRACTIONS[choice[1]], prior.rho_max),
    )
    arms = {}
    for method, rho, cap in methods:
        _, pred = weighted_gp(fold.gp, prior.x, prior.y, rho * prior.probabilities,
                              tau2=prior.tau2)(fold.query)
        arms[("ARD-GP", method, "L4")] = (
            pred, None, None, dict(rho_selected=rho, rho_max=cap, m_eff=len(fold.y) * rho)
        )
    return arms


def mechanism_baselines(fold, level, mechanism, models, forward):
    x, y, query = fold.x, fold.y, fold.query
    vx = fold.candidates[:200]
    vy = mechanism(vx)
    arms = {}
    for model in models:
        shifted = real_only(model, fold, forward, mechanism=mechanism)
        if model == "TabPFN-v2":
            feature = forward(np.column_stack((x, mechanism(x))), y,
                              np.column_stack((query, mechanism(query))))
        else:
            feature = point_model(model, fold, x[:0], y[:0], y[:0], query,
                                  feature=mechanism)[0]
        naive = predict(model, fold, vx, vy, forward)
        arms[(model, "Residual-Shifting", level)] = (shifted, None, None, {})
        arms[(model, "Feature-Aug", level)] = (feature, None, None, {})
        arms[(model, NAIVE, level)] = (naive, None, None, {"m_cov": len(vx)})
    return arms


def calibration_rows(arms, safe, metadata, evaluation):
    rows = [dict(row, variance="Safe Var" if row["method"] in V3 else "Native")
            for row in safe if row["method"] in (PURE, NAIVE, *V3)]
    for (model, method, level), (_, naive, _, _) in arms.items():
        if naive is not None:
            info = dict(metadata, model=model, method=method, mechanism=level, variance="Naive Var")
            rows.extend(record(naive, info, *evaluation))
    return rows


def run_synthetic(tabpfn):
    results = dict(exp2=[], exp3=[], exp4=[], exp4_regime_shift=[])
    configs = [(MISSPEC, n) for n in (15, 30, 60, 120, 240)] + [(REGIME_SHIFT, 60)]
    for design, n in configs:
        sites, evaluation = test_design(design)
        main_benchmark = design is MISSPEC
        full_models = n in (30, 60)
        models = MODELS if full_models else ("ARD-GP",)
        levels = ("L4", "L5") if main_benchmark and full_models else ("L4",)
        for seed in SEEDS:
            forward = partial(tabpfn, seed=seed)
            x, y, groups = sample(design, n, seed)
            fold = Fold(design, x, y, groups, sobol(design.d, 12, seed), sites, seed)
            splits = lbo(x, groups, seed)
            parts = inner_folds(fold)
            held = [test for _, test in splits]
            fold.folds = [(train, test, part.gp) for (train, test), part in zip(splits, parts)]
            pure = {model: real_only(model, fold, forward) for model in models}
            pure_cv = {model: [real_only(model, part, forward, cv=True) for part in parts]
                       for model in models}
            common = {(model, PURE): (pred, None, None, {}) for model, pred in pure.items()}
            if full_models:
                common.update({(model, method): (pred, None, None, info)
                               for model, method, pred, info in predictions_for_fold(tabpfn, fold)})
            metadata = dict(benchmark=design.name, n=n, seed=seed)
            for level in levels:
                mechanism, dual = dual_context_arms(fold, parts, held, level, models, pure,
                                                   pure_cv, forward)
                if level == "L4" and main_benchmark:
                    exp2 = {key: val for key, val in dual.items() if key[0] == "ARD-GP"}
                    exp2[("ARD-GP", PURE, level)] = common[("ARD-GP", PURE)]
                    exp2.update(unbounded_and_gated(fold, parts))
                    results["exp2"].extend(evaluate_arms(exp2, metadata, *evaluation))
                if full_models:
                    arms = {(model, name, level): arm for (model, name), arm in common.items()}
                    arms.update(dual)
                    arms.update(mechanism_baselines(fold, level, mechanism, models, forward))
                    evaluated = evaluate_arms(arms, metadata, *evaluation)
                    key = "exp4" if main_benchmark else "exp4_regime_shift"
                    results[key].extend(evaluated)
                    if main_benchmark and n == 60 and level == "L4":
                        results["exp3"].extend(calibration_rows(arms, evaluated, metadata, evaluation))
            print(f"Synthetic {design.name} n={n} seed={seed}", flush=True)

    for name, rows in results.items():
        summarize(rows, name, (*KEYS, "variance") if name == "exp3" else KEYS)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    TABLES.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with threadpool_limits(limits=1):
        run_synthetic(partial(run_tabpfn, args.checkpoint, device))
    print(f"Synthetic Exp 2–4 completed in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
