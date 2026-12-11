"""Run UA-M2D v3 Exp 5 and paired condition bootstrap intervals."""
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[1]
for _d in (str(_REPO / "src" / "ua_m2d"), str(_REPO / "scripts")):
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from stage0_v3 import (TABLES, evaluate_arms, fit_case, laser_virtual_regions,
                      run_tabpfn)
from experiment_models import Fold, REGIONS, calibrate, point_model
from experiments import SEEDS, evaluation_sites
from laser_experiment import attach_geometry
from run import laser_design, load_real, material_split
from vsg_baselines import MECHANISM as VSG_MECHANISM, predictions_for_fold
from vsg_models import sobol

PURE = ("Pure-Data", "none")
AUTO = "v3 Anchored (Auto-Mech)"
STRATA = ["material", "block", "train_fraction"]
ARMS = ["method", "mechanism"]
RUN_KEYS = STRATA + ["model", "region"] + ARMS
N_BOOTSTRAPS = 2_000


def scarce_train(frame, full, seed):
    strata = frame.loc[full, ["block", "f_kHz", "cond_id"]].drop_duplicates()
    rng = np.random.default_rng(seed + 30)
    selected = set()
    for _, part in strata.groupby(["block", "f_kHz"], sort=True):
        ids = np.sort(part.cond_id.unique())
        selected.update(rng.choice(ids, size=max(1, round(0.30 * len(ids))), replace=False))
    return full & frame.cond_id.isin(selected).to_numpy()


def fit_arms(fold, forward, classify_virtual):
    forward_here = lambda x, y, query: forward(x, y, query, fold.seed)
    arms = fit_case(fold, forward_here, True, classify_virtual)
    for model, method, pred, info in predictions_for_fold(forward, fold):
        arms[model, method, VSG_MECHANISM] = (pred, None, None, info)

    mechanism = calibrate(fold.design, fold.gp, fold.x, fold.y, fold.groups,
                          fold.candidates[:768], "L4-2D")
    empty = fold.x[:0], fold.y[:0], fold.y[:0]
    for model, method, _ in tuple(arms):
        if method != "Pure-Data":
            continue
        if model == "TabPFN-v2":
            train_x = np.column_stack((fold.x, mechanism(fold.x)))
            query = np.column_stack((fold.query, mechanism(fold.query)))
            pred = forward_here(train_x, fold.y, query)
        else:
            pred = point_model(model, fold, *empty, fold.query, feature=mechanism)[0]
        arms[model, "Feature-Aug (2D)", "2D"] = (pred, None, None, {})
    return arms


def fit_material(item, checkpoint):
    material, frame = item
    frame = frame.reset_index(drop=True)
    design, x = laser_design(frame)
    attach_geometry(design, frame)
    y, groups = frame.depth_um.to_numpy(), frame.cond_id.to_numpy()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    rows, losses = [], []

    def forward(train_x, train_y, query, seed):
        return run_tabpfn(checkpoint, device, train_x, train_y, query, seed=seed)

    with threadpool_limits(limits=1):
        for seed in SEEDS:
            roles = material_split(frame, x, seed)
            full = roles == "train"
            test = ~full
            query, truth = x[test], y[test]
            sites, pairs = evaluation_sites(design, query)
            classify = laser_virtual_regions(frame, x, roles)
            candidates = sobol(design.d, 11, seed)
            for axis in (2, 4):
                values = np.unique(x[:, axis])
                candidates[:, axis] = values[(candidates[:, axis] * len(values)).astype(int)]
            targets = frame.loc[test, ["block", "cond_id"]].assign(region=roles[test])
            for fraction, train in ((0.30, scarce_train(frame, full, seed)), (1.0, full)):
                fold = Fold(design, x[train], y[train], groups[train], candidates, sites, seed)
                arms = fit_arms(fold, forward, classify)
                meta = dict(material=material, seed=seed, train_fraction=fraction,
                            n=int(train.sum()), n_train_conditions=np.unique(groups[train]).size)
                for block in ("design", "ladder"):
                    labels = np.where(targets.block.eq(block), roles[test], "excluded")
                    rows.extend(evaluate_arms(arms, dict(meta, block=block), query, truth,
                                              truth, labels, pairs, groups[test]))
                for (model, method, mechanism), (pred, _, _, _) in arms.items():
                    losses.append(targets.assign(material=material, seed=seed,
                                                 train_fraction=fraction, model=model,
                                                 method=method, mechanism=mechanism,
                                                 squared=(truth - pred.mean[:len(query)])**2))
                print(f"Exp 5 {material} seed={seed} fraction={fraction:.2f} "
                      f"slots={int(train.sum())} complete", flush=True)
    return rows, losses


def references(method, mechanism):
    yield PURE
    if method == AUTO:
        for kind in ("0D", "2D"):
            yield f"v3 Anchored ({kind})", kind
    elif method.startswith("v3 Anchored"):
        yield f"v3 Raw ({mechanism})", mechanism


def paired_intervals(losses):
    # Repeated slots within condition and seed are averaged first. Each observed
    # test condition is then equally weighted, including when dense holdouts
    # vary by seed. A bootstrap draw is shared by every method in the stratum.
    keys = STRATA + ["model", "region", "cond_id"] + ARMS
    by_seed = pd.concat(losses, ignore_index=True).groupby(keys + ["seed"]).squared.mean()
    by_condition = by_seed.groupby(level=keys).mean()
    rng = np.random.default_rng(SEEDS[0])
    rows = []
    for (material, block, fraction, model), current in by_condition.groupby(level=STRATA + ["model"]):
        current = current.droplevel(STRATA + ["model"]).unstack(ARMS)
        points, draws, sizes = {}, {}, {}
        for region in REGIONS:
            if region not in current.index.get_level_values("region"):
                continue
            values = current.xs(region).to_numpy()
            size = len(values)
            picks = rng.integers(size, size=(N_BOOTSTRAPS, size))
            points[region] = np.sqrt(values.mean(axis=0))
            draws[region] = np.sqrt(values[picks].mean(axis=1))
            sizes[region] = size
        points["macro"] = np.mean(list(points.values()), axis=0)
        draws["macro"] = np.mean(list(draws.values()), axis=0)
        sizes["macro"] = sum(sizes.values())
        for method, mechanism in current.columns:
            if (method, mechanism) == PURE:
                continue
            treated = current.columns.get_loc((method, mechanism))
            for reference, ref_mechanism in references(method, mechanism):
                control = current.columns.get_loc((reference, ref_mechanism))
                for region in points:
                    point = points[region][treated] - points[region][control]
                    diff = draws[region][:, treated] - draws[region][:, control]
                    lower, upper = (np.quantile(diff, [0.025, 0.975])
                                    if sizes[region] > 1 else (np.nan, np.nan))
                    rows.append(dict(material=material, block=block, train_fraction=fraction,
                                     model=model, region=region, method=method, mechanism=mechanism,
                                     reference=reference, reference_mechanism=ref_mechanism,
                                     n_pairs=sizes[region], n_seeds=len(SEEDS),
                                     delta_rmse=point, lower_95=lower, upper_95=upper))
    return pd.DataFrame(rows)


def save_outputs(rows, losses):
    TABLES.mkdir(parents=True, exist_ok=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(TABLES / "exp5_laser_runs.csv", index=False)
    columns = [name for name in raw.select_dtypes("number") if name not in (*RUN_KEYS, "seed")]
    grouped = raw.groupby(RUN_KEYS, sort=False)
    summary = grouped[columns].agg(["mean", "std"])
    summary.columns = ["_".join(key) for key in summary.columns]
    variance_gain = "min_safe_minus_naive_var"
    summary[f"{variance_gain}_min"] = grouped[variance_gain].min()
    summary.reset_index().to_csv(TABLES / "exp5_laser.csv", index=False)
    paired_intervals(losses).to_csv(TABLES / "exp5_paired_bootstrap.csv", index=False)

    keys = ["material", "train_fraction", "model"]
    choices = raw.loc[raw.method.eq(AUTO), keys + ["seed", "selected_mechanism"]].drop_duplicates()
    counts = choices.groupby(keys).selected_mechanism.value_counts().unstack(fill_value=0)
    counts = counts.reindex(columns=["0D", "2D"], fill_value=0)
    counts = counts.rename_axis(columns="selected_mechanism").stack().rename("count").reset_index()
    counts["n_seeds"] = counts.groupby(keys)["count"].transform("sum")
    counts["proportion"] = counts["count"] / counts.n_seeds
    counts.to_csv(TABLES / "exp5_auto_mech_selection.csv", index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    start = perf_counter()
    data = load_real()
    rows, losses = [], []
    print(f"Exp 5 v3 started: {len(data)} slots, {len(SEEDS)} seeds, "
          f"{args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for results, observations in pool.map(fit_material, data.groupby("material", sort=True),
                                             repeat(args.checkpoint.resolve())):
            rows.extend(results)
            losses.extend(observations)
    save_outputs(rows, losses)
    print(f"Exp 5 v3 finished: {len(rows)} metric rows, {perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
