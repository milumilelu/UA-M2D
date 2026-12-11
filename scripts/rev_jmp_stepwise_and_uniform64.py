"""Read-only JMP supplementary evaluation on the 4-material real laser dataset:
1) UA-M2D (Uniform, q=0) across all 64 extrapolation pairings (design + ladder) and interior voids;
2) Direct-Physics VSG (m=200, 0D-BL & 2D-EO) and unpooled single-branch physics VSG on real laser splits.
Writes only new files under results/revision_tables/ without modifying any locked CSVs.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[1]
for _d in (str(_REPO / "src" / "ua_m2d"), str(_REPO / "scripts")):
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.machinery import SourcelessFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
import sys
from time import perf_counter

_SK161_SITE = r"C:\Users\RZF\.gemini\antigravity\brain\d212e285-7bb3-441e-a886-4316e1f1739c\scratch\sk161_pkgs"
_EXTRA_SITE = r"C:\Users\RZF\.gemini\antigravity\brain\d212e285-7bb3-441e-a886-4316e1f1739c\scratch\pure_pkgs"
for _p in (_EXTRA_SITE, _SK161_SITE):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import rev_ablations as rev
from experiments import SEEDS
from laser_experiments import N_BOOTSTRAPS, REGIONS
from rev_baselines_and_runtime import STACK, stacking_arms
from rev_postprocess import adjust, paired_bootstrap, test_outcome
from run import load_real

DIRECT_M200 = "Direct-Physics VSG"
UNPOOLED_M100 = "Unpooled-Maximin"
UNIFORM_AUTO = "UA-M2D (Uniform, q=0)"
SPATIAL_AUTO = "UA-M2D (Auto)"


def evaluate_laser_task(task, checkpoint, device):
    material, frame, fraction, seed = task
    forward = rev.tab_forward(checkpoint, device, seed)
    with threadpool_limits(limits=1):
        fold, evaluation, meta, geometry, _, _ = rev.laser_fold(material, frame, seed, fraction)
        dual = rev.DualContext(fold, forward)

        # 1. Pure-Data + Spatial UA-M2D (Raw/Anchored 0D, 2D, Auto)
        ua_arms, _ = dual.fit(rev.LASER_LEVELS)
        ua_arms.update(rev.auto_arms(ua_arms))

        # 2. Uniform pooling mode (q=0): 0D, 2D, and fold-local LBO-CV Auto
        unif_per_level = {}
        for level, name in rev.LASER_LEVELS:
            unif_per_level.update(stacking_arms(dual, ((level, name),)))
        unif_auto = rev.auto_arms(unif_per_level, STACK, UNIFORM_AUTO)

        # 3. Direct-Physics VSG (m=200 Sobol, unit weights, native learner variance)
        #    plus single-branch Unpooled-Maximin (m=100, unit weights, native variance)
        direct_arms = {}
        vx_200 = fold.candidates[:200]
        for level, name in rev.LASER_LEVELS:
            g, contexts, _ = dual.builder.build(fold, level)
            vy_200 = g(vx_200)
            raw_ctx = contexts["Raw"]
            anch_ctx = contexts["Anchored"]
            for learner in rev.LEARNERS:
                pred_200 = rev.v3.predict(learner, fold, vx_200, vy_200, forward)
                direct_arms[learner, f"{DIRECT_M200} ({name})", name] = (pred_200, None, None, {"m_cov": len(vx_200)})

                pred_unp_raw = dual.augmented(learner, fold, raw_ctx)
                direct_arms[learner, f"{UNPOOLED_M100} (Unanch., {name})", name] = (
                    pred_unp_raw, None, None, {"m_cov": len(raw_ctx.x)}
                )
                pred_unp_anch = dual.augmented(learner, fold, anch_ctx)
                direct_arms[learner, f"{UNPOOLED_M100} (Anch., {name})", name] = (
                    pred_unp_anch, None, None, {"m_cov": len(anch_ctx.x)}
                )

        all_arms = {
            **rev.plain_arms(dual.pure),
            **ua_arms,
            **unif_per_level,
            **unif_auto,
            **direct_arms,
        }
        score_rows = rev.laser_scores(all_arms, meta, evaluation, blocks=("design", "ladder"))
        loss_df = rev.condition_losses(all_arms, meta, evaluation)
        geometry.cache_clear()
        print(f"[JMP-Supp] {material} seed={seed} frac={fraction:.0%} done", flush=True)
        return score_rows, loss_df


def compute_paired_vs_pure(losses_df):
    strata = ["material", "block", "train_fraction"]
    arms_cols = ["method", "mechanism"]
    keys = strata + ["model", "region", "cond_id"] + arms_cols
    by_seed = losses_df.groupby(keys + ["seed"]).squared.mean()
    by_condition = by_seed.groupby(level=keys).mean()
    rng = np.random.default_rng(SEEDS[0])
    rows = []
    pure_key = (rev.PURE, "none")

    for (material, block, fraction, model), current in by_condition.groupby(level=strata + ["model"]):
        current = current.droplevel(strata + ["model"]).unstack(arms_cols)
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
        control = current.columns.get_loc(pure_key)
        for method, mechanism in current.columns:
            if (method, mechanism) == pure_key:
                continue
            treated = current.columns.get_loc((method, mechanism))
            for region in points:
                point = points[region][treated] - points[region][control]
                diff = draws[region][:, treated] - draws[region][:, control]
                lower, upper = (np.quantile(diff, [0.025, 0.975])
                                if sizes[region] > 1 else (np.nan, np.nan))
                p_two = min(1.0, 2.0 * (1 + min((diff <= 0).sum(), (diff >= 0).sum())) / (len(diff) + 1))
                rows.append(dict(
                    material=material, block=block, train_fraction=fraction,
                    model=model, region=region, method=method, mechanism=mechanism,
                    n_pairs=sizes[region], delta_rmse=point,
                    lower_95=lower, upper_95=upper,
                    ci_outcome=str(test_outcome(lower, upper)),
                    p_bootstrap=p_two,
                ))
    return pd.DataFrame(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = perf_counter()

    data = list(load_real().groupby("material", sort=True))
    tasks = [
        (material, frame, fraction, seed)
        for material, frame in data
        for fraction in (0.30, 1.0)
        for seed in SEEDS
    ]
    all_scores, all_losses = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=rev.set_threads, initargs=(2,)) as pool:
        fn = partial(evaluate_laser_task, checkpoint=checkpoint, device=device)
        for s_rows, l_df in pool.map(fn, tasks):
            all_scores.extend(s_rows)
            all_losses.append(l_df)

    keys = ["material", "block", "train_fraction", "model", "method", "mechanism", "region"]
    summary = rev.summarize(all_scores, keys, "rev_jmp_stepwise_and_uniform64.csv")
    losses_cat = pd.concat(all_losses, ignore_index=True)
    paired = compute_paired_vs_pure(losses_cat)
    paired.to_csv(rev.OUT / "rev_jmp_stepwise_paired_bootstrap.csv", index=False)

    # Print concise summary for Table 4 columns & multiplicity families
    print("\n================ TABLE 4 SUMMARY ================")
    extrap_64 = paired[paired.region.eq("extrap")]
    wlt_64 = extrap_64.groupby(["method", "mechanism"]).agg(
        W=("ci_outcome", lambda s: int((s == "W").sum())),
        L=("ci_outcome", lambda s: int((s == "L").sum())),
        Tie=("ci_outcome", lambda s: int((s == "Tie").sum())),
        mean_delta=("delta_rmse", "mean"),
    ).reset_index()

    mw = summary[summary.block.eq("design") & summary.region.eq("extrap")].groupby(
        ["train_fraction", "method", "mechanism"]
    )[["RMSE_mean", "PICP_mean", "NLL_mean", "MPIW_mean"]].mean().unstack("train_fraction")

    print("\n--- All 64 Extrapolation Pairings: W / L / Tie (mean paired delta_rmse) ---")
    print(wlt_64.to_string(index=False))

    print("\n--- Main Window (30% & 100%) Mean RMSE / PICP / NLL / MPIW ---")
    for (mth, mech), row in mw.iterrows():
        r30, p30, n30, w30 = row[("RMSE_mean", 0.3)], row[("PICP_mean", 0.3)], row[("NLL_mean", 0.3)], row[("MPIW_mean", 0.3)]
        r100, p100, n100, w100 = row[("RMSE_mean", 1.0)], row[("PICP_mean", 1.0)], row[("NLL_mean", 1.0)], row[("MPIW_mean", 1.0)]
        print(f"{mth:34s} [{mech:4s}] | 30%: RMSE={r30:6.2f}, PICP={100*p30:5.1f}%, NLL={n30:5.2f}, MPIW={w30:6.2f} "
              f"| 100%: RMSE={r100:6.2f}, PICP={100*p100:5.1f}%, NLL={n100:5.2f}, MPIW={w100:6.2f}")

    print("\n--- Multiplicity-Adjusted Counts (Holm & BH, alpha=0.05) ---")
    for target_method in (SPATIAL_AUTO, UNIFORM_AUTO, f"{DIRECT_M200} (0D)", f"{DIRECT_M200} (2D)"):
        sub = extrap_64[extrap_64.method.eq(target_method)].copy()
        if sub.empty:
            continue
        fams = {
            "100pct_main_16": sub.block.eq("design") & sub.train_fraction.eq(1.0),
            "all_main_32": sub.block.eq("design"),
            "all_extrap_64": pd.Series(True, index=sub.index),
        }
        print(f"\nMethod: {target_method}")
        for fname, fmask in fams.items():
            fsub = sub[fmask]
            holm, bh = adjust(fsub.p_bootstrap)
            for cname, pvals in (("raw_p", fsub.p_bootstrap.to_numpy()), ("Holm", holm), ("BH", bh)):
                w = int(((pvals < 0.05) & (fsub.delta_rmse.to_numpy() < 0)).sum())
                l = int(((pvals < 0.05) & (fsub.delta_rmse.to_numpy() > 0)).sum())
                t = len(pvals) - w - l
                print(f"  {fname:16s} | {cname:5s}: {w:2d} W / {l:2d} L / {t:2d} Tie")

    print("\n--- Multi-Pass (ladder) & Interior Void Summary ---")
    other_zones = summary[
        ((summary.block.eq("design") & summary.region.eq("void")) |
         (summary.block.eq("ladder") & summary.region.isin(("void", "extrap"))))
        & summary.method.isin((rev.PURE, f"{DIRECT_M200} (0D)", f"{DIRECT_M200} (2D)", SPATIAL_AUTO, UNIFORM_AUTO))
    ].groupby(["block", "train_fraction", "region", "method"])[["RMSE_mean", "PICP_mean", "NLL_mean"]].mean()
    print(other_zones.round(3).to_string())
    print(f"\nCompleted in {perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
