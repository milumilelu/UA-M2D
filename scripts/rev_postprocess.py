"""Reconstruct the JMS revision tables from locked results and condition losses."""
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[1]
for _d in (str(_REPO / "src" / "ua_m2d"), str(_REPO / "scripts")):
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
from argparse import ArgumentParser
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LOCKED = _REPO / "results" / "summary_tables"
OUT = _REPO / "results" / "revision_tables"
from run import load_real, material_split, laser_design

SEEDS = tuple(range(20261130, 20261135))
AUTO = "v3 Anchored (Auto-Mech)"
PURE = "Pure-Data"
KEY = ["material", "block", "train_fraction", "model", "region"]
ARM = ["method", "mechanism"]
METRICS = ["RMSE", "PICP", "NLL", "MPIW"]
TRAIN = {0.3: "train_30", 1.0: "train_100"}


def scarce_train(frame, full, seed):
    """The original Exp 5 stratified choice of training conditions."""
    strata = frame.loc[full, ["block", "f_kHz", "cond_id"]].drop_duplicates()
    rng = np.random.default_rng(seed + 30)
    selected = set()
    for _, part in strata.groupby(["block", "f_kHz"], sort=True):
        ids = np.sort(part.cond_id.unique())
        selected.update(rng.choice(ids, size=max(1, round(0.30 * len(ids))), replace=False))
    return full & frame.cond_id.isin(selected).to_numpy()


def dataset_partitions(data):
    rows = []
    for material, frame in data.groupby("material", sort=True):
        frame = frame.reset_index(drop=True)
        _, x = laser_design(frame)
        for seed in SEEDS:
            roles = material_split(frame, x, seed)
            full = roles == "train"
            masks = dict(train_100=full, train_30=scarce_train(frame, full, seed))
            masks.update({f"test_{region}": roles == region for region in ("dense", "void", "extrap")})
            for block, part in frame.groupby("block"):
                row = dict(material=material, block=block, seed=seed,
                           n_grooves=len(part), n_unique_conds=part.cond_id.nunique())
                for split, mask in masks.items():
                    portion = part.loc[mask[part.index]]
                    row[f"{split}_n_conds"] = portion.cond_id.nunique()
                    row[f"{split}_n_grooves"] = len(portion)
                rows.append(row)
    raw = pd.DataFrame(rows)
    keys = ["material", "block", "n_grooves", "n_unique_conds"]
    out = raw.drop(columns="seed").groupby(keys).agg(["mean", "min", "max"])
    out.columns = ["_".join(c) for c in out.columns]
    return out.reset_index()


def test_outcome(lower, upper):
    return np.select([upper < 0, lower > 0], ["W", "L"], default="Tie")


def metric_table(metrics, intervals, regions):
    interval_cols = KEY + ARM + ["n_pairs", "delta_rmse", "lower_95", "upper_95"]
    use = metrics.region.isin(regions)
    cols = KEY + ARM + [f"{m}_{stat}" for m in METRICS for stat in ("mean", "std")]
    table = metrics.loc[use, cols].merge(intervals[interval_cols], on=KEY + ARM, how="left")
    table["ci_outcome"] = test_outcome(table.lower_95, table.upper_95)
    table.loc[table.method.eq(PURE), "ci_outcome"] = "Reference"
    return table.sort_values(KEY + ARM)


def by_condition(losses):
    return losses.groupby(KEY + ["cond_id", "seed", "method"], as_index=False).squared.mean()


def paired_bootstrap(comparison):
    """Equal condition weights after averaging repeated slots and paired seeds."""
    paired = comparison.dropna(subset=["Pure", "Auto"])
    paired = paired.groupby("cond_id")[["Pure", "Auto"]].mean()
    values = paired.to_numpy()
    rng = np.random.default_rng(SEEDS[0])
    picks = rng.integers(len(values), size=(2000, len(values)))
    boot = np.sqrt(values[picks].mean(axis=1))
    diff = boot[:, 1] - boot[:, 0]
    # Add one at each tail to avoid claiming a zero p-value from finite draws.
    p = min(1., 2 * (1 + min((diff <= 0).sum(), (diff >= 0).sum())) / (len(diff) + 1))
    return p, len(values)


def adjust(pvalues):
    values = pvalues.to_numpy()
    order = np.argsort(values)
    ranks = np.arange(1, len(order) + 1)
    ordered = values[order]
    holm = np.minimum(1, np.maximum.accumulate(ordered * (len(order) - ranks + 1)))
    bh = np.minimum(1, np.minimum.accumulate((ordered * len(order) / ranks)[::-1])[::-1]
                    ) if len(order) else np.array([])
    inverse = np.argsort(order)
    return holm[inverse], bh[inverse]


def per_material(table, pure, auto):
    measures = [f"{m}_mean" for m in METRICS]
    base = table[table.method.eq(PURE)][KEY + measures]
    treatment = table[table.method.eq(AUTO)].drop(columns=ARM + [f"{m}_std" for m in METRICS])
    out = base.merge(treatment, on=KEY, suffixes=("_Pure", "_Auto"))
    out = out.rename(columns={f"{m}_mean_{method}": f"{method}_{m}"
                              for m in METRICS for method in ("Pure", "Auto")})
    out["rel_delta_rmse_pct"] = 100 * (out.Auto_RMSE / out.Pure_RMSE - 1)
    out["mean_rmse_difference"] = out.Auto_RMSE - out.Pure_RMSE
    out["p_bootstrap"] = np.nan
    out["bootstrap_n_conditions"] = np.nan
    if auto is not None:
        losses = by_condition(pd.concat([pure, auto], ignore_index=True))
        for idx, part in losses[losses.region.isin(("void", "extrap"))].groupby(KEY):
            paired = part.pivot(index=["cond_id", "seed"], columns="method", values="squared")
            if {PURE, AUTO} <= set(paired):
                pval, n = paired_bootstrap(paired.rename(columns={PURE: "Pure", AUTO: "Auto"}))
                mask = out[KEY].eq(pd.Series(idx, index=KEY)).all(axis=1)
                out.loc[mask, ["p_bootstrap", "bootstrap_n_conditions"]] = [pval, n]

    design = out.region.eq("extrap") & out.block.eq("design") & out.train_fraction.eq(1.)
    families = {"100pct_design_extrap": design, "all_extrap": out.region.eq("extrap")}
    counts = []
    selected_fields = ["Pure_" + m for m in METRICS] + ["Auto_" + m for m in METRICS]
    selected_fields += ["rel_delta_rmse_pct", "mean_rmse_difference", "delta_rmse"]
    aggregates = []
    for idx, part in out.groupby(["block", "train_fraction", "region"]):
        robust = part[~(part.material.eq("CFRP") & part.model.eq("TabPFN-v2"))]
        for name, values in (("mean", part[selected_fields].mean()),
                             ("median", part[selected_fields].median()),
                             ("mean_excluding_CFRP_TabPFN", robust[selected_fields].mean())):
            aggregates.append(dict(zip(("block", "train_fraction", "region"), idx),
                                   row_type=name, **values.to_dict()))
    for name, mask in families.items():
        subset = out.loc[mask & out.p_bootstrap.notna()]
        adjusted = adjust(subset.p_bootstrap)
        for correction, p in zip(("raw", "Holm", "BH"), (subset.p_bootstrap, *adjusted)):
            column = f"{name}_{correction}"
            out.loc[subset.index, f"p_{column}"] = np.asarray(p)
            outcome = np.select([(p < .05) & subset.delta_rmse.lt(0),
                                 (p < .05) & subset.delta_rmse.gt(0)], ["W", "L"], default="Tie")
            out.loc[subset.index, f"outcome_{column}"] = outcome
            counts.append(dict(row_type="family_count", family=name, adjustment=correction,
                               n_comparisons=int(mask.sum()), n_available=len(outcome),
                               W=int((outcome == "W").sum()), L=int((outcome == "L").sum()),
                               Tie=int((outcome == "Tie").sum())))
    return pd.concat([out.assign(row_type="material_model"), pd.DataFrame(aggregates),
                      pd.DataFrame(counts)], ignore_index=True)


def table4(table):
    extrap = table[(~table.method.eq(PURE)) & table.region.eq("extrap")]
    counts = extrap.groupby(ARM).ci_outcome.value_counts().unstack(fill_value=0)
    counts = counts.reindex(columns=["W", "L", "Tie"], fill_value=0)
    counts["n_comparisons"] = counts.sum(axis=1)
    return counts.reset_index()


def cfrp_conditions(data, pure, auto):
    part = data[data.material.eq("CFRP") & data.block.eq("ladder")]
    part = part[part.f_kHz.eq(part.f_kHz.max())]
    physical = part.groupby("cond_id", as_index=False).agg(
        f_kHz=("f_kHz", "first"), v_mm_s=("v_mm_s", "first"),
        h_um=("h_um", "first"), tau_fs=("tau_fs", "first"),
        N=("N", lambda x: ",".join(f"{n:g}" for n in sorted(x.unique()))),
        n_grooves=("depth_um", "size"), actual_mean_depth_um=("depth_um", "mean"))
    losses = by_condition(pd.concat([pure, auto], ignore_index=True) if auto is not None else pure)
    use = losses.material.eq("CFRP") & losses.block.eq("ladder") & losses.region.eq("extrap")
    losses = losses.loc[use]
    keys = ["cond_id", "train_fraction", "model"]
    wide = losses.groupby(keys + ["method"]).squared.mean().unstack("method")
    wide = wide.rename(columns={PURE: "Pure_MSE", AUTO: "Auto_MSE"}).reset_index()
    if "Auto_MSE" not in wide:
        wide["Auto_MSE"] = np.nan
    for method in ("Pure", "Auto"):
        mse = wide[f"{method}_MSE"]
        wide[f"{method}_RMSE"] = np.sqrt(mse)
        by_case = wide.groupby(["train_fraction", "model"])[f"{method}_MSE"]
        wide[f"leave_one_out_{method}_RMSE"] = np.sqrt(
            (by_case.transform("sum", min_count=1) - mse) / (by_case.transform("size") - 1))
    wide["leave_one_out_delta_rmse"] = wide.leave_one_out_Auto_RMSE - wide.leave_one_out_Pure_RMSE
    return physical.merge(wide, on="cond_id").sort_values(["train_fraction", "model", "cond_id"])


def stability(selection, runs):
    keys = ["material", "train_fraction", "model"]
    # Collapse the locked run table to its single choice per seed before pooling.
    per_run = runs.loc[runs.method.eq(AUTO), keys + ["seed", "selected_mechanism"]].drop_duplicates()
    material = per_run.groupby(keys[:2] + ["selected_mechanism"], as_index=False).size()
    material = material.rename(columns={"size": "count"}).assign(model="All")
    combined = pd.concat([selection[keys + ["selected_mechanism", "count"]], material],
                         ignore_index=True)
    grid = combined[keys].drop_duplicates().merge(
        pd.DataFrame({"selected_mechanism": ["0D", "2D"]}), how="cross")
    out = grid.merge(combined, on=keys + ["selected_mechanism"], how="left")
    out["count"] = out["count"].fillna(0).astype(int)
    group = out.groupby(keys)["count"]
    n = group.transform("sum")
    p = out["count"] / n
    z = 1.959963984540054
    center = (p + z*z/(2*n)) / (1+z*z/n)
    width = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return out.assign(n_choices=n, proportion=p, wilson_lower_95=(center-width).clip(0, 1),
                      wilson_upper_95=(center+width).clip(0, 1),
                      agreement_rate=(group.transform("max") / n).where(out.model.ne("All")))


def tabddpm_breakdown(table, pure, deep):
    methods = [PURE, "TabDDPM", "WGAN-GP", "TabFlow", AUTO]
    use = table.block.eq("design") & table.region.eq("extrap") & table.method.isin(methods)
    output = table.loc[use].copy()
    pure_rmse = output.loc[output.method.eq(PURE), KEY + ["RMSE_mean"]]
    output = output.merge(pure_rmse.rename(columns={"RMSE_mean": "Pure_RMSE"}), on=KEY)
    output["mean_rmse_difference"] = output.RMSE_mean - output.Pure_RMSE
    detail = by_condition(pd.concat([pure, deep], ignore_index=True))
    detail = detail[detail.block.eq("design") & detail.region.eq("extrap") & detail.method.isin(methods)]
    counts = detail.groupby(KEY + ["method"], as_index=False).cond_id.nunique()
    return output.merge(counts.rename(columns={"cond_id": "n_saved_condition_losses"}),
                        on=KEY + ["method"], how="left")


def main(auto_path):
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_real()
    metrics, runs, intervals, selection, pure, deep = [
        pd.read_csv(LOCKED / f"exp5_{name}.csv") for name in
        ("laser", "laser_runs", "paired_bootstrap", "auto_mech_selection",
         "pure_condition_losses", "deep_condition_losses")]
    auto = pd.read_csv(auto_path) if auto_path is not None else None
    intervals = intervals[intervals.reference.eq(PURE)]
    table = metric_table(metrics, intervals, ("void", "extrap"))
    outputs = {
        "rev_s1_dataset_partitions": dataset_partitions(data),
        "rev_s2_real_void_and_ladder_tables": table,
        "rev_s3_real_per_material_metrics_and_holm": per_material(table, pure, auto),
        "rev_s3b_table4_wltie_summary": table4(table),
        "rev_s4_cfrp_ladder_per_condition": cfrp_conditions(data, pure, auto),
        "rev_s5_closure_selection_stability": stability(selection, runs),
        "rev_s6_tabddpm_100pct_breakdown": tabddpm_breakdown(table, pure, deep),
    }
    for name, output in outputs.items():
        output.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name}: {len(output)} rows", flush=True)
    print(f"Module 1 elapsed {perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--auto-losses", type=Path,
                        help="Condition losses obtained during the Full-Additive revision runs.")
    main(parser.parse_args().auto_losses)
