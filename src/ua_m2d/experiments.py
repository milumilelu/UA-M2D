"""Run UA-M2D v2 Exp 1–5 and save per-seed and aggregate tables."""
import sys as _sys
from pathlib import Path as _Path
_PKG_DIR = str(_Path(__file__).resolve().parent)
if _PKG_DIR not in _sys.path:
    _sys.path.insert(0, _PKG_DIR)
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from stage0_tabpfn import (MISSPEC, SEED, dual_context, pool_predictions, run_tabpfn)
from run import designs, make_eval, region, sample, synthetic_laser
from vsg_models import sobol
from experiment_models import (FRACTIONS, MODELS, REGIONS, UNBOUNDED, Fold,
                               block_eta, inner_folds, interval, point_model, points_and_signs,
                               prediction_slice, scores, select_rhos, training_hints, weighted_gp,
                               laser_point_model,select_laser_hints,variance_delta_by_region)

HERE = Path(__file__).resolve().parent
TABLES = HERE.parents[1] / "results" / "summary_tables"
SEEDS = tuple(range(SEED, SEED+5))
COUNTS = (0, 5, 10, 25, 50, 100, 200, 500, 1000)
EXPERIMENTS = {
    1: "exp1_phase_diagram_and_decoupling",
    2: "exp2_large_n_consistency_gating",
    3: "exp3_uq_calibration_and_s1s2_ablation",
    4: "exp4_four_paradigms_three_interfaces",
    5: "exp5_real_laser_4mat_0d_vs_2d",
}


def save(rows, exp, keys, directory=TABLES):
    directory.mkdir(parents=True, exist_ok=True)
    stem = EXPERIMENTS[exp]
    raw = pd.DataFrame(rows)
    raw.to_csv(directory/f"{stem}_runs.csv", index=False)
    columns = [c for c in raw.select_dtypes("number").columns if c not in keys and c != "seed"]
    grouped = raw.groupby(keys, sort=False, dropna=False)
    agg = grouped[columns].agg(["mean", "std"])
    agg.columns = ["_".join(column) for column in agg.columns]
    if "hints_mode" in raw:
        mode_counts = grouped.hints_mode.value_counts().unstack(fill_value=0)
        mode_counts.columns = [f"hints_{mode}_count" for mode in mode_counts.columns]
        agg = agg.join(mode_counts)
    agg.reset_index().to_csv(directory/f"{stem}.csv", index=False)


def evaluate(design, seed):
    if design.d == 1:
        return make_eval(design, seed)
    query = sobol(design.d, 10, SEED+1)
    return query, design.f(query), region(design, query)


def observation(design, truth):
    noise = np.random.default_rng(SEED+2).normal(0, design.noise, len(truth))
    return np.maximum(truth+noise, 0) if design.kind == "laser" else truth+noise


def effect_moments(base, mechanism, truth, labels, n):
    raw = {}
    for name in REGIONS:
        where = labels == name
        u, v = (base-truth)[where], (mechanism-truth)[where]
        raw[name] = np.array([np.mean(u*u), np.mean(v*v), np.mean(u*v)])
    raw["macro"] = np.mean(list(raw.values()), axis=0)
    result = {}
    for name, (a, b, c) in raw.items():
        sq = a+b-2*c
        alpha = np.clip((a-c)/sq, 0, 1) if sq > 0 else 0
        phase = 1 if a <= c else (3 if b <= c else 2)
        m = 0 if phase == 1 else (np.inf if phase == 3 else n*(a-c)/(b-c))
        result[name] = dict(A=a, B=b, C=c, alpha_star=alpha, m_star=m, phase=phase,
                            phase_I=int(phase==1), phase_II=int(phase==2), phase_III=int(phase==3))
    return result


def exp1():
    rows = []
    simple, _, nonlinear, oracle = designs()
    configs = ((simple,"L4","1A",1), (nonlinear,"L4","1B-nonlinear",2),
               (MISSPEC,"L4","1C-misspec-L4",2), (oracle,"L5","1C-oracle-L5",3))
    for design, level, name, assigned in configs:
        query, truth, labels = evaluate(design, SEED)
        for seed in SEEDS:
            x, y, groups = sample(design, 30, seed)
            candidates = sobol(design.d, 16 if design.d==1 else 18, seed)
            fold = Fold(design, x, y, groups, candidates, query, seed)
            prior = fold.prior(level)
            base = fold.gp.base(query)[0]
            mechanism = prior.mechanism(query)
            moments = effect_moments(base, mechanism, truth, labels, len(y))
            for series, counts in (("Equal-weight", COUNTS),
                                   ("Fixed-rho", (*COUNTS[1:], 2000))):
                for m in counts:
                    xx, yy = prior.x[:m], prior.y[:m]
                    spatial = prior.probabilities[:m]
                    w = np.full(len(xx), 1/len(y)) if series == "Equal-weight" else spatial/spatial.sum()
                    mean = fold.gp.posterior(xx, yy, w)(query)[0]
                    ph = fold.gp.features(xx)
                    eig = np.maximum(np.linalg.eigvalsh((ph.T*w)@ph), 0)
                    d_eff = np.sum(eig/(eig+0.1))
                    alpha = m/(len(y)+m)
                    mixed = (1-alpha)*base+alpha*mechanism
                    ideal = {s["region"]:s["RMSE"] for s in
                             scores(truth, truth, interval(mixed, None), labels)}
                    for out in scores(truth, truth, interval(mean, None), labels):
                        rows.append(dict(out, benchmark=name, seed=seed, model="ARD-GP",
                                         series=series, n=len(y), m=m, m_realized=len(xx),
                                         rho=w.sum(), d_eff=d_eff, assigned_phase=assigned,
                                         mixture_RMSE=ideal[out["region"]],
                                         **moments[out["region"]]))
            print(f"Exp 1 {name} seed={seed}", flush=True)
    table = pd.DataFrame(rows)
    table["empirical_m_star"] = np.nan
    mask = table.series.eq("Equal-weight")
    for _, p in table[mask].groupby(["benchmark","seed","region"]):
        table.loc[p.index, "empirical_m_star"] = p.loc[p.RMSE.idxmin(), "m"]
    save(table, 1, ["benchmark","model","series","n","m","region"])


def exp2():
    rows = []
    query, truth, labels = evaluate(MISSPEC, SEED)
    obs = observation(MISSPEC, truth)
    for n in (15, 30, 60, 120, 240):
        for seed in SEEDS:
            x, y, groups = sample(MISSPEC, n, seed)
            fold = Fold(MISSPEC, x, y, groups, sobol(4,12,seed), query, seed)
            prior = fold.prior("L4")
            inner = inner_folds(fold)
            cv = [part.prior("L4") for part in inner]
            index = select_rhos(inner, cv, fold, (None,1,2))
            arms = (("Pure-Data", 0.0, prior.rho_max),
                    ("UA-M2D (Unbounded LBO-CV)", UNBOUNDED[index[None]], np.inf),
                    *( (f"UA-M2D (Gated c0={c:.1f})", c*prior.rho_max*FRACTIONS[index[c]], c*prior.rho_max)
                       for c in (1.0,2.0) ))
            for method, rho, cap in arms:
                pred = weighted_gp(fold.gp, prior.x, prior.y, rho*prior.probabilities,
                                   tau2=prior.tau2 if method != "Pure-Data" else None)(query)[1]
                for out in scores(truth, obs, pred, labels):
                    rows.append(dict(out, benchmark=MISSPEC.name, seed=seed, n=n, model="ARD-GP",
                                     method=method, rho_selected=rho, rho_max=cap, m_eff=n*rho,
                                     rho_fraction=rho/cap if np.isfinite(cap) and cap>0 else np.nan,
                                     d_gap=prior.d_gap, tau_eff2=prior.tau2))
            print(f"Exp 2 n={n} seed={seed}", flush=True)
    save(rows, 2, ["benchmark","model","method","n","region"])


def evaluation_sites(design, query, labels=None):
    pairs = points_and_signs(design, query, getattr(design, "all_axes", design.signs))
    if labels is not None:
        rng = np.random.default_rng(SEED)
        selected = []
        for a,b,sign,index in pairs:
            by_region = [np.flatnonzero(labels[index]==name) for name in REGIONS]
            use = np.concatenate([rng.choice(local,min(16,len(local)),replace=False) for local in by_region])
            selected.append((a[use],b[use],sign[use],index[use]))
        pairs = selected
    return np.vstack([query]+[p[1] for p in pairs]), pairs


def record(pred, meta, query, truth, obs, regions, pairs, groups=None):
    n = len(query)
    report = scores(truth, obs, prediction_slice(pred, slice(n)), regions, groups)
    end_offset = n
    bad, region_pairs = [], []
    for a, b, sign, start in pairs:
        error = (pred.mean[end_offset:end_offset+len(b)]-pred.mean[start])*sign
        bad.extend(error < -1e-8)
        region_pairs.extend(regions[start])
        end_offset += len(b)
    bad, region_pairs = np.asarray(bad), np.asarray(region_pairs)
    for row in report:
        use = region_pairs == row["region"]
        row["MVR"] = np.mean(bad[use]) if np.any(use) else np.nan
    if report:
        values = [row["MVR"] for row in report if row["region"] != "macro"]
        report[-1]["MVR"] = np.nanmean(values) if np.any(np.isfinite(values)) else np.nan
    return [dict(row, **meta) for row in report]


def prior_meta(prior, fold, rho, eta=np.nan, count=np.nan):
    return dict(rho_selected=rho, rho_max=prior.rho_max,
                m_eff=len(fold.y)*rho, eta_cv=eta, m_cov=count,
                d_gap=prior.d_gap, tau_eff2=prior.tau2, sigma_cal2=prior.calibration_var,
                structural_var=prior.structural_var, available=len(prior.x),
                mean_test_trust=float(np.mean(prior.trust)))


def fit_experiment_models(forward, fold, level_names, baselines, filters=False,
                          alsic=False, models=MODELS, ungated_l2=False):
    x, y, query = fold.x, fold.y, fold.query
    inner = inner_folds(fold)
    empty = (x[:0], y[:0], y[:0])
    arms = {}
    pure = {}
    real = fold.design.f is None
    forward_here = lambda a, b, c: forward(a,b,c,fold.seed)
    baseline_info = {"hints_mode": "none"} if real else {}
    for model in models:
        pure[model] = (forward_here(x, y, query) if model=="TabPFN-v2" else
                       point_model(model, fold, *empty, query)[0])
        arms[(model,"Pure-Data","none")] = (pure[model], baseline_info)

    has_tabpfn = "TabPFN-v2" in models
    if has_tabpfn:
        tabpfns = [forward(part.x, part.y, part.query, fold.seed) for part in inner]
    if not real:
        hints = training_hints(fold, "windowed")
        monotonic = np.zeros(x.shape[1], dtype=int)
        for axis, sign in fold.design.signs:
            monotonic[axis] = sign

    for level, name in level_names:
        prior = fold.prior(level)
        fold_priors = [part.prior(level) for part in inner]
        chosen = select_rhos(inner, fold_priors, fold, (1,))[1]
        rho = prior.rho_max*FRACTIONS[chosen]
        if has_tabpfn:
            eta = block_eta(forward, inner, fold_priors, fold, tabpfns)
            pure_tab, aug, count = dual_context(forward_here, x, y, query, prior,
                                                seed=fold.seed, pure=pure["TabPFN-v2"])
            raw, safe = pool_predictions(pure_tab, aug, prior, eta)
            meta = dict(prior_meta(prior, fold, np.nan, eta, count), **baseline_info)
            arms[("TabPFN-v2","UA-M2D",name)] = (safe, meta)
            arms[("TabPFN-v2","UA-M2D (Naive Var)",name)] = (raw, meta)

        g = prior.mechanism
        if not real and name in baselines:
            pseudo = fold.candidates[:200]
            labels = g(pseudo)
        for model in models:
            if model != "TabPFN-v2":
                info = prior_meta(prior, fold, rho)
                if real:
                    mode, losses = select_laser_hints(model, fold, inner, fold_priors, chosen)
                    raw, safe = laser_point_model(model, fold, prior, rho, mode, pure[model])
                    info.update(hints_mode=mode, **losses)
                else:
                    tau = prior.tau2 if model == "ARD-GP" else prior.discrepancy_var
                    raw, safe = point_model(model, fold, prior.x, prior.y, rho*prior.probabilities,
                                            query, hints, monotonic, tau2=tau, pure=pure[model])
                arms[(model,"UA-M2D",name)] = (safe, info)
                arms[(model,"UA-M2D (Naive Var)",name)] = (raw, info)
            if name not in baselines:
                continue
            if model == "TabPFN-v2":
                from dataclasses import replace
                residual = forward_here(x, y-g(x), query)
                shift = g(query)
                shifted = replace(residual, mean=residual.mean+shift,
                                  low=residual.low+shift, high=residual.high+shift)
                feature = forward_here(np.column_stack((x,g(x))), y, np.column_stack((query,shift)))
                if not real:
                    naive = forward_here(np.vstack((x,pseudo)), np.r_[y,labels], query)
            else:
                shifted = point_model(model, fold, *empty, query, offset=g)[0]
                feature = point_model(model, fold, *empty, query, feature=g)[0]
                if not real:
                    at_unit_weight = np.full(len(pseudo),1/len(x))
                    tau = prior.tau2 if filters and name=="L4" and model=="ARD-GP" else None
                    naive, safe_aug = point_model(model, fold, pseudo, labels, at_unit_weight,query,tau2=tau)
                    if tau is not None:
                        arms[(model,"Naive-Aug (m=200, Safe Var)",name)] = (safe_aug,{})
            arms[(model,"Residual-Shifting",name)] = (shifted,baseline_info)
            arms[(model,"Feature-Aug",name)] = (feature,baseline_info)
            if not real:
                arms[(model,"Naive-Aug (m=200)",name)] = (naive,{})

        if filters and name=="L4":
            arms[("ARD-GP","S1+S2",name)] = arms[("ARD-GP","UA-M2D",name)]
            for enabled in ("No-Filter","S1-only","S2-only"):
                p = fold.prior(level, enabled)
                cv = [part.prior(level, enabled) for part in inner]
                idx = select_rhos(inner, cv, fold, (1,))[1]
                weight = p.rho_max*FRACTIONS[idx]
                pred = weighted_gp(fold.gp,p.x,p.y,weight*p.probabilities,hints,p.tau2)(query)[1]
                arms[("ARD-GP",enabled,name)] = (pred,prior_meta(p,fold,weight))
        if ungated_l2 and name=="L4-2D":
            for model in ("ARD-GP","MLP-5"):
                info = prior_meta(prior, fold, rho)
                mode = "windowed_all"
                _, old = laser_point_model(model, fold, prior, rho, mode, pure[model])
                arms[(model,"UA-M2D (Ungated L2-all)",name)] = (old, dict(info,hints_mode=mode))
                if alsic:
                    arms[(model,"L2-windowed",name)] = (old, dict(info,hints_mode=mode))
                    _, pred = laser_point_model(model, fold, prior, rho, "global_all", pure[model])
                    arms[(model,"L2-global",name)] = (pred, dict(info,hints_mode="global_all"))
    return arms


EXP34_KEYS = ["benchmark","model","method","mechanism","n","region"]


def exp3_records(arms, design, seed, query, truth, obs, labels, pairs):
    rows = []
    comparisons = {
        "UA-M2D": "UA-M2D (Naive Var)",
        "Naive-Aug (m=200, Safe Var)": "Naive-Aug (m=200)",
    }
    calibration = ("Pure-Data", "Naive-Aug (m=200)", "Naive-Aug (m=200, Safe Var)",
                   "UA-M2D", "UA-M2D (Naive Var)")
    for (model,method,mechanism),(pred,info) in arms.items():
        if model=="HistGBDT" or mechanism not in ("none","L4"):
            continue
        if method in calibration:
            study = "Calibration"
            label = "UA-M2D (Safe Var)" if method=="UA-M2D" else method
        elif method in ("No-Filter","S1-only","S2-only","S1+S2"):
            study = "Filter ablation"
            label = method
        else:
            continue
        meta = dict(info,benchmark=design.name,n=60,seed=seed,model=model,
                    method=label,mechanism=mechanism,study=study)
        results = record(pred,meta,query,truth,obs,labels,pairs)
        if method in comparisons:
            raw = arms[(model,comparisons[method],mechanism)][0]
            changes = variance_delta_by_region(raw,pred,labels)
            for result in results:
                result["min_safe_minus_naive_var"] = changes[result["region"]]
        rows.extend(results)
    return rows


def synthetic_context():
    design = MISSPEC
    design.signs = ((1,-1),(2,1),(3,-1))
    design.pass_step = 1/29
    query = sobol(design.d,9,SEED+1)
    truth, labels = design.f(query), region(design,query)
    obs = observation(design,truth)
    sites, pairs = evaluation_sites(design,query,labels)
    return design,query,truth,labels,obs,sites,pairs


def refresh_exp3():
    existing = pd.read_csv(TABLES/f"{EXPERIMENTS[3]}_runs.csv")
    rows = []
    design,query,truth,labels,obs,sites,pairs = synthetic_context()
    for seed in SEEDS:
        x,y,groups = sample(design,60,seed)
        fold = Fold(design,x,y,groups,sobol(4,12,seed),sites,seed)
        arms = fit_experiment_models(None,fold,[("L4","L4")],{"L4"},filters=True,models=("ARD-GP",))
        rows.extend(exp3_records(arms,design,seed,query,truth,obs,labels,pairs))
        print(f"Exp 3 ARD-GP v2.1 seed={seed}",flush=True)
    combined = pd.concat([existing[existing.model!="ARD-GP"],pd.DataFrame(rows)],ignore_index=True)
    save(combined,3,["study",*EXP34_KEYS])


def exp34(forward, sizes=(30,60), directory=TABLES):
    rows3, rows4 = [], []
    design,query,truth,labels,obs,sites,pairs = synthetic_context()
    for n in sizes:
        for seed in SEEDS:
            x,y,groups = sample(design,n,seed)
            fold = Fold(design,x,y,groups,sobol(4,12,seed),sites,seed)
            arms = fit_experiment_models(forward,fold,[("L4","L4"),("L5","L5")],
                                         {"L4","L5"},filters=n==60)
            for (model,method,mechanism),(pred,info) in arms.items():
                if method in ("Pure-Data","Residual-Shifting","Feature-Aug",
                              "Naive-Aug (m=200)","UA-M2D"):
                    meta = dict(info,benchmark=design.name,n=n,seed=seed,model=model,
                                method=method,mechanism=mechanism)
                    rows4.extend(record(pred,meta,query,truth,obs,labels,pairs))
            if n==60:
                rows3.extend(exp3_records(arms,design,seed,query,truth,obs,labels,pairs))
            print(f"Exp 3–4 n={n} seed={seed}", flush=True)
    if rows3:
        save(rows3,3,["study",*EXP34_KEYS],directory)
    save(rows4,4,EXP34_KEYS,directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all","exp1","exp2","exp34","exp5","exp3-refresh","exp5-refresh"))
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--sample-size",type=int,choices=(30,60))
    parser.add_argument("--tables-dir",type=Path,default=TABLES)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def forward(x,y,q,seed):
        return run_tabpfn(args.checkpoint,device,x,y,q,seed=seed)

    started = perf_counter()
    with threadpool_limits(limits=1):
        if args.stage in ("all","exp1"):
            exp1()
        if args.stage in ("all","exp2"):
            exp2()
        if args.stage in ("all","exp34"):
            sizes = (args.sample_size,) if args.sample_size else (30,60)
            exp34(forward,sizes,args.tables_dir)
        if args.stage == "exp3-refresh":
            refresh_exp3()
        if args.stage in ("all","exp5","exp5-refresh"):
            from laser_experiment import exp5
            exp5(forward, refresh=args.stage=="exp5-refresh")
    print(f"{args.stage} completed in {perf_counter()-started:.1f}s",flush=True)


if __name__ == "__main__":
    main()
