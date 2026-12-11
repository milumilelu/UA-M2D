"""Whole-condition laser evaluation with the canonical two-dimensional threshold closure."""
import sys as _sys
from pathlib import Path as _Path
_PKG_DIR = str(_Path(__file__).resolve().parent)
if _PKG_DIR not in _sys.path:
    _sys.path.insert(0, _PKG_DIR)
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments import EXPERIMENTS, SEEDS, TABLES, evaluation_sites, fit_experiment_models, record, save
from experiment_models import Fold, MODELS, REGIONS
from run import laser_design, load_real, material_split
from vsg_models import sobol

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"src"))
from compare_m1_closures import GH_WEIGHTS_2D, P_W, periodic_field


def attach_geometry(design, frame):
    log_tau = np.log(frame.tau_fs.to_numpy())
    tau_min, tau_scale = log_tau.min(), np.ptp(log_tau)

    @lru_cache(maxsize=24)
    def geometry_arrays(nrows, payload):
        q = np.frombuffer(payload).reshape(nrows, design.d)
        _, hatch, speed, passes, repetition = design.fluor(q)
        inputs = pd.DataFrame({"f_kHz":repetition, "v_mm_s":speed, "h_um":hatch,
                               "N":np.rint(passes).astype(int),
                               "tau_fs":np.exp(tau_min+q[:,4]*tau_scale)})
        field = periodic_field(inputs).reshape(nrows,-1)
        total = 1e5*P_W*inputs.N.to_numpy()/(speed*hatch)
        measure = total[:,None]*GH_WEIGHTS_2D.ravel()/np.maximum(field,1e-12)
        return field, measure

    def geometry(q):
        return geometry_arrays(len(q),np.asarray(q,dtype=float).tobytes())

    design.geometry = geometry
    design.all_axes = ((1,-1),(2,1),(3,-1))
    return geometry_arrays


def paired_intervals(predictions):
    records = pd.concat(predictions,ignore_index=True)
    match = ["material","block","region","seed","row_id","cond_id","model"]
    comparisons = []
    for (model,method,mechanism), part in records.groupby(["model","method","mechanism"],sort=False):
        if method=="Pure-Data":
            continue
        refs = [("Pure-Data","none")]
        if method=="UA-M2D" and mechanism=="L4-2D":
            refs.extend([("UA-M2D","L4-0D"),("UA-M2D (Ungated L2-all)","L4-2D")])
        for reference, ref_mech in refs:
            base = records[(records.model==model)&(records.method==reference)&(records.mechanism==ref_mech)]
            paired = part[match+["squared"]].merge(base[match+["squared"]],on=match,suffixes=("","_ref"))
            summary = paired.groupby(
                ["material","block","region","cond_id"],sort=True)[["squared","squared_ref"]].mean()
            rng = np.random.default_rng(SEEDS[0])
            for (material,block), conditions in summary.groupby(level=[0,1],sort=True):
                region_point, region_draws, counts = [], [], []
                labels = conditions.index.get_level_values("region")
                for name in REGIONS:
                    loss = conditions[labels==name].to_numpy()
                    n = len(loss)
                    if not n:
                        continue
                    point = np.diff(np.sqrt(loss.mean(axis=0)))[0]*-1
                    indices = rng.integers(n,size=(2000,n))
                    draws = np.diff(np.sqrt(loss[indices].mean(axis=1)),axis=1).ravel()*-1
                    ci = np.quantile(draws,[0.025,0.975]) if n>1 else [np.nan,np.nan]
                    region_point.append(point)
                    region_draws.append(draws)
                    counts.append(n)
                    comparisons.append(dict(material=material,block=block,region=name,model=model,
                                            method=method,mechanism=mechanism,reference=reference,
                                            reference_mechanism=ref_mech,n_pairs=n,delta_rmse=point,
                                            lower_95=ci[0],upper_95=ci[1]))
                macro = np.quantile(np.mean(region_draws,axis=0),[0.025,0.975])
                comparisons.append(dict(material=material,block=block,region="macro",model=model,
                                        method=method,mechanism=mechanism,reference=reference,
                                        reference_mechanism=ref_mech,n_pairs=sum(counts),
                                        delta_rmse=np.mean(region_point),lower_95=macro[0],upper_95=macro[1]))
    return pd.DataFrame(comparisons)


def write_paired_seed_table(raw):
    match = ["material","block","region","seed","model","n_test"]
    columns = match+["method","mechanism","hints_mode","RMSE"]
    baseline = raw[raw.method=="Pure-Data"][match+["RMSE"]].rename(columns={"RMSE":"RMSE_ref"})
    tested = raw[raw.method!="Pure-Data"][columns]
    pairs = tested.merge(baseline,on=match).assign(reference="Pure-Data",reference_mechanism="none")
    zero = raw[(raw.method=="UA-M2D")&(raw.mechanism=="L4-0D")][match+["RMSE"]]
    two = raw[(raw.method=="UA-M2D")&(raw.mechanism=="L4-2D")][columns]
    between = two.merge(zero.rename(columns={"RMSE":"RMSE_ref"}),on=match).assign(
        reference="UA-M2D",reference_mechanism="L4-0D")
    ungated = raw[(raw.method=="UA-M2D (Ungated L2-all)")&(raw.mechanism=="L4-2D")]
    shape = two.merge(ungated[match+["RMSE"]].rename(columns={"RMSE":"RMSE_ref"}),on=match).assign(
        reference="UA-M2D (Ungated L2-all)",reference_mechanism="L4-2D")
    table = pd.concat([pairs,between,shape],ignore_index=True)
    table["delta_rmse"] = table.RMSE-table.RMSE_ref
    table.to_csv(TABLES/"exp5_paired_bootstrap_runs.csv",index=False)


def exp5(forward, refresh=False):
    data = load_real()
    rows, predictions = [], []
    unchanged = ("Residual-Shifting", "Feature-Aug")
    models = ("ARD-GP","MLP-5","HistGBDT") if refresh else MODELS
    if refresh:
        saved = pd.read_csv(TABLES/f"{EXPERIMENTS[5]}_runs.csv")
        kept = saved[(saved.model=="TabPFN-v2")|saved.method.isin(unchanged)].copy()
        kept["hints_mode"] = "none"
        cached_intervals = pd.read_csv(TABLES/"exp5_paired_bootstrap.csv")
        cached_intervals = cached_intervals[
            (cached_intervals.model=="TabPFN-v2")|cached_intervals.method.isin(unchanged)]
    for material, frame in data.groupby("material",sort=True):
        frame = frame.reset_index(drop=True)
        design,x = laser_design(frame)
        cached = attach_geometry(design,frame)
        y,groups = frame.depth_um.to_numpy(),frame.cond_id.to_numpy()
        for seed in SEEDS:
            roles = material_split(frame,x,seed)
            train = roles=="train"
            test = ~train
            query,truth = x[test],y[test]
            sites,pairs = evaluation_sites(design,query)
            cand = sobol(design.d,11,seed)
            for axis in (2,4):
                settings = np.unique(x[:,axis])
                cand[:,axis] = settings[(cand[:,axis]*len(settings)).astype(int)]
            fold = Fold(design,x[train],y[train],groups[train],cand,sites,seed)
            arms = fit_experiment_models(
                forward,fold,[("L4","L4-0D"),("L4-2D","L4-2D")],
                set() if refresh else {"L4-2D"},
                alsic=material=="AlSiC", models=models, ungated_l2=material in ("AlSiC","CFRP"))
            target = frame.loc[test,["block","row_id","cond_id"]].copy()
            target["region"] = roles[test]
            for (model,method,mechanism),(pred,info) in arms.items():
                if method=="UA-M2D (Naive Var)":
                    continue
                evaluation = target.copy()
                evaluation["material"],evaluation["seed"],evaluation["model"] = material,seed,model
                evaluation["method"],evaluation["mechanism"] = method,mechanism
                evaluation["squared"] = (truth-pred.mean[:len(query)])**2
                predictions.append(evaluation)
                for block in ("design","ladder"):
                    use = target.block.eq(block).to_numpy()
                    labels = np.where(use,roles[test],"excluded")
                    meta = dict(info,material=material,block=block,seed=seed,n=int(train.sum()),
                                n_train_conditions=np.unique(groups[train]).size,
                                model=model,method=method,mechanism=mechanism)
                    rows.extend(record(pred,meta,query,truth,truth,labels,pairs,groups[test]))
            print(f"Exp 5 v2.1 {material} seed={seed} slots={len(frame)}",flush=True)
        cached.cache_clear()
    raw = pd.DataFrame(rows)
    intervals = paired_intervals(predictions)
    if refresh:
        raw = pd.concat([raw,kept],ignore_index=True)
        intervals = pd.concat([intervals,cached_intervals],ignore_index=True)
    save(raw,5,["material","block","model","method","mechanism","region"])
    intervals.to_csv(TABLES/"exp5_paired_bootstrap.csv",index=False)
    write_paired_seed_table(raw)
