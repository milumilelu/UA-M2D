"""Add the training-only MTD-VSG and GMM-VSG controls to Exp 4 and Exp 5."""
import sys as _sys
from pathlib import Path as _Path
_PKG_DIR = str(_Path(__file__).resolve().parent)
if _PKG_DIR not in _sys.path:
    _sys.path.insert(0, _PKG_DIR)
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from experiments import (EXPERIMENTS, EXP34_KEYS, SEEDS, TABLES, evaluation_sites,
                         record, synthetic_context)
from experiment_models import Fold, MODELS, point_model
from laser_experiment import attach_geometry, paired_intervals
from run import laser_design, load_real, material_split, sample
from stage0_tabpfn import run_tabpfn
from vsg_models import sobol

METHODS = ("MTD-VSG", "GMM-VSG")
MECHANISM = "pure_data_vsg"
N_VIRTUAL = 200


def mtd_samples(fold):
    x = fold.x
    lower, upper = x.min(axis=0), x.max(axis=0)
    midpoint = (lower+upper)/2
    left = (x < midpoint).sum(axis=0)
    right = (x > midpoint).sum(axis=0)
    variance = x.var(axis=0, ddof=1)
    valid = (left>0)&(right>0)&(variance>0)
    n_left, n_right = left[valid], right[valid]
    weight_left = n_left/(n_left+n_right)
    weight_right = n_right/(n_left+n_right)
    scale = -2*np.log(1e-20)*variance[valid]
    lower[valid] = np.maximum(0, midpoint[valid]-weight_left*np.sqrt(scale/n_left))
    upper[valid] = np.minimum(1, midpoint[valid]+weight_right*np.sqrt(scale/n_right))
    rng = np.random.default_rng(fold.seed)
    vx = np.broadcast_to(midpoint, (N_VIRTUAL, x.shape[1])).copy()
    varies = lower < upper
    vx[:,varies] = rng.triangular(lower[varies],midpoint[varies],upper[varies],
                                  size=(N_VIRTUAL,int(varies.sum())))
    return vx, fold.gp.base(vx)[0], None


def gmm_samples(fold):
    y = fold.y
    mean, scale = y.mean(), y.std()
    z = np.column_stack((fold.x,(y-mean)/scale))
    max_k = min(4,max(1,len(y)//10))
    candidates = [GaussianMixture(k,covariance_type="full",reg_covar=1e-4,
                                   random_state=fold.seed).fit(z)
                  for k in range(1,max_k+1)]
    mixture = min(candidates,key=lambda model:model.bic(z))
    virtual, _ = mixture.sample(N_VIRTUAL)
    return np.clip(virtual[:,:-1],0,1), virtual[:,-1]*scale+mean, mixture.n_components


def predictions_for_fold(forward, fold, paired=False):
    x, y, query = fold.x, fold.y, fold.query
    weights = np.full(N_VIRTUAL,1/len(y))
    if paired:
        for model in MODELS:
            if model=="TabPFN-v2":
                pure = forward(x,y,query,fold.seed)
            else:
                pure = point_model(model,fold,x[:0],y[:0],y[:0],query)[0]
            yield model,"Pure-Data",pure,{}
    for method, generator in zip(METHODS,(mtd_samples,gmm_samples)):
        vx,vy,k = generator(fold)
        if fold.design.kind=="laser":
            vy = np.maximum(vy,0)
        for model in MODELS:
            if model=="TabPFN-v2":
                pred = forward(np.vstack((x,vx)),np.r_[y,vy],query,fold.seed)
            else:
                pred = point_model(model,fold,vx,vy,weights,query)[0]
            yield model,method,pred,{"n_virtual":N_VIRTUAL,"gmm_components":k}


def append_methods(stem, new):
    """Keep all pre-existing cells as strings so old numeric values stay verbatim."""
    path = TABLES/f"{stem}.csv"
    with path.open(encoding="utf-8",newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        old = [row for row in reader if row["method"] not in METHODS]
    columns = columns+[key for key in new.columns if key not in columns]
    with path.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=columns,lineterminator="\n")
        writer.writeheader()
        writer.writerows(old)
        writer.writerows(new.astype(object).where(new.notna(),None).to_dict("records"))


def save_baselines(rows, exp, keys):
    frame = pd.DataFrame(rows)
    grouped = frame.groupby(keys,sort=False,dropna=False)
    values = [k for k in frame.select_dtypes("number").columns if k not in (*keys,"seed")]
    summary = grouped[values].agg(["mean","std"])
    summary.columns = ["_".join(k) for k in summary.columns]
    if "hints_mode" in frame:
        # Pure-data augmentation carries no shape constraints.
        summary["hints_none_count"] = grouped.size()
        for mode in ("pass_only","windowed_all","global_all"):
            summary[f"hints_{mode}_count"] = 0
    append_methods(f"{EXPERIMENTS[exp]}_runs",frame)
    append_methods(EXPERIMENTS[exp],summary.reset_index())


def synthetic(forward):
    design,query,truth,labels,obs,sites,pairs = synthetic_context()
    rows = []
    for n in (30,60):
        for seed in SEEDS:
            x,y,groups = sample(design,n,seed)
            fold = Fold(design,x,y,groups,sobol(4,12,seed),sites,seed)
            for model,method,pred,info in predictions_for_fold(forward,fold):
                meta = dict(info,benchmark=design.name,n=n,seed=seed,model=model,
                            method=method,mechanism=MECHANISM)
                rows.extend(record(pred,meta,query,truth,obs,labels,pairs))
            print(f"Exp 4 VSG n={n} seed={seed}",flush=True)
    save_baselines(rows,4,EXP34_KEYS)


def laser(forward):
    rows, predictions = [], []
    for material, frame in load_real().groupby("material",sort=True):
        frame = frame.reset_index(drop=True)
        design,x = laser_design(frame)
        attach_geometry(design,frame)
        y,groups = frame.depth_um.to_numpy(),frame.cond_id.to_numpy()
        for seed in SEEDS:
            roles = material_split(frame,x,seed)
            train = roles=="train"
            test = ~train
            query,truth = x[test],y[test]
            sites,pairs = evaluation_sites(design,query)
            cand = sobol(design.d,11,seed)
            for axis in (2,4):
                levels = np.unique(x[:,axis])
                cand[:,axis] = levels[(cand[:,axis]*len(levels)).astype(int)]
            fold = Fold(design,x[train],y[train],groups[train],cand,sites,seed)
            target = frame.loc[test,["block","row_id","cond_id"]].copy()
            target["region"] = roles[test]
            for model,method,pred,info in predictions_for_fold(forward,fold,paired=True):
                mechanism = "none" if method=="Pure-Data" else MECHANISM
                evaluation = target.assign(material=material,seed=seed,model=model,
                                           method=method,mechanism=mechanism,
                                           squared=(truth-pred.mean[:len(query)])**2)
                predictions.append(evaluation)
                for block in ("design","ladder"):
                    labels = np.where(target.block.eq(block),roles[test],"excluded")
                    meta = dict(info,material=material,block=block,seed=seed,n=int(train.sum()),
                                n_train_conditions=np.unique(groups[train]).size,model=model,
                                method=method,mechanism=mechanism,hints_mode="none")
                    rows.extend(record(pred,meta,query,truth,truth,labels,pairs,groups[test]))
            print(f"Exp 5 VSG {material} seed={seed} slots={len(frame)}",flush=True)
    frame = pd.DataFrame(rows)
    new = frame[frame.method.isin(METHODS)]
    save_baselines(new,5,["material","block","model","method","mechanism","region"])
    append_methods("exp5_paired_bootstrap",paired_intervals(predictions))

    keys = ["material","block","region","seed","model","n_test"]
    pure = frame[frame.method=="Pure-Data"][keys+["RMSE"]].rename(columns={"RMSE":"RMSE_ref"})
    pairs = new[keys+["method","mechanism","hints_mode","RMSE"]].merge(pure,on=keys)
    pairs["reference"], pairs["reference_mechanism"] = "Pure-Data", "none"
    pairs["delta_rmse"] = pairs.RMSE-pairs.RMSE_ref
    append_methods("exp5_paired_bootstrap_runs",pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment",choices=("exp4","exp5"))
    parser.add_argument("checkpoint",type=Path)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)

    def forward(x,y,query,seed):
        return run_tabpfn(args.checkpoint,device,x,y,query,seed=seed)

    with threadpool_limits(limits=1):
        if args.experiment=="exp4":
            synthetic(forward)
        else:
            laser(forward)


if __name__=="__main__":
    main()
