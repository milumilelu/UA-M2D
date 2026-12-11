"""Run only the single-seed UA-M2D Stage 0v3b verification gate."""
import sys as _sys
from pathlib import Path as _Path
_PKG_DIR = str(_Path(__file__).resolve().parent)
if _PKG_DIR not in _sys.path:
    _sys.path.insert(0, _PKG_DIR)
from argparse import ArgumentParser
from copy import copy
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
try:
    import torch
except ImportError:
    torch = None
from scipy.spatial.distance import cdist
try:
    from threadpoolctl import threadpool_limits
except ImportError:
    from contextlib import nullcontext as threadpool_limits

HERE = Path(__file__).resolve().parent

from stage0_tabpfn import (ETA_GRID, MISSPEC, REGIME_SHIFT, SEED,
                           pool_predictions, run_tabpfn)
from experiments import evaluation_sites, observation, record
from experiment_models import (FRACTIONS, MODELS, REGIONS, Fold, inner_folds,
                               interval, lbo, point_model, prediction_slice, scores,
                               select_rhos)
from laser_experiment import attach_geometry
from run import laser_design, load_real, material_split, region, sample
from vsg_models import group_weights, mlp_member, sobol
from stage0_priors import build_contexts

TABLES = HERE.parents[1] / "results" / "summary_tables"
MODE_NAMES = ("Raw", "Anchored")


def predict(model, fold, vx, vy, forward, cv=False, mechanism=None):
    x, y, q = fold.x, fold.y, fold.query
    if model=="TabPFN-v2":
        train_x, train_y = np.vstack((x,vx)), np.r_[y,vy]
        if mechanism is None:
            return forward(train_x,train_y,q)
        from dataclasses import replace
        pred = forward(train_x,train_y-mechanism(train_x),q)
        shift = mechanism(q)
        return replace(pred,mean=pred.mean+shift,low=pred.low+shift,high=pred.high+shift)
    if model=="MLP-5":
        train_x, train_y = np.vstack((x,vx)), np.r_[y,vy]
        gp = fold.gp
        if mechanism is not None:
            train_y = train_y-mechanism(train_x)
            gp = copy(gp)
            gp.offset, gp.scale = train_y.mean(), max(train_y.std(),1e-6)
        rng = np.random.default_rng(fold.seed)
        weights = np.ones(len(train_y))
        preds = [mlp_member(train_x,train_y,weights,gp,rng,None,3)(q)
                 for _ in range(3 if cv else 5)]
        mu = np.mean(preds,axis=0)+(mechanism(q) if mechanism is not None else 0)
        noise = fold.gp.noise*fold.gp.scale**2
        return interval(mu,np.var(preds,axis=0)+noise)
    weights = np.full(len(vx),1/len(y))
    return point_model(model,fold,vx,vy,weights,q,offset=mechanism,mean_only=cv)[0]


def real_only(model,fold,forward,cv=False,mechanism=None):
    return predict(model,fold,fold.x[:0],fold.y[:0],forward,cv,mechanism)


def augmented(model,fold,prior,forward,pure,cv=False):
    count = len(prior.x)
    if count == 0:
        return pure,0
    return predict(model,fold,prior.x,prior.y,forward,cv),count


def select_eta(model,outer,parts,held_sets,priors,bases,forward):
    mse = []
    for fold,held,prior,pure in zip(parts,held_sets,priors,bases):
        aug,_ = augmented(model,fold,prior,forward,pure,cv=True)
        difference = prior.trust*(aug.mean-pure.mean)
        means = pure.mean[None,:]+ETA_GRID[:,None]*difference
        mse.append(np.average((means-outer.y[held])**2,axis=1,
                              weights=group_weights(outer.groups[held])))
    errors = np.mean(mse,axis=0)
    index = int(np.argmin(errors))
    return float(ETA_GRID[index]),float(errors[index])


def v2_gated(outer,parts):
    prior = outer.prior("L4")
    ranked = [part.prior("L4") for part in parts]
    idx = select_rhos(parts,ranked,outer,(1,))[1]
    rho = prior.rho_max * FRACTIONS[idx]
    arms = {}
    for model in ("ARD-GP","MLP-5","HistGBDT"):
        base = point_model(model,outer,outer.x[:0],outer.y[:0],outer.y[:0],outer.query)[0]
        tau2 = prior.tau2 if model=="ARD-GP" else prior.discrepancy_var
        pred = point_model(model,outer,prior.x,prior.y,rho*prior.probabilities,outer.query,
                           tau2=tau2,pure=base)[1]
        arms[(model,"v2 Gated Loss","L4")] = (
            pred,None,None,{"rho_selected":rho,"rho_max":prior.rho_max,"m_eff":len(outer.y)*rho})
    return arms


def fit_case(outer,forward,real,classify_virtual):
    active_models = MODELS if forward is not None else tuple(m for m in MODELS if m != "TabPFN-v2")
    parts = inner_folds(outer)
    splits = lbo(outer.x,outer.groups,outer.seed)
    held = [test for _,test in splits]
    outer.folds = [(train,test,part.gp) for (train,test),part in zip(splits,parts)]
    pure = {model:real_only(model,outer,forward) for model in active_models}
    pure_cv = {model:[real_only(model,part,forward,cv=True) for part in parts] for model in active_models}
    arms = {(model,"Pure-Data","none"):(pred,None,None,{}) for model,pred in pure.items()}
    levels = (("L4","0D"),("L4-2D","2D")) if real else (("L4","L4"),)
    for level,name in levels:
        mechanism,*contexts = build_contexts(outer,level)
        fold_contexts = [build_contexts(part,level)[1:] for part in parts]
        for idx,(mode,context) in enumerate(zip(MODE_NAMES,contexts)):
            priors = [p[idx] for p in fold_contexts]
            counts = classify_virtual(context.x)
            for model in active_models:
                eta,cv_mse = select_eta(model,outer,parts,held,priors,pure_cv[model],forward)
                aug,count = augmented(model,outer,context,forward,pure[model])
                naive,safe = pool_predictions(pure[model],aug,context,eta)
                method = f"v3 {mode} ({name})" if real else f"v3 Dual-Context ({mode})"
                info = {"eta_cv":eta,"cv_mse":cv_mse,"m_cov":count,"virtual_counts":counts}
                gamma = eta*context.trust if count else np.zeros_like(context.trust)
                arms[(model,method,name)] = (safe,naive,gamma,info)
        if name=="2D":
            for model in active_models:
                pred = real_only(model,outer,forward,mechanism=mechanism)
                arms[(model,"Residual-Shifting (2D)","2D")] = (pred,None,None,{})
        if not real:
            vx = outer.candidates[:200]
            vy = mechanism(vx)
            for model in active_models:
                pred = predict(model,outer,vx,vy,forward)
                arms[(model,"Naive-Aug (m=200)","L4")] = (pred,None,None,{"m_cov":len(vx)})
    if real:
        for model in active_models:
            choice = min(("0D","2D"),
                         key=lambda name:arms[(model,f"v3 Anchored ({name})",name)][3]["cv_mse"])
            safe,naive,gamma,info = arms[(model,f"v3 Anchored ({choice})",choice)]
            arms[(model,"v3 Anchored (Auto-Mech)","Auto-Mech")] = (
                safe,naive,gamma,dict(info,selected_mechanism=choice))
    else:
        arms.update(v2_gated(outer,parts))
    return arms


def evaluate_arms(arms,metadata,query,truth,obs,labels,pairs,groups=None):
    rows = []
    for (model,method,mechanism),(pred,naive,gamma,info) in arms.items():
        fit_info = dict(info)
        counts = fit_info.pop("virtual_counts",None)
        meta = dict(metadata,model=model,method=method,mechanism=mechanism,**fit_info)
        if counts is not None:
            meta.update(counts[metadata.get("block","synthetic")])
        output = record(pred,meta,query,truth,obs,labels,pairs,groups)
        if naive is not None:
            n = len(query)
            naive_scores = {r["region"]:r for r in scores(
                truth,obs,prediction_slice(naive,slice(n)),labels,groups)}
            variance_gain = pred.variance[:n]-naive.variance[:n]
            regional_gamma = []
            for row in output:
                name = row["region"]
                use = np.isin(labels,REGIONS) if name=="macro" else labels==name
                if name=="macro":
                    row["gamma_mean"] = np.mean(regional_gamma)
                else:
                    weight = None if groups is None else group_weights(groups[use])
                    row["gamma_mean"] = np.average(gamma[:n][use],weights=weight)
                    regional_gamma.append(row["gamma_mean"])
                row["min_safe_minus_naive_var"] = float(variance_gain[use].min())
                for key in ("PICP","NLL","CRPS","MPIW"):
                    row[f"{key}_naive"] = naive_scores[name][key]
        rows.extend(output)
    return rows


def count_virtual_regions(labels):
    return {f"n_virtual_{name}": int(np.sum(labels==name)) for name in REGIONS}


def laser_virtual_regions(frame,x,roles):
    """Map continuous sites to fixed real holdout strata for reporting only."""
    coordinates = [0,1,3,4]
    references = {}
    for block in ("design","ladder"):
        idx = frame[frame.block.eq(block)].drop_duplicates("cond_id").index.to_numpy()
        labels = np.where(roles[idx]=="train","dense",roles[idx])
        references[block] = (x[idx][:,coordinates],labels)

    def classify(sites):
        return {block:count_virtual_regions(labels[cdist(sites[:,coordinates],locations).argmin(axis=1)])
                for block,(locations,labels) in references.items()}

    return classify


def synthetic(forward):
    rows = []
    for design,n in ((MISSPEC,30),(MISSPEC,60),(MISSPEC,240),(REGIME_SHIFT,60)):
        design.signs = ((1,-1),(2,1),(3,-1))
        design.pass_step = 1/29
        query = sobol(design.d,9,SEED+1)
        truth,labels = design.f(query),region(design,query)
        obs = observation(design,truth)
        sites,pairs = evaluation_sites(design,query,labels)
        x,y,groups = sample(design,n,SEED)
        outer = Fold(design,x,y,groups,sobol(4,12,SEED),sites,SEED)
        def classify_virtual(sites):
            return {"synthetic":count_virtual_regions(region(design,sites))}

        arms = fit_case(outer,forward,False,classify_virtual)
        rows.extend(evaluate_arms(arms,{"benchmark":design.name,"n":n,"seed":SEED},
                                  query,truth,obs,labels,pairs))
        print(f"Block A {design.name} n={n} complete",flush=True)
    pd.DataFrame(rows).to_csv(TABLES/"stage0_v3_synthetic.csv",index=False)


def scarce_train(frame,full):
    strata = frame.loc[full,["block","f_kHz","cond_id"]].drop_duplicates()
    rng = np.random.default_rng(SEED+30)
    selected = set()
    for _,part in strata.groupby(["block","f_kHz"],sort=True):
        ids = np.sort(part.cond_id.unique())
        selected.update(rng.choice(ids,size=max(1,round(0.30*len(ids))),replace=False))
    return full & frame.cond_id.isin(selected).to_numpy()


def laser(forward):
    rows = []
    for material,frame in load_real().groupby("material",sort=True):
        frame = frame.reset_index(drop=True)
        design,x = laser_design(frame)
        cached_geometry = attach_geometry(design,frame)
        roles = material_split(frame,x,SEED)
        full,test = roles=="train",roles!="train"
        full_groups = frame.cond_id.to_numpy()
        query = x[test]
        y = frame.depth_um.to_numpy()
        truth,groups = y[test],full_groups[test]
        sites,pairs = evaluation_sites(design,query)
        classify_virtual = laser_virtual_regions(frame,x,roles)
        cand = sobol(design.d,11,SEED)
        for axis in (2,4):
            values = np.unique(x[:,axis])
            cand[:,axis] = values[(cand[:,axis]*len(values)).astype(int)]
        for fraction,train in ((0.30,scarce_train(frame,full)),(1.0,full)):
            outer = Fold(design,x[train],y[train],full_groups[train],cand,sites,SEED)
            arms = fit_case(outer,forward,True,classify_virtual)
            for block in ("design","ladder"):
                use = frame.block.to_numpy()[test]==block
                labels = np.where(use,roles[test],"excluded")
                meta = dict(material=material,block=block,seed=SEED,train_fraction=fraction,
                            n=int(train.sum()),n_train_conditions=np.unique(full_groups[train]).size)
                rows.extend(evaluate_arms(arms,meta,query,truth,truth,labels,pairs,groups))
            print(f"Block B {material} fraction={fraction:.2f} n={train.sum()} complete",flush=True)
        cached_geometry.cache_clear()
    pd.DataFrame(rows).to_csv(TABLES/"stage0_v3_laser.csv",index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--block",choices=("all","synthetic","laser"),default="all")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    print(f"Stage 0v3b {args.block}: {device}, torch={torch.__version__}",flush=True)

    def forward(x,y,q):
        return run_tabpfn(args.checkpoint,device,x,y,q,seed=SEED)

    TABLES.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    with threadpool_limits(limits=1):
        if args.block in ("all","synthetic"):
            synthetic(forward)
        if args.block in ("all","laser"):
            laser(forward)
    print(f"Stage 0v3b {args.block} completed in {perf_counter()-start:.1f}s",flush=True)


if __name__=="__main__":
    main()
