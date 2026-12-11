"""Noise sensitivity for the v3 synthetic 1C-misspec experiment."""
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[1]
for _d in (str(_REPO / "src" / "ua_m2d"), str(_REPO / "scripts")):
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent

from stage0_tabpfn import MISSPEC, run_tabpfn
from stage0_v3 import MODELS, Fold, count_virtual_regions, evaluate_arms, fit_case, predict
from experiments import SEEDS, evaluation_sites
from experiment_models import REGIONS
from run import region, sample
from vsg_models import sobol
from deep_vsg_baselines import VSG_MECHANISM, generate_joint

TABLES = _REPO / "results" / "summary_tables"
REPORT = _REPO / "results" / "execution_report_v3.md"
NOISE_LEVELS = (1.0, 2.0, 4.0)
N_TRAIN = 60
METHODS = ("Pure-Data", "TabFlow", "Naive-Aug (m=200)", "UA-M2D v3 Raw", "UA-M2D v3 Anchored")


def tabflow_arms(outer, forward, checkpoint, device, seed):
    vx, vy = generate_joint("TabFlow", outer.x, outer.y, checkpoint, device, seed)
    vy = np.maximum(vy, 0.0)
    arms = {}
    for model in MODELS:
        pred = predict(model, outer, vx, vy, forward)
        arms[(model, "TabFlow", VSG_MECHANISM)] = (pred, None, None, {"m_cov": len(vx)})
    return arms


def run_one(noise_sigma, seed, checkpoint):
    design = replace(MISSPEC, noise=float(noise_sigma))
    design.signs = ((1, -1), (2, 1), (3, -1))
    design.pass_step = 1 / 29
    query = sobol(design.d, 9, SEEDS[0] + 1)
    truth = design.f(query)
    labels = region(design, query)
    obs = np.maximum(truth + np.random.default_rng(seed + 2).normal(0.0, noise_sigma, len(truth)), 0.0)
    sites, pairs = evaluation_sites(design, query, labels)
    x, y, groups = sample(design, N_TRAIN, seed)
    outer = Fold(design, x, y, groups, sobol(design.d, 12, seed), sites, seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def forward(train_x, train_y, test_x):
        return run_tabpfn(checkpoint, device, train_x, train_y, test_x, seed=seed)

    def classify_virtual(sites_):
        return {"synthetic": count_virtual_regions(region(design, sites_))}

    with threadpool_limits(limits=1):
        arms = fit_case(outer, forward, False, classify_virtual)
        arms.update(tabflow_arms(outer, forward, checkpoint, device, seed))

    selected = {}
    for (model, method, mechanism), value in arms.items():
        if method == "v3 Dual-Context (Raw)":
            selected[(model, "UA-M2D v3 Raw", "L4")] = value
        elif method == "v3 Dual-Context (Anchored)":
            selected[(model, "UA-M2D v3 Anchored", "L4")] = value
        elif method in METHODS:
            selected[(model, method, mechanism)] = value

    return evaluate_arms(
        selected,
        {"benchmark": design.name, "n": N_TRAIN, "seed": seed, "noise_sigma": float(noise_sigma)},
        query, truth, obs, labels, pairs,
    )


def summarize(runs):
    keys = ["noise_sigma", "benchmark", "n", "model", "method", "mechanism", "region"]
    numeric = ["RMSE", "PICP", "NLL", "CRPS", "MPIW", "gamma_mean", "eta_cv", "min_safe_minus_naive_var"]
    grouped = runs.groupby(keys, sort=True, dropna=False)
    summary = grouped[numeric].agg(["mean", "std"])
    summary.columns = [f"{column}_{stat}" for column, stat in summary.columns]
    summary["n_seeds"] = grouped.seed.nunique().to_numpy()
    return summary.reset_index()


def report_section(summary):
    macro = summary[summary.region.eq("macro")]
    lines = []
    for sigma in NOISE_LEVELS:
        for method in METHODS:
            part = macro[macro.noise_sigma.eq(sigma) & macro.method.eq(method)]
            lines.append(f"| {sigma:.1f} | {method} | {part.RMSE_mean.mean():.3f} | {part.PICP_mean.mean():.3f} |")
    ua = macro[macro.method.str.startswith("UA-M2D")]
    ua_summary = ua.groupby(["noise_sigma", "method"], sort=True)[["gamma_mean_mean", "eta_cv_mean", "min_safe_minus_naive_var_mean"]].mean().reset_index()
    ua_lines = [
        f"| {r.noise_sigma:.1f} | {r.method} | {r.gamma_mean_mean:.3f} | {r.eta_cv_mean:.3f} | {r.min_safe_minus_naive_var_mean:.3g} |"
        for r in ua_summary.itertuples()
    ]
    return """## v3.2 观测噪声（低信噪比）敏感性补充

在 1C-misspec、n=60、L4 上，将训练响应噪声和测试观测噪声同步设置为 sigma_n = 1, 2, 4。五个种子使用同一测试网格，激光响应截断为非负。TabFlow 在每个训练折内生成 200 个联合虚拟样本，五种下游方法使用等权接口。表中为四类学习器宏观分区均值的平均，完整分区和逐种子结果见 CSV。

| sigma_n | 方法 | RMSE | 95% PICP |
| ---: | --- | ---: | ---: |
""" + "\n".join(lines) + """

UA-M2D 的宏观分区诊断如下。gamma_mean、eta_cv 和 min Safe−Naive Var 是四类学习器的平均。

| sigma_n | 方法 | gamma_mean | eta_cv | min Safe−Naive Var |
| ---: | --- | ---: | ---: | ---: |
""" + "\n".join(ua_lines) + """

新增结果只写入 exp3b_noise_sensitivity.csv 和 exp3b_noise_sensitivity_runs.csv。既有 Exp 3–5 表未修改。
"""


def main():
    parser = ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = [(noise_sigma, seed) for noise_sigma in NOISE_LEVELS for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, noise_sigma, seed, args.checkpoint.resolve()) for noise_sigma, seed in jobs]
        rows = []
        for future in futures:
            rows.extend(future.result())
    runs = pd.DataFrame(rows)
    runs = runs[runs.method.isin(METHODS)].copy()
    TABLES.mkdir(parents=True, exist_ok=True)
    runs.to_csv(TABLES / "exp3b_noise_sensitivity_runs.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(TABLES / "exp3b_noise_sensitivity.csv", index=False)
    marker = "## v3.2 观测噪声（低信噪比）敏感性补充"
    text = REPORT.read_text(encoding="utf-8")
    text = text.split(marker)[0].rstrip() + "\n\n" + report_section(summary)
    REPORT.write_text(text, encoding="utf-8")
    print(f"noise sensitivity completed: {len(runs)} run rows, {len(summary)} summary rows", flush=True)


if __name__ == "__main__":
    main()
