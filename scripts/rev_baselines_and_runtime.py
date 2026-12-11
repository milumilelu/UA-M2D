"""Fit reference methods, evaluate the independent 6D benchmark, and time v3."""
import sys as _sys
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[1]
for _d in (str(_REPO / "src" / "ua_m2d"), str(_REPO / "scripts")):
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import os
import platform
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import minimize_scalar
import tabpfn
from threadpoolctl import threadpool_info, threadpool_limits

import rev_ablations as rev
from experiments import SEEDS, observation
from run import load_real
from vsg_models import Design, sobol

KOH = "Standard-KOH"
STACK = "Global-Stacking"
AUTO = "UA-M2D (Auto)"
ANCH = "UA-M2D (Anchored)"
RAW = "UA-M2D (Raw)"
REGIONAL_METRICS = ("RMSE", "PICP", "NLL", "MPIW", "eta_cv", "gamma_mean", "cv_mse")


def koh_fit(fold, level, calibrate):
    """Plug-in calibration plus a freely fitted Matérn-5/2 residual GP."""
    x, y, groups, gp = fold.x, fold.y, fold.groups, fold.gp
    g = calibrate(fold.design, gp, x, y, groups, fold.candidates[:768], level)
    residual = y - g(x)
    scale = max(residual.std(), 1e-6)
    estimated_noise = np.clip(gp.noise * gp.scale**2 / scale**2, 1e-4, 1.)
    kernel = rev.prior.ConstantKernel(1., (.05, 5.)) * rev.prior.Matern(
        length_scale=np.full(x.shape[1], .8), length_scale_bounds=(.05, 5.), nu=2.5
    ) + rev.prior.WhiteKernel(estimated_noise, (1e-8, 10.))
    model = rev.prior.GaussianProcessRegressor(kernel=kernel, alpha=1e-8, normalize_y=False)
    model.fit(x, residual / scale)
    mean, sd = model.predict(fold.query, return_std=True)
    return rev.models.interval(g(fold.query) + scale*mean, (scale*sd)**2)


def koh_arm(dual, levels):
    if len(levels) == 1:
        level, name = levels[0]
        mse = np.nan
    else:
        losses = {}
        for level, name in levels:
            errors = []
            for held, part in zip(dual.held, dual.parts):
                pred = koh_fit(part, level, dual.builder.calibrate)
                errors.append(np.average((pred.mean - dual.outer.y[held])**2,
                                         weights=rev.prior.group_weights(dual.outer.groups[held])))
            losses[level, name] = np.mean(errors)
        level, name = min(losses, key=losses.get)
        mse = losses[level, name]
    pred = koh_fit(dual.outer, level, dual.builder.calibrate)
    return {("Matérn GP", KOH, name if len(levels) == 1 else "Auto"):
            (pred, None, None, dict(cv_mse=mse, selected_mechanism=name))}


def stacking_arms(dual, levels):
    """Select the exact constrained least-squares constant using held blocks."""
    arms = {}
    for level, name in levels:
        context = dual.builder.build(dual.outer, level, modes=("Anchored",))[1]["Anchored"]
        nested = [dual.builder.build(p, level, modes=("Anchored",))[1]["Anchored"] for p in dual.parts]
        for learner in dual.learners:
            parts = []
            for fold, held, p, base in zip(dual.parts, dual.held, nested, dual.pure_cv[learner]):
                aug = dual.augmented(learner, fold, p, cv=True)
                parts.append((dual.outer.y[held] - base.mean, aug.mean - base.mean,
                              rev.prior.group_weights(dual.outer.groups[held])))
            cross = np.mean([np.average(error*diff, weights=g) for error, diff, g in parts])
            second = np.mean([np.average(diff**2, weights=g) for _, diff, g in parts])
            weight = float(np.clip(cross / second, 0, 1)) if second > 0 else 0.
            mse = np.mean([np.average((error-weight*diff)**2, weights=g) for error, diff, g in parts])
            base = dual.pure[learner]
            aug = dual.augmented(learner, dual.outer, context)
            constant = rev.replace(context, trust=np.ones_like(context.trust))
            naive, safe = rev.pool_predictions(base, aug, constant, weight)
            arms[learner, STACK, name] = safe, naive, weight*constant.trust, dict(eta_cv=weight, cv_mse=mse)
    return arms if len(levels) == 1 else rev.auto_arms(arms, STACK, STACK)


def baseline_arms(dual, levels):
    ua, _ = dual.fit(levels)
    if len(levels) > 1:
        ua.update(rev.auto_arms(ua))
    return {**rev.plain_arms(dual.pure), **ua, **stacking_arms(dual, levels), **koh_arm(dual, levels)}


def transport_truth(x):
    load, resistance, flow, interaction, mixing, environment = x.T
    transport = 48*(.12+load)**1.35 * (1+.4*flow) / (1+.9*resistance)
    combined_load = (load*interaction + .85*flow*mixing)**1.45
    transfer = 24*combined_load / (.30+combined_load) * (.2+.8*environment)
    modulation = 2.8*np.sin(2*np.pi*(resistance+.55*mixing))*(.3+.7*environment)
    return transport/(1+1.4*load*interaction**1.5*environment) + transfer + modulation


def transport_regions(x):
    extrap = (x[:, 0] >= .72) & (x[:, 3] >= .62)
    space = (x[:, [0, 2, 4]] - [.47, .50, .50]) / [.21, .39, .35]
    void = (space**2).sum(axis=1) < 1.
    return np.where(extrap, "extrap", np.where(void, "void", "dense"))


def transport_calibration(design, gp, x, y, groups, grid, level):
    def shape(q, exponent):
        return q[:, 0]**exponent / (1 + .5*q[:, 1]) * (1 + .4*q[:, 2])

    mean, sd = gp.base(grid, latent=True)
    dense = sd <= np.quantile(sd, .30)
    z, response = grid[dense], mean[dense]
    weight = 1 / np.maximum(sd[dense], .05*gp.scale)**2

    def profile(exponent, return_amplitude=False):
        feature = shape(z, exponent)
        amplitude = max(0., np.dot(weight*feature, response) / np.dot(weight, feature**2))
        return amplitude if return_amplitude else np.dot(weight, (amplitude*feature-response)**2)

    exponent = minimize_scalar(profile, bounds=(.25, 3.), method="bounded").x
    amplitude = profile(exponent, return_amplitude=True)
    return lambda q: amplitude*shape(q, exponent)


def transport_noise():
    reference_seed = SEEDS[0] - 1
    original_signal = rev.MISSPEC.f(sobol(4, 12, reference_seed)).std()
    independent_signal = transport_truth(sobol(6, 12, reference_seed)).std()
    return rev.MISSPEC.noise * independent_signal / original_signal


def transport_case(n, seed):
    rng = np.random.default_rng(seed)
    design = Design("Transport-6D", 6, transport_truth, "transport", noise=transport_noise())
    centers = np.array([[.24, .29, .28, .38, .28, .55], [.64, .65, .32, .29, .67, .42],
                        [.42, .35, .72, .48, .71, .69]])
    pool = rng.random((10*n, design.d))
    cluster = rng.random(len(pool)) < .70
    pool[cluster] = rng.normal(centers[rng.integers(len(centers), size=cluster.sum())], .14)
    pool = pool[((pool >= 0) & (pool <= 1)).all(axis=1)]
    x = pool[transport_regions(pool) == "dense"][:n]
    y = transport_truth(x) + rng.normal(0, design.noise, n)
    query = sobol(design.d, 9, SEEDS[0]+1)
    truth = design.f(query)
    evaluation = query, truth, observation(design, truth), transport_regions(query), []
    fold = rev.models.Fold(design, x, y, np.arange(n), sobol(design.d, 12, seed), query, seed)
    return fold, evaluation


def run_comparison(task, checkpoint, device):
    benchmark, seed, case = task
    forward = rev.tab_forward(checkpoint, device, seed)
    with threadpool_limits(limits=1):
        if benchmark == "laser":
            material, frame, fraction = case
            fold, evaluation, meta, geometry, _, _ = rev.laser_fold(material, frame, seed, fraction)
            dual = rev.DualContext(fold, forward)
            rows = rev.laser_scores(baseline_arms(dual, rev.LASER_LEVELS), meta, evaluation, ("design",))
            geometry.cache_clear()
            print(f"Module 3A laser {material} {seed} {fraction:.0%} finished", flush=True)
            return "koh", rows

        n = case
        levels = (("L4", "L4"),)
        if benchmark == "Transport-6D":
            fold, evaluation = transport_case(n, seed)
            builder = rev.Contexts(transport_calibration)
            levels = (("transport", "transport"),)
        else:
            fold, evaluation = rev.synth_fold(n, seed)
            builder = rev.Contexts()
        dual = rev.DualContext(fold, forward, builder)
        arms = baseline_arms(dual, levels)
        name = "koh"
        if benchmark == "Transport-6D":
            level = levels[0][0]
            physical = builder.prepared(fold, level, .5, .5)[0]
            for method in ("MTD-VSG", "GMM-VSG", "TabFlow", "Naive-Aug"):
                if method == "Naive-Aug":
                    vx = fold.candidates[:200]
                    vy = physical(vx)
                else:
                    vx, vy = rev.generated(method, fold, checkpoint, device, 200)
                for learner in rev.LEARNERS:
                    pred = (rev.v3.predict(learner, fold, vx, vy, forward) if method == "Naive-Aug"
                            else rev.branch(learner, fold, vx, vy, forward))
                    arms[learner, method, level] = pred, None, None, {}
            name = "transport"
        meta = dict(benchmark=benchmark, n=n, seed=seed, material="synthetic", block="synthetic",
                    train_fraction=1.)
        rows = rev.v3.evaluate_arms(arms, meta, *evaluation)
    print(f"Module 3 {'3B' if name == 'transport' else '3A'} {benchmark} n={n} {seed} finished", flush=True)
    return name, rows


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def time_call(device, fn, *args, **kwargs):
    synchronize(device)
    start = perf_counter()
    result = fn(*args, **kwargs)
    synchronize(device)
    return result, perf_counter()-start


def timed_ua(fold, learner, levels, forward, device):
    def prepare():
        parts, held = rev.split_folds(fold)
        contexts = {name: rev.prior.build_contexts(fold, level)[2] for level, name in levels}
        return parts, held, contexts

    def tune(parts, held):
        bases = [rev.v3.real_only(learner, part, forward, cv=True) for part in parts]
        return {name: rev.v3.select_eta(learner, fold, parts, held,
                                      [rev.prior.build_contexts(part, level)[2] for part in parts],
                                      bases, forward)
                for level, name in levels}

    (parts, held, contexts), prior_sec = time_call(device, prepare)
    choices, cv_sec = time_call(device, tune, parts, held)
    selected = min(choices, key=lambda name: choices[name][1])

    def fit():
        pure = rev.v3.real_only(learner, fold, forward)
        aug, _ = rev.v3.augmented(learner, fold, contexts[selected], forward, pure)
        return rev.pool_predictions(pure, aug, contexts[selected], choices[selected][0])

    _, final_sec = time_call(device, fit)
    return prior_sec, cv_sec, final_sec


def run_runtime(checkpoint, device):
    rows = []
    sic = load_real()
    sic = sic[sic.material.eq("SiC")]
    cpu = os.environ.get("PROCESSOR_IDENTIFIER", platform.processor())
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    with threadpool_limits(limits=1):
        hardware = dict(python=platform.python_version(), pytorch=str(torch.__version__),
                        tabpfn=tabpfn.__version__, cpu=cpu, device=device,
                        gpu=torch.cuda.get_device_name() if device == "cuda" else "none",
                        torch_threads=torch.get_num_threads(), library_thread_limit=1,
                        library_threadpools="; ".join(f"{p['prefix']}={p['num_threads']}" for p in threadpool_info()),
                        processes=1)
        for seed in SEEDS:
            for benchmark in (rev.MISSPEC.name, "SiC 100%"):
                forward = rev.tab_forward(checkpoint, device, seed)
                if benchmark == rev.MISSPEC.name:
                    levels = (("L4", "L4"), ("L5", "L5"))
                    anchored = levels[:1]
                    ((fold, _), setup) = time_call(device, rev.synth_fold, 60, seed)
                    axes, geometry = (), None
                else:
                    levels, anchored = rev.LASER_LEVELS, rev.LASER_LEVELS[1:]
                    ((fold, _, _, geometry, _, axes), setup) = time_call(
                        device, rev.laser_fold, "SiC", sic, seed, 1.)
                info = dict(hardware, benchmark=benchmark, seed=seed, n=len(fold.y),
                            n_train_conditions=len(np.unique(fold.groups)), setup_sec=setup)
                for learner in rev.LEARNERS:
                    _, downstream = time_call(device, rev.v3.real_only, learner, fold, forward)
                    rows.append(dict(info, model=learner, method=rev.PURE, generator_sec=0.,
                                     downstream_sec=downstream, total_sec=setup+downstream))
                for method in rev.GENERATORS:
                    (vx, vy), generation = time_call(device, rev.generated, method, fold,
                                                     checkpoint, device, 200, axes)
                    for learner in rev.LEARNERS:
                        _, down = time_call(device, rev.branch, learner, fold, vx, vy, forward)
                        rows.append(dict(info, model=learner, method=method, generator_sec=generation,
                                         downstream_sec=down, total_sec=setup+generation+down))
                for method, chosen_levels in ((ANCH, anchored), ("UA-M2D (Auto, K=2)", levels)):
                    for learner in rev.LEARNERS:
                        if geometry is not None:
                            geometry.cache_clear()
                        prior, cv, final = timed_ua(fold, learner, chosen_levels, forward, device)
                        rows.append(dict(info, model=learner, method=method, stage_prior_sec=setup+prior,
                                         stage_cv_sec=cv, stage_final_fit_infer_sec=final,
                                         total_sec=setup+prior+cv+final))
                if geometry is not None:
                    geometry.cache_clear()
                print(f"Module 3C runtime {benchmark} {seed} finished", flush=True)
    keys = ["benchmark", "model", "method", *hardware]
    metrics = ["n", "n_train_conditions", "setup_sec", "generator_sec", "downstream_sec",
               "stage_prior_sec", "stage_cv_sec", "stage_final_fit_infer_sec", "total_sec"]
    rev.summarize(rows, keys, "rev_runtime_benchmark.csv", metrics)


def markdown(frame):
    headers = list(frame.columns)
    body = [headers, ["---"] * len(headers)]
    for row in frame.itertuples(index=False, name=None):
        body.append([f"{cell:.3f}" if isinstance(cell, float) else str(cell) for cell in row])
    return "\n".join("| " + " | ".join(str(v).replace("|", r"\|") for v in row) + " |" for row in body)


def write_report(elapsed, postprocess_seconds, ablation_seconds):
    import pandas as pd

    def table(stem):
        return pd.read_csv(rev.OUT / f"rev_{stem}.csv")

    def section(title, frame):
        return f"### {title}\n\n{markdown(frame.reset_index(drop=True))}"

    def score_means(frame, index):
        cols = ["RMSE_mean", "PICP_mean", "NLL_mean", "MPIW_mean"]
        return frame.groupby(index, as_index=False)[cols].mean()

    def count_intervals(frame, lo, hi):
        return f"{int(frame[hi].lt(0).sum())}/{int(frame[lo].gt(0).sum())}/{int((frame[lo].le(0) & frame[hi].ge(0)).sum())}"

    def seconds(value):
        return f"{value:.2f} s" if value is not None else "未传入原运行日志耗时"

    runtime = table("runtime_benchmark")
    environment = runtime.iloc[0]
    parts = [
        "# JMS 大修补充实验与统计汇总",
        (f"运行环境为 Python {environment.python}、PyTorch {environment.pytorch}、"
         f"TabPFN {environment.tabpfn}（官方本地回归权重）；CPU 为 {environment.cpu}，"
         f"设备 {environment.device}。计时单进程，Torch {environment.torch_threads} 线程，"
         f"线程池上限 {environment.library_thread_limit}。训练种子为 20261130–20261134。").replace("；", "。"),
        (f"模块一首次零重跑补表 {seconds(postprocess_seconds)}。模块二 {seconds(ablation_seconds)}，"
         f"包含用已有 Full-Additive 运行补录 Auto 工况误差后的统计更新。模块三 {elapsed:.2f} s。"),
        ("结果目录含 15 张任务书逐项指定的 CSV。每模型的试验指标采用五种子均值和样本标准差。"
         "实测先在工况内对重复槽等权聚合，再对工况等权聚合。"
         "负的 ΔRMSE 表示相对所列参照组的误差下降。PICP 在表中以 0–1 表示。"),
        "## 一、锁定数据与配对统计",
    ]

    split = table("s1_dataset_partitions")
    count_cols = ["material", "block", "n_grooves", "n_unique_conds"]
    count_cols += [c + "_n_conds_mean" for c in ("train_100", "train_30", "test_dense", "test_void", "test_extrap")]
    parts.append(section(f"S1 工况分区（{split.n_grooves.sum()} 槽，按材料和区块计 {split.n_unique_conds.sum()} 个工况）",
                         split[count_cols]))
    s2 = table("s2_real_void_and_ladder_tables")
    s2_minimal = s2[s2.method.isin((rev.PURE, rev.AUTO))]
    parts.append(section("S2 空洞与外推补表（Pure 与 Auto 跨 16 个材料和学习器组合）",
                         score_means(s2_minimal, ["block", "train_fraction", "region", "method"])))

    s3 = table("s3_real_per_material_metrics_and_holm")
    s3cols = ["block", "train_fraction", "region", "row_type", "Pure_RMSE", "Auto_RMSE", "delta_rmse",
              "rel_delta_rmse_pct"]
    parts.append(section("S3 自举效应与种子平均 RMSE", s3[s3.row_type.isin(
        ("mean", "median", "mean_excluding_CFRP_TabPFN"))][s3cols]))
    count_cols = ["family", "adjustment", "n_comparisons", "n_available", "W", "L", "Tie"]
    parts.append(section("S3 多重比较（α = 0.05）", s3[s3.row_type.eq("family_count")][count_cols].astype(
        {"n_comparisons": int, "n_available": int, "W": int, "L": int, "Tie": int})))
    parts.append("双侧 p 值用 2,000 次工况配对 Bootstrap 的较小尾概率乘二，尾计数加一。"
                 "最小可报告 p 值约为 0.001，因此 64 项家族的 Holm 首步阈值 0.00078125 "
                 "低于本轮的 p 值分辨率。S3b 沿用原百分位 95% CI 的方向判定，属于未做多重校正的统计。"
                 "每行的相对变化是种子平均 RMSE 之比，配对 ΔRMSE 则以等权工况 MSE 开平方。")
    parts.append(section("S3b Table 4 的原区间胜负计数", table("s3b_table4_wltie_summary")))

    s4 = table("s4_cfrp_ladder_per_condition")
    s4_cols = ["cond_id", "f_kHz", "v_mm_s", "h_um", "tau_fs", "N", "n_grooves", "actual_mean_depth_um"]
    parts.append(section("S4 CFRP ladder 的 4 个外推工况", s4[s4_cols].drop_duplicates()))
    s4stats = s4.groupby(["train_fraction", "model"], as_index=False).agg(
        LOO_min=("leave_one_out_delta_rmse", "min"), LOO_max=("leave_one_out_delta_rmse", "max"))
    parts.append(section("S4 每次剔除 1 个工况后的 ΔRMSE 范围（μm）", s4stats))
    cfrp_tabpfn = s4stats[s4stats.model.eq("TabPFN-v2")]
    parts.append(f"CFRP ladder 的 TabPFN-v2 在 30% 训练时留一工况的 ΔRMSE 为 "
                 f"{cfrp_tabpfn.iloc[0].LOO_min:+.2f} 至 {cfrp_tabpfn.iloc[0].LOO_max:+.2f} μm，"
                 f"100% 时为 {cfrp_tabpfn.iloc[1].LOO_min:+.2f} 至 {cfrp_tabpfn.iloc[1].LOO_max:+.2f} μm。"
                 "删去任意一个工况后，Auto 在这个组合的平均误差仍高于 Pure。")
    parts.append("模块一保持零模型拟合。锁定 CSV 未保存 Auto 逐工况损失，S3 原始 p 值及 S4 Auto/留一结果"
                 "在模块二 Full-Additive 路径上重建，其余统计使用锁定表。"
                 "CFRP ladder 单个工况内 N 取 1–6 共 6 个档位。")

    s5 = table("s5_closure_selection_stability")
    parts.append(section("S5 材料层 0D-BL 选择比例和 Wilson 区间",
                         s5[s5.model.eq("All") & s5.selected_mechanism.eq("0D")][
                             ["material", "train_fraction", "count", "n_choices", "proportion",
                              "wilson_lower_95", "wilson_upper_95"]]))
    unique_agreement = s5[s5.model.ne("All") & s5.selected_mechanism.eq("0D")].agreement_rate
    parts.append(f"同材料、比例和学习器的跨种子一致率平均 {unique_agreement.mean():.1%}，"
                 f"范围 {unique_agreement.min():.0%}–{unique_agreement.max():.0%}。"
                 "材料汇总中的 Wilson 区间描述 20 次选择频率，对跨学习器和种子的相关性保持描述性解释。")
    s6 = table("s6_tabddpm_100pct_breakdown")
    parts.append(section("S6 design 外推的生成基线和 Auto 对照",
                         score_means(s6, ["train_fraction", "method"])))
    tabddpm = s6[s6.train_fraction.eq(1.) & s6.method.eq("TabDDPM")]
    tcols = ["material", "model", "Pure_RMSE", "RMSE_mean", "mean_rmse_difference", "PICP_mean", "ci_outcome"]
    parts.append(section("S6 100% design 上 TabDDPM 的三项最大改善与三项最大退化",
                         pd.concat([tabddpm.nsmallest(3, "mean_rmse_difference"),
                                    tabddpm.nlargest(3, "mean_rmse_difference")])[tcols]))

    parts.append("## 二、消融与公平对齐")
    mcov = table("ablation_mcov")
    extrap = mcov[mcov.region.eq("extrap")]
    parts.append(section("2A 外推区 Maximin 点数扫描",
                         extrap.groupby(["method", "m"], as_index=False)[
                             ["RMSE_mean", "PICP_mean", "NLL_mean", "gamma_mean_mean", "eta_cv_mean"]].mean()))
    for name, profile in extrap.groupby("method"):
        low, high = profile.groupby("m").RMSE_mean.mean().loc[[25, 200]]
        parts.append(f"{name} 从 25 增至 200 点时，四学习器平均外推 RMSE 从 {low:.3f} 变为 {high:.3f}。")
    m100 = table("ablation_baselines_m100")
    m100 = m100[m100.region.eq("extrap")].groupby("method", as_index=False)[
        ["RMSE_mean", "RMSE_m200_mean", "PICP_mean", "NLL_mean"]].mean()
    ref100 = extrap[extrap.m.eq(100)].groupby("method")[["RMSE_mean", "PICP_mean"]].mean()
    lowest = m100[m100.method.ne("Naive-Aug")].nsmallest(1, "RMSE_mean").iloc[0]
    naive100 = m100[m100.method.eq("Naive-Aug")].iloc[0]
    parts.append(section("2A 七项同为 100 个虚拟样本的对照（外推）", m100))
    parts.append(f"100 点下 Raw / Anchored 的四学习器平均外推 RMSE 为 "
                 f"{ref100.loc[RAW, 'RMSE_mean']:.3f} / {ref100.loc[ANCH, 'RMSE_mean']:.3f}，"
                 f"纯数据生成基线最佳为 {lowest.RMSE_mean:.3f}（{lowest['method']}）。"
                 f"Naive-Aug 的 RMSE 为 {naive100.RMSE_mean:.3f}，PICP 为 {naive100.PICP_mean:.3f}，"
                 f"Anchored 的 PICP 为 {ref100.loc[ANCH, 'PICP_mean']:.3f}。"
                 "表内 200 点是同切分下原有基线。")
    snap = table("ablation_laser_snap_symmetry")
    snap_summary = []
    for (block, fraction, region), p in snap.groupby(["block", "train_fraction", "region"]):
        snap_summary.append(dict(block=block, train_fraction=fraction, region=region,
                                 machine_RMSE=p.machine_grid_RMSE.mean(), train_snap_RMSE=p.RMSE_mean.mean(),
                                 machine_PICP=p.machine_grid_PICP.mean(), train_snap_PICP=p.PICP_mean.mean(),
                                 machine_NLL=p.machine_grid_NLL.mean(), train_snap_NLL=p.NLL_mean.mean(),
                                 snap_vs_machine=count_intervals(p, "lower_95_vs_machine_grid",
                                                                "upper_95_vs_machine_grid"),
                                 snap_vs_Pure=count_intervals(p, "lower_95_vs_pure", "upper_95_vs_pure")))
    parts.append(section("2A 训练档位最近邻吸附与原机器档位（工况配对 CI 胜/负/平）",
                         pd.DataFrame(snap_summary)))
    paired_effect = snap.delta_rmse_vs_machine_grid
    snap_keys = ["material", "block", "train_fraction", "model", "region"]
    locked_effect = s3[s3.row_type.eq("material_model")].set_index(snap_keys).delta_rmse
    native_effect = snap.set_index(snap_keys).eval("delta_rmse_vs_pure - delta_rmse_vs_machine_grid")
    recovery_error = (native_effect - locked_effect).abs().max()
    parts.append(f"用于补录的原机器档位配对效应与锁定表最大相差 {recovery_error:.2e} μm。")
    ndiff = (snap.lower_95_vs_machine_grid.gt(0) | snap.upper_95_vs_machine_grid.lt(0)).sum()
    parts.append("吸附按物理单位的距离选择当前折已观测 N 和脉宽档位，嵌套 CV 各折也只使用自己的训练档位。"
                 f"相对原档位，{len(snap)} 组的配对 ΔRMSE 中位数为 {paired_effect.median():+.3f} μm，"
                 f"95% CI 排除零的有 {ndiff} 组，最大绝对变化为 {paired_effect.abs().max():.3f} μm。"
                 "在 design 外推中，两种比例吸附后的平均配对效应均有利于 Auto。"
                 "ladder 外推平均效应在两个比例下均有利于 Pure。")

    variance = table("ablation_variance_components")
    important = variance[variance.region.isin(("dense", "extrap"))]
    parts.append(section("2B 误设方差拆项（按场景与分区平均）",
                         important.groupby(["benchmark", "region", "variant"], as_index=False)[
                             ["RMSE_mean", "PICP_mean", "NLL_mean", "CRPS_mean", "MPIW_mean"]].mean()))
    max_decomp = important[important.variant.eq("Max-Decomp")]
    full = important[important.variant.eq("Full-Additive")]
    vkeys = ["benchmark", "region", "model"]
    means = ["PICP_mean", "NLL_mean"]
    differences = (full.groupby(vkeys)[means].mean() - max_decomp.groupby(vkeys)[means].mean()).reset_index()
    differences = differences.rename(columns={"PICP_mean": "Full_minus_Max_PICP",
                                               "NLL_mean": "Full_minus_Max_NLL"})
    parts.append(section("2B 各学习器的 Full-Additive 减 Max-Decomp", differences))
    for benchmark, delta in differences[differences.region.eq("extrap")].groupby("benchmark"):
        change = delta[["Full_minus_Max_PICP", "Full_minus_Max_NLL"]].mean()
        parts.append(f"{benchmark} 外推中，Full-Additive 相对 Max-Decomp 的平均变化为 "
                     f"PICP {100*change.Full_minus_Max_PICP:+.2f} 个百分点，"
                     f"NLL {change.Full_minus_Max_NLL:+.3f}。")

    hp = table("ablation_hyperparams")
    hp = hp[hp.region.eq("extrap")].groupby(["parameter", "value"], as_index=False)[
        ["RMSE_mean", "PICP_mean", "NLL_mean", "MPIW_mean", "calibration_sec_mean",
         "calibration_var_repeat_cv_mean"]].mean()
    parts.append(section("2C 单因素扫描（外推）", hp.fillna("—")))
    parts.append("B_boot 的变异系数对每组 3 批独立工况 Bootstrap 估计的逐点标定方差计算，"
                 "再对目标点和种子取平均。表中标定耗时只包含这一标定阶段，单位秒。"
                 "本合成场景的长度尺度扫描在 0.05 得到最低外推 RMSE。"
                 "增加 Bootstrap 次数主要改善方差估计的重复稳定性，外推 RMSE 小幅上升。")

    parts.append("## 三、经典基线、独立六维算例和耗时")
    comparison = table("koh_and_stacking")
    is_synth = comparison.benchmark.eq("1C-misspec")
    laser = comparison[~is_synth]
    laser = laser[(laser.method.isin((rev.PURE, KOH, STACK, AUTO))) |
                  (laser.method.eq(RAW) & laser.mechanism.eq("2D"))].copy()
    laser.loc[laser.method.eq(RAW), "method"] = "UA-M2D (Raw, 2D)"
    parts.append(section("3A 1C-misspec 外推",
                         score_means(comparison[is_synth & comparison.region.eq("extrap")],
                                     ["n_scenario", "method"])))
    real_extrap = score_means(laser[laser.region.eq("extrap")], ["train_fraction", "method"])
    parts.append(section("3A 实测 design 外推", real_extrap))
    for fraction, per_fraction in real_extrap.groupby("train_fraction"):
        head = per_fraction.set_index("method")
        parts.append(f"{fraction:.0%} design 外推的平均 RMSE 为 "
                     f"Global-Stacking {head.loc[STACK, 'RMSE_mean']:.3f}，"
                     f"Auto {head.loc[AUTO, 'RMSE_mean']:.3f}，"
                     f"Standard-KOH {head.loc[KOH, 'RMSE_mean']:.3f}，"
                     f"Pure {head.loc[rev.PURE, 'RMSE_mean']:.3f} μm。"
                     f"Global-Stacking 与 Auto 的 PICP 分别为 "
                     f"{head.loc[STACK, 'PICP_mean']:.3f} 和 {head.loc[AUTO, 'PICP_mean']:.3f}。")
    synth_laser = comparison[is_synth & comparison.region.eq("extrap") &
                            (comparison.model.eq("ARD-GP") | comparison.method.eq(KOH))]
    laser_ard = laser[laser.region.eq("extrap") & (laser.model.eq("ARD-GP") | laser.method.eq(KOH))]
    parts.append(section("3A 与 KOH 的单 GP 对照，合成与实测",
                         score_means(pd.concat([synth_laser, laser_ard]),
                                     ["benchmark", "train_fraction", "n_scenario", "method"])))
    parts.append("Standard-KOH 报告标定闭式的点估计加 Matérn-5/2 残差 GP 的观测预测方差，"
                 "WhiteKernel 由边际似然估计，未加主方法基于噪声的约束。"
                 "Global-Stacking 对三折留块的均方误差求空间常数的解析最优值，"
                 "与 UA-M2D 共用观测/增强预测和同一安全方差表达式。"
                 "实测两个基线各自以训练折 LBO 优选闭式。"
                 "全学习器描述均值只给 Standard-KOH 一条独立 GP，上表同时给出 ARD-GP 同族对照。")
    parts.append("[Kennedy & O’Hagan, 2001](https://doi.org/10.1111/1467-9868.00294) · "
                 "[Yao et al., 2018](https://doi.org/10.1214/17-BA1091)")

    transport = table("independent_synthetic_6d")
    parts.append(section("3B 六维传输算例外推（响应为合成单位）",
                         score_means(transport[transport.region.eq("extrap")], ["n_scenario", "method"])))
    ex6 = transport[transport.region.eq("extrap")].groupby(["n_scenario", "method"]).RMSE_mean.mean()
    for n, p in ex6.groupby(level="n_scenario"):
        mean = p.droplevel("n_scenario")
        methods = [rev.PURE, "MTD-VSG", "GMM-VSG", "TabFlow"]
        best = mean[methods].idxmin()
        parts.append(f"n={n} 的六维外推中，Anchored RMSE {mean[ANCH]:.3f}，"
                     f"最佳纯数据方法 {best} 为 {mean[best]:.3f}，"
                     f"Standard-KOH 为 {mean[KOH]:.3f}，Global-Stacking 为 {mean[STACK]:.3f}。")
    parts.append("六维算例的三档样本量上，Raw 与 Anchored 均较 Pure 降低外推 RMSE。"
                 "相对经典基线的排名随 n 改变。Naive-Aug 的外推 RMSE 最低，"
                 "但三档外推 PICP 均低于 Raw、Anchored 和 Global-Stacking。")
    f_test = transport_truth(sobol(6, 9, SEEDS[0] + 1))
    old_test = rev.MISSPEC.f(sobol(4, 9, SEEDS[0] + 1))
    noise_6d = transport_noise()
    parts.append(f"六维真响应由有理幂律传输、饱和、交叉耦合和周期项组成，"
                 f"用独立的真值参考网格将两套算例的信噪比对齐，六维噪声标准差为 {noise_6d:.3f}。"
                 f"测试域信号标准差与噪声标准差之比为 {f_test.std()/noise_6d:.2f}，"
                 f"原 1C-misspec 为 {old_test.std()/rev.MISSPEC.noise:.2f}。"
                 "训练候选为 70% 三团聚集与 30% 均匀候选，仅从 dense 补足；"
                 "void 为第 1、3、5 轴上的固定椭球投影，"
                 "extrap 要求第 1 轴至少 0.72 且第 4 轴至少 0.62。"
                 "标定只拟合给定低维闭式的幅度与指数，输入域为单位超立方体。".replace("；", "。"))
    timed = runtime[runtime.method.isin((rev.PURE, ANCH, "UA-M2D (Auto, K=2)"))]
    sic = timed[timed.benchmark.eq("SiC 100%")].iloc[0]
    parts.append(f"SiC 100% 计时的五种子平均训练规模为 {sic.n_train_conditions_mean:.1f} 个工况、"
                 f"{sic.n_mean:.1f} 条槽记录。")
    parts.append(section("3C 四学习器端到端均值与 SD（秒）", timed[
        ["benchmark", "model", "method", "stage_prior_sec_mean", "stage_cv_sec_mean",
         "stage_final_fit_infer_sec_mean", "downstream_sec_mean", "total_sec_mean", "total_sec_std"]].fillna("—")))
    generator = runtime[runtime.method.isin(rev.GENERATORS)]
    parts.append(section("3C 生成基线耗时（四类学习器平均，秒）",
                         generator.groupby(["benchmark", "method"], as_index=False)[
                             ["generator_sec_mean", "downstream_sec_mean", "total_sec_mean"]].mean()))
    parts.append("UA-M2D 的 prior 段含共用 GP 设置、外层闭式标定、偏差 GP、12 次 Bootstrap 和 100 点 Maximin。"
                 "CV 段含三折子模型及权重/闭式选择，最后一段仅拟合所选双分支并预测。"
                 "合成 K=2 比较 L4/L5，实测 K=2 比较 0D-BL/2D-EO。"
                 "纯数据生成器每折训练采样一次供四个学习器复用，表中每个方法×学习器的总耗时为单独运行口径。")
    (rev.OUT / "REVISION_EXPERIMENTS_REPORT.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def main(checkpoint, workers, postprocess_seconds, ablation_seconds):
    checkpoint = checkpoint.resolve()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = perf_counter()
    data = list(load_real().groupby("material", sort=True))
    tasks = [(rev.MISSPEC.name, seed, n) for n in (30, 60, 240) for seed in SEEDS]
    tasks += [("laser", seed, (material, frame, fraction))
              for material, frame in data for seed in SEEDS for fraction in (.3, 1.)]
    tasks += [("Transport-6D", seed, n) for n in (30, 60, 180) for seed in SEEDS]
    outputs = {"koh": [], "transport": []}
    with ProcessPoolExecutor(max_workers=workers, initializer=rev.set_threads, initargs=(2,)) as pool:
        for name, rows in pool.map(partial(run_comparison, checkpoint=checkpoint, device=device), tasks):
            outputs[name].extend(rows)
    keys = ["benchmark", "material", "block", "train_fraction", "model", "method", "mechanism", "region"]
    # Laser training sizes vary with the seed; preserve their mean and SD.
    for name, stem in (("koh", "rev_koh_and_stacking"), ("transport", "rev_independent_synthetic_6d")):
        for row in outputs[name]:
            row["n_scenario"] = 0 if row["benchmark"] == "laser" else row["n"]
        rev.summarize(outputs[name], keys+["n_scenario"], f"{stem}.csv",
                      [*REGIONAL_METRICS, "n", "n_train_conditions", "n_test"])
    rev.set_threads(2)
    run_runtime(checkpoint, device)
    elapsed = perf_counter() - start
    write_report(elapsed, postprocess_seconds, ablation_seconds)
    print(f"Module 3 elapsed {elapsed:.2f} s", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--postprocess-seconds", type=float)
    parser.add_argument("--ablation-seconds", type=float)
    args = parser.parse_args()
    main(args.checkpoint, args.workers, args.postprocess_seconds, args.ablation_seconds)
