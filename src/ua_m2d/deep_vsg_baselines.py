"""Run the four v3.1 pure-data VSG baselines and append their metric rows."""

import sys as _sys
from pathlib import Path as _Path
_PKG_DIR = str(_Path(__file__).resolve().parent)
if _PKG_DIR not in _sys.path:
    _sys.path.insert(0, _PKG_DIR)
import csv
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import ndtri
from tabpfn import TabPFNRegressor
from tabpfn.preprocessing import PreprocessorConfig, RemoveConstantFeaturesStep
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

# Stage 0 adds the existing v2 learner modules to the import path.
from stage0_v3 import evaluate_arms, run_tabpfn
from experiment_models import MODELS, point_model
from experiments import SEEDS, evaluation_sites
from laser_experiment import attach_geometry
from laser_experiments import RUN_KEYS as LASER_KEYS, paired_intervals, scarce_train
from run import laser_design, load_real, material_split, sample
from stage0_tabpfn import MISSPEC, REGIME_SHIFT
from synthetic_experiments import KEYS as SYNTHETIC_KEYS, test_design
from vsg_baselines import MECHANISM as VSG_MECHANISM
from vsg_models import GP

TABLES = Path(__file__).resolve().parent / "results" / "summary_tables"
LASER_LOSS_KEYS = ("material", "block", "train_fraction", "model", "region",
                   "cond_id", "method", "mechanism", "seed")

DEEP_METHODS = ("WGAN-GP", "TabDDPM", "TabFlow", "TabPFN-Gen")
DEEP_SAMPLE_COUNT = 200
DEEP_BATCH_SIZE = 64
DIFFUSION_STEPS = 100
FLOW_STEPS = 50


def _wgan_gp(data):
    width = data.shape[1]
    device = data.device
    generator = nn.Sequential(
        nn.Linear(16, 64), nn.LeakyReLU(0.2),
        nn.Linear(64, 64), nn.LeakyReLU(0.2),
        nn.Linear(64, width),
    ).to(device)
    critic = nn.Sequential(
        nn.Linear(width, 64), nn.LeakyReLU(0.2),
        nn.Linear(64, 64), nn.LeakyReLU(0.2),
        nn.Linear(64, 1),
    ).to(device)
    gen_opt = torch.optim.Adam(generator.parameters(), lr=1e-3, betas=(0.0, 0.9))
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3, betas=(0.0, 0.9))
    batch_size = min(DEEP_BATCH_SIZE, len(data))

    for _ in range(250):
        critic.requires_grad_(True)
        for _ in range(5):
            real = data[torch.randperm(len(data), device=device)[:batch_size]]
            with torch.no_grad():
                fake = generator(torch.randn(batch_size, 16, device=device))
            alpha = torch.rand(batch_size, 1, device=device)
            mixed = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
            gradient, = torch.autograd.grad(critic(mixed).sum(), mixed, create_graph=True)
            gp = (gradient.norm(2, dim=1) - 1).square().mean()
            loss = critic(fake).mean() - critic(real).mean() + 10 * gp
            critic_opt.zero_grad(set_to_none=True)
            loss.backward()
            critic_opt.step()
        critic.requires_grad_(False)
        fake = generator(torch.randn(batch_size, 16, device=device))
        gen_opt.zero_grad(set_to_none=True)
        (-critic(fake).mean()).backward()
        gen_opt.step()

    with torch.no_grad():
        return generator(torch.randn(DEEP_SAMPLE_COUNT, 16, device=device))


class _TimeResidualMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("frequencies", 100 * torch.logspace(0, -4, steps=8))
        self.input_layer = nn.Linear(width + 16, 64)
        self.layers = nn.ModuleList(nn.Linear(64, 64) for _ in range(2))
        self.output_layer = nn.Linear(64, width)

    def forward(self, data, time):
        phase = time[:, None] * self.frequencies
        states = F.silu(self.input_layer(torch.cat((data, phase.sin(), phase.cos()), dim=1)))
        for layer in self.layers:
            states = states + F.silu(layer(states))
        return self.output_layer(states)


def _train_time_model(data, training_batch):
    model = _TimeResidualMLP(data.shape[1]).to(data.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(300):
        for indices in torch.randperm(len(data), device=data.device).split(DEEP_BATCH_SIZE):
            states, times, target = training_batch(data[indices])
            loss = F.mse_loss(model(states, times), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model


def _tabddpm(data):
    device = data.device
    steps = DIFFUSION_STEPS
    times = torch.linspace(0, 1, steps + 1, device=device, dtype=torch.float64)
    cumulative = torch.cos((times + 0.008) / 1.008 * torch.pi / 2).square()
    cumulative = cumulative / cumulative[0]
    beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=0.999).float()
    alpha = 1 - beta
    alpha_bar = alpha.cumprod(dim=0)
    previous = F.pad(alpha_bar[:-1], (1, 0), value=1)
    noise_variance = 1 - alpha_bar
    posterior_std = (beta * (1 - previous) / noise_variance).sqrt()
    clean_coefficient = previous.sqrt() * beta / noise_variance
    state_coefficient = alpha.sqrt() * (1 - previous) / noise_variance
    noise_std = noise_variance.sqrt()
    signal = alpha_bar.sqrt()

    def training_batch(real):
        t = torch.randint(steps, (len(real),), device=device)
        noise = torch.randn_like(real)
        states = signal[t, None] * real + noise_std[t, None] * noise
        return states, (t + 1) / steps, noise

    model = _train_time_model(data, training_batch)
    with torch.no_grad():
        states = torch.randn(DEEP_SAMPLE_COUNT, data.shape[1], device=device)
        for t in range(steps - 1, -1, -1):
            times = states.new_full((len(states),), (t + 1) / steps)
            predicted_noise = model(states, times)
            clean = ((states - noise_std[t] * predicted_noise) / signal[t]).clamp(-5, 5)
            states = clean_coefficient[t] * clean + state_coefficient[t] * states
            if t > 0:
                states = states + posterior_std[t] * torch.randn_like(states)
    return states


def _tabflow(data):
    device = data.device

    def training_batch(real):
        noise = torch.randn_like(real)
        costs = cdist(noise.cpu().numpy(), real.cpu().numpy(), metric="sqeuclidean")
        _, target_indices = linear_sum_assignment(costs)
        paired = real[target_indices]
        time = torch.rand(len(real), device=device)
        velocity = paired - noise
        return noise + time[:, None] * velocity, time, velocity

    model = _train_time_model(data, training_batch)
    dt = 1 / FLOW_STEPS
    with torch.no_grad():
        states = torch.randn(DEEP_SAMPLE_COUNT, data.shape[1], device=device)
        for step in range(FLOW_STEPS):
            time = states.new_full((len(states),), step * dt)
            middle = states + dt / 2 * model(states, time)
            states = states + dt * model(middle, time + dt / 2)
    return states


def _bar_icdf(full, uniforms):
    """Invert the conditional mixture, including its half-normal tails."""
    probabilities = full["logits"].detach().cpu().double().softmax(dim=-1).numpy()
    probabilities = np.broadcast_to(probabilities, (len(uniforms), probabilities.shape[-1]))
    cumulative = probabilities.cumsum(axis=-1)
    cumulative[:, -1] = 1
    row = np.arange(len(uniforms))
    bar = (cumulative <= uniforms[:, None]).sum(axis=1)
    before = np.where(bar == 0, 0, cumulative[row, bar - 1])
    inside = (uniforms - before) / probabilities[row, bar]
    borders = full["criterion"].borders.detach().cpu().double().numpy()
    values = borders[bar] + inside * (borders[bar + 1] - borders[bar])
    left, right = bar == 0, bar == len(borders) - 2
    # Bar widths put half of each half-normal tail's mass inside the written borders.
    values[left] = borders[1] - (borders[1] - borders[0]) / ndtri(0.75) * ndtri(
        1 - inside[left] / 2
    )
    values[right] = borders[-2] + (borders[-1] - borders[-2]) / ndtri(0.75) * ndtri(
        (1 + inside[right]) / 2
    )
    return values


def _retain_dummy(self, features, categorical_features):
    self.sel_ = [True] * features.shape[1]
    return categorical_features


def _tabpfn_gen(data, checkpoint, device, seed):
    rng = np.random.default_rng(seed)
    samples = np.empty((DEEP_SAMPLE_COUNT, data.shape[1]))
    for column in range(data.shape[1]):
        features, query = data[:, :column], samples[:, :column]
        inference_config = {"FINGERPRINT_FEATURE": False}
        context = nullcontext()
        if column == 0:
            features, query = np.zeros((len(data), 1)), np.zeros((1, 1))
            inference_config["PREPROCESS_TRANSFORMS"] = [
                PreprocessorConfig("none", categorical_name="numeric"),
            ]
            # TabPFN 2.0.9 otherwise drops the sole constant column and raises.
            context = patch.object(RemoveConstantFeaturesStep, "_fit", _retain_dummy)
        regressor = TabPFNRegressor(
            model_path=checkpoint, device=device, n_estimators=4, n_jobs=1,
            random_state=seed, inference_config=inference_config,
        )
        with context:
            regressor.fit(features, data[:, column])
            full = regressor.predict(query, output_type="full", quantiles=[0.5])
        uniforms = rng.uniform(np.finfo(float).eps, 1 - np.finfo(float).eps, len(samples))
        samples[:, column] = _bar_icdf(full, uniforms)
    return samples


def generate_joint(method, x, y, checkpoint, device, seed):
    """Draw one shared, unscaled virtual set from a training-fold joint sample."""
    joint = np.column_stack((x, y))
    center = joint.mean(axis=0)
    scale = joint.std(axis=0)
    scale[scale == 0] = 1
    standardized = (joint - center) / scale
    if method == "TabPFN-Gen":
        samples = _tabpfn_gen(standardized, checkpoint, device, seed)
    else:
        fit_generate = {"WGAN-GP": _wgan_gp, "TabDDPM": _tabddpm, "TabFlow": _tabflow}[method]
        data = torch.as_tensor(standardized, device=device, dtype=torch.float32)
        rng_devices = [data.device] if data.is_cuda else []
        with torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(seed)
            samples = fit_generate(data).cpu().numpy()
    samples = samples * scale + center
    return samples[:, :-1], samples[:, -1]


def laser_axes(frame, x, train):
    """Return training-observed legal N and pulse-width settings."""
    pass_levels = np.unique(x[train, 2])
    pulse_levels = np.unique(x[train, 4])
    pulse_log_range = np.ptp(np.log(frame.tau_fs.to_numpy()))
    return ((2, pass_levels, 0.0), (4, pulse_levels, pulse_log_range))


def deep_predictions(x, y, query, seed, checkpoint, device, laser, axes=()):
    """Draw one 200-row table per method and share it across the four learners."""
    # point_model needs the real-data GP kernel and its common response scale.
    fold = SimpleNamespace(x=x, y=y, gp=GP(x, y, seed), seed=seed)
    arms = {}
    for method in DEEP_METHODS:
        vx, vy = generate_joint(method, x, y, checkpoint, device, seed)
        vx = np.clip(vx, 0.0, 1.0)
        if laser:
            vy = np.maximum(vy, 0.0)
        for axis, levels, log_range in axes:
            sites = vx[:, axis]
            # The legacy x[:, 4] is affine in log(tau_fs); its constant factor
            # cancels when finding the closest legal setting in physical units.
            if log_range:
                distances = np.abs(np.exp(log_range * sites[:, None])
                                   - np.exp(log_range * levels))
            else:
                distances = np.abs(sites[:, None] - levels)
            vx[:, axis] = levels[np.argmin(distances, axis=1)]

        weights = np.full(len(vx), 1.0 / len(y))
        for model in MODELS:
            if model == "TabPFN-v2":
                pred = run_tabpfn(checkpoint, device, np.vstack((x, vx)),
                                  np.r_[y, vy], query, seed=seed)
            else:
                pred = point_model(model, fold, vx, vy, weights, query)[0]
            arms[(model, method, VSG_MECHANISM)] = (
                pred, None, None, {"n_virtual": len(vx)}
            )
    return arms


def deep_synthetic_case(benchmark, n, seed, checkpoint):
    design = MISSPEC if benchmark == MISSPEC.name else REGIME_SHIFT
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sites, evaluation = test_design(design)
    x, y, _ = sample(design, n, seed)
    with threadpool_limits(limits=1):
        arms = deep_predictions(x, y, sites, seed, checkpoint, device,
                                laser=design.kind == "laser")
    is_misspec = design.name == MISSPEC.name
    levels = ("L4", "L5") if is_misspec else ("L4",)
    metadata = dict(benchmark=design.name, n=n, seed=seed)
    rows = []
    for level in levels:
        # Match the existing MTD/GMM table: the same pure-data result appears
        # under both mechanism strata, so it is fitted only once.
        labelled = {(model, method, level): result
                    for (model, method, _), result in arms.items()}
        rows.extend(evaluate_arms(labelled, metadata, *evaluation))
    print(f"Exp 4 v3.1 {design.name} n={n} seed={seed} complete", flush=True)
    return ("exp4" if is_misspec else "exp4_regime_shift"), rows


def deep_laser_case(item, checkpoint):
    material, frame = item
    frame = frame.reset_index(drop=True)
    design, x = laser_design(frame)
    attach_geometry(design, frame)
    y, groups = frame.depth_um.to_numpy(), frame.cond_id.to_numpy()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, losses = [], []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            roles = material_split(frame, x, seed)
            full = roles == "train"
            test = ~full
            query, truth = x[test], y[test]
            sites, pairs = evaluation_sites(design, query)
            targets = frame.loc[test, ["block", "cond_id"]].assign(region=roles[test])
            for fraction, train in ((0.30, scarce_train(frame, full, seed)), (1.0, full)):
                arms = deep_predictions(x[train], y[train], sites, seed, checkpoint, device,
                                        laser=True, axes=laser_axes(frame, x, train))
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
                print(f"Exp 5 v3.1 {material} seed={seed} fraction={fraction:.2f} "
                      f"slots={int(train.sum())} complete", flush=True)
    return rows, losses


def merge_rows(path, additions, methods=DEEP_METHODS):
    """Replace only this increment's rows on a repeat run."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        retained = [row for row in reader if row["method"] not in methods]
    pending = path.with_suffix(".csv.tmp")
    with pending.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(retained)
        additions.reindex(columns=columns).to_csv(handle, index=False, header=False)
    pending.replace(path)


def merge_metrics(stem, rows, keys):
    runs = pd.DataFrame(rows)
    metrics = [column for column in runs.select_dtypes("number")
               if column not in (*keys, "seed")]
    groups = runs.groupby(list(keys), sort=False, dropna=False)
    summary = groups[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_seeds"] = groups.seed.nunique()
    merge_rows(TABLES / f"{stem}_runs.csv", runs)
    merge_rows(TABLES / f"{stem}.csv", summary.reset_index())


def run_synthetic_increment(pool, checkpoint):
    cases = [(design, n, seed) for design, n in
             ((MISSPEC, 30), (MISSPEC, 60), (REGIME_SHIFT, 60)) for seed in SEEDS]
    jobs = [pool.submit(deep_synthetic_case, design.name, n, seed, checkpoint)
            for design, n, seed in cases]
    all_rows = defaultdict(list)
    for job in jobs:
        stem, rows = job.result()
        all_rows[stem].extend(rows)
    for stem, rows in all_rows.items():
        merge_metrics(stem, rows, SYNTHETIC_KEYS)


def run_laser_increment(pool, checkpoint, loss_output):
    cases = load_real().groupby("material", sort=True)
    jobs = [pool.submit(deep_laser_case, item, checkpoint) for item in cases]
    all_rows, all_losses = [], []
    for job in jobs:
        rows, losses = job.result()
        all_rows.extend(rows)
        all_losses.extend(losses)
    losses = pd.concat(all_losses, ignore_index=True)
    grouped = losses.groupby(list(LASER_LOSS_KEYS), sort=False).squared.mean().reset_index()
    grouped.to_csv(loss_output, index=False)
    merge_metrics("exp5_laser", all_rows, LASER_KEYS)
    return grouped


def merge_paired_intervals(new_losses, pure_losses):
    pure = pure_losses[pure_losses["method"].eq("Pure-Data")]
    bootstrap = paired_intervals([pure, new_losses])
    merge_rows(TABLES / "exp5_paired_bootstrap.csv", bootstrap)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?")
    parser.add_argument("--block", choices=("all", "synthetic", "laser"), default="all")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--loss-output", type=Path,
                        default=TABLES / "exp5_deep_condition_losses.csv")
    parser.add_argument("--cached-losses", type=Path, help="Compute intervals from saved new losses")
    parser.add_argument("--pure-losses", type=Path, help="Archived Pure condition-level losses")
    args = parser.parse_args()
    pure_losses = pd.read_csv(args.pure_losses) if args.pure_losses is not None else None
    if args.cached_losses is not None:
        if pure_losses is None:
            parser.error("--cached-losses requires --pure-losses")
        merge_paired_intervals(pd.read_csv(args.cached_losses), pure_losses)
        return
    if args.checkpoint is None:
        parser.error("checkpoint is required when generating virtual data")
    started = perf_counter()
    checkpoint = args.checkpoint.resolve()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.block in ("all", "synthetic"):
            run_synthetic_increment(pool, checkpoint)
        if args.block in ("all", "laser"):
            new_losses = run_laser_increment(pool, checkpoint, args.loss_output)
            if pure_losses is not None:
                merge_paired_intervals(new_losses, pure_losses)
    print(f"Deep VSG {args.block} completed in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
