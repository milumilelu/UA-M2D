# -*- coding: utf-8 -*-
"""Synthetic benchmark generators, region definitions, spatial CV splits,
and four-material ultrafast laser dataset loader for UA-M2D.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from vsg_models import Design, laser_response, sobol

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "data" / "e0_canonical_slots.csv"


def synthetic_fluor(x: np.ndarray):
    """Map normalized 4D inputs x in [0,1]^4 to (F0, h, v, N, f)."""
    F = 4.0 + 48.0 * x[:, 0]
    v = 0.65 + 1.9 * x[:, 1]
    n = 1.0 + 29.0 * x[:, 2]
    h = 0.65 + 1.8 * x[:, 3]
    f = 20.0 / F
    return F, h, v, n, f


def synthetic_laser(x: np.ndarray) -> np.ndarray:
    """Auxiliary 6-parameter laser benchmark response."""
    _, _, _, _, repetition = synthetic_fluor(x)
    core = laser_response(x, synthetic_fluor, [3.7, 11.0, 0.32, 5.0, 14.0, 3.0], True)
    screen = 1.0 / (1.0 + 0.46 * (np.maximum(repetition - 1.4, 0.0) ** 2))
    return core * screen * (0.94 + 0.11 * x[:, 1] * x[:, 3])


def designs() -> tuple[Design, ...]:
    """Four canonical synthetic diagnostic tasks (1A, 1B-linear, 1B-nonlinear, 1C)."""
    def simple(x):
        t = 0.2 + 5.8 * x[:, 0]
        return 0.65 * t / (1.0 + t / 20.0)

    def forrester(x):
        t = x[:, 0]
        return ((6.0 * t - 2.0) ** 2) * np.sin(12.0 * t - 4.0)

    def nonlin(x):
        t = x[:, 0]
        return t * t + np.sin(8.0 * np.pi * t + np.pi / 10.0) ** 2

    return (
        Design("1A", 1, simple, "simple_machine", noise=0.05),
        Design("1B-linear", 1, forrester, "forrester", noise=0.35),
        Design("1B-nonlinear", 1, nonlin, "forrester", noise=0.055),
        Design(
            "1C", 4, synthetic_laser, "laser", synthetic_fluor, 2.0,
            ((1, -1), (2, 1), (3, -1)), 7.4799999999999995, 1.0 / 29.0,
        ),
    )


def region(design: Design, x: np.ndarray) -> np.ndarray:
    """Partition normalized domain into 'dense', 'void', and 'extrap' zones."""
    v = x[:, 0]
    if design.name == "1A":
        extrap = v > (3.8 / 5.8)
        void = (v > (0.95 / 5.8)) & (v < (1.65 / 5.8))
    elif design.d == 1:
        extrap = v > 0.8
        void = (v > 0.37) & (v < 0.55)
    else:
        overlap = (1.0 - x[:, 1]) * (1.0 - x[:, 3])
        extrap = (v >= 0.69) & (x[:, 2] >= 0.68)
        void = (v > 0.30) & (v < 0.69) & (overlap > 0.12) & (overlap < 0.47)
    return np.where(extrap, "extrap", np.where(void, "void", "dense"))


def sample(design: Design, n: int, seed: int):
    """Draw clustered noisy training samples exclusively from the dense zone."""
    rng = np.random.default_rng(seed)
    if design.d == 1:
        centers = np.array([[0.12], [0.53 if design.name == "1A" else 0.68]])
    else:
        centers = np.array([
            [0.20, 0.33, 0.58, 0.57],
            [0.74, 0.66, 0.33, 0.26],
            [0.23, 0.67, 0.32, 0.72],
        ])
    pool = rng.random((6 * n, design.d))
    use_cluster = rng.random(len(pool)) < 0.7
    pool[use_cluster] = rng.normal(
        centers[rng.integers(len(centers), size=use_cluster.sum())],
        0.12 if design.d == 1 else 0.16,
    )
    pool = pool[((pool >= 0.0) & (pool <= 1.0)).all(axis=1)]
    x = pool[region(design, pool) == "dense"][:n]
    y = design.f(x) + rng.normal(0.0, design.noise, n)
    if design.kind == "laser":
        y = np.maximum(y, 0.0)
    return x, y, np.arange(n)


def cv_splits(x: np.ndarray, g: np.ndarray, seed: int, scheme: str, blocks: int = 3):
    """Generate random, group, or primary-axis spatial leave-block-out CV splits."""
    if scheme == "random":
        return KFold(blocks, shuffle=True, random_state=seed).split(x)
    if scheme == "group":
        return GroupKFold(blocks, shuffle=True, random_state=seed).split(x, groups=g)
    keys, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    axis = np.bincount(inv, weights=x[:, 0]) / counts
    order = np.argsort(axis)
    return [
        (np.where(~np.isin(inv, val))[0], np.where(np.isin(inv, val))[0])
        for val in np.array_split(order, blocks)
    ]


def make_eval(design: Design, seed: int):
    """Construct evaluation grid, ground-truth responses, and region labels."""
    test = np.linspace(0, 1, 1201)[:, None] if design.d == 1 else sobol(design.d, 12, seed)
    if design.name == "1A":
        test = np.sort(np.r_[test[:, 0], 1.3 / 5.8])[:, None]
    y = design.f(test)
    regions = region(design, test)
    if design.name == "1A":
        raw = 0.2 + test[:, 0] * 5.8
        use = (raw >= 0.5) & ((raw <= 3.5) | (raw > 4.0))
        return test[use], y[use], regions[use]
    return test, y, regions


def load_real(path: Path | None = None) -> pd.DataFrame:
    """Load the curated 792-pocket four-material ultrafast laser dataset."""
    return pd.read_csv(SOURCE if path is None else path)


def laser_design(frame: pd.DataFrame):
    """Normalize 5D real laser parameters (ln F0, ln v, N, ln h, ln tau) into [0,1]^5."""
    optics = 1066660.0 / (np.pi * 16.0)
    derived = np.column_stack((
        np.log(optics / frame.f_kHz),
        np.log(frame.v_mm_s),
        frame.N,
        np.log(frame.h_um),
        np.log(frame.tau_fs),
    ))
    minimum, maximum = derived.min(axis=0), derived.max(axis=0)
    scale = np.where(maximum > minimum, maximum - minimum, 1.0)
    x = (derived - minimum) / scale

    def physical(z):
        F, v, n, h, _ = (z * scale + minimum).T
        return np.exp(F), np.exp(h), np.exp(v), n, optics / np.exp(F)

    task = Design(
        str(frame.material.iat[0]), x.shape[1], None, "laser",
        physical, 0, ((2, 1),), pass_step=1.0 / scale[2],
    )
    return task, x


def material_split(frame: pd.DataFrame, x: np.ndarray, seed: int) -> np.ndarray:
    """Whole-condition holdout partition into train / dense / void / extrap."""
    groups = frame.cond_id.to_numpy()
    labels: dict = {}

    for block in ("design", "ladder"):
        part = frame[frame.block.eq(block)]
        top = part.f_kHz.max()
        for cond in part.cond_id[part.f_kHz.eq(top)].unique():
            labels[cond] = "extrap"

    for block in ("design", "ladder"):
        part = frame[frame.block.eq(block)]
        sub = part.drop_duplicates("cond_id")
        sub = sub[~sub.cond_id.isin(labels)]
        middle = sub[(sub.f_kHz > sub.f_kHz.min()) & (sub.f_kHz < sub.f_kHz.max())]
        source = middle if len(middle) >= 2 else sub
        coords = x[source.index.to_numpy()][:, [0, 1, 3, 4]]
        dist = np.sum((coords - np.median(coords, axis=0)) ** 2, axis=1)
        num = max(2, int(np.ceil(len(sub) * 0.13)))
        for cond in source.cond_id.iloc[np.argsort(dist)[:num]]:
            labels[cond] = "void"

    rng = np.random.default_rng(seed)
    for block in ("design", "ladder"):
        pool = frame[(frame.block == block) & (~frame.cond_id.isin(labels))].drop_duplicates("cond_id")
        selected: list = []
        for _, local in pool.groupby("f_kHz"):
            if len(local) >= 3:
                selected.extend(rng.choice(local.cond_id.to_numpy(), max(1, len(local) // 6), replace=False))
        if not selected and len(pool) >= 3:
            selected = rng.choice(pool.cond_id.to_numpy(), 1, replace=False)
        for cond in selected:
            labels[cond] = "dense"

    return np.array([labels.get(cond, "train") for cond in groups])
