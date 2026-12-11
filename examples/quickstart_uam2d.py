# -*- coding: utf-8 -*-
"""Fast quickstart demo of UA-M2D on the 4D laser ablation benchmark.

Compares Unaugmented, Direct-Physics VSG, UA-M2D (Unanchored), and
UA-M2D (Anchored, q=1) on ARD-GP, MLP-5, and HistGBDT without requiring PyTorch.
"""
from __future__ import annotations

from copy import copy
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "ua_m2d"))

from experiment_models import Fold  # noqa: E402
from experiments import evaluation_sites, observation  # noqa: E402
from run import region, sample  # noqa: E402
from stage0_tabpfn import MISSPEC, SEED  # noqa: E402
from stage0_v3 import count_virtual_regions, evaluate_arms, fit_case  # noqa: E402
from vsg_models import sobol  # noqa: E402


def main():
    n_train = 60
    design = copy(MISSPEC)
    design.signs = ((1, -1), (2, 1), (3, -1))
    design.pass_step = 1.0 / 29.0

    query = sobol(design.d, 9, SEED + 1)
    truth = design.f(query)
    labels = region(design, query)
    obs = observation(design, truth)
    sites, pairs = evaluation_sites(design, query, labels)

    x_tr, y_tr, g_tr = sample(design, n_train, SEED)
    outer = Fold(design, x_tr, y_tr, g_tr, sobol(design.d, 12, SEED), sites, SEED)

    def classify_virtual(pts):
        return {"synthetic": count_virtual_regions(region(design, pts))}

    # Pass forward=None to run ARD-GP, MLP-5, and HistGBDT cleanly on CPU
    arms = fit_case(outer, None, False, classify_virtual)
    rows = evaluate_arms(
        arms, {"benchmark": design.name, "n": n_train, "seed": SEED},
        query, truth, obs, labels, pairs,
    )
    df = pd.DataFrame(rows)
    ext = df[df["region"] == "extrap"][["model", "method", "RMSE", "PICP", "NLL", "MPIW"]]
    print(f"\n4D Laser Ablation Benchmark (n={n_train}, sigma_n={design.noise}, Extrapolation Zone):")
    print(ext.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
