# UA-M2D: Discrepancy-Anchored Physics-to-Data Virtual Sample Generation

Official code, curated four-material ultrafast laser micro-pocketing dataset, and figure/table reproduction package for:

> **Discrepancy-Anchored Physics-to-Data Virtual Sample Generation: Uncertainty-Safe Process Modeling with Validation in Ultrafast Laser Micromachining**  
> Ziwei Ren, Shijin Zhang, Ming Chen\*, Chuangrui Zheng  
> *Submitted to Journal of Manufacturing Processes (JMP)*

---

## Overview

Qualifying precision processes on difficult-to-machine ceramics and composites yields sparse, noisy trials clustered inside narrow operating windows. Adopting a **mechanism-to-data** strategy via virtual sample generation (VSG), **UA-M2D** resolves two core methodological bottlenecks without modifying downstream learner architectures:

1. **Imperfect-physics fusion via long-wavelength discrepancy anchoring**: Restricts Matérn-5/2 residual GP correction to long-wavelength offsets ($\ell_{\min}=0.50$), smoothly aligning simplified physical closures to measured boundaries while preserving far-field scaling and quantifying heteroscedastic misspecification variance.
2. **Input–output trust decoupling & gradient-free sandwich variance**: Saturates multidimensional void geometry at the input with space-filling virtual points ($m_{\mathrm{cov}}=100$) while governing real-versus-virtual statistical trust at the output through dual-branch spatial uncertainty gating ($q \in \{0,1\}$) and a gradient-free variance-compression floor.

UA-M2D applies seamlessly across heterogeneous regression paradigms: **ARD-GP**, **MLP-5**, **HistGBDT**, and pre-trained **TabPFN-v2**.

---

## Repository Structure

```text
UA-M2D/
├── src/ua_m2d/                 # Core UA-M2D modules, learners, closures & VSG baselines
│   ├── stage0_priors.py        # Bounded Matérn-5/2 discrepancy anchoring & misspecification variance
│   ├── stage0_tabpfn.py        # Dual-sample predictive pooling, sandwich variance & TabPFN-v2 adapter
│   ├── stage0_v3.py            # End-to-end UA-M2D estimator & nested 3-fold spatial LBO-CV
│   ├── experiment_models.py    # Learner adapters (ARD-GP, MLP-5, HistGBDT, TabPFN-v2) & 0D-BL/2D-EO closures
│   ├── vsg_models.py           # Sparse Nyström GP, MLP ensemble member & analytical closure utilities
│   ├── run.py                  # Synthetic benchmarks, region splits & real laser dataset loader
│   ├── vsg_baselines.py        # MTD-VSG, GMM-VSG, Residual Learning & Physics-Feature Input
│   └── deep_vsg_baselines.py   # WGAN-GP, TabDDPM, TabFlow (OT-CFM) & TabPFN-Gen
├── scripts/                    # Full experiment & figure reproduction runners
│   ├── synthetic_experiments.py
│   ├── noise_sensitivity.py
│   ├── laser_experiments.py
│   ├── rev_ablations.py
│   ├── rev_baselines_and_runtime.py
│   ├── rev_jmp_stepwise_and_uniform64.py
│   ├── rev_postprocess.py
│   └── reproduce_figures.py
├── examples/
│   └── quickstart_uam2d.py     # Fast 3-second quickstart demo on the 4D laser benchmark
├── data/
│   ├── README.md
│   └── e0_canonical_slots.csv  # Curated 792-pocket (499 conditions) four-material ultrafast laser dataset
├── results/
│   ├── summary_tables/         # Precomputed summary CSVs for direct figure/table reproduction
│   └── revision_tables/        # Extended ablation, baseline, 6D benchmark & runtime CSVs
├── requirements.txt
└── LICENSE
```

---

## Installation

Python 3.10–3.12+ is recommended. To reproduce exact `TabPFN-v2` checkpoints used in the manuscript, install `scikit-learn==1.6.1`:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Quickstart (3 Seconds)

Run the standalone quickstart script comparing **Unaugmented ARD-GP**, **Direct-Physics VSG**, and **UA-M2D (Anchored, $q=1$)** on the 4D laser ablation benchmark:

```bash
python examples/quickstart_uam2d.py
```

---

## Reproducing Paper Figures & Full Experiments

### 1. Reproduce Manuscript Quantitative Figures from Summary CSVs

```bash
python scripts/reproduce_figures.py
```

Generated vector PDFs and 300-DPI PNGs (`fig5`–`fig8`, `figS1`–`figS2`) are written to `results/figures/`.

### 2. Re-run Full Benchmarks from Scratch

```bash
# 4D laser scaling (n=15..240), cross-paradigm UQ (4 learners), 12-method & regime-shift benchmarks
python scripts/synthetic_experiments.py

# 4x measurement noise sweep (sigma_n in {1.0, 2.0, 4.0})
python scripts/noise_sensitivity.py

# Real four-material ultrafast laser micro-pocketing benchmark (792 pockets)
python scripts/laser_experiments.py

# Four-stage real laser ablation (Direct-Physics VSG -> Unanchored -> UA-M2D q=1 / q=0)
python scripts/rev_jmp_stepwise_and_uniform64.py

# Hyperparameter ablations, Standard-KOH, 6D thermal-processing benchmark & single-CPU runtime
python scripts/rev_ablations.py
python scripts/rev_baselines_and_runtime.py
```

---

## Citation

If you find this framework or dataset useful, please cite:

```bibtex
@article{ren2026uam2d,
  title   = {Discrepancy-Anchored Physics-to-Data Virtual Sample Generation: Uncertainty-Safe Process Modeling with Validation in Ultrafast Laser Micromachining},
  author  = {Ren, Ziwei and Zhang, Shijin and Chen, Ming and Zheng, Chuangrui},
  journal = {Journal of Manufacturing Processes},
  year    = {2026},
  note    = {Under review}
}
```

## License

This project is released under the [MIT License](LICENSE).
