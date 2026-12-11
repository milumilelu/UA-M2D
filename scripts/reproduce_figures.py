"""Render the seven JMS submission figures from the locked CSV tables."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import MaxNLocator, NullLocator, PercentFormatter, ScalarFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[0]
MAIN = REPO_ROOT / "results/summary_tables"
REVISION = REPO_ROOT / "results/revision_tables"
PHASE = REPO_ROOT / "results/summary_tables/exp1_phase_diagram_and_decoupling.csv"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "mathtext.fontset": "stixsans", "axes.unicode_minus": False,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "font.size": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "legend.frameon": False, "hatch.linewidth": 0.55,
    "figure.facecolor": "white", "axes.labelpad": 3,
})

PURE = "Pure-Data"
NAIVE = "Naive-Aug (m=200)"
LBO = "Unbounded LBO-CV (Loss)"
RAW = "UA-M2D v3 Raw"
ANCH = "UA-M2D v3 Anchored"
AUTO = "v3 Anchored (Auto-Mech)"
RAW0, RAW2 = "v3 Raw (0D)", "v3 Raw (2D)"
ANCH0, ANCH2 = "v3 Anchored (0D)", "v3 Anchored (2D)"
PURE_VSG = ("MTD-VSG", "GMM-VSG", "WGAN-GP", "TabDDPM", "TabFlow", "TabPFN-Gen")
BASELINES = (PURE, *PURE_VSG, "Residual-Shifting", "Feature-Aug", NAIVE, RAW, ANCH)
LASER_METHODS = (
    PURE, *PURE_VSG, "Residual-Shifting (2D)", "Feature-Aug (2D)",
    RAW0, RAW2, ANCH0, ANCH2, AUTO,
)
MODELS = ("ARD-GP", "MLP-5", "HistGBDT", "TabPFN-v2")
MODEL_LABELS = ("ARD-GP", "MLP-5", "HistGBDT", "TabPFN-v2")
MATERIALS = ("AlSiC", "CFRP", "SiC", "ZrO2")
MATERIAL_LABELS = ("AlSiC", "CFRP", "SiC", r"ZrO$_2$")
LABELS = {
    PURE: "Unaugmented", NAIVE: "Direct-Physics VSG", LBO: "Uncapped Weighted Loss",
    RAW: "UA-M2D (Unanchored)", ANCH: "UA-M2D (Anchored)", AUTO: "UA-M2D (Spatial, q=1)",
    RAW0: "UA-M2D (Unanch., 0D-BL)", RAW2: "UA-M2D (Unanch., 2D-EO)",
    ANCH0: "UA-M2D (Anchored, 0D-BL)", ANCH2: "UA-M2D (Anchored, 2D-EO)",
    "Residual-Shifting (2D)": "Residual Learning", "Residual-Shifting": "Residual Learning",
    "Feature-Aug (2D)": "Physics-Feature Input", "Feature-Aug": "Physics-Feature Input",
    **{method: method for method in PURE_VSG},
    "TabFlow": "TabFlow (OT-CFM)",
}
COLORS = {
    PURE: "#4A5568", "Unaugmented": "#4A5568", RAW: "#0D9488", ANCH: "#1D4ED8", AUTO: "#1D4ED8",
    RAW0: "#0D9488", RAW2: "#0D9488", ANCH0: "#2563EB", ANCH2: "#4F46E5",
    NAIVE: "#DC2626", "Direct-Physics VSG": "#DC2626", LBO: "#D97706", "Uncapped Weighted Loss": "#D97706",
    "TabFlow (OT-CFM)": "#7C3AED",
    "TabDDPM": "#9333EA", "TabPFN-Gen": "#C026D3", "WGAN-GP": "#B45309",
    "MTD-VSG": "#64748B", "GMM-VSG": "#94A3B8",
    "Residual-Shifting": "#65A30D", "Residual Learning": "#65A30D",
    "Feature-Aug": "#CA8A04", "Physics-Feature Input": "#CA8A04",
}
LINESTYLE = {PURE: "--", RAW: "-.", ANCH: "-", NAIVE: ":", LBO: "-.", "TabFlow": "--"}
MARKERS = {PURE: "o", RAW: "^", ANCH: "s", NAIVE: "x", LBO: "v", "TabFlow": "D"}
INK, MUTED, GUIDE = "#172236", "#475569", "#94A3B8"


def read(name):
    return pd.read_csv(MAIN / f"{name}.csv")


def color(method):
    return COLORS[method] if method in COLORS else COLORS[LABELS[method]]


def line_style(method):
    return dict(color=color(method), linestyle=LINESTYLE[method], marker=MARKERS[method],
                linewidth=2 if method == ANCH else 1.15, markersize=3.6)


def panel(ax, letter, title):
    ax.set_title(title, loc="left", pad=5, color=INK)
    ax.annotate(f"({letter})", (0, 1), xycoords="axes fraction", xytext=(-6, 5),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=9.5, fontweight="bold", color=INK)


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, linestyle="--", color=GUIDE, alpha=0.22, linewidth=0.55)
    ax.tick_params(length=2.7, pad=2.7)


def note(ax, x, y, label, **kwargs):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=7, color=kwargs.pop("color", MUTED), **kwargs)


def shared_legend(fig, handles, y, cols):
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, y),
               ncol=cols, handlelength=1.7, handletextpad=0.45, columnspacing=1.0)


def save(fig, stem):
    # Include the print margins in the tight bounds so the exported page stays 7.2 in wide.
    pad = 0.04
    w, h = fig.get_size_inches()
    bounds = Rectangle((pad / w, pad / h), 1 - 2 * pad / w, 1 - 2 * pad / h,
                       transform=fig.transFigure, facecolor="none", edgecolor="none")
    fig.add_artist(bounds)
    for suffix in ("pdf", "png"):
        out_dir = REPO_ROOT / "results" / "figures"
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{stem}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=pad)
    plt.close(fig)


def card(ax, x, y, w, h, text, fill="#ffffff", edge="#CBD5E1", size=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
                                facecolor=fill, edgecolor=edge, linewidth=0.75))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK)


def arrow(ax, start, end, tone=GUIDE):
    ax.annotate("", end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=tone, linewidth=0.8, mutation_scale=8))


def fig1():
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.0),
                             gridspec_kw=dict(left=.028, right=.978, bottom=.066, top=.96, wspace=.21))
    titles = ("Low-quality data\n& physical closures", "Discrepancy anchoring\n& space-filling",
              "Dual-sample\nposterior pooling", "Safe output &\nclosure selection")
    for n, (ax, title) in enumerate(zip(axes, titles)):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((.008, .017), .984, .86,
                                    boxstyle="round,pad=0.008,rounding_size=0.025",
                                    facecolor="#F8FAFC", edgecolor="#D5DEE9", linewidth=.75))
        ax.text(-.005, .972, f"({chr(97+n)})", va="top", fontsize=9.5, fontweight="bold")
        ax.text(.14, .972, title, va="top", fontsize=9, color=INK, fontweight="bold")

    ax = axes[0]
    x = np.linspace(.09, .91, 160)
    signal = .60 + .08*np.sin(8*x) + .12*x
    ax.add_patch(Rectangle((.09, .50), .82, .29, facecolor="white", edgecolor="#D5DEE9", lw=.6))
    for left, right in ((.35, .46), (.70, .91)):
        ax.fill_between([left, right], .50, .79, color="#E7EDF3", linewidth=0)
    ax.plot(x, signal, color=COLORS[PURE], lw=1)
    points = np.array([.12, .16, .21, .25, .28, .32, .50, .56, .59, .66, .68])
    offsets = [.00, -.022, .025, -.015, .018, -.02, -.009, .019, -.024, .019, -.014]
    ax.scatter(points, .60 + .08*np.sin(8*points) + .12*points + offsets,
               s=9, color=COLORS[PURE], zorder=4)
    ax.text(.11, .807, r"$\mathcal{D}_n$ in $\Omega_{\mathrm{obs}}$", fontsize=7.5, color=INK)
    ax.text(.405, .535, "Void", ha="center", fontsize=7, color=MUTED)
    ax.text(.805, .535, r"$\Omega_{\mathrm{gap}}$", ha="center", fontsize=7.5, color=MUTED)
    ax.text(.5, .403, r"Physical library $\mathcal{F}_{\mathrm{phy}}=\{f_k\}$", ha="center", fontsize=7.5)
    card(ax, .09, .26, .82, .093, r"Closure $f_1$ (e.g., 0D-BL)", size=6.9)
    card(ax, .09, .102, .82, .117, "Closure " + r"$f_2$" + "\n(e.g., 2D-EO)", size=6.9)

    ax = axes[1]
    x = np.linspace(.085, .92, 180)
    anchored = .53 + .095*np.sin(4.8*x) + .15*x
    raw = anchored + np.where(x < .46, -.048, .040 + .05*(x-.46))
    band = .011 + .095*np.maximum(x-.46, 0)
    for width, opacity in ((1.8, .14), (1.30, .16), (.82, .22)):
        ax.fill_between(x, anchored-width*band, anchored+width*band, color="#93C5FD", alpha=opacity, lw=0)
    ax.plot(x, raw, ls="--", lw=1.05, color=COLORS[PURE])
    ax.plot(x, anchored, lw=1.6, color=COLORS[ANCH])
    ax.plot([.46, .46], [.48, .76], color=GUIDE, ls=":", lw=.8)
    ax.annotate("Boundary offset", (.46, .64), xytext=(.16, .805), color=MUTED, fontsize=7,
                arrowprops=dict(arrowstyle="-", linewidth=.7, color=MUTED))
    ax.text(.465, .445, r"$\partial\Omega_{\mathrm{obs}}$", ha="center", fontsize=7, color=MUTED)
    xvir = np.array([.285, .335, .515, .586, .657, .728, .799, .87])
    ax.scatter(xvir, .53 + .095*np.sin(4.8*xvir) + .15*xvir, s=13, marker="D",
               color=COLORS[ANCH], edgecolor="white", linewidth=.3, zorder=3)
    ax.text(.11, .366, r"Raw closure $\hat g_k(\mathbf{x})$", fontsize=7, color=COLORS[PURE])
    ax.text(.11, .289, r"$\tilde y_{\mathrm{vir}}^{\mathrm{anc}}=\hat g_k+\hat\delta_{k,n}$", fontsize=8, color=COLORS[ANCH])
    ax.text(.11, .214, r"Matérn-5/2 · $\hat\sigma_\delta^2(\mathbf{x})$", fontsize=7.2, color=MUTED)
    ax.text(.11, .131, r"Maximin · $m_{\mathrm{cov}}=100$", fontsize=7.2, color=INK)
    ax.text(.11, .061, r"Misspec. · $\hat\tau^2_{\mathrm{eff,anc}}(\mathbf{x})$", fontsize=7.2, color=INK)

    ax = axes[2]
    card(ax, .095, .707, .81, .129, "Learner " + r"$\mathcal{M}$" + "\nARD-GP · MLP-5\nHistGBDT · TabPFN-v2", "#E9F1FF", size=6.8)
    card(ax, .05, .485, .39, .145, r"$\mathcal{D}_n$" + "\n" + r"$(\hat\mu_0,\hat v_0)$")
    card(ax, .56, .485, .39, .145, r"$\mathcal{D}_n\cup\mathcal{D}_{\mathrm{vir}}$" + "\n" + r"$(\hat\mu_{\mathrm{aug}},\hat v_{\mathrm{aug}})$")
    for xbranch in (.245, .755):
        arrow(ax, (.5, .693), (xbranch, .643))
        arrow(ax, (xbranch, .472), (.5, .402))
    ax.text(.5, .33, r"$\gamma_k(\mathbf{x})=\hat\eta_{\mathrm{CV},k}$", ha="center", fontsize=7.7)
    ax.text(.5, .235,
            r"$\times\,\frac{\hat\sigma_{\mathrm{data,epi}}^2(\mathbf{x})}"
            r"{\hat\sigma_{\mathrm{data,epi}}^2(\mathbf{x})+\hat\tau_{\mathrm{eff},k}^2(\mathbf{x})}$",
            ha="center", fontsize=8.4)
    ax.text(.5, .128, r"Dense $\;\gamma\to0$", ha="center", fontsize=7.5, color=MUTED)
    ax.text(.5, .057, r"Gap $\;\gamma=\Theta(1)$", ha="center", fontsize=7.5, color=COLORS[ANCH])

    ax = axes[3]
    ax.text(.09, .806, "UA-M2D Safe Band", fontsize=7.2, color=COLORS[ANCH])
    x = np.linspace(.095, .91, 120)
    mean = .619 + .048*np.sin(7*x)+.065*x
    ax.fill_between(x, mean-.075, mean+.075, color="#DBEAFE", lw=0)
    ax.fill_between(x, mean-.012, mean+.012, color="#FECACA", lw=0)
    ax.plot(x, mean, color=COLORS[ANCH], lw=1.1)
    ax.plot(x, mean+.012, color=COLORS[NAIVE], ls=":", lw=1.05)
    ax.text(.09, .49, "Naive-Aug (False precision)", fontsize=7, color=COLORS[NAIVE])
    ax.text(.5, .414, r"$\hat v_{\mathrm{UA,safe}}=\hat v_{\mathrm{UA,naive}}$", ha="center", fontsize=7.5)
    ax.text(.5, .343, r"$+(\gamma\alpha_{\mathrm{aug}})^2\hat\tau_{\mathrm{eff}}^2$", ha="center", fontsize=7.5)
    ax.text(.5, .261, "Leave-block closure selection", ha="center", fontsize=7, color=MUTED)
    ax.text(.5, .190, r"$\arg\min_{k,\eta}\,\mathrm{MSE}_{\mathrm{LBO-CV}}$", ha="center", fontsize=7.4)
    arrow(ax, (.5, .166), (.5, .116))
    card(ax, .12, .045, .76, .055, "UA-M2D (Auto)", "#DBEAFE", COLORS[ANCH])
    for left, right in zip(axes[:-1], axes[1:]):
        x1, x2 = left.get_position().x1, right.get_position().x0
        axes[0].annotate("", (x2-.003, .56), xytext=(x1+.003, .56),
                         xycoords=fig.transFigure, textcoords=fig.transFigure,
                         annotation_clip=False,
                         arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=.85, mutation_scale=9))
    save(fig, "fig1_ua_m2d_architecture")


def scaling_ticks(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks([15, 30, 60, 120, 240])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlim=(12.9, 278), xlabel=r"Training samples, $n$")


def fig2():
    scaling = read("exp2")
    noise = read("exp3b_noise_sensitivity")
    fig = plt.figure(figsize=(7.2, 4.9))
    top = fig.add_gridspec(1, 2, left=.10, right=.963, bottom=.574, top=.867, wspace=.30)
    lower = fig.add_gridspec(1, 3, left=.10, right=.963, bottom=.107, top=.401, wspace=.44)
    a, b = [fig.add_subplot(cell) for cell in top]
    methods = (PURE, LBO, RAW, ANCH)
    extrap = scaling[scaling.region.eq("extrap")]
    dense = scaling[scaling.region.eq("dense")]
    dodge = {PURE: 0.96, LBO: 0.985, RAW: 1.015, ANCH: 1.04}
    for method in methods:
        rows = extrap[extrap.method.eq(method)].sort_values("n")
        a.errorbar(rows.n * dodge[method], rows.RMSE_mean, yerr=rows.RMSE_std, capsize=1.8, elinewidth=.7,
                   **line_style(method))
    scaling_ticks(a)
    a.set(ylabel="Extrapolation RMSE")
    grid(a)
    panel(a, "a", "Sample-size scaling")
    inset = a.inset_axes([.53, .51, .44, .40], facecolor="white")
    inset_methods = (PURE, LBO, ANCH)
    values = dense[dense.n.eq(240)].set_index("method").loc[list(inset_methods), "RMSE_mean"]
    inset.bar(range(3), values, color=[color(m) for m in inset_methods], width=.58)
    for i, value in enumerate(values):
        inset.text(i, value + .09, f"{value:.2f}", ha="center", va="bottom", fontsize=6.8)
    inset.set(title=r"Dense RMSE at $n=240$", ylim=(0, 4.30), xlim=(-.55, 2.55))
    inset.set_title(inset.get_title(), fontsize=7, pad=1.5)
    inset.set_xticks([0, 1, 2], ["Unaug.", "Uncap.", "Anch."])
    inset.tick_params(axis="x", length=0, pad=1.8, labelsize=6.5)
    inset.set_yticks([0, 2])
    grid(inset)
    for method in (RAW, ANCH):
        lo = dense[dense.method.eq(method)].sort_values("n")
        hi = extrap[extrap.method.eq(method)].sort_values("n")
        if method == ANCH:
            b.fill_between(lo.n, lo.gamma_mean_mean, hi.gamma_mean_mean, color="#E2E8F0", alpha=.55, lw=0)
        for rows, style in ((lo, "--"), (hi, "-")):
            b.plot(rows.n, rows.gamma_mean_mean, **dict(line_style(method), linestyle=style))
    scaling_ticks(b)
    b.set(ylabel=r"Mean weight $\bar{\gamma}$", ylim=(0, 1))
    grid(b)
    panel(b, "b", "Spatial weight separation")
    note(b, .04, .12, "Solid: extrapolation   Dashed: dense")
    shared_legend(fig, [Line2D([0], [0], label=LABELS[m], **line_style(m)) for m in methods], .962, 4)

    methods = (PURE, "TabFlow", NAIVE, RAW, ANCH)
    panels = (
        ("extrap", "RMSE_mean", "Extrapolation error", "Extrapolation RMSE"),
        ("macro", "PICP_mean", "Interval coverage", "Macro 95% PICP"),
        ("extrap", "NLL_mean", "Predictive score", "Extrapolation NLL"),
    )
    for i, (region, metric, title, ylabel) in enumerate(panels):
        ax = fig.add_subplot(lower[i])
        data = noise[noise.region.eq(region)].pivot_table(index="noise_sigma", columns="method", values=metric)
        for method in methods:
            ax.plot(data.index, data[method], **line_style(method))
        ax.set_xticks([1, 2, 4], ["1.0", "2.0", "4.0"])
        ax.set(xlim=(.74, 4.27), xlabel=r"Observation noise, $\sigma_n$", ylabel=ylabel)
        if i == 0:
            gain = 100*(data.at[4, ANCH] / data.at[4, PURE] - 1)
            ax.set_ylim(3.2, 11.15)
            note(ax, .045, .90, f"Anchored: −{abs(gain):.1f}% vs. Unaug.", color=color(ANCH))
            note(ax, .045, .805, f"At 4.0: {data.at[4, ANCH]:.2f} vs. {data.at[4, RAW]:.2f} (Unanch.)")
        elif i == 1:
            ax.axhline(.95, ls="--", color=GUIDE, lw=.8)
            ax.set_ylim(.60, 1.0)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            note(ax, .97, .946, "Nominal 95%", ha="right")
        else:
            ax.set_ylim(2.65, 7.02)
            ax.annotate(f"{data.at[4, NAIVE]:.2f}", (4, data.at[4, NAIVE]),
                        xytext=(-6, 3), textcoords="offset points", ha="right",
                        fontsize=7, color=color(NAIVE))
        grid(ax)
        panel(ax, "cde"[i], title)
    shared_legend(fig, [Line2D([0], [0], label=LABELS[m], **line_style(m)) for m in methods], .474, 5)
    save(fig, "fig5_scaling_and_noise")


def fig3():
    extrap = read("exp3").query("region == 'extrap'").copy()
    extrap["variance"] = extrap["variance"].str.lower().map({
        "native": "standard", "standard": "standard",
        "safe var": "safe", "safe": "safe", "naive var": "naive", "naive": "naive",
    })
    methods = (PURE, NAIVE, RAW, ANCH)
    rows = extrap.set_index(["method", "variance", "model"]).sort_index()
    final = {m: rows.loc[m, "standard" if m in (PURE, NAIVE) else "safe"].reindex(MODELS)
             for m in methods}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0),
                             gridspec_kw=dict(left=.095, right=.975, bottom=.275, top=.84, wspace=.45))
    x = np.arange(len(MODELS))
    metrics = (("RMSE", "Extrapolation error", "Extrapolation RMSE"),
               ("PICP", "Coverage recovery", "95% PICP"),
               ("NLL", "Predictive score", "Extrapolation NLL"))
    for i, (ax, (metric, title, ylabel)) in enumerate(zip(axes, metrics)):
        for j, method in enumerate(methods):
            positions = x + (j-1.5)*.194
            mean = final[method][f"{metric}_mean"].to_numpy()
            error = final[method].RMSE_std.to_numpy() if metric == "RMSE" else None
            ax.bar(positions, mean, yerr=error, width=.172, color=color(method), linewidth=0,
                   error_kw=dict(ecolor=INK, elinewidth=.65, capsize=1.35))
            if metric == "PICP" and method in (RAW, ANCH):
                naive = rows.loc[method, "naive"].reindex(MODELS).PICP_mean.to_numpy()
                ax.scatter(positions, naive, s=10, facecolor="white", edgecolor=color(method),
                           linewidth=.75, zorder=4)
                for x0, lo, hi in zip(positions, naive, mean):
                    if hi - lo > .008:
                        ax.annotate("", (x0, hi-.002), xytext=(x0, lo+.010),
                                    arrowprops=dict(arrowstyle="->", color="white",
                                                    linewidth=1.05, mutation_scale=7.5), zorder=5)
        ax.set_xticks(x, MODEL_LABELS, rotation=24, ha="right", rotation_mode="anchor")
        ax.set(xlim=(-.54, 3.54), ylabel=ylabel)
        grid(ax)
        panel(ax, "abc"[i], title)
    coverage = axes[1]
    coverage.set_ylim(0, 1.19)
    coverage.set_yticks([0, .25, .5, .75, 1])
    coverage.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    coverage.axhline(.95, color=GUIDE, ls="--", lw=.8)
    p0 = final[NAIVE].loc[MODELS[-1], "PICP_mean"]
    p1 = final[ANCH].loc[MODELS[-1], "PICP_mean"]
    coverage.annotate("", (3 + 1.35*.194, p1 + .04), xytext=(3 - 0.5*.194, p0 + .04),
                      arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=-0.12",
                                      color=color(ANCH), linewidth=0.95, mutation_scale=7.5), zorder=6)
    note(coverage, .97, .93, f"{p0:.1%} → {p1:.1%}", ha="right", color=color(ANCH), fontweight="bold")
    score = axes[2]
    score.set_ylim(0, 8.5)
    score.set_yticks([0, 2, 4, 6, 8])
    nll = final[NAIVE].loc[MODELS[-1], "NLL_mean"]
    score.text(3-.097, nll+.17, f"{nll:.2f}", ha="center", color=color(NAIVE), fontsize=7)
    width_delta = 1 - final[ANCH].loc[MODELS[-1], "MPIW_mean"] / final[PURE].loc[MODELS[-1], "MPIW_mean"]
    note(score, .025, .88, f"TabPFN-v2: MPIW\n−{width_delta:.1%} vs. Unaug.", va="top", color=color(ANCH))
    handles = [Patch(facecolor=color(m), edgecolor="none", label=LABELS[m]) for m in methods]
    handles.append(Line2D([0], [0], ls="none", marker="o", markersize=3.5,
                          markerfacecolor="white", markeredgecolor=MUTED, label="Uncorrected variance"))
    shared_legend(fig, handles, .105, 5)
    save(fig, "fig6_cross_paradigm_uq")


def synthetic_means(data, mechanism):
    # Use one closure copy of each learner. The locked table repeats pure-data rows by closure.
    selected = data[data.mechanism.isin((mechanism, "pure_data_vsg", "none"))]
    units = selected.drop_duplicates(["n", "region", "model", "method"])
    return units.groupby(["n", "region", "method"]).RMSE_mean.mean()


def fig4():
    data = synthetic_means(read("exp4"), "L4")
    shift = read("exp4_regime_shift").query("region == 'extrap'")
    stress_methods = (PURE, "TabFlow", "TabDDPM", NAIVE, RAW, ANCH)
    stress_rmse = shift.groupby("method").RMSE_mean.mean().reindex(stress_methods)
    stress_picp = shift[shift.model.eq(MODELS[-1])].set_index("method").PICP_mean.reindex(stress_methods)
    fig = plt.figure(figsize=(7.2, 3.4))
    slots = fig.add_gridspec(1, 3, left=.222, right=.977, bottom=.155, top=.865,
                             wspace=.20, width_ratios=[1, 1, 1.39])
    a = fig.add_subplot(slots[0])
    b = fig.add_subplot(slots[1], sharey=a)
    c = fig.add_subplot(slots[2])
    y = np.arange(len(BASELINES))
    for ax, n, letter, title in ((a, 30, "a", "Scarce data"), (b, 60, "b", "Moderate data")):
        values = data.loc[n, "extrap"].reindex(BASELINES)
        ax.barh(y, np.minimum(values, 16), height=.66, color=[color(m) for m in BASELINES])
        for sep in (0.5, 6.5, 9.5):
            ax.axhline(sep, color="#CBD5E1", ls=":", lw=0.75, zorder=2)
        ax.axvline(values[PURE], color=color(PURE), ls="--", lw=.75)
        ax.set(ylim=(len(y)-.42, -1.13), xlim=(0, 16), xlabel="Extrapolation RMSE")
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.set_yticks(y, [LABELS[m] for m in BASELINES])
        ax.text(.18, -.70, f"Unaugmented {values[PURE]:.2f}", color=MUTED, va="center", fontsize=6.7)
        for yi, value in enumerate(values):
            if value > 16:
                for offset in (0, .41):
                    ax.plot([14.25+offset, 14.85+offset], [yi+.39, yi-.39],
                            color="white", lw=1.35, solid_capstyle="butt", zorder=5)
                ax.text(13.9, yi, f"{value:.1f}", color="white", ha="right", va="center", fontsize=7.2)
        panel(ax, letter, title + f" ($n={n}$)")
        grid(ax, axis="x")
    b.tick_params(axis="y", left=False, labelleft=False)

    for i, method in enumerate(stress_methods):
        row = i * 1.34
        rmse = stress_rmse[method]
        c.text(0, row-.35, LABELS[method], va="center", fontsize=7, color=INK)
        c.barh(row+.14, rmse, height=.31, color=color(method))
        c.text(rmse+.27, row+.14, f"{rmse:.2f}", va="center", fontsize=7)
        picp_color = color(NAIVE) if method == NAIVE else (color(ANCH) if method == ANCH else MUTED)
        picp_weight = "bold" if method in (NAIVE, ANCH) else "normal"
        c.text(16.9, row+.14, f"{stress_picp[method]:.1%}", ha="right", va="center",
               color=picp_color, fontweight=picp_weight, fontsize=7)
    c.axvline(14.05, color="#CBD5E1", lw=.6)
    c.text(16.9, -1.06, "TabPFN-v2 PICP", ha="right", va="center", fontsize=6.8, color=MUTED)
    c.set(xlim=(0, 17.1), ylim=(7.38, -1.36), xlabel="Extrapolation RMSE")
    c.set_xticks([0, 4, 8, 12])
    c.set_yticks([])
    grid(c, axis="x")
    panel(c, "c", r"Regime shift, zero overlap ($n=60$)")
    save(fig, "fig7_baselines_and_regime_shift")


def forest(ax, fig, pairs):
    colors = {0.3: color(RAW), 1.0: color(ANCH)}
    axis_limits = (np.floor(pairs.lower_95.min()/2)*2-1, np.ceil(pairs.upper_95.max())+1)
    ax.set(xlim=axis_limits, ylim=(15.64, -0.65), xlabel=r"Paired $\Delta$RMSE (μm), 95% CI")
    ax.axvspan(axis_limits[0], 0, color="#edf8f3", lw=0, zorder=0)
    for i in (1, 3):
        ax.axhspan(i*4-.5, i*4+3.5, color="#cbd5e1", alpha=.21, lw=0, zorder=1)
    ax.axvline(0, color=MUTED, ls="--", lw=.75)
    order = pd.MultiIndex.from_product([MATERIALS, MODELS], names=["material", "model"])
    markers = []
    for fraction, marker, offset in ((.3, "o", -.15), (1.0, "s", .15)):
        data = pairs[pairs.train_fraction.eq(fraction)].set_index(["material", "model"]).reindex(order)
        points = data.delta_rmse.to_numpy()
        face = "white" if fraction == .3 else colors[fraction]
        ax.errorbar(points, np.arange(16)+offset, xerr=[points-data.lower_95, data.upper_95-points],
                    fmt=marker, ms=3, color=colors[fraction], markerfacecolor=face,
                    markeredgewidth=.75, capsize=1.4, linewidth=.75, zorder=4)
        markers.append(Line2D([0], [0], ls="none", marker=marker, markersize=4,
                              color=colors[fraction], markerfacecolor=face,
                              label=f"{fraction:.0%} training"))
    ax.set_yticks(np.arange(16), list(MODEL_LABELS)*4)
    ax.tick_params(axis="y", length=0)
    for i, name in enumerate(MATERIAL_LABELS):
        ax.annotate(name, (0, i*4+1.5), xycoords=("axes fraction", "data"),
                    xytext=(-90, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=7.5, fontweight="bold", color=INK)
    full = pairs[pairs.train_fraction.eq(1)]
    wins, losses = (full.upper_95 < 0).sum(), (full.lower_95 > 0).sum()
    fig.legend(handles=markers, loc="center left", bbox_to_anchor=(.195, .942),
               ncol=2, handletextpad=.22, columnspacing=.65, handlelength=1)
    note(ax, .015, -.235, f"100% training: {wins} intervals below zero, {losses} above", va="top")
    note(ax, .035, .96, "Improvement", color="#16634b", va="top")
    extreme = full[(full.material == "CFRP") & (full.model == MODELS[-1])].iloc[0].delta_rmse
    ax.annotate(f"−{abs(extreme):.1f} μm", (extreme, 7.15), xytext=(-26, 12),
                textcoords="offset points", fontsize=7, color=color(ANCH),
                arrowprops=dict(arrowstyle="-", color=color(ANCH), lw=.55))
    ax.set_xticks([-30, -20, -10, 0])
    grid(ax, axis="x")
    panel(ax, "a", "Process window: paired accuracy")


def pareto(ax, table):
    means = table.query("block == 'design' and region == 'extrap' and train_fraction == 1")
    means = means.groupby("method")[["RMSE_mean", "PICP_mean"]].mean().loc[list(LASER_METHODS)]
    scarce_auto = table.query("block == 'design' and region == 'extrap' and train_fraction == 0.3 and method == @AUTO")
    scarce_pt = scarce_auto[["RMSE_mean", "PICP_mean"]].mean()
    gw_table = pd.read_csv(REVISION / "rev_koh_and_stacking.csv")
    gw_pt = gw_table.query(
        "benchmark == 'laser' and block == 'design' and region == 'extrap' "
        "and train_fraction == 1 and method == 'Global-Stacking'"
    )[["RMSE_mean", "PICP_mean"]].mean()
    gw_scarce_pt = gw_table.query(
        "benchmark == 'laser' and block == 'design' and region == 'extrap' "
        "and train_fraction == 0.3 and method == 'Global-Stacking'"
    )[["RMSE_mean", "PICP_mean"]].mean()
    step_table = pd.read_csv(REVISION / "rev_jmp_stepwise_and_uniform64.csv")
    dp_pts = step_table.query(
        "block == 'design' and region == 'extrap' and train_fraction == 1 "
        "and method.str.startswith('Direct-Physics VSG')"
    ).groupby("method")[["RMSE_mean", "PICP_mean"]].mean()
    dp_rmin, dp_rmax = dp_pts.RMSE_mean.min(), dp_pts.RMSE_mean.max()
    dp_pmin, dp_pmax = dp_pts.PICP_mean.min(), dp_pts.PICP_mean.max()
    ref = means.loc[PURE]
    bounds = (15.05, 20.55, .642, .912)
    ax.set(xlim=bounds[:2], ylim=bounds[2:], xlabel="Extrapolation RMSE (μm)", ylabel="95% PICP")
    ax.axvline(ref.RMSE_mean, ls="--", color=GUIDE, lw=.75)
    ax.axhline(ref.PICP_mean, ls="--", color=GUIDE, lw=.75)
    ax.add_patch(Rectangle((bounds[0], ref.PICP_mean), ref.RMSE_mean-bounds[0],
                           bounds[3]-ref.PICP_mean, facecolor="#EAF2FF", lw=0, zorder=0))
    markers = ("o", "v", "v", "P", "X", "D", "p", "<", ">", "^", "^", "s", "s", "*")
    handles = []
    for (method, values), marker in zip(means.iterrows(), markers):
        fill = "white" if method in ("GMM-VSG", RAW2, ANCH2) else color(method)
        ax.scatter(values.RMSE_mean, values.PICP_mean, marker=marker, s=34 if method == AUTO else 20,
                   facecolor=fill, edgecolor=color(method), linewidth=.75, zorder=3)
        handles.append(Line2D([0], [0], color=color(method), marker=marker, ls="none",
                              markerfacecolor=fill, markersize=4.5, markeredgewidth=.75,
                              label=LABELS[method]))
    ax.scatter(gw_pt.RMSE_mean, gw_pt.PICP_mean, marker="h", s=34,
               facecolor="#1E3A8A", edgecolor="#1E3A8A", linewidth=.85, zorder=5)
    handles.append(Line2D([0], [0], color="#1E3A8A", marker="h", ls="none",
                          markerfacecolor="#1E3A8A", markersize=4.8, markeredgewidth=.85,
                          label="UA-M2D (Uniform, q=0)"))
    ax.scatter(gw_scarce_pt.RMSE_mean, gw_scarce_pt.PICP_mean, marker="h", s=36,
               facecolor="white", edgecolor="#1E3A8A", linewidth=.95, zorder=5)
    handles.append(Line2D([0], [0], color="#1E3A8A", marker="h", ls="none",
                          markerfacecolor="white", markersize=4.8, markeredgewidth=.95,
                          label="UA-M2D (Uniform, 30% data)"))
    ax.scatter(scarce_pt.RMSE_mean, scarce_pt.PICP_mean, marker="*", s=46,
               facecolor="white", edgecolor=color(ANCH), linewidth=.95, zorder=5)
    handles.append(Line2D([0], [0], color=color(ANCH), marker="*", ls="none",
                          markerfacecolor="white", markersize=5.5, markeredgewidth=.95,
                          label="UA-M2D (Spatial, 30% data)"))
    ax.annotate("30% data\n(−70% tests)", (scarce_pt.RMSE_mean, scarce_pt.PICP_mean),
                xytext=(20.48, .904), textcoords="data", ha="right", va="top",
                fontsize=6.0, color=color(ANCH), fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=color(ANCH), lw=.6))
    ax.annotate(
        f"Direct-Physics VSG:\n{dp_rmin:.1f}–{dp_rmax:.1f} μm, {dp_pmin:.0%}–{dp_pmax:.0%}",
        xy=(20.49, .645), xytext=(20.44, .677), textcoords="data",
        ha="right", va="bottom", fontsize=5.3, color=color(NAIVE), fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.5),
        arrowprops=dict(arrowstyle="->", color=color(NAIVE), lw=.65, shrinkA=1, shrinkB=0),
    )
    front = means.sort_values("RMSE_mean")
    front = front[front.PICP_mean.gt(front.PICP_mean.cummax().shift(fill_value=0))]
    ax.plot(front.RMSE_mean, front.PICP_mean, color=color(ANCH), lw=.75, zorder=2)
    ax.set_xticks([16, 18, 20])
    ax.set_yticks([.65, .70, .75, .80, .85, .90])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.03, 1.03),
              borderaxespad=0, handlelength=1, handletextpad=.25, labelspacing=.14, fontsize=6.4)
    note(ax, .02, -.235, "Shaded: lower error and higher coverage\nrelative to Unaugmented", va="top")
    grid(ax)
    panel(ax, "b", "Accuracy and coverage (main window)")


def anchoring(ax, pairs):
    values = [pairs[pairs.method.eq(m) & pairs.reference.eq(r)].delta_rmse.to_numpy()
              for m, r in ((ANCH0, RAW0), (ANCH2, RAW2))]
    box = ax.boxplot(values, positions=(0, 1), widths=.40, patch_artist=True, showfliers=False,
                     medianprops=dict(color=INK, linewidth=1),
                     whiskerprops=dict(color=MUTED, linewidth=.65),
                     capprops=dict(color=MUTED, linewidth=.65))
    rng = np.random.default_rng(42)
    for i, (group, tone, patch) in enumerate(zip(values, (color(ANCH0), color(ANCH2)), box["boxes"])):
        patch.set(facecolor=tone, alpha=.18, edgecolor=tone)
        ax.scatter(i+rng.uniform(-.16, .16, len(group)), group, color=tone,
                   alpha=.46, s=7, linewidth=0, zorder=3)
        ax.text(i, 2.55, f"Mean {group.mean():+.2f} μm".replace("-", "−"),
                ha="center", va="bottom", fontsize=6.8, color=tone, fontweight="bold")
    ax.axhline(0, ls="--", lw=.75, color=GUIDE)
    ax.set(xlim=(-.53, 1.53), ylabel=r"Anchored − Unanch. $\Delta$RMSE (μm)")
    ax.set_xticks([0, 1], ["0D-BL", "2D-EO"])
    wins = sum(np.count_nonzero(v < 0) for v in values)
    total = sum(map(len, values))
    pct = np.floor(1000*wins/total + .5)/10
    note(ax, .02, .94, f"{wins} / {total} ({pct:.1f}%) improved", color=color(ANCH), va="top")
    grid(ax)
    panel(ax, "c", "Discrepancy anchoring")


def closure_choice(ax, selection):
    key = ["material", "train_fraction", "selected_mechanism"]
    proportions = selection.groupby(key).proportion.mean()
    x = np.arange(len(MATERIALS))
    for fraction, offset in ((.3, -.205), (1.0, .205)):
        positions = x+offset
        bottom = np.zeros(len(x))
        for closure, tone in (("0D", color(ANCH0)), ("2D", color(ANCH2))):
            values = np.array([proportions.loc[m, fraction, closure] for m in MATERIALS])
            ax.bar(positions, values, width=.35, bottom=bottom, color=tone, linewidth=0)
            for x0, base, value in zip(positions, bottom, values):
                ax.text(x0, base+value/2, f"{value:.0%}", ha="center", va="center", color="white", fontsize=7)
            bottom += values
        for x0 in positions:
            ax.text(x0, -.052, f"{fraction:.0%}", ha="center", va="top",
                    transform=ax.get_xaxis_transform(), fontsize=7, color=MUTED)
    for x0, label in zip(x, MATERIAL_LABELS):
        ax.text(x0, -.175, label, ha="center", va="top",
                transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK)
    ax.set(xlim=(-.49, 3.49), ylim=(0, 1.14), ylabel="Selection proportion")
    ax.set_xticks([])
    ax.set_yticks([0, .25, .50, .75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(handles=[Patch(facecolor=color(ANCH0), label="0D-BL"),
                       Patch(facecolor=color(ANCH2), label="2D-EO")],
              loc="upper center", bbox_to_anchor=(.50, 1.02), ncol=2,
              borderpad=.1, handlelength=1.2)
    grid(ax)
    panel(ax, "d", "Fold-local closure selection")


def fig5():
    pairs = read("exp5_paired_bootstrap").query("region == 'extrap'")
    fig = plt.figure(figsize=(7.2, 6.0))
    a = fig.add_axes([.196, .603, .295, .277])
    b = fig.add_axes([.592, .603, .185, .277])
    c = fig.add_axes([.196, .125, .295, .297])
    d = fig.add_axes([.592, .125, .365, .297])
    forest(a, fig, pairs[(pairs.block == "design") & (pairs.method == AUTO) & (pairs.reference == PURE)])
    pareto(b, read("exp5_laser"))
    anchoring(c, pairs)
    closure_choice(d, read("exp5_auto_mech_selection"))
    save(fig, "fig8_real_laser_validation")


def figS1():
    data = pd.read_csv(PHASE).query("region == 'macro'")
    cases = ("1A", "1B-nonlinear", "1C-misspec-L4", "1C-oracle-L5")
    titles = ("Severe mismatch · Regime I", "Moderate mismatch · Regime II",
              "4D laser · Regime II", "Exact closure · Regime III")
    fig = plt.figure(figsize=(7.2, 4.6))
    panels = fig.add_gridspec(2, 2, left=.091, right=.963, bottom=.202, top=.893,
                              hspace=.57, wspace=.23)
    main_legend = [Line2D([0], [0], color=color(PURE), marker="o", markersize=3.4,
                          lw=1.1, label="Equal-weight fit"),
                   Line2D([0], [0], color=color("TabFlow"), ls="--", lw=1.1,
                          label="Shared-parameter mixture"),
                   Line2D([0], [0], color=color(RAW), marker="^", markersize=3.2,
                          ls="-.", lw=1.1, label=r"Fixed total weight, $\rho=1$"),
                   Line2D([0], [0], color=color(ANCH), marker="s", markersize=3.2,
                          lw=1.1, label=r"$d_{\mathrm{eff}}$ at $\rho=1$")]
    for i, (slot, case, title) in enumerate(zip(panels, cases, titles)):
        pair = slot.subgridspec(1, 2, width_ratios=[2.35, 1.13], wspace=.37)
        ax, eff = (fig.add_subplot(cell) for cell in pair)
        rows = data[data.benchmark.eq(case)]
        equal = rows[rows.series.eq("Equal-weight")].sort_values("m")
        fixed = rows[rows.series.eq("Fixed-rho")].sort_values("m")
        ref = equal.RMSE_mean.iloc[0]
        ax.axhline(1, color=GUIDE, ls=":", lw=.75)
        ax.plot(equal.m, equal.RMSE_mean/ref, "o-", color=color(PURE), lw=1.1, ms=3)
        ax.plot(equal.m, equal.mixture_RMSE_mean/ref, "--", color=color("TabFlow"), lw=1.1)
        ax.plot(fixed.m, fixed.RMSE_mean/ref, "^-.", color=color(RAW), lw=1.1, ms=3)
        eff.plot(fixed.m, fixed.d_eff_mean, "s-", color=color(ANCH), lw=1.1, ms=2.8)
        for subject in (ax, eff):
            subject.set_xscale("symlog", linthresh=5)
            subject.set_xlim(-.4, 2450)
            subject.xaxis.set_minor_locator(NullLocator())
            grid(subject)
        ax.set_xticks([0, 30, 200, 2000], ["0", "30", "200", "2000"])
        eff.set_xticks([0, 2000], ["0", "2000"])
        eff.yaxis.tick_right()
        eff.spines["left"].set_visible(False)
        eff.yaxis.set_major_locator(MaxNLocator(nbins=3))
        eff.set_title(r"$d_{\mathrm{eff}}$", fontsize=8.5, loc="right", pad=5)
        if i % 2 == 0:
            ax.set_ylabel("Relative macro RMSE")
        panel(ax, "abcd"[i], title)
    fig.text(.5, .105, r"Virtual samples, $m$", ha="center", fontsize=8.5)
    shared_legend(fig, main_legend, .049, 4)
    save(fig, "figS1_three_regimes_and_dof")


def figS2():
    data = read("exp4")
    regions = ("dense", "void", "extrap")
    methods = (PURE, *PURE_VSG, RAW, ANCH)
    low = synthetic_means(data, "L4")
    high = synthetic_means(data, "L5")
    fig, (a, b) = plt.subplots(1, 2, sharey=True, figsize=(7.2, 4.2),
                                gridspec_kw=dict(left=.225, right=.975, bottom=.14,
                                                  top=.84, wspace=.18))
    positions = np.arange(len(methods))
    outline = [color(m) for m in methods]
    for i, (region, hatch, opacity) in enumerate(zip(regions, ("///", "xx", ""), (.19, .38, 1))):
        values = low.loc[60, region].reindex(methods)
        fill = [matplotlib.colors.to_rgba(tone, opacity) for tone in outline]
        a.barh(positions+(i-1)*.22, values, height=.18,
               color=fill, edgecolor=outline, linewidth=.5, hatch=hatch)
    for i, (n, hatch, opacity) in enumerate(((30, "///", .32), (60, "", 1))):
        values = high.loc[n, "extrap"].reindex(methods)
        fill = [matplotlib.colors.to_rgba(tone, opacity) for tone in outline]
        ypos = positions + (i - .5) * .30
        b.barh(ypos, np.minimum(values, 16), height=.24,
               color=fill, edgecolor=outline, linewidth=.5, hatch=hatch)
        for yi, value in zip(ypos, values):
            if value > 16:
                for offset in (0, .42):
                    b.plot([14.25 + offset, 14.85 + offset], [yi + .15, yi - .15],
                           color="white", lw=1.35, solid_capstyle="butt", zorder=5)
                b.text(13.9, yi, f"{value:.1f}", color=INK, ha="right", va="center",
                       fontsize=6.8, fontweight="bold",
                       bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.6))
    a.set_yticks(positions, [LABELS[m] for m in methods])
    a.set(ylim=(len(methods)-.48, -.52), xlim=(0, 13), xlabel="RMSE")
    b.set(xlim=(0, 16), xlabel="Extrapolation RMSE")
    b.tick_params(axis="y", left=False, labelleft=False)
    a.set_xticks([0, 3, 6, 9, 12])
    b.set_xticks([0, 4, 8, 12, 16])
    for ax in (a, b):
        grid(ax, axis="x")
    panel(a, "a", r"Regional performance ($n=60$)")
    panel(b, "b", "6-parameter analytical closure")
    for ax, options in ((a, (("Dense", "///", .19), ("Void", "xx", .38), ("Extrapolation", "", 1))),
                        (b, ((r"$n=30$", "///", .32), (r"$n=60$", "", 1)))):
        handles = [Patch(facecolor=matplotlib.colors.to_rgba(MUTED, opacity), edgecolor=MUTED,
                         hatch=hatch, label=label) for label, hatch, opacity in options]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.10),
                  ncol=len(options), handlelength=1.25, borderaxespad=0,
                  columnspacing=.75, handletextpad=.33)
    save(fig, "figS2_all_pure_data_vsg_and_mhigh")


if __name__ == "__main__":
    fig2()
    fig3()
    fig4()
    fig5()
    figS1()
    figS2()
    print("JMS data figures generated")
