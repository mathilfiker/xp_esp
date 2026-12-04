from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import kendalltau, spearmanr

systems = [
    ("cdk2", "CDK2 (9)"),
    ("cmet", "CMET (5)"),
    ("frag_liga", "frag_liga (11)"),
    ("hif2a", r"HIF2$\alpha$ (36)"),
    ("p38", "P38 (28)"),
    ("pde2", "PDE2 (21)"),
    ("pfkfb3", "PFKFB3 (30)"),
    ("tyk2", "TYK2 (13)"),
]

columns = {
    "AM1-BCC": "dG_am1bcc",
    "X-ESP": "dG_xesp",
    "XP-ESP": "dG_xpesp",
}

colors = {
    "AM1-BCC": "#55A868",
    "X-ESP": "#4C72B0",
    "XP-ESP": "#DD8452",
}

data = pd.read_csv("dG.csv")
metrics = {
    name: {method: [] for method in columns}
    for name in ("mae", "rmse", "tau", "rho")
}

for protein, _ in systems:
    rows = data.loc[data["protein"].str.lower() == protein]

    for method, column in columns.items():
        values = rows[["exp", column]].dropna()
        exp = values["exp"].to_numpy()
        pred = values[column].to_numpy()

        metrics["mae"][method].append(np.mean(np.abs(pred - exp)))
        metrics["rmse"][method].append(np.sqrt(np.mean((pred - exp) ** 2)))
        metrics["tau"][method].append(kendalltau(exp, pred).statistic)
        metrics["rho"][method].append(spearmanr(exp, pred).statistic)

x = np.arange(len(systems))
bar_width = 0.24
overlay_width = 0.10
methods = tuple(columns)
offsets = (-bar_width, 0, bar_width)


def plot_panel(ax, main_values, overlay_values, overlay_label):
    """Draw wide solid bars with narrower hatched bars overlaid."""
    for method, offset in zip(methods, offsets):
        ax.bar(
            x + offset,
            main_values[method],
            width=bar_width,
            color=colors[method],
            edgecolor="black",
            linewidth=0.6,
            zorder=2,
        )

        ax.bar(
            x + offset,
            overlay_values[method],
            width=overlay_width,
            color=colors[method],
            edgecolor="black",
            linewidth=0.6,
            linestyle="--",
            hatch="//",
            zorder=3,
        )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=11)

    legend_handles = [
        Patch(facecolor=colors[method], edgecolor="black", label=method)
        for method in methods
    ]
    legend_handles.append(
        Patch(
            facecolor="white",
            edgecolor="black",
            hatch="//",
            linestyle="--",
            label=overlay_label,
        )
    )

    ax.legend(
        handles=legend_handles,
        loc="upper right",
        ncol=4,
        frameon=False,
        fontsize=10.5,
        columnspacing=0.9,
        handlelength=1.5,
    )


with plt.rc_context({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
}):
    fig, (ax_a, ax_b) = plt.subplots(
        2, 1,
        figsize=(7.6, 7.4),
        sharex=True,
    )

    plot_panel(ax_a, metrics["mae"], metrics["rmse"], "RMSE")
    ax_a.set_ylabel("Error [kcal/mol]", fontsize=13)
    ax_a.set_ylim(0, 2.85)

    plot_panel(ax_b, metrics["tau"], metrics["rho"], r"$\rho$")
    ax_b.set_ylabel(r"Rank correlation ($\tau$)", fontsize=13)
    ax_b.set_ylim(-0.12, 1.28)

    ax_b.set_xticks(x)
    ax_b.set_xticklabels([label for _, label in systems], rotation=30, ha="right")
    ax_b.set_xlabel("Protein system", fontsize=13)

    for ax, label in ((ax_a, "a)"), (ax_b, "b)")):
        ax.text(
            -0.075, 1.045, label,
            transform=ax.transAxes,
            fontsize=16,
            fontweight="bold",
            ha="left",
            va="bottom",
            clip_on=False,
        )

    fig.subplots_adjust(
        left=0.12,
        right=0.985,
        top=0.94,
        bottom=0.17,
        hspace=0.24,
    )

    output = Path("figures/metrics_neutral.jpg")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output,
        format="jpg",
        bbox_inches="tight",
        pad_inches=0.06,
    )

    plt.show()
    plt.close(fig)