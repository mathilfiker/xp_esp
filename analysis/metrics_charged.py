from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------
systems = [
    "MCL1 (25)",
    "SHP2 (24)",
    "TNKS2 (27)",
]

# Panel a: errors
am1_bcc_mae = [1.69, 1.74, 0.86]
esp_solv_mae = [2.00, 1.82, 1.19]

am1_bcc_rmse = [2.06, 2.10, 1.06]
esp_solv_rmse = [2.35, 2.14, 1.46]

# Panel b: rankings
am1_bcc_tau = [0.65, 0.09, 0.35]
esp_solv_tau = [0.65, 0.25, 0.22]

am1_bcc_rho = [0.85, 0.18, 0.47]
esp_solv_rho = [0.85, 0.33, 0.29]

colors = {
    "AM1-BCC": "#55A868",
    "XP-ESP": "#DD8452",
}

x = np.arange(len(systems))
bar_width = 0.30
overlay_width = 0.12
offset = 0.18


def draw_panel(ax, am1_main, esp_main, am1_overlay, esp_overlay,
               overlay_label):
    """Plot wide metric bars with narrower hatched bars overlaid."""

    # Wide bars: MAE in a), tau in b).
    ax.bar(
        x - offset, am1_main,
        width=bar_width,
        color=colors["AM1-BCC"],
        edgecolor="black",
        linewidth=0.7,
        zorder=2,
    )
    ax.bar(
        x + offset, esp_main,
        width=bar_width,
        color=colors["XP-ESP"],
        edgecolor="black",
        linewidth=0.7,
        zorder=2,
    )

    # Narrow hatched bars: RMSE in a), rho in b).
    ax.bar(
        x - offset, am1_overlay,
        width=overlay_width,
        color=colors["AM1-BCC"],
        edgecolor="black",
        linewidth=0.7,
        linestyle="--",
        hatch="//",
        zorder=3,
    )
    ax.bar(
        x + offset, esp_overlay,
        width=overlay_width,
        color=colors["XP-ESP"],
        edgecolor="black",
        linewidth=0.7,
        linestyle="--",
        hatch="//",
        zorder=3,
    )

    ax.set_xlim(-0.5, len(systems) - 0.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", linestyle=":", color="0.7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=11)

    legend_handles = [
        Patch(
            facecolor=colors["AM1-BCC"],
            edgecolor="black",
            label="AM1-BCC",
        ),
        Patch(
            facecolor=colors["XP-ESP"],
            edgecolor="black",
            label="XP-ESP",
        ),
        Patch(
            facecolor="white",
            edgecolor="black",
            hatch="//",
            linestyle="--",
            label=overlay_label,
        ),
    ]

    ax.legend(
        handles=legend_handles,
        loc="upper right",
        ncol=3,
        frameon=False,
        fontsize=10.5,
        columnspacing=1.2,
        handletextpad=0.5,
    )


# ------------------------------------------------------------------
# Combined figure
# ------------------------------------------------------------------
with plt.rc_context({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}):
    fig, (ax_a, ax_b) = plt.subplots(
        2, 1,
        figsize=(7.2, 5.6),
        sharex=True,
    )

    # Panel a: MAE and RMSE
    draw_panel(
        ax_a,
        am1_main=am1_bcc_mae,
        esp_main=esp_solv_mae,
        am1_overlay=am1_bcc_rmse,
        esp_overlay=esp_solv_rmse,
        overlay_label="RMSE",
    )
    ax_a.set_ylabel("Error [kcal/mol]", fontsize=13)
    ax_a.set_ylim(0, 2.85)
    ax_a.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax_a.tick_params(axis="x", bottom=False, labelbottom=False)

    # Panel b: tau and rho
    draw_panel(
        ax_b,
        am1_main=am1_bcc_tau,
        esp_main=esp_solv_tau,
        am1_overlay=am1_bcc_rho,
        esp_overlay=esp_solv_rho,
        overlay_label=r"$\rho$",
    )
    ax_b.set_ylabel(r"Rank correlation ($\tau$)", fontsize=13)
    ax_b.set_ylim(0, 1.08)
    ax_b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(systems)
    ax_b.set_xlabel("Protein system", fontsize=13)

    # Panel labels outside the plots, level with their top edges.
    for ax, label in ((ax_a, "a)"), (ax_b, "b)")):
        ax.annotate(
            label,
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(-30, +5),
            textcoords="offset points",
            fontsize=16,
            fontweight="bold",
            ha="right",
            va="top",
            annotation_clip=False,
        )

    fig.subplots_adjust(
        left=0.15,
        right=0.98,
        top=0.97,
        bottom=0.15,
        hspace=0.24,
    )

    output = Path(
        "figures/rbfe_errors_and_rankings_charged.jpg"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output,
        format="jpg",
        bbox_inches="tight",
        pad_inches=0.06,
    )

    plt.show()
    plt.close(fig)