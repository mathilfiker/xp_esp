import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("ddG.csv")

groups = {
    "ddG_initial.jpg": [
        "cdk2", "cmet", "frag_liga", "hif2a",
        "p38", "pde2", "pfkfb3", "tyk2",
    ],
    "ddG_validation.jpg": ["cdk8", "hne", "jnk1"],
    "ddG_charged.jpg": ["mcl1", "shp2", "tnks2"],
}

methods = [
    ("ddG_xesp", "sddG_xesp", "o", "X-ESP", "C0"),
    ("ddG_xpesp", "sddG_xpesp", "s", "XP-ESP", "C1"),
    ("ddG_am1bcc", "sddG_am1bcc", "^", "AM1-BCC", "C2"),
]

for filename, proteins in groups.items():
    ncols = 4 if len(proteins) == 8 else 3
    nrows = 2 if len(proteins) == 8 else 1

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(16 * ncols, 16 * nrows),
        squeeze=False,
        constrained_layout=True,
    )

    for ax, protein in zip(axes.flat, proteins):
        subset = df[df["protein"] == protein]

        values = subset[
            ["exp", "ddG_am1bcc", "ddG_xesp", "ddG_xpesp"]
        ].to_numpy(dtype=float)
        lower = np.nanmin(values) - 1
        upper = np.nanmax(values) + 1
        x_range = np.linspace(lower, upper, 400)

        ax.plot(x_range, x_range, "k-")
        ax.fill_between(
            x_range, x_range - 2, x_range + 2,
            color="gray", alpha=0.3,
        )
        ax.fill_between(
            x_range, x_range - 1, x_range + 1,
            color="gray", alpha=0.5,
        )

        for y_col, error_col, marker, label, color in methods:
            valid = subset[["exp", y_col, error_col]].dropna()
            if valid.empty:
                continue

            ax.errorbar(
                valid["exp"],
                valid[y_col],
                yerr=valid[error_col],
                fmt=marker,
                color=color,
                alpha=0.8,
                markersize=20,
                label=label,
            )

        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
        ax.set_xlabel(r"$\Delta \Delta G_{EXP} \ \text{[kcal/mol]}$", fontsize=45)
        ax.set_ylabel(r"$\Delta \Delta G_{FEP} \ \text{[kcal/mol]}$", fontsize=45)
        ax.tick_params(axis="both", labelsize=40)
        ax.set_title(protein.upper(), fontsize=45)
        ax.legend(
            handles=[c.lines[0] for c in ax.containers],
            labels=[c.get_label() for c in ax.containers],
            loc="upper left",
            fontsize=35,
            frameon=False,
        )

    fig.savefig(f'figures/{filename}', dpi=100)
    plt.close(fig)