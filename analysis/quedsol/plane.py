import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from matplotlib.patches import Patch
import joblib

new_data = pd.read_csv('quedsol_neutral.csv')
group_A = {'hif2a', 'pde2', 'P38'}
group_B = {'pfkfb3', 'cdk2', 'tyk', 'frag_liga'}

df = new_data[new_data['protein'].isin(group_A | group_B)].copy()
df['label'] = df['protein'].isin(group_B).astype(int)

features = ['mbd', 'alpha', 'fraction_charges']
X = df[features].values
y = df['label'].values

print(f"Class 0: {(y==0).sum()} points")
print(f"Class 1: {(y==1).sum()} points")

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('svm', SVC(kernel='linear', C=1.0)),
])
pipe.fit(X, y)

train_acc = pipe.score(X, y)
cv_acc = cross_val_score(pipe, X, y, cv=5).mean()
print(f"\nTraining accuracy:      {train_acc:.3f}")
print(f"5-fold CV accuracy:     {cv_acc:.3f}")

scaler = pipe.named_steps['scaler']
svm    = pipe.named_steps['svm']

w_s = svm.coef_[0]
b_s = svm.intercept_[0]

w = w_s / scaler.scale_
b = b_s - np.sum(w_s * scaler.mean_ / scaler.scale_)

print("\nSeparating plane:  w . x + b = 0")
for name, coef in zip(features, w):
    print(f"  {name:20s}  {coef:+.4f}")
print(f"  intercept            {b:+.4f}")

joblib.dump(pipe, "separation.joblib")
pred = pipe.predict(X)
mis = df[pred != y]
print(f"\nMisclassified points ({len(mis)}):")
print(mis[['ligand', 'protein'] + features])
# MAKING FIGURE

pretty_names = {
    'hif2a':     r'HIF2$\alpha$',
    'P38':       'P38',
    'pde2':      'PDE2',
    'pfkfb3':    'PFKFB3',
    'cdk2':      'CDK2',
    'tyk':       'TYK2',
    'frag_liga': 'frag_liga',
}

protein_colors = {
    'hif2a':     '#1f77b4',
    'P38':       '#17becf',
    'pde2':      '#2ca02c',
    'pfkfb3':    '#d62728',
    'cdk2':      '#ff7f0e',
    'tyk':       '#9467bd',
    'frag_liga': '#8c564b',
}

group_A_list = ['hif2a', 'pde2', 'P38']
group_B_list = ['pfkfb3', 'cdk2', 'tyk', 'frag_liga']
protein_order = group_A_list + group_B_list

# ------------------------------------------------------------------
# Prepare data
# ------------------------------------------------------------------
X = np.asarray(X)
w = np.asarray(w).ravel()
proteins = df['protein'].to_numpy()

signed_dist = (X @ w + b) / np.linalg.norm(w)
pred = np.asarray(pipe.predict(X))
mis_mask = pred != np.asarray(y).ravel()

# Each boundary is a slice through the fitted hyperplane:
# the coordinate not shown is fixed at its mean.
alpha_mean = X[:, 1].mean()
fc_mean = X[:, 2].mean()

x_min, x_max = X[:, 0].min(), X[:, 0].max()
x_pad = 0.05 * (x_max - x_min)
xs = np.linspace(x_min - x_pad, x_max + x_pad, 200)

# Panel a: alpha vs E_MBD, fixing fraction_charges at its mean.
ys_a = -(w[0] * xs + w[2] * fc_mean + b) / w[1]

# Panel b: fraction_charges vs E_MBD, fixing alpha at its mean.
zs_b = -(w[0] * xs + w[1] * alpha_mean + b) / w[2]


def padded_limits(values, padding_fraction=0.08):
    """Return limits with a little padding around the data."""
    values = np.asarray(values)
    lower, upper = values.min(), values.max()
    span = upper - lower

    if span == 0:
        span = max(abs(lower), 1.0)

    padding = padding_fraction * span
    return lower - padding, upper + padding


# ------------------------------------------------------------------
# Plot
# ------------------------------------------------------------------
with plt.rc_context({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
}):
    fig = plt.figure(figsize=(7.2, 7.0))

    gs = fig.add_gridspec(
        2, 2,
        left=0.15,
        right=0.985,
        top=0.975,
        bottom=0.16,
        wspace=0.28,
        hspace=0.26,
        height_ratios=[1.0, 1.0],
    )

    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    axis_fontsize = 12.5
    tick_fontsize = 10.5
    panel_fontsize = 16
    legend_fontsize = 10

    point_size = 52
    outline_size = 145

    def style_axis(ax):
        ax.tick_params(axis='both', labelsize=tick_fontsize)
        ax.grid(color='0.88', linewidth=0.7)
        ax.set_axisbelow(True)

    # --------------------------------------------------------------
    # Panel a: alpha vs E_MBD
    # --------------------------------------------------------------
    for prot in protein_order:
        mask = proteins == prot
        if not np.any(mask):
            continue

        axA.scatter(
            X[mask, 0],
            X[mask, 1],
            color=protein_colors[prot],
            s=point_size,
            edgecolors='black',
            linewidths=0.5,
            zorder=3,
        )

    axA.plot(
        xs,
        ys_a,
        color='black',
        linewidth=1.8,
        linestyle='--',
        zorder=2,
    )

    if mis_mask.any():
        axA.scatter(
            X[mis_mask, 0],
            X[mis_mask, 1],
            s=outline_size,
            facecolors='none',
            edgecolors='black',
            linewidths=1.4,
            zorder=4,
        )

    axA.set_xlim(xs[0], xs[-1])
    axA.set_ylim(*padded_limits(X[:, 1]))
    axA.set_xlabel(
        r'$E_{\mathrm{MBD}}$ [kcal/mol]',
        fontsize=axis_fontsize,
    )
    axA.set_ylabel(
        r'$\alpha$ [$a_0^3$]',
        fontsize=axis_fontsize,
    )
    style_axis(axA)

    # --------------------------------------------------------------
    # Panel b: fraction_charges vs E_MBD
    # --------------------------------------------------------------
    for prot in protein_order:
        mask = proteins == prot
        if not np.any(mask):
            continue

        axB.scatter(
            X[mask, 0],
            X[mask, 2],
            color=protein_colors[prot],
            s=point_size,
            edgecolors='black',
            linewidths=0.5,
            zorder=3,
        )

    axB.plot(
        xs,
        zs_b,
        color='black',
        linewidth=1.8,
        linestyle='--',
        zorder=2,
    )

    if mis_mask.any():
        axB.scatter(
            X[mis_mask, 0],
            X[mis_mask, 2],
            s=outline_size,
            facecolors='none',
            edgecolors='black',
            linewidths=1.4,
            zorder=4,
        )

    axB.set_xlim(xs[0], xs[-1])
    axB.set_ylim(*padded_limits(X[:, 2]))
    axB.set_xlabel(
        r'$E_{\mathrm{MBD}}$ [kcal/mol]',
        fontsize=axis_fontsize,
    )
    axB.set_ylabel(
        r'$f_{\mathrm{charged}}$',
        fontsize=axis_fontsize,
    )
    style_axis(axB)

    # --------------------------------------------------------------
    # Panel c: signed distance to the hyperplane
    # --------------------------------------------------------------
    rng = np.random.default_rng(0)

    # Save jittered x-positions.
    strip_x = np.full(len(proteins), np.nan)

    for i, prot in enumerate(protein_order):
        mask = proteins == prot
        if not np.any(mask):
            continue

        strip_x[mask] = i + rng.uniform(
            -0.15, 0.15, size=mask.sum()
        )

        axC.scatter(
            strip_x[mask],
            signed_dist[mask],
            color=protein_colors[prot],
            s=point_size,
            edgecolors='black',
            linewidths=0.5,
            zorder=3,
        )

    if mis_mask.any():
        axC.scatter(
            strip_x[mis_mask],
            signed_dist[mis_mask],
            s=outline_size,
            facecolors='none',
            edgecolors='black',
            linewidths=1.4,
            zorder=4,
        )

    y_lower, y_upper = padded_limits(
        np.r_[signed_dist, 0.0],
        padding_fraction=0.10,
    )

    axC.axhspan(
        0, y_upper,
        color='tab:red',
        alpha=0.05,
        zorder=0,
    )
    axC.axhspan(
        y_lower, 0,
        color='tab:blue',
        alpha=0.05,
        zorder=0,
    )
    axC.axhline(
        0,
        color='black',
        linewidth=1.4,
        linestyle='--',
        zorder=2,
    )

    axC.set_xlim(-0.55, len(protein_order) - 0.45)
    axC.set_ylim(y_lower, y_upper)
    axC.set_xticks(range(len(protein_order)))
    axC.set_xticklabels(
        [pretty_names[p] for p in protein_order],
        rotation=20,
        ha='right',
        rotation_mode='anchor',
    )
    axC.set_ylabel(
        'Signed distance to\nhyperplane',
        fontsize=axis_fontsize,
    )
    style_axis(axC)

    for ax, label in (
        (axA, 'a)'),
        (axB, 'b)'),
        (axC, 'c)'),
    ):
        ax.annotate(
            label,
            xy=(0, 1),
            xycoords='axes fraction',
            xytext=(-30, 0),
            textcoords='offset points',
            fontsize=panel_fontsize,
            fontweight='bold',
            ha='right',
            va='top',
            annotation_clip=False,
        )

    # --------------------------------------------------------------
    # Shared legend
    # --------------------------------------------------------------
    protein_handles = [
        Line2D(
            [0], [0],
            marker='o',
            linestyle='none',
            markerfacecolor=protein_colors[prot],
            markeredgecolor='black',
            markeredgewidth=0.5,
            markersize=7.5,
            label=pretty_names[prot],
        )
        for prot in protein_order
    ]

    boundary_handle = Line2D(
        [0], [0],
        color='black',
        linewidth=1.8,
        linestyle='--',
        label='SVM boundary (slice)',
    )

    misclassified_handle = Line2D(
        [0], [0],
        marker='o',
        linestyle='none',
        markerfacecolor='none',
        markeredgecolor='black',
        markeredgewidth=1.4,
        markersize=10,
        label='Misclassified',
    )

    fig.legend(
        handles=protein_handles + [
            boundary_handle,
            misclassified_handle,
        ],
        loc='lower center',
        bbox_to_anchor=(0.5, 0.008),
        ncol=5,
        fontsize=legend_fontsize,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.45,
    )

    output = Path('plane_neutral.jpg')
    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output,
        format='jpg',
        transparent=True,
        bbox_inches='tight',
        pad_inches=0.06,
    )

    plt.show()
    plt.close(fig)

## NOW THE FIGURE ON VALIDATION SYSTEMS
df_new = pd.read_csv('quedsol_validation.csv')
X_new = df_new[features].to_numpy()
proteins_new = df_new['protein'].to_numpy()

pretty_new = {
    'hne': 'HNE',
    'jnk1': 'JNK1',
    'cdk8': 'CDK8',
}

colors_new = {
    'hne': '#bcbd22',
    'jnk1': '#e377c2',
    'cdk8': '#7f7f7f',
}

protein_order_new = ['hne', 'jnk1', 'cdk8']

# Signed distance to the hyperplane.
w = np.asarray(w).ravel()
signed_dist_new = (X_new @ w + b) / np.linalg.norm(w)

# ================================================================
# 2. Values for panels b and c
# ================================================================

systems = ['HNE (16)', 'JNK1 (18)', 'CDK8 (30)']
x = np.arange(len(systems))

# Panel b: error metrics
am1_bcc_mae = [0.79, 0.47, 1.18]
esp_solv_mae = [0.99, 0.46, 1.24]

am1_bcc_rmse = [0.97, 0.61, 1.44]
esp_solv_rmse = [1.07, 0.58, 1.49]

# Panel c: ranking metrics
am1_bcc_tau = [0.79, 0.70, 0.44]
esp_solv_tau = [0.79, 0.70, 0.34]

am1_bcc_rho = [0.92, 0.84, 0.61]
esp_solv_rho = [0.87, 0.87, 0.46]

method_colors = {
    'AM1-BCC': '#55A868',
    'XP-ESP': '#DD8452',
}


def padded_limits(values, padding_fraction=0.08):
    """Calculate y-limits with padding, including zero."""
    values = np.r_[np.asarray(values), 0.0]
    lower, upper = values.min(), values.max()
    span = upper - lower

    if span == 0:
        span = 1.0

    padding = padding_fraction * span
    return lower - padding, upper + padding


def draw_metric_bars(ax, am1_main, esp_main, am1_overlay, esp_overlay):
    """Draw wide metric bars and narrower hatched metric overlays."""
    bar_width = 0.30
    overlay_width = 0.12
    offset = 0.18

    # Wide bars: MAE in b; tau in c.
    ax.bar(
        x - offset,
        am1_main,
        width=bar_width,
        color=method_colors['AM1-BCC'],
        edgecolor='black',
        linewidth=0.7,
        zorder=2,
    )
    ax.bar(
        x + offset,
        esp_main,
        width=bar_width,
        color=method_colors['XP-ESP'],
        edgecolor='black',
        linewidth=0.7,
        zorder=2,
    )

    # Narrow, hatched bars: RMSE in b; rho in c.
    ax.bar(
        x - offset,
        am1_overlay,
        width=overlay_width,
        color=method_colors['AM1-BCC'],
        edgecolor='black',
        linewidth=0.7,
        linestyle='--',
        hatch='//',
        zorder=3,
    )
    ax.bar(
        x + offset,
        esp_overlay,
        width=overlay_width,
        color=method_colors['XP-ESP'],
        edgecolor='black',
        linewidth=0.7,
        linestyle='--',
        hatch='//',
        zorder=3,
    )

    ax.set_xlim(-0.48, len(systems) - 0.52)
    ax.set_xticks(x)
    ax.set_xticklabels(systems)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.grid(axis='y', linestyle=':', color='0.7', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', labelsize=11)


# ================================================================
# 3. Draw the combined figure
# ================================================================

with plt.rc_context({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
}):
    fig = plt.figure(figsize=(8.0, 6.2))

    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[0.9, 1.1],
        left=0.125,
        right=0.985,
        top=0.965,
        bottom=0.18,
        wspace=0.28,
        hspace=0.43,
    )

    axA = fig.add_subplot(gs[:, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 1])

    axis_fontsize = 12.5
    tick_fontsize = 11
    panel_fontsize = 16

    # ------------------------------------------------------------
    # Panel a: signed distances for validation systems
    # ------------------------------------------------------------
    rng = np.random.default_rng(0)

    for i, prot in enumerate(protein_order_new):
        mask = proteins_new == prot
        if not np.any(mask):
            continue

        jitter = rng.uniform(-0.15, 0.15, size=mask.sum())

        axA.scatter(
            np.full(mask.sum(), i) + jitter,
            signed_dist_new[mask],
            color=colors_new[prot],
            s=62,
            edgecolors='black',
            linewidths=0.5,
            zorder=3,
        )

    y_lower, y_upper = padded_limits(
        signed_dist_new,
        padding_fraction=0.09,
    )

    axA.axhspan(
        0, y_upper,
        color='tab:red',
        alpha=0.05,
        zorder=0,
    )
    axA.axhspan(
        y_lower, 0,
        color='tab:blue',
        alpha=0.05,
        zorder=0,
    )
    axA.axhline(
        0,
        color='black',
        linewidth=1.3,
        linestyle='--',
        zorder=2,
    )

    axA.set_xlim(-0.5, len(protein_order_new) - 0.5)
    axA.set_ylim(y_lower, y_upper)
    axA.set_xticks(range(len(protein_order_new)))
    axA.set_xticklabels(
        [pretty_new[p] for p in protein_order_new],
        fontsize=tick_fontsize,
    )
    axA.set_ylabel(
        'Signed distance to hyperplane',
        fontsize=axis_fontsize,
    )
    axA.tick_params(axis='y', labelsize=tick_fontsize)
    axA.grid(axis='y', linestyle=':', color='0.8', linewidth=0.7)
    axA.set_axisbelow(True)

    # ------------------------------------------------------------
    # Panel b: MAE and RMSE
    # ------------------------------------------------------------
    draw_metric_bars(
        axB,
        am1_main=am1_bcc_mae,
        esp_main=esp_solv_mae,
        am1_overlay=am1_bcc_rmse,
        esp_overlay=esp_solv_rmse,
    )

    axB.set_ylim(0, 1.65)
    axB.set_yticks([0, 0.5, 1.0, 1.5])
    axB.set_ylabel(
        'Error [kcal/mol]',
        fontsize=axis_fontsize,
    )

    # ------------------------------------------------------------
    # Panel c: tau and rho
    # ------------------------------------------------------------
    draw_metric_bars(
        axC,
        am1_main=am1_bcc_tau,
        esp_main=esp_solv_tau,
        am1_overlay=am1_bcc_rho,
        esp_overlay=esp_solv_rho,
    )

    axC.set_ylim(0, 1.05)
    axC.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axC.set_ylabel(
        r"Rank correlation ($\tau$)",
        fontsize=axis_fontsize,
    )
    axC.set_xlabel(
        'Protein system',
        fontsize=axis_fontsize,
    )

    for ax, label in (
        (axA, 'a)'),
        (axB, 'b)'),
        (axC, 'c)'),
    ):
        ax.annotate(
            label,
            xy=(0, 1),
            xycoords='axes fraction',
            xytext=(-30, +5),  
            textcoords='offset points',
            fontsize=panel_fontsize,
            fontweight='bold',
            ha='right',
            va='top',
            annotation_clip=False,
        )

    method_am1 = Patch(
        facecolor=method_colors['AM1-BCC'],
        edgecolor='black',
        label='AM1-BCC',
    )
    method_esp = Patch(
        facecolor=method_colors['XP-ESP'],
        edgecolor='black',
        label='XP-ESP',
    )
    wide_bar = Patch(
        facecolor='0.75',
        edgecolor='black',
        label=r'Wide: MAE (b), $\tau$ (c)',
    )
    narrow_bar = Patch(
        facecolor='white',
        edgecolor='black',
        hatch='//',
        linestyle='--',
        label=r'Hatched: RMSE (b), $\rho$ (c)',
    )

    fig.legend(
        handles=[method_am1, wide_bar, method_esp, narrow_bar],
        loc='lower center',
        bbox_to_anchor=(0.55, 0.015),
        ncol=2,
        frameon=False,
        fontsize=10.5,
        columnspacing=1.7,
        handletextpad=0.6,
    )

    output = Path('plane_validation.jpg')
    output.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output,
        format='jpg',
        transparent=True,
        bbox_inches='tight',
        pad_inches=0.06,
    )

    plt.show()
    plt.close(fig)

# Numerical summary
for prot in protein_order_new:
    mask = proteins_new == prot
    n_pos = int((signed_dist_new[mask] > 0).sum())
    n_neg = int((signed_dist_new[mask] < 0).sum())

    print(
        f"{pretty_new[prot]:>6s}: {mask.sum()} ligands  "
        f"| class 1 side (d>0): {n_pos}  "
        f"| class 0 side (d<0): {n_neg}"
    )

# TNSK2
data_tnks2 = pd.read_csv('quedsol_tnks2.csv')

feature_cols = ['mbd', 'alpha', 'fraction_charges']

# Remove rows that cannot be plotted/classified because of missing features
data_tnks2 = data_tnks2.dropna(subset=feature_cols).copy()

X_tnks2 = data_tnks2[feature_cols].to_numpy(dtype=float)

# Signed distance for TNKS2 points
signed_dist = (X @ w + b) / np.linalg.norm(w)
signed_dist_tnks2 = (X_tnks2 @ w + b) / np.linalg.norm(w)

class_colors = {
    0: '#1f77b4',   # blue
    1: '#d62728',   # red
}

class_labels = {
    0: 'Class 0',
    1: 'Class 1',
}

tnks2_color = '#404040'

# Keep the boundary projection based on the original training data.
alpha_mean = X[:, 1].mean()
fc_mean = X[:, 2].mean()

# Extend the boundary line over both the original systems and TNKS2.
x_values_all = np.concatenate([X[:, 0], X_tnks2[:, 0]])
x_min, x_max = x_values_all.min(), x_values_all.max()
x_pad = 0.05 * (x_max - x_min)
xs = np.linspace(x_min - x_pad, x_max + x_pad, 200)

# a) alpha vs E_MBD at fraction_charges = fc_mean
ys_a = -(w[0] * xs + w[2] * fc_mean + b) / w[1]

# b) fraction_charges vs E_MBD at alpha = alpha_mean
zs_b = -(w[0] * xs + w[1] * alpha_mean + b) / w[2]

fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))


# ---- Panel a): alpha vs E_MBD ----
axA = axes[0]

for class_id in [0, 1]:
    m = y == class_id

    if np.any(m):
        axA.scatter(
            X[m, 0],
            X[m, 1],
            c=class_colors[class_id],
            s=70,
            edgecolors='black',
            linewidths=0.5,
            label=class_labels[class_id],
            zorder=3,
        )

axA.scatter(
    X_tnks2[:, 0],
    X_tnks2[:, 1],
    c=tnks2_color,
    marker='D',
    s=80,
    edgecolors='black',
    linewidths=0.6,
    label='TNKS2',
    zorder=4,
)

axA.plot(
    xs,
    ys_a,
    color='k',
    lw=1.5,
    ls='--',
    label='SVM boundary (proj.)',
    zorder=2,
)

axA.set_xlabel(r'$E_{MBD}$ [kcal/mol]', fontsize=18)
axA.set_ylabel(r'$\alpha$ [$a_0^3$]', fontsize=18)
axA.tick_params(axis='both', labelsize=16)
axA.legend(fontsize=12, loc='best', frameon=True)


# ---- Panel b): fraction_charges vs E_MBD ----
axB = axes[1]

for class_id in [0, 1]:
    m = y == class_id

    if np.any(m):
        axB.scatter(
            X[m, 0],
            X[m, 2],
            c=class_colors[class_id],
            s=70,
            edgecolors='black',
            linewidths=0.5,
            label=class_labels[class_id],
            zorder=3,
        )

axB.scatter(
    X_tnks2[:, 0],
    X_tnks2[:, 2],
    c=tnks2_color,
    marker='D',
    s=80,
    edgecolors='black',
    linewidths=0.6,
    label='TNKS2',
    zorder=4,
)

axB.plot(
    xs,
    zs_b,
    color='k',
    lw=1.5,
    ls='--',
    label='SVM boundary (proj.)',
    zorder=2,
)

axB.set_xlabel(r'$E_{MBD}$ [kcal/mol]', fontsize=18)
axB.set_ylabel(r'$f_{\mathrm{charged}}$', fontsize=18)
axB.tick_params(axis='both', labelsize=16)
axB.legend(fontsize=12, loc='best', frameon=True)


# ---- Panel c): signed-distance strip plot ----
axC = axes[2]
rng = np.random.default_rng(0)

# Plot original training systems grouped only by class.
for class_id, xpos in zip([0, 1], [0, 1]):
    m = y == class_id

    if np.any(m):
        jitter = rng.uniform(-0.15, 0.15, size=m.sum())

        axC.scatter(
            np.full(m.sum(), xpos) + jitter,
            signed_dist[m],
            c=class_colors[class_id],
            s=70,
            edgecolors='black',
            linewidths=0.5,
            label=class_labels[class_id],
            zorder=3,
        )

tnks2_jitter = rng.uniform(-0.15, 0.15, size=len(X_tnks2))

axC.scatter(
    np.full(len(X_tnks2), 2) + tnks2_jitter,
    signed_dist_tnks2,
    c=tnks2_color,
    marker='D',
    s=80,
    edgecolors='black',
    linewidths=0.6,
    label='TNKS2',
    zorder=4,
)

axC.axhline(0.0, color='k', lw=1.2, ls='--', zorder=2)

axC.set_xticks([0, 1, 2])
axC.set_xticklabels(
    ['Class 0', 'Class 1', 'TNKS2'],
    fontsize=16,
)

axC.set_ylabel('Signed distance to hyperplane', fontsize=18)
axC.tick_params(axis='y', labelsize=16)

ymin, ymax = axC.get_ylim()
axC.axhspan(0, ymax, color='tab:red', alpha=0.05, zorder=1)
axC.axhspan(ymin, 0, color='tab:blue', alpha=0.05, zorder=1)
axC.set_ylim(ymin, ymax)

axC.legend(fontsize=12, loc='best', frameon=True)


for ax, label in zip(axes, ('a)', 'b)', 'c)')):
    ax.annotate(
        label,
        xy=(0, 1),
        xycoords='axes fraction',
        xytext=(-45, 0),
        textcoords='offset points',
        fontsize=20,
        fontweight='bold',
        ha='right',
        va='top',
        annotation_clip=False,
    )

plt.tight_layout()

plt.savefig(
    'plane_tnks2.png',
    format='png',
    bbox_inches='tight',
    pad_inches=0.05,
)

plt.show()


# correlation distance-delta rho
new_data = pd.read_csv('quedsol_neutral.csv')

df = new_data[new_data['protein'].isin(group_A | group_B)].copy()
df['label'] = df['protein'].isin(group_B).astype(int)

features = ['mbd', 'alpha', 'fraction_charges']
X = df[features].values
group_A_list = ['hif2a', 'pde2', 'P38']
group_B_list = ['pfkfb3', 'cdk2', 'tyk', 'frag_liga']
protein_order = group_A_list + group_B_list

signed_dist = (X @ w + b) / np.linalg.norm(w)
pred = pipe.predict(X)
mis_mask = pred != y
proteins = df['protein'].values
# One row per observation
distance_df = pd.DataFrame({
    'protein': proteins,
    'signed_distance_to_plane': signed_dist,
    'distance_to_plane': np.abs(signed_dist),
})

# Summary statistics per system/protein
distance_summary = (
    distance_df
    .groupby('protein', sort=False)
    .agg(
        n_observations=('distance_to_plane', 'size'),
        mean_distance_to_plane=('distance_to_plane', 'mean'),
        median_distance_to_plane=('distance_to_plane', 'median'),
        mean_signed_distance=('signed_distance_to_plane', 'mean'),
        median_signed_distance=('signed_distance_to_plane', 'median'),
    )
    .reindex(protein_order)  # preserve your desired display order
    .reset_index()
)

# Add publication-friendly names
distance_summary.insert(
    1,
    'system',
    distance_summary['protein'].map(pretty_names)
)

# Round numerical columns for display
distance_summary = distance_summary.round(4)

df_new = pd.read_csv('quedsol_validation.csv')
X_new = df_new[features].to_numpy(dtype=float)
proteins_new = df_new['protein'].to_numpy()

# IMPORTANT:
# X_new must be in exactly the same feature space as X used to fit w and b.
# If X was scaled/transformed before calculating w and b, apply the same
# transformation here before computing signed_dist_new.

signed_dist_new = (X_new @ w + b) / np.linalg.norm(w)

# ============================================================
# Create per-ligand distance dataset for new proteins
# ============================================================

distance_new_df = pd.DataFrame({
    'protein': proteins_new,
    'ligand': df_new['ligand'].to_numpy(),
    'signed_distance_to_plane': signed_dist_new,
    'distance_to_plane': np.abs(signed_dist_new),
})

# Optional: retain the original feature values in the output
distance_new_df = pd.concat(
    [
        distance_new_df.reset_index(drop=True),
        df_new[features].reset_index(drop=True),
    ],
    axis=1,
)

# ============================================================
# Combine old and new systems, then summarise by protein
# ============================================================

# Existing systems: `proteins` and `signed_dist` were calculated previously
distance_old_df = pd.DataFrame({
    'protein': proteins,
    'signed_distance_to_plane': signed_dist,
    'distance_to_plane': np.abs(signed_dist),
})

# Full ligand-level dataset: original + new systems
distance_all_df = pd.concat(
    [distance_old_df, distance_new_df],
    ignore_index=True,
    sort=False,
)

pretty_all = {
    **pretty_names,
    'hne': 'HNE',
    'jnk1': 'JNK1',
    'cdk8': 'CDK8',
}

protein_order_all = [
    'hif2a', 'pde2', 'P38',
    'pfkfb3', 'cdk2', 'tyk', 'frag_liga',
    'hne', 'jnk1', 'cdk8',
]

# One row per protein/system
distance_summary_all = (
    distance_all_df
    .groupby('protein', sort=False)
    .agg(
        n_observations=('distance_to_plane', 'size'),
        mean_distance_to_plane=('distance_to_plane', 'mean'),
        median_distance_to_plane=('distance_to_plane', 'median'),
        mean_signed_distance=('signed_distance_to_plane', 'mean'),
        median_signed_distance=('signed_distance_to_plane', 'median'),
        min_signed_distance=('signed_distance_to_plane', 'min'),
        max_signed_distance=('signed_distance_to_plane', 'max'),
    )
    .reindex(protein_order_all)
    .reset_index()
)

distance_summary_all.insert(
    1,
    'system',
    distance_summary_all['protein'].map(pretty_all),
)

distance_summary_all = distance_summary_all.round(4)

print(distance_summary_all)

# Now the rho gap
rhos_semi_order = np.array([0.41, 0.00, 0.45, 0.78, 0.48, 0.84, 0.94, 0.92, 0.84, 0.61])
rhos_solv_order = np.array([0.60, 0.28, 0.55, 0.74, 0.12, 0.72, 0.84, 0.87, 0.87, 0.46])
from matplotlib.lines import Line2D

# Match the rho arrays to these systems in this exact order
rho_order = [
    'hif2a', 'pde2', 'P38',
    'pfkfb3', 'cdk2', 'tyk', 'frag_liga',
    'hne', 'jnk1', 'cdk8'
]

plot_df = (
    distance_summary_all
    .set_index('protein')
    .reindex(rho_order)
    .reset_index()
    .copy()
)

plot_df['rho_gap'] = rhos_semi_order - rhos_solv_order
plot_df['label'] = plot_df['protein'].map(pretty_all)

initial_systems = ['hif2a', 'P38', 'pde2', 'pfkfb3', 'frag_liga', 'tyk', 'cdk2']
validation_systems = ['hne', 'jnk1', 'cdk8']

fig, ax = plt.subplots(figsize=(7.2, 5.6))

# Set limits first, so the background spans cover the full plotting area
x = plot_df['mean_signed_distance']
y = plot_df['rho_gap']

x_pad = 0.10 * max(x.max() - x.min(), 0.1)
y_pad = 0.18 * max(y.max() - y.min(), 0.05)

ax.set_xlim(x.min() - x_pad, x.max() + x_pad)
ax.set_ylim(y.min() - y_pad, y.max() + y_pad)

# Subtle coloured background: red for positive rho gap, blue for negative
ax.axhspan(0, ax.get_ylim()[1], color='tab:red', alpha=0.06, zorder=0)
ax.axhspan(ax.get_ylim()[0], 0, color='tab:blue', alpha=0.06, zorder=0)

# Reference lines
ax.axhline(0, color='black', lw=1.0, ls='--', alpha=0.75, zorder=1)
ax.axvline(0, color='black', lw=1.0, ls='--', alpha=0.75, zorder=1)

# Initial systems: circles
initial_df = plot_df[plot_df['protein'].isin(initial_systems)]
ax.scatter(
    initial_df['mean_signed_distance'],
    initial_df['rho_gap'],
    s=90,
    marker='o',
    color='#1f77b4',
    edgecolor='black',
    linewidth=0.6,
    zorder=3,
)

# Validation systems: diamonds
validation_df = plot_df[plot_df['protein'].isin(validation_systems)]
ax.scatter(
    validation_df['mean_signed_distance'],
    validation_df['rho_gap'],
    s=100,
    marker='D',
    color='#2ca02c',
    edgecolor='black',
    linewidth=0.6,
    zorder=3,
)

# Labels
for _, row in plot_df.iterrows():
    ax.annotate(
        row['label'],
        xy=(row['mean_signed_distance'], row['rho_gap']),
        xytext=(5, 5),
        textcoords='offset points',
        fontsize=12,
        zorder=4,
    )

ax.set_xlabel('Mean signed distance to SVM hyperplane', fontsize=16)
ax.set_ylabel(
    r'$\rho_{\mathrm{AM1-BCC}} - \rho_{\mathrm{XP-ESP}}$',
    fontsize=16,
)

ax.tick_params(axis='both', labelsize=14)
ax.grid(alpha=0.18, zorder=0)
ax.set_axisbelow(True)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Legend
legend_handles = [
    Line2D(
        [0], [0],
        marker='o',
        color='white',
        label='Initial systems',
        markerfacecolor='#1f77b4',
        markeredgecolor='black',
        markersize=9,
    ),
    Line2D(
        [0], [0],
        marker='D',
        color='white',
        label='Validation systems',
        markerfacecolor='#2ca02c',
        markeredgecolor='black',
        markersize=9,
    ),
]

ax.legend(
    handles=legend_handles,
    loc='best',
    frameon=True,
    framealpha=0.95,
    fontsize=14,
)

plt.tight_layout()
plt.savefig(
    'rho_gap_vs_signed_distance.jpg',
    format='jpg',
    bbox_inches='tight',
    pad_inches=0.05,
)
plt.show()

from scipy.stats import pearsonr
r = pearsonr(distance_summary_all['mean_signed_distance'], rhos_semi_order - rhos_solv_order)
print(f'Pearson correlation coefficient: {r}')