import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
ddg = pd.read_csv('ddG.csv')
colors = {
    'hif2a':     '#1f77b4',
    'p38':       '#17becf',
    'pde2':      '#2ca02c',
    'pfkfb3':    '#d62728',
    'cdk2':      '#ff7f0e',
    'tyk':       '#9467bd',
    'tyk2':      '#9467bd',
    'frag_liga': '#8c564b',
    'hne':       '#bcbd22',
    'jnk1':      '#e377c2',
    'cdk8':      '#7f7f7f',
    'cmet':      '#a55194',
    'mcl1':      '#393b79',
    'shp2':      '#b15928',
    'tnks2':     '#006d2c',
}

matched = ddg[['protein', 'ddG_xpesp', 'ddG_am1bcc']].dropna().copy()
matched['protein'] = matched['protein'].str.lower()
proteins = matched['protein'].unique()

rng = np.random.default_rng(0)

plt.figure(figsize=(max(12, len(proteins) * 0.9), 6))

for x, prot in enumerate(proteins):
    data = matched[matched['protein'] == prot]
    charge_effect = data['ddG_xpesp'] - data['ddG_am1bcc']
    jitter = rng.uniform(-0.2, 0.2, size=len(data))

    plt.scatter(
        x + jitter,
        charge_effect,
        color=colors[prot],
        alpha=0.7,
        s=35
    )

plt.axhline(0, color='black', linestyle='--', linewidth=1)

labels = []
for prot in proteins:
    name = r'HIF2$\alpha$' if prot == 'hif2a' else (
        'frag_liga' if prot == 'frag_liga' else prot.upper()
    )
    n = (matched['protein'] == prot).sum()
    labels.append(f'{name} ({n})')

plt.xticks(range(len(proteins)), labels, rotation=45, ha='right', fontsize=13)
plt.yticks(fontsize=13)
plt.xlabel('Protein system', fontsize=16)
plt.ylabel('ΔΔG(XP-ESP) − ΔΔG(AM1-BCC) [kcal/mol]', fontsize=15)

plt.tight_layout()
plt.savefig(
    'figures/rbfe_by_protein.jpg',
    format='jpg',
    bbox_inches='tight',
    pad_inches=0.08,
    facecolor='white',
    dpi=300
)
plt.show()

matched = ddg[['protein', 'ddG_xpesp', 'ddG_am1bcc']].dropna().copy()
matched['abs_change'] = (
    matched['ddG_xpesp'] - matched['ddG_am1bcc']
).abs()

table = matched.groupby('protein').agg(
    n_transformations=('abs_change', 'size'),
    median_abs_change=('abs_change', 'median'),
    p90_abs_change=('abs_change', lambda x: x.quantile(0.90)),
    n_over_1_kcal=('abs_change', lambda x: (x > 1).sum())
)

table.loc['All proteins'] = [
    len(matched),
    matched['abs_change'].median(),
    matched['abs_change'].quantile(0.90),
    (matched['abs_change'] > 1).sum()
]

print(table.round(2).to_string())