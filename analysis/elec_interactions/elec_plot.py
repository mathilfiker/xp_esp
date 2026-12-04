import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

data_elec = pd.read_csv('pockets.csv')
fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
data_elec['el_gas'].plot(
    kind='kde',
    ax=ax,
    label='X-ESP',
    linewidth=2
)

data_elec['el_solv'].plot(
    kind='kde',
    ax=ax,
    label='XP-ESP',
    linewidth=2
)

data_elec['el_semi'].plot(
    kind='kde',
    ax=ax,
    label='AM1-BCC',
    linewidth=2
)

ax.set_xlabel('Electrostatic interaction energy [kcal/mol]', fontsize=16)
ax.set_ylabel('Density', fontsize=16)

ax.legend(
    loc='best',
    frameon=True,
    fontsize=14
)

ax.tick_params(axis='both', labelsize=14)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.tight_layout()

fig.savefig(
    'elec_int.jpg',
    format='jpg',
    bbox_inches='tight',
    pad_inches=0.05
)

plt.show()

prot = ['cmet','cdk2', 'frag_liga', 'hif2a','P38', 'pfkfb3', 'pde2', 'tyk']
for pr in prot:
    sub = data_elec[data_elec['protein']==pr]
    print(f'Protein: {pr}')
    print(f'Avg interaction X-ESP: {np.mean(sub['el_gas'])}, std: {np.std(sub['el_gas'])}, max: {max(abs(sub['el_gas']))}')
    print(f'Avg interaction XP-ESP: {np.mean(sub['el_solv'])}, std: {np.std(sub['el_solv'])}, max: {max(abs(sub['el_solv']))}')
    print(f'Avg interaction AM1-BCC: {np.mean(sub['el_semi'])}, std: {np.std(sub['el_semi'])}, max: {max(abs(sub['el_semi']))}')
