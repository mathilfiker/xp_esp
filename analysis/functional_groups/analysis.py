from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, chi2_contingency
from statsmodels.stats.multitest import multipletests

# Define the two molecular classes
class_a = {"hif2a", "p38", "pde2"}
class_b = {"cdk2", "pfkfb3", "tyk", "frag_liga"}

# Read all matching CSV files
tables = []

for file in Path(".").glob("functional_groups_*.csv"):
    target = file.stem.replace("functional_groups_", "")

    if target not in class_a | class_b:
        continue

    df = pd.read_csv(file, usecols=["molecule_number", "functional_group"])
    df["target"] = target
    df["class"] = "A" if target in class_a else "B"
    tables.append(df)

data = pd.concat(tables, ignore_index=True)

# A molecule can contain a functional group more than once.
# For enrichment, count it only once per molecule.
data["molecule_id"] = data["target"] + "_" + data["molecule_number"].astype(str)

presence = (
    data[["molecule_id", "class", "functional_group"]]
    .drop_duplicates()
)

# Molecule-by-functional-group binary matrix: 1 = group is present in molecule
matrix = (
    presence.assign(present=1)
    .pivot(index="molecule_id", columns="functional_group", values="present")
    .fillna(0)
)

classes = (
    presence.drop_duplicates("molecule_id")
    .set_index("molecule_id")["class"]
    .reindex(matrix.index)
)

is_class_a = (classes == "A").to_numpy()
X = matrix.to_numpy()
functional_groups = matrix.columns

n_a = is_class_a.sum()
n_b = 63

# Overall compositional difference: permutation test at molecule level
def composition_statistic(group_a_mask):
    table = np.vstack([
        X[group_a_mask].sum(axis=0),
        X[~group_a_mask].sum(axis=0)
    ])
    return chi2_contingency(table, correction=False).statistic

observed_stat = composition_statistic(is_class_a)

rng = np.random.default_rng(42)
n_permutations = 10000

permuted_stats = np.array([
    composition_statistic(rng.permutation(is_class_a))
    for _ in range(n_permutations)
])

overall_p = (1 + (permuted_stats >= observed_stat).sum()) / (n_permutations + 1)

# Per-functional-group enrichment tests
results = []

for group in functional_groups:
    a_present = int(((presence["class"] == "A") &
                     (presence["functional_group"] == group)).sum())
    b_present = int(((presence["class"] == "B") &
                     (presence["functional_group"] == group)).sum())

    table = [[a_present, n_a - a_present],
             [b_present, n_b - b_present]]

    odds_ratio, p_value = fisher_exact(table, alternative="two-sided")

    prevalence_a = a_present / n_a
    prevalence_b = b_present / n_b

    enriched_in = (
        "Class A" if prevalence_a > prevalence_b
        else "Class B" if prevalence_b > prevalence_a
        else "Neither"
    )

    results.append([
        group, a_present, b_present,
        prevalence_a, prevalence_b,
        odds_ratio, p_value, enriched_in
    ])

results = pd.DataFrame(
    results,
    columns=[
        "functional_group",
        "molecules_with_group_class_A",
        "molecules_with_group_class_B",
        "prevalence_class_A",
        "prevalence_class_B",
        "odds_ratio",
        "p_value",
        "enriched_in"
    ]
)

# Correct all individual tests for multiple comparisons
results["fdr_q_value"] = multipletests(
    results["p_value"], method="fdr_bh"
)[1]

results["significant"] = results["fdr_q_value"] < 0.05

results = results.sort_values(
    ["significant", "fdr_q_value", "p_value"],
    ascending=[False, True, True]
)

results.to_csv("functional_group_enrichment.csv", index=False)

print(f"Molecules in Class A (hif2a, p38, pde2): {n_a}")
print(f"Molecules in Class B (cdk2, frag_liga, pfkfb3, tyk): {n_b}")
print(f"Overall compositional-difference p-value: {overall_p:.5f}")
print("\nSignificantly enriched functional groups:")
print(results[results["significant"]].to_string(index=False))

print('Halogen')
group = "Halogen"

# Unique molecules containing this functional group, by target
with_group = (
    data.loc[data["functional_group"].eq(group),
             ["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("molecules_with_group")
)

# Total unique molecules available for each target
total_molecules = (
    data[["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("total_molecules")
)

summary = (
    pd.concat([with_group, total_molecules], axis=1)
    .fillna({"molecules_with_group": 0})
)

summary["molecules_with_group"] = summary["molecules_with_group"].astype(int)
summary["prevalence"] = (
    summary["molecules_with_group"] / summary["total_molecules"]
)

print(summary.sort_values("prevalence", ascending=False))

print("amide")
group = "Amide"

# Unique molecules containing this functional group, by target
with_group = (
    data.loc[data["functional_group"].eq(group),
             ["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("molecules_with_group")
)

# Total unique molecules available for each target
total_molecules = (
    data[["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("total_molecules")
)

summary = (
    pd.concat([with_group, total_molecules], axis=1)
    .fillna({"molecules_with_group": 0})
)

summary["molecules_with_group"] = summary["molecules_with_group"].astype(int)
summary["prevalence"] = (
    summary["molecules_with_group"] / summary["total_molecules"]
)

print(summary.sort_values("prevalence", ascending=False))

print("Alcohol")
group = "Alcohol"

# Unique molecules containing this functional group, by target
with_group = (
    data.loc[data["functional_group"].eq(group),
             ["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("molecules_with_group")
)

# Total unique molecules available for each target
total_molecules = (
    data[["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("total_molecules")
)

summary = (
    pd.concat([with_group, total_molecules], axis=1)
    .fillna({"molecules_with_group": 0})
)

summary["molecules_with_group"] = summary["molecules_with_group"].astype(int)
summary["prevalence"] = (
    summary["molecules_with_group"] / summary["total_molecules"]
)

print(summary.sort_values("prevalence", ascending=False))

print("Secondary Amine")
group = "Secondary amine"

# Unique molecules containing this functional group, by target
with_group = (
    data.loc[data["functional_group"].eq(group),
             ["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("molecules_with_group")
)

# Total unique molecules available for each target
total_molecules = (
    data[["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("total_molecules")
)

summary = (
    pd.concat([with_group, total_molecules], axis=1)
    .fillna({"molecules_with_group": 0})
)

summary["molecules_with_group"] = summary["molecules_with_group"].astype(int)
summary["prevalence"] = (
    summary["molecules_with_group"] / summary["total_molecules"]
)

print(summary.sort_values("prevalence", ascending=False))

print("Amide")
group = "Amide"

# Unique molecules containing this functional group, by target
with_group = (
    data.loc[data["functional_group"].eq(group),
             ["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("molecules_with_group")
)

# Total unique molecules available for each target
total_molecules = (
    data[["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("total_molecules")
)

summary = (
    pd.concat([with_group, total_molecules], axis=1)
    .fillna({"molecules_with_group": 0})
)

summary["molecules_with_group"] = summary["molecules_with_group"].astype(int)
summary["prevalence"] = (
    summary["molecules_with_group"] / summary["total_molecules"]
)

print(summary.sort_values("prevalence", ascending=False))


print("Ether")
group = "Ether"

# Unique molecules containing this functional group, by target
with_group = (
    data.loc[data["functional_group"].eq(group),
             ["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("molecules_with_group")
)

# Total unique molecules available for each target
total_molecules = (
    data[["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("total_molecules")
)

summary = (
    pd.concat([with_group, total_molecules], axis=1)
    .fillna({"molecules_with_group": 0})
)

summary["molecules_with_group"] = summary["molecules_with_group"].astype(int)
summary["prevalence"] = (
    summary["molecules_with_group"] / summary["total_molecules"]
)

print(summary.sort_values("prevalence", ascending=False))

print("Nitrile")
group = "Nitrile"

# Unique molecules containing this functional group, by target
with_group = (
    data.loc[data["functional_group"].eq(group),
             ["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("molecules_with_group")
)

# Total unique molecules available for each target
total_molecules = (
    data[["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("total_molecules")
)

summary = (
    pd.concat([with_group, total_molecules], axis=1)
    .fillna({"molecules_with_group": 0})
)

summary["molecules_with_group"] = summary["molecules_with_group"].astype(int)
summary["prevalence"] = (
    summary["molecules_with_group"] / summary["total_molecules"]
)

print(summary.sort_values("prevalence", ascending=False))

print("Tertiary amine")
group = "Tertiary amine"

# Unique molecules containing this functional group, by target
with_group = (
    data.loc[data["functional_group"].eq(group),
             ["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("molecules_with_group")
)

# Total unique molecules available for each target
total_molecules = (
    data[["target", "molecule_number"]]
    .drop_duplicates()
    .groupby("target")["molecule_number"]
    .nunique()
    .rename("total_molecules")
)

summary = (
    pd.concat([with_group, total_molecules], axis=1)
    .fillna({"molecules_with_group": 0})
)

summary["molecules_with_group"] = summary["molecules_with_group"].astype(int)
summary["prevalence"] = (
    summary["molecules_with_group"] / summary["total_molecules"]
)

print(summary.sort_values("prevalence", ascending=False))