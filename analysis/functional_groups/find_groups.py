from rdkit import Chem
from rdkit.Chem import Draw, rdDepictor
from IPython.display import SVG, display
import csv
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
functional_group_smarts = {
    "Carboxylic acid": "[CX3](=[OX1])[OX2H1]",
    "Ester": "[CX3](=[OX1])[OX2][#6]",
    "Amide": "[NX3][CX3](=[OX1])",
    "Alcohol": "[CX4][OX2H1]",
    "Phenol": "[c][OX2H1]",
    "Primary amine": "[NX3;H2;!$([N]-[C,S,P]=[O,S])][#6]",
    "Secondary amine": "[NX3;H1;!$([N]-[C,S,P]=[O,S])]([#6])[#6]",
    "Tertiary amine": "[NX3;H0;!$([N]-[C,S,P]=[O,S])]([#6])([#6])[#6]",
    "Nitrile": "[CX2]#[NX1]",
    "Sulfonamide": "[SX4](=[OX1])(=[OX1])[NX3]",
    "Sulfone": "[#6][SX4](=[OX1])(=[OX1])[#6]",
    "Sulfoxide": "[#6][SX3](=[OX1])[#6]",
    "Ether": "[OX2;H0]([#6;!$(C=O)])[#6;!$(C=O)]",
    "Ketone": "[#6][CX3](=[OX1])[#6]",
    "Aldehyde": "[CX3H1](=[OX1])[#6]",
    "Halogen": "[F,Cl,Br,I]",
    "Thiol": "[#6][SX2H1]",
    "Tetrazole": "c1[n,nH][n,nH][n,nH][n,nH]1",
    "Methyl": "[CX4H3]",
}

patterns = {}
for group_name, smarts in functional_group_smarts.items():
    pattern = Chem.MolFromSmarts(smarts)
    if pattern is None:
        raise ValueError(f"Invalid SMARTS for {group_name}: {smarts}")
    patterns[group_name] = pattern


def identify_functional_groups(mol, patterns):
    """Return group names, highlighted atom indices, and individual matches."""
    detected_groups = []
    highlight_atoms = set()
    group_matches = []

    for group_name, pattern in patterns.items():
        matches = mol.GetSubstructMatches(pattern)

        if matches:
            detected_groups.append(group_name)

        for occurrence_number, match in enumerate(matches, start=1):
            highlight_atoms.update(match)
            group_matches.append({
                "functional_group": group_name,
                "occurrence": occurrence_number,
                "atom_indices": list(match),
            })

    return detected_groups, sorted(highlight_atoms), group_matches

# ------------------------------------------------------------
# Read the multi-molecule SDF file and prepare CSV records
# ------------------------------------------------------------
sdf_file = "../example_rbfe/ligands_hif2a.sdf"
csv_file = "functional_groups_hif2a.csv"

supplier = Chem.SDMolSupplier(sdf_file, removeHs=False)

molecules = []
legends = []
highlight_atom_lists = []
csv_rows = []

for molecule_number, mol in enumerate(supplier, start=1):

    if mol is None:
        print(f"Molecule {molecule_number}: could not be read and was skipped.")
        continue

    # Obtain molecule name from the SDF title field
    compound_name = (
        mol.GetProp("_Name").strip()
        if mol.HasProp("_Name") and mol.GetProp("_Name").strip()
        else f"Compound {molecule_number}"
    )

    # Detect functional groups
    detected_groups, highlight_atoms, group_matches = identify_functional_groups(
        mol,
        patterns
    )

    # --------------------------------------------------------
    # Create one CSV row for every functional-group occurrence
    # --------------------------------------------------------
    for group_match in group_matches:
        atom_indices = group_match["atom_indices"]

        atom_symbols = [
            mol.GetAtomWithIdx(atom_index).GetSymbol()
            for atom_index in atom_indices
        ]

        csv_rows.append({
            "molecule_number": molecule_number,
            "molecule_name": compound_name,
            "functional_group": group_match["functional_group"],
            "occurrence_in_molecule": group_match["occurrence"],
            "atom_indices": "; ".join(map(str, atom_indices)),
            "atom_symbols": "; ".join(atom_symbols)
        })

    # Text shown below each molecule in the grid
    groups_text = (
        ", ".join(detected_groups)
        if detected_groups
        else "No matched functional groups"
    )

    legend_text = f"{groups_text}\n{compound_name}"

    molecules.append(mol)
    legends.append(legend_text)
    highlight_atom_lists.append(highlight_atoms)

# ------------------------------------------------------------
# Save functional-group assignments to CSV
# ------------------------------------------------------------
csv_columns = [
    "molecule_number",
    "molecule_name",
    "functional_group",
    "occurrence_in_molecule",
    "atom_indices",
    "atom_symbols"
]

with open(csv_file, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=csv_columns)
    writer.writeheader()
    writer.writerows(csv_rows)

print(f"\nCSV file saved: {csv_file}")
print(f"Functional-group matches written: {len(csv_rows)}")