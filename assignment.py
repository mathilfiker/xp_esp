"""
assignment.py

Workflow:
    1. Reads protein .pdb and ligands .sdf files.
    2. Computes descriptors (QUEDSol + pocket ionicity) per each ligand-protein couple.
    3. Applies the SVM classifier to the new data.
    4. Recommends which charge set to use according to the mean distance from the hyperplane.

Usage:
    python3 assignment.py --protein protein.pdb --ligands ligands.sdf

Example: For a quick test, run
    python3 assignment.py --protein analysis/example_rbfe/hif2a.pdb --ligands analysis/example_rbfe/ligands_hif2a.sdf

If available, running on GPU is recommended
"""
import MDAnalysis as mda
import numpy as np
import pandas as pd
from ase import Atoms
from mace.calculators import MACECalculator
from MDAnalysis.lib.distances import capped_distance
from rdkit import Chem
from rdkit.Chem import AllChem
import joblib
import torch
import argparse
import warnings

warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser()
parser.add_argument("--protein", required=True, help="Path to the protein .pdb file")
parser.add_argument("--ligands", required=True, help="Path to the ligand .sdf file")
args = parser.parse_args()

PROTEIN_PDB = args.protein
LIGANDS_SDF = args.ligands
MODEL_DIR = "models"
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == 'cpu':
    print('CUDA not available - falling back to CPU. MACE inference will be significantly slower.')

def fraction_charged_residues(mol, protein, cutoff=5.0):
    hydrophobic = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "GLY"}
    polar = {"SER", "THR", "ASN", "GLN", "TYR", "CYS", "CYX"}
    charged = {
        "ASP", "ASH", "GLU", "GLH", "LYS", "LYN", "ARG",
        "HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP",
    }
    classified = hydrophobic | polar | charged

    pairs = capped_distance(
        mol.GetConformer().GetPositions(),
        protein.positions,
        max_cutoff=cutoff,
        box=None,
        return_distances=False,
    )

    # Count each residue once, even if several of its atoms are within cutoff.
    pocket = {protein[int(i)].residue for i in pairs[:, 1]}
    names = [res.resname.upper() for res in pocket]
    total = sum(name in classified for name in names)

    return sum(name in charged for name in names) / total if total else np.nan


u = mda.Universe(PROTEIN_PDB)
protein = u.select_atoms("protein")
ligands = Chem.SDMolSupplier(LIGANDS_SDF, removeHs=False)
calculator_alpha = MACECalculator(
    model_paths=f"{MODEL_DIR}/pol_nodelta_70.model",
    device=device,
    default_dtype="float32",
)
calculator_mbd = MACECalculator(
    model_paths=f"{MODEL_DIR}/mbd_nodelta_70.model",
    device=device,
    default_dtype="float32",
)

params = AllChem.ETKDGv3()
params.randomSeed = 42
params.pruneRmsThresh = 0.2
params.numThreads = 0

rows = []

for idx, mol in enumerate(ligands):
    if mol is None:
        print(f"Skipping unreadable SDF entry {idx}")
        continue

    name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
    name = name or f"mol_{idx}"
    print(f'Processing molecule: {name}')
    # Phosphorus filter (element not available on QUEDSol).
    if any(atom.GetAtomicNum() == 15 for atom in mol.GetAtoms()):
        print(f"Skipping {name}: contains phosphorus")
        continue

    f_charges = fraction_charged_residues(mol, protein)
    if np.isnan(f_charges):
        print(f"{name}: no classified pocket residues; leaving f_charges blank")

    mol = Chem.AddHs(mol)
    conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=200, params=params)
    if len(conf_ids) == 0:
        print(f"Skipping {name}: no conformers generated")
        continue

    if not AllChem.MMFFHasAllMoleculeParams(mol):
        print(f"Skipping {name}: missing MMFF parameters")
        continue

    AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0)

    atomic_numbers = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
    alpha, mbd = [], []

    for conf_id in conf_ids:
        atoms = Atoms(
            numbers=atomic_numbers,
            positions=mol.GetConformer(conf_id).GetPositions(),
        )

        atoms.calc = calculator_alpha
        alpha.append(atoms.get_potential_energy())

        atoms.calc = calculator_mbd
        mbd.append(atoms.get_potential_energy())

    rows.append({
        "molecule": name,
        "mbd": np.mean(mbd),
        "alpha": np.mean(alpha),
        "fraction_charges": f_charges,
    })

data = pd.DataFrame(rows, columns=["molecule", "mbd", "alpha", "fraction_charges"])
#.to_csv(
#    "descriptors.csv", index=False
#)

#data = pd.read_csv('descriptors.csv')
pipeline = joblib.load("models/separation.joblib")

X = data[["mbd", "alpha", "fraction_charges"]]
data["prediction"] = pipeline.predict(X)
data.to_csv('descriptors_w_predictions.csv')
print('Recap Predictions')
print(data['prediction'].value_counts())

scaler = pipeline.named_steps["scaler"]
svm = pipeline.named_steps["svm"]

w = svm.coef_[0] / scaler.scale_
signed_dist = pipeline.decision_function(X) / np.linalg.norm(w)

mean_dist = np.mean(signed_dist)
print(f"\nMean distance to boundary: {mean_dist:.6g}")
if mean_dist < -0.05: 
    print('Mean distance is negative, XP-ESP is recommended')
if mean_dist > +0.05:
    print('Mean distance is non-negative, AM1-BCC is recommended')
if (mean_dist > -0.05) & (mean_dist < 0.05):
    print('Mean distance is on the boundary, the two methods are expected to behave similarly')
