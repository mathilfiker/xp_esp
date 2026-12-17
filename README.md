# XP-ESP: Polarized XGBoost-ESP

Repository containing the charge assignment model presented in the publication:

> *"Environment-Aware Partial Charges for Relative Binding Free Energy Calculations"* ()

XP-ESP allows the user to rapidly assign atomic partial charges for relative binding free energy calculations. The model comes with an empirical criterion to establish *a priori* whether the system at hand will benefit of XP-ESP charges or if AM1-BCC charges are likely to perform better.

---

## Repository Structure

- **`models/`** — XP-ESP, SVM classifier, and QUEDSol predictor models for polarizability and dispersion energy.
- **`analysis/`** — Scripts to reproduce the results presented in the original publication.
- **`assignment.py`** — Script to establish which charge assignment will likely perform better given a protein in .pdb and a ligand series in .sdf

---

## Requirements

- **environment.yml** — To easily set up the requirements necessary.
- **MACE-OFF23(L)** — Required to run XP-ESP. It can be downloaded from https://github.com/ACEsuit/mace-off with a non-commercial license.

---



## Usage

Run the script to find the most appropriate charging method using the following command (GPU is recommended):

```bash
python3 assignment.py --protein protein.pdb --ligands ligands.sdf
```

### Example

For a quick test, run the following command:

```bash
python3 assignment.py --protein analysis/example_rbfe/hif2a.pdb --ligands analysis/example_rbfe/ligands_hif2a.sdf
```

---
## Citation

If you use XP-ESP in your research, please cite the original publication:

```bibtex

```
