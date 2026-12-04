import pandas as pd
import numpy as np
import MDAnalysis as mda
from rdkit import Chem
from rdkit.Chem import AllChem
from MDAnalysis.lib.distances import capped_distance
from openmm.app import PDBFile, ForceField
from openmm import NonbondedForce
from openmm import unit

def get_protein_charges_and_coords(pdb_path, ff_xmls=None):
    """
    Parameterize protein with ff14SB and extract charges and coordinates.
    
    Parameters
    ----------
    pdb_path : str
        Path to the protein PDB file (must be protonated, no ligand/waters).
    ff_xml : str
        Force field XML identifier for OpenMM. Replace 'your_path_to_openfe_environment'
        with the relevant path before running this script
        
    Returns
    -------
    coords : np.ndarray of shape (n_atoms, 3)
        Protein atom coordinates in Angstroms.
    charges : np.ndarray of shape (n_atoms,)
        Partial charges in elementary charge units.
    """
    if ff_xmls is None:
        ff_xmls = [
            'your_path_to_openfe_environment/lib/python3.12/site-packages/openmmforcefields/ffxml/amber/ff14SB.xml',
            'your_path_to_openfe_environment/lib/python3.12/site-packages/openmmforcefields/ffxml/amber/phosaa10.xml',  # phosphorylated residues (TPO, SEP, PTR)
            'your_path_to_openfe_environment/lib/python3.12/site-packages/openmmforcefields/ffxml/amber/tip3p_standard.xml',
            'your_path_to_openfe_environment/lib/python3.12/site-packages/openmmforcefields/ffxml/amber/tip3p_HFE_multivalent.xml'
        ]
    pdb = PDBFile(pdb_path)
    forcefield = ForceField(*ff_xmls)
    system = forcefield.createSystem(pdb.topology)
    
    # Find the NonbondedForce to extract charges
    nonbonded = next(
        f for f in system.getForces() if isinstance(f, NonbondedForce)
    )
    
    n_atoms = system.getNumParticles()
    charges = np.zeros(n_atoms)
    for i in range(n_atoms):
        charge, _, _ = nonbonded.getParticleParameters(i)
        charges[i] = charge.value_in_unit(unit.elementary_charge)
    
    coords = np.array(pdb.positions.value_in_unit(unit.angstrom))
    
    return coords, charges


def compute_electrostatic_potential(ligand_coords, prot_coords, prot_charges, cutoff=None):
    """
    Compute Coulombic electrostatic potential from the protein at ligand positions.
    
    Parameters
    ----------
    ligand_coords : array-like of shape (n_lig, 3)
        Positions (Angstroms) at which to evaluate the potential.
    prot_coords : array-like of shape (n_prot, 3)
        Protein atom positions in Angstroms.
    prot_charges : array-like of shape (n_prot,)
        Protein partial charges in elementary charge units.
    cutoff : float or None
        If provided, only include protein atoms within this distance (Angstroms).
        
    Returns
    -------
    phi : np.ndarray of shape (n_lig,)
        Electrostatic potential in kcal/(mol·e) at each ligand position.
    """
    K_COULOMB = 332.0637  # kcal·Å/(mol·e²)
    
    ligand_coords = np.asarray(ligand_coords, dtype=np.float64)
    prot_coords = np.asarray(prot_coords, dtype=np.float64)
    prot_charges = np.asarray(prot_charges, dtype=np.float64)
    
    n_lig = len(ligand_coords)
    phi = np.zeros(n_lig)
    
    for i in range(n_lig):
        dists = np.linalg.norm(prot_coords - ligand_coords[i], axis=1)
        
        if cutoff is not None:
            mask = dists < cutoff
            phi[i] = K_COULOMB * np.sum(prot_charges[mask] / dists[mask])
        else:
            phi[i] = K_COULOMB * np.sum(prot_charges / dists)
    
    return phi 

protein_pdb = "../example_system/hif2a.pdb"
prot_coords, prot_charges = get_protein_charges_and_coords("../example_system/hif2a.pdb")
ligands = "../example_system/ligands_hif2a.sdf"
u = mda.Universe(protein_pdb)
mols = Chem.SDMolSupplier(ligands, removeHs=False)

prot = []
names = []
e_gas = []
e_solv = []
e_semi = []
for mo in mols:
    name = mo.GetProp('_Name')
    conf = mo.GetConformer()
    ligand_coords = conf.GetPositions()
    phi = compute_electrostatic_potential(ligand_coords, prot_coords, prot_charges)#, cutoff=20.0
    gas_chgs = np.load(f'../all_charges/xesp/hif2a/pred_{name}.npy')
    solv_chgs = np.load(f'../all_charges/xpesp/hif2a/pred_{name}.npy')
    semi_chgs = np.load(f'../all_charges/am1bcc/hif2a/{name}.npy')
    
    names.append(name)
    prot.append('hif2a')
    e_gas.append(np.dot(gas_chgs, phi))
    e_solv.append(np.dot(solv_chgs, phi))
    e_semi.append(np.dot(semi_chgs, phi))
df = {
    'ligand': names,
    'protein': prot,
    'el_gas': e_gas,
    'el_solv': e_solv,
    'el_semi': e_semi
}

df = pd.DataFrame(df)
df.to_csv('example_elec.csv')