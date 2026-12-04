import openfe
from rdkit import Chem
from openff.toolkit import Molecule
from pint import UnitRegistry
from openff.units import unit, Quantity
import numpy as np
from openfe.utils.atommapping_network_plotting import plot_atommapping_network
from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol
import pathlib
from openfe.setup import LigandNetwork
from ase import Atoms
import numpy as np
from ase.io import read, write
import pandas as pd
from mace.calculators import MACECalculator
import h5py
import joblib
import sys
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import AllChem

def charge_norm(qs,delta_q):
    """Enforce total charge to correct value"""
    new_q = []
    add = delta_q/len(qs)
    for i in qs:
        new_q.append(i-add)
    return new_q

def mol_to_ase(mol):
    """Convert an RDKit Mol object to an ASE Atoms object"""
    conf = mol.GetConformer()
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    positions = [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
    atoms = Atoms(symbols=symbols, positions=np.array(positions))

    # Attach name from RDKit as metadata
    name = mol.GetProp("_Name")
    atoms.info["name"] = name

    return atoms
#First, predict charges
sys.stdout.flush()
# Replace 'your_path_to_mace' to your path to MACE-OFF23(L)
calculator = MACECalculator(model_paths='your_path_to_mace',device='cpu')
model = xgb.XGBRegressor()
model.load_model('../../models/xp_esp.json')
supplier = Chem.SDMolSupplier("ligands_hif2a.sdf", removeHs=False)
ase_ligands = [mol_to_ase(mol) for mol in supplier if mol is not None]

for mol in ase_ligands:
    name = mol.info["name"]
    descriptor_mace = calculator.get_descriptors(mol)
    predictions = model.predict(descriptor_mace)
    delta = np.sum(predictions) #In this case the total charge is 0 
    new_q = charge_norm(predictions,delta)
    np.save(f'charges_xpesp/{name}',new_q)

#Second, generate transformation network
suppl = Chem.SDMolSupplier("ligands_hif2a.sdf", removeHs=False)
ligands = [openfe.SmallMoleculeComponent.from_rdkit(mol) for mol in suppl]

names = [ligands[i].name for i in range(len(ligands))]
charged_ligands = []
# The following loop is necessary to charge the ligands
for i in range(len(suppl)):
    molecule = suppl[i]
    off_molecule = Molecule.from_rdkit(suppl[i])
    conf = molecule.GetConformer()
    name = names[i]
    new_q = np.load(f'charges_xpesp/{name}.npy')
    ureg=UnitRegistry()
    charges = new_q*ureg.elementary_charge
    off_molecule.partial_charges =Quantity(new_q,unit.elementary_charge)
    ligand = openfe.SmallMoleculeComponent.from_openff(off_molecule)
    charged_ligands.append(ligand)

mapper = openfe.LomapAtomMapper()
scorer = openfe.lomap_scorers.default_lomap_score
network_planner = openfe.ligand_network_planning.generate_minimal_spanning_network
ligand_network = network_planner(
    ligands=charged_ligands,
    mappers=[mapper],
    scorer=scorer
)
with open("ligand_network_xpesp.graphml", mode='w') as f:
    f.write(ligand_network.to_graphml())

#Third, create transformations
solvent = openfe.SolventComponent()
protein = openfe.ProteinComponent.from_pdb_file("hif2a.pdb")
default_settings = RelativeHybridTopologyProtocol.default_settings()
default_settings.lambda_settings.lambda_windows = 15
default_settings.simulation_settings.n_replicas=15
default_settings.forcefield_settings.small_molecule_forcefield='gaff-2.11'
protocol = RelativeHybridTopologyProtocol(default_settings)

#semiempirical
transformations = []
with open("ligand_network_xpesp.graphml") as f:
    graphml = f.read()
ligand_network_one = LigandNetwork.from_graphml(graphml)
for mapping in ligand_network_one.edges:
    for leg in ['solvent', 'complex']:
        # use the solvent and protein created above
        sysA_dict = {'ligand': mapping.componentA,
                     'solvent': solvent}
        sysB_dict = {'ligand': mapping.componentB,
                     'solvent': solvent}
        
        if leg == 'complex':
            sysA_dict['protein'] = protein
            sysB_dict['protein'] = protein
        
        # we don't have to name objects, but it can make things (like filenames) more convenient
        sysA = openfe.ChemicalSystem(sysA_dict, name=f"{mapping.componentA.name}_{leg}")
        sysB = openfe.ChemicalSystem(sysB_dict, name=f"{mapping.componentB.name}_{leg}")
        
        prefix = "rbfe_"  # prefix is only to exactly reproduce CLI
        
        transformation = openfe.Transformation(
            stateA=sysA,
            stateB=sysB,
            mapping={'ligand': mapping},
            protocol=protocol,  # use protocol created above
            name=f"{prefix}{sysA.name}_{sysB.name}"
        )
        transformations.append(transformation)

network = openfe.AlchemicalNetwork(transformations)
transformation_dir = pathlib.Path("transformations_xpesp")
transformation_dir.mkdir(exist_ok=True)

# then we write out each transformation
for transformation in network.edges:
    transformation.dump(transformation_dir / f"{transformation.name}.json")