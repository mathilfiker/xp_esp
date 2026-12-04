import openfe
from rdkit import Chem
from openfe.protocols.openmm_utils.omm_settings import OpenFFPartialChargeSettings
from openfe.protocols.openmm_utils.charge_generation import bulk_assign_partial_charges
from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol
from openff.units import unit
from openff.toolkit import Molecule
from pint import UnitRegistry
from openff.units import unit, Quantity
import numpy as np
import pathlib
from openfe.setup import LigandNetwork

supp = Chem.SDMolSupplier("ligands_hif2a.sdf", removeHs=False)
ligands = [openfe.SmallMoleculeComponent.from_rdkit(mol) for mol in supp]
# Assign AM1-BCC charges to ligands
charge_settings = OpenFFPartialChargeSettings(partial_charge_method="am1bcc", off_toolkit_backend="ambertools")

charged_ligands = bulk_assign_partial_charges(
    molecules=ligands,
    overwrite=False,  
    method=charge_settings.partial_charge_method,
    toolkit_backend=charge_settings.off_toolkit_backend,
    generate_n_conformers=charge_settings.number_of_conformers,
    nagl_model=charge_settings.nagl_model,
    processors=1
)
# Generate transformation network
mapper = openfe.LomapAtomMapper()
scorer = openfe.lomap_scorers.default_lomap_score
network_planner = openfe.ligand_network_planning.generate_minimal_spanning_network
ligand_network = network_planner(
    ligands=charged_ligands,
    mappers=[mapper],
    scorer=scorer
)
mapping = next(iter(ligand_network.edges))
with open("ligand_network_am1bcc.graphml", mode='w') as f:
    f.write(ligand_network.to_graphml())

#Create transformations
solvent = openfe.SolventComponent()
protein = openfe.ProteinComponent.from_pdb_file("hif2a.pdb")
default_settings = RelativeHybridTopologyProtocol.default_settings()
default_settings.lambda_settings.lambda_windows = 15
default_settings.simulation_settings.n_replicas=15
default_settings.forcefield_settings.small_molecule_forcefield='gaff-2.11'
protocol = RelativeHybridTopologyProtocol(default_settings)

transformations = []
with open("ligand_network_am1bcc.graphml") as f:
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
transformation_dir = pathlib.Path("transformations_am1bcc")
transformation_dir.mkdir(exist_ok=True)

# then we write out each transformation
for transformation in network.edges:
    transformation.dump(transformation_dir / f"{transformation.name}.json")