import os
import logging
from pymatgen.io.vasp.outputs import Vasprun
from pymatgen.io.vasp.inputs import Incar
from pymatgen.core import Structure
from pymatgen.io.vasp.sets import MPRelaxSet
from collections import OrderedDict
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Constants
MATERIAL = "Nd2NiO4"
VASPRUN_FILE = f"./{MATERIAL}_bulk/Bulk_HSE/vasprun.xml.gz"  # Path to your vasprun.xml.gz file
INCAR_FILE = f"./{MATERIAL}_bulk/Bulk_HSE/INCAR"  # Path to your INCAR file
OPTICAL_DIR = f"./{MATERIAL}_bulk/Optical"
IONIC_DIR = f"./{MATERIAL}_bulk/Ionic"

# Oxidation States (Customizable)
OXIDATION_STATES = {
    "Nd": +3,
    "Ni": +2,
    "O": -2,
}
POTCAR_OVERRIDES = {
    "Nd": "Nd",
    "Ni": "Ni_pv",
    "O": "O"
}
# PBE+U Settings
PBE_U_SETTINGS = {
    "LDAUTYPE": 2,
    "LDAUL": {"Nd": -1, "Ni": 2, "O": -1},
    "LDAUU": {"Nd": 0.0, "Ni": 6.2, "O": 0.0},
    "LDAUJ": {"Nd": 0.0, "Ni": 0.0, "O": 0.0},
}

# INCAR Settings
OPTICAL_INCAR_SETTINGS = {
    "ALGO": "Normal",
    "CSHIFT": 1e-06,
    "EDIFF": 1e-7,
    "ENCUT": 520,
    "IBRION": -1,  # Required for dielectric tensor calculations
    "ISIF": 2,
    "ISMEAR": 0,
    "ISPIN": 2,
    "LASPH": True,
    "LDAU": True,
    "LORBIT": 11,
    "LEPSILON": True,  # Computes electronic (optical) dielectric tensor
    "LREAL": False,
    "LWAVE": True,
    "NEDOS": 2000,
    "NELM": 100,
    "NSW": 0,
    "PREC": "Accurate",
    "KPAR": 10,
    "NCORE": 30,
    "SIGMA": 0.01,
}

IONIC_INCAR_SETTINGS = {
    "ALGO": "Normal",
    "CSHIFT": 1e-06,
    "EDIFF": 1e-7,
    "ENCUT": 520,
    "IBRION": 8,  # Required for dielectric tensor calculations
    "ISIF": 2,
    "ISMEAR": 0,
    "ISPIN": 2,
    "LASPH": True,
    "LDAU": True,
    "LORBIT": 11,
    "LEPSILON": True,  # Computes dielectric tensor
    "LREAL": False,
    "LWAVE": True,
    "NEDOS": 2000,
    "NELM": 100,
    "NSW": 1,
    "PREC": "Accurate",
    "KPAR": 10,
    "NCORE": 30,
    "SIGMA": 0.01,
}

# Merge PBE+U settings into INCAR settings
OPTICAL_INCAR_SETTINGS.update(PBE_U_SETTINGS)
IONIC_INCAR_SETTINGS.update(PBE_U_SETTINGS)

def validate_vasprun_file(file_path: str) -> Structure:
    """Validate and load the vasprun.xml.gz file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Vasprun file '{file_path}' not found.")
    try:
        vasprun = Vasprun(file_path, parse_dos=False, parse_eigen=False)
        return vasprun.final_structure
    except Exception as e:
        raise ValueError(f"Failed to load vasprun from file '{file_path}': {e}")

def parse_magnetic_moments_from_incar(inca_path: str, num_sites: int) -> list:
    """
    Parse magnetic moments from the INCAR file.
    
    Args:
        inca_path (str): Path to the INCAR file.
        num_sites (int): Number of sites in the structure.
    
    Returns:
        list: List of magnetic moments for each site.
    """
    if not os.path.exists(inca_path):
        raise FileNotFoundError(f"INCAR file not found: {inca_path}")
    
    incar = Incar.from_file(inca_path)
    magmom_value = incar.get("MAGMOM", None)
    
    if magmom_value is None:
        raise ValueError("MAGMOM tag not found in the INCAR file.")
    
    magmom_list = []
    if isinstance(magmom_value, str):  # If MAGMOM is a string
        for part in magmom_value.split():
            if "*" in part:
                count, value = part.split("*")
                magmom_list.extend([float(value)] * int(count))
            else:
                magmom_list.append(float(part))
    elif isinstance(magmom_value, list):  # If MAGMOM is already a list
        magmom_list = magmom_value
    else:
        raise TypeError("Unexpected type for MAGMOM in INCAR file. Expected string or list.")
    
    if len(magmom_list) != num_sites:
        raise ValueError(f"MAGMOM length ({len(magmom_list)}) does not match number of sites ({num_sites}).")
    
    return magmom_list

def assign_oxidation_states(structure: Structure, oxidation_states: dict) -> Structure:
    """
    Assign oxidation states to the structure based on a dictionary mapping elements to oxidation states.
    
    Args:
        structure (Structure): Pymatgen Structure object.
        oxidation_states (dict): Dictionary mapping elements to their oxidation states.
    
    Returns:
        Structure: Structure with oxidation states assigned.
    """
    element_to_charge = {site.specie.symbol: oxidation_states.get(site.specie.symbol, 0) for site in structure}
    structure.add_oxidation_state_by_element(element_to_charge)
    logging.info("Oxidation states assigned to the structure.")
    return structure

def generate_input_files(structure: Structure, output_dir: str, incar_settings: dict, potcar_overides: dict, force_gamma: bool = False):
    """
    Generate VASP input files for a given directory using MPRelaxSet.
    
    Args:
        structure (Structure): Pymatgen Structure object.
        output_dir (str): Output directory for input files.
        incar_settings (dict): INCAR settings.
        force_gamma (bool): Whether to force Gamma-centered k-point mesh.
    """
    vasp_set = MPRelaxSet(
        structure,
        user_incar_settings=incar_settings,
        force_gamma=force_gamma,
        user_potcar_functional="PBE",
        user_potcar_settings=potcar_overides,
    )
    vasp_set.write_input(output_dir)
    logging.info(f"Input files generated in '{output_dir}'.")

def main():
    try:
        # Load vasprun data
        structure = validate_vasprun_file(VASPRUN_FILE)
        logging.info(f"Structure loaded successfully from '{VASPRUN_FILE}'.")

        # Parse magnetic moments from INCAR
        num_sites = len(structure.sites)
        magmom_list = parse_magnetic_moments_from_incar(INCAR_FILE, num_sites)
        logging.info(f"Magnetic moments parsed from INCAR: {magmom_list}")

        # Add magnetic moments as site properties
        structure.add_site_property("magmom", magmom_list)
        logging.info("Magnetic moments added as site properties to the structure.")

        # Assign oxidation states
        structure = assign_oxidation_states(structure, OXIDATION_STATES)

        # Create directories
        os.makedirs(OPTICAL_DIR, exist_ok=True)
        os.makedirs(IONIC_DIR, exist_ok=True)

        # Generate input files
        logging.info("Generating input files for optical dielectric tensor...")
        generate_input_files(structure, OPTICAL_DIR, OPTICAL_INCAR_SETTINGS,POTCAR_OVERRIDES)
        logging.info("Generating input files for ionic dielectric tensor...")
        generate_input_files(structure, IONIC_DIR, IONIC_INCAR_SETTINGS,POTCAR_OVERRIDES, force_gamma=True)

        logging.info("All input files have been successfully generated.")
    except Exception as e:
        logging.error(f"An error occurred: {e}")

if __name__ == "__main__":
    main()