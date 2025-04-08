import os
from monty.serialization import loadfn
from pymatgen.io.vasp.inputs import Poscar
from pymatgen.io.vasp.sets import MPStaticSet, MPRelaxSet
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.core.structure import Structure
from mp_api.client import MPRester
from collections import OrderedDict
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def extract_elements(structure):
    """Extract unique elements from a structure."""
    unique_elements = OrderedDict()
    for site in structure:
        unique_elements[site.species_string] = None
    return list(unique_elements.keys())

def assign_charges(structure: Structure, element_properties: dict) -> list:
    """Assign formal charges to structure sites."""
    return [element_properties[site.species_string]["charge"] 
            if site.species_string in element_properties else 0.0 
            for site in structure]
    
def assign_magnetic_moments(structure: Structure, element_properties: dict, afm_species: set) -> list:
    """Assign magnetic moments with alternating signs for AFM species."""
    magmom_list = []
    afm_counter = {element: 0 for element in afm_species}
    
    for site in structure:
        species = site.species_string
        if species in element_properties:
            base_moment = element_properties[species]["magmom"]
            if species in afm_species:
                moment = base_moment if (afm_counter[species] % 2 == 0) else -base_moment
                afm_counter[species] += 1
            else:
                moment = base_moment
        else:
            moment = 0.0
        magmom_list.append(moment)
    return magmom_list

def fetch_structure_from_materials_project(material_id: str, target_space_group: str = None) -> Structure:
    """
    Fetch structure from Materials Project and filter by target space group.

    Args:
        material_id (str): The Materials Project ID of the material.
        target_space_group (str, optional): The target space group (e.g., "I4/mmm").
            If provided, the function will return the structure only if it matches this space group.

    Returns:
        Structure: The fetched structure.

    Raises:
        ValueError: If no entries are found for the material ID or if the structure does not match the target space group.
    """
    try:
        with MPRester() as mpr:
            # Fetch entries from Materials Project
            entries = mpr.get_entries([material_id], inc_structure=True)
            if not entries:
                raise ValueError(f"No entries found for material ID: {material_id}")
            
            # Get the first entry
            entry = entries[0]
            structure = entry.structure
            
            # Check space group if target_space_group is provided
            if target_space_group:
                analyzer = SpacegroupAnalyzer(structure)
                space_group = analyzer.get_space_group_symbol()
                
                if space_group != target_space_group:
                    raise ValueError(
                        f"Structure space group ({space_group}) does not match target space group ({target_space_group})."
                    )
                logging.info(f"Fetched structure for {material_id} with space group {space_group}.")
            else:
                logging.info(f"Fetched structure for {material_id} successfully.")
            
            return structure
    except Exception as e:
        logging.error(f"Failed to fetch structure for {material_id}: {e}")
        raise

def generate_vasp_input_files(structure: Structure, material_id: str, relax_dir: str, static_dir: str):
    """Generate VASP input files for relaxation, static, and HSE calculations."""
    element_properties = {
        'La': {'charge': +3, 'magmom': 0.6, 'LDAUL': -1, 'LDAUU': 0.0, 'LDAUJ': 0.0},
        'Ni': {'charge': +2, 'magmom': 2.0, 'LDAUL': 2, 'LDAUU': 6.2, 'LDAUJ': 0.0},
        'O': {'charge': -2, 'magmom': 0.6, 'LDAUL': -1, 'LDAUU': 0.0, 'LDAUJ': 0.0},
    }
    AFM_species = {'Nd', 'Ni'}
      
    POTCAR_OVERRIDES = {
        "Nd": "Nd",
        "Ni": "Ni_pv",
        "O": "O"
    }
    
    # Base INCAR settings
    base_incar_settings = {
        "ALGO": "Normal",
        "ISIF" : 3,
        "ISMEAR": 0,
        "KPAR" : 10,
        "LASPH": True,
        "LMAXMIX": 6,
        "LORBIT": 11,
        "LVHAR": True,
        "LWAVE": True,
        "POTIM": 0.1,
        "PREC": "Accurate",
        "PRECFOCK": "Fast",
        "NUPDOWN": 0,
        "SIGMA": 0.05,
    }
    
    # Relaxation-specific INCAR settings
    relax_incar_settings = base_incar_settings.copy()
    relax_incar_settings.update({
        "IBRION": 2,
        "EDIFF": 1E-7,
        "LDAU": True,
        "LDAUTYPE": 2,
        "LDAUU": {el: element_properties[el]["LDAUU"] for el in extract_elements(structure)},
        "LDAUL": {el: element_properties[el]["LDAUL"] for el in extract_elements(structure)},
        "LDAUJ": {el: element_properties[el]["LDAUJ"] for el in extract_elements(structure)},
    })
    
    # Static-specific INCAR settings
    static_incar_settings = base_incar_settings.copy()
    static_incar_settings.update({
        "EDIFF": 1E-8,
        "IBRION": -1,
        "ICHARG": 2,
        "ISIF": 2,
        "LDAU": True,
        "LDAUTYPE": 2,
        "LDAUU": {el: element_properties[el]["LDAUU"] for el in extract_elements(structure)},
        "LDAUL": {el: element_properties[el]["LDAUL"] for el in extract_elements(structure)},
        "LDAUJ": {el: element_properties[el]["LDAUJ"] for el in extract_elements(structure)},
        "LREAL": False,
        "NEDOS": 3000,
    })
    
    # Assign magnetic moments to the structure
    bulk_magmom = assign_magnetic_moments(structure, element_properties, AFM_species)
    bulk_charge = assign_charges(structure, element_properties)
    structure.add_site_property("magmom", bulk_magmom)
    structure.add_site_property("charge",bulk_charge)
    
    # Ensure output directories exist
    os.makedirs(relax_dir, exist_ok=True)
    os.makedirs(static_dir, exist_ok=True)
    
    # Initialize sets and write input files
    relax_set = MPRelaxSet(structure, 
                           user_incar_settings=relax_incar_settings,
                           user_potcar_settings=POTCAR_OVERRIDES,
                           user_potcar_functional='PBE',
                           user_kpoints_settings={'reciprocal_density': 100})
    relax_set.write_input(relax_dir)
    static_set = MPStaticSet(structure,
                             user_incar_settings=static_incar_settings,
                             user_potcar_settings=POTCAR_OVERRIDES,
                             user_potcar_functional='PBE',
                             user_kpoints_settings={'reciprocal_density': 300})
    static_set.write_input(static_dir)

    logging.info(f"VASP input files written to {relax_dir}")
    logging.info(f"VASP input files written to {static_dir}")

if __name__ == "__main__":
    material_id = 'mp-21326'
    material_name = 'La2NiO4'
    target_space_group = "I4/mmm"
    main_dir = f"{material_name}_bulk"
    relax_dir = "Bulk_relax"
    static_dir = "Bulk_static"
    
    # Fetch structure and generate VASP input files
    try:
                # Load structure with fallback
        try:
            
            structure = Structure.from_file(f"{material_name}_{target_space_group.replace('/', '_')}.cif")
            print("Loaded structure from CIF")
        except FileNotFoundError:
            print("CIF not found, using Materials Project structure")
            entries = fetch_structure_from_materials_project(material_id,target_space_group)
            filtered_entries = [
                e for e in entries 
                if SpacegroupAnalyzer(e.structure).get_space_group_symbol() == target_space_group
            ]
            structure = filtered_entries[0].structure
        Poscar(structure).write_file("prim_struc_POSCAR")
        # Create subdirectories inside main_dir
        relax_path = os.path.join(main_dir, relax_dir)
        static_path = os.path.join(main_dir, static_dir)
        os.makedirs(relax_path, exist_ok=True)
        os.makedirs(static_path, exist_ok=True)
        generate_vasp_input_files(structure, material_id, relax_path, static_path)
    except Exception as e:
        logging.error(f"An error occurred: {e}")