import os
from collections import OrderedDict
from doped.generation import DefectsGenerator
from doped.vasp import DefectsSet
from pymatgen.io.vasp.sets import MPScanRelaxSet
from pymatgen.core.structure import Structure
from monty.serialization import dumpfn

def load_structure(file_path: str) -> Structure:
    """Load crystal structure from file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Structure file not found: {file_path}")
    return Structure.from_file(file_path)

def extract_elements(structure: Structure) -> list:
    """Extract unique elements from structure while preserving order."""
    return list(OrderedDict((site.species_string, None) for site in structure).keys())

def assign_magnetic_moments(structure: Structure, element_properties: dict, afm_species: set) -> list:
    """Assign magnetic moments with alternating signs for AFM species."""
    magmom_list = []
    afm_counter = {element: 0 for element in afm_species}  # Initialize counter only for AFM species
    
    for site in structure:
        # Get element symbol without oxidation state
        element = site.species.elements[0].symbol
        if element in element_properties:
            base_moment = element_properties[element]["magmom"]
            if element in afm_species:
                # Alternate sign for AFM species
                moment = base_moment if (afm_counter[element] % 2 == 0) else -base_moment
                afm_counter[element] += 1  # Increment counter only for AFM species
            else:
                # Use base moment for non-AFM species
                moment = base_moment
        else:
            # Default to zero moment for unknown species
            moment = 0.0
        magmom_list.append(moment)
    return magmom_list

def assign_charges(structure: Structure, element_properties: dict) -> list:
    """Assign charges to the structure."""
    charge_list = []
    for site in structure:
        species = site.species_string
        if species in element_properties:
            charge = element_properties[species]["charge"]
        else:
            # Default to zero charge for unknown species
            charge = 0.0
        charge_list.append(charge)
    return charge_list

def format_magmom_for_incar(magmom_list: list) -> str:
    """Convert magnetic moments list to INCAR format string."""
    return " ".join(map(str, magmom_list))

def add_magmom_to_incar(incar_path: str, magmom_incar: str) -> None:
    """Add/update MAGMOM tag in INCAR file."""
    os.makedirs(os.path.dirname(incar_path), exist_ok=True)
    
    # Preserve existing INCAR content except MAGMOM
    incar_lines = []
    if os.path.exists(incar_path):
        with open(incar_path, "r") as f:
            incar_lines = [line for line in f if not line.startswith("MAGMOM")]
    
    # Write updated INCAR
    with open(incar_path, "w") as f:
        f.writelines(incar_lines)
        f.write(f"MAGMOM = {magmom_incar}\n")

def main():
    # ========== Configuration ==========
    material = "La2NiO4"
    structure_file = "./CONTCAR"
    main_dir = f"./{material}_defect"
    bulk_dir = f"{main_dir}/{material}_bulk"
    output_file = f"{main_dir}/{material}_defects_dict.json"
    incar_path = f"{bulk_dir}/INCAR"

    # ========== Initial Setup ==========
    primitive = load_structure(structure_file)
    elements = extract_elements(primitive)
    os.makedirs(main_dir, exist_ok=True)
    os.makedirs(bulk_dir, exist_ok=True)

    element_properties = {
        'La': {'charge': +3, 'magmom': 1.0, 'LDAUL': -1, 'LDAUU': 0.0, 'LDAUJ': 0.0},
        'Ni': {'charge': +2, 'magmom': 2.0, 'LDAUL':  2, 'LDAUU': 6.2, 'LDAUJ': 0.0},
        'O':  {'charge': -2, 'magmom': 0.6, 'LDAUL': -1, 'LDAUU': 0.0, 'LDAUJ': 0.0},
    }
    AFM_species = {"Nd","Ni"}  
    user_potcar_settings = {
        "La": "La",
        "Ni": "Ni_pv",
        "O" : "O"
    }

    # ========== VASP Settings ==========
    user_incar_settings = {
        "SYSTEM": f"{material}",
        "ALGO": "Normal",
        "ENCUT": 520,
        "EDIFF": 1e-4,
        "EDIFFG": -0.01,
        "GGA" : None,
        "IBRION": 2,
        "ICHARG": 2,
        "ISIF": 2,
        "ISMEAR": 0,
        "SIGMA": 0.1,
        "NELM": 200,
        "KPAR": 1,
        "LCHARG": True,
        "LHFCALC": False,
        "LMAXMIX": 6,
        "LORBIT": 11,
        "LREAL": False,
        "LWAVE": True,
        "NSW": 100,
        "PREC": "Accurate",
    }
    
    r2scan_u = {
        "ENAUG": 1040,
        "KSPACING" : 0.2,
        "LAECHG": True,
        "LASPH": True,
        "LDAU": True,
        "LDAUTYPE": 2,
        "LDAUL": {el: element_properties[el]["LDAUL"] for el in elements},
        "LDAUU": {el: element_properties[el]["LDAUU"] for el in elements},
        "LDAUJ": {el: element_properties[el]["LDAUJ"] for el in elements},
        "LMIXTAU" : True,
        "LVTOT" : True,

    }
    r2scan_u_settings = {**user_incar_settings, **r2scan_u}
    primitive_magmom = assign_magnetic_moments(primitive, element_properties, AFM_species)
    primitive.add_site_property("magmom", primitive_magmom)

    # ========== Defect Generation ==========
    defect_gen = DefectsGenerator(
        primitive,
        generate_supercell=True,
        interstitial_gen_kwargs=True,
        vacancy_elements=[],  # Generate vacancies for oxygen
        substitution_elements=[],   # Disable substitutions
        interstitial_elements=["O"],   # Disable interstitials
    )
    
    bulk_supercell = defect_gen.bulk_supercell
    bulk_magmom = assign_magnetic_moments(bulk_supercell, element_properties, AFM_species)
    bulk_supercell.add_site_property("magmom", bulk_magmom)
    vasp_input = MPScanRelaxSet(
        bulk_supercell,
        user_incar_settings=r2scan_u_settings,
        user_kpoints_settings={"reciprocal_density": 1000},
        user_potcar_functional="PBE_54",
        user_potcar_settings=user_potcar_settings,
    )
    vasp_input.write_input(bulk_dir)
    
    magmom_list = assign_magnetic_moments(bulk_supercell, element_properties, AFM_species)
    #bulk_supercell.add_site_property("magmom", magmom_list) 
    #bulk_magmom = [site.properties["magmom"] for site in bulk_supercell]
    magmom_incar = format_magmom_for_incar(magmom_list)
    add_magmom_to_incar(incar_path, magmom_incar)
    print(f"Bulk files written to: {bulk_dir}")
    
    try:
        # ===== Defect Processing =====
        for defect_entry in defect_gen.defect_entries.values():
            defect_name = defect_entry.name
            defect_dir = os.path.join(main_dir, defect_name, "vasp_gam")
            
            # Create DefectsSet for the defect entry
            defect_dict = DefectsSet(
                defect_entry,
                user_incar_settings=r2scan_u_settings,  # Use the updated INCAR settings
                user_potcar_functional="PBE_54",
                user_potcar_settings=user_potcar_settings,
            )
            
            # Write ONLY vasp_gam files
            os.makedirs(defect_dir, exist_ok=True)
            for defect_species, defect_relax_set in defect_dict.defect_sets.items():
                defect_relax_set.vasp_gam.write_input(output_path=defect_dir)
                print(f"VASP files written for defect '{defect_species}' in '{defect_dir}'.")
            
            # Post-process MAGMOM
            defect_supercell = defect_entry.defect_supercell
            defect_magmom = assign_magnetic_moments(defect_supercell, element_properties, AFM_species)
            defect_magmom_incar = format_magmom_for_incar(defect_magmom)
            add_magmom_to_incar(os.path.join(defect_dir, "INCAR"), defect_magmom_incar)
            print(f"Updated MAGMOM for defect '{defect_name}' in '{defect_dir}'.")
        
        # Save defect dictionary to JSON
        dumpfn(defect_gen.defect_entries, output_file)
        print("VASP files generated successfully.")
    except Exception as e:
        print(f"\nERROR: {str(e)}")

if __name__ == "__main__":
    main()