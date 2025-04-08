import os
from pymatgen.ext.matproj import MPRester
from pymatgen.io.cif import CifWriter
from pymatgen.core.structure import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.sets import MPStaticSet
from ase.visualize import view
from ase.io import write
import matplotlib.pyplot as plt

def load_structure(file_path: str) -> Structure:
    """Load crystal structure from file with error handling."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Structure file not found: {file_path}")
    return Structure.from_file(file_path)

def assign_magnetic_moments(structure: Structure, element_properties: dict, afm_species: set) -> list:
    """Assign magnetic moments (all zeros for non-magnetic Al)."""
    return [element_properties[site.species_string]["magmom"] 
            if site.species_string in element_properties 
            else 0.0 
            for site in structure]

def assign_charges(structure: Structure, element_properties: dict) -> list:
    """Assign formal charges (neutral for metallic Al)."""
    return [element_properties[site.species_string]["charge"] 
            if site.species_string in element_properties 
            else 0.0 
            for site in structure]

def main():
    try:
        # Configuration
        api_key = "n8aGzYQW2CXYIsrNvNzUeMsY37hJBtV0"
        material_formula = "Al"
        target_space_group = "Fm-3m"
        contcar_path = "CONTCAR"
        #main_dir = f"./{material_formula}_{target_space_group.replace('/','_')}"
        #bulk_dir = f"{main_dir}/{material_formula}_bulk/Bulk_R2SCAN"
        
        # Ensure directories exist
        #os.makedirs(main_dir, exist_ok=True)
        #os.makedirs(bulk_dir, exist_ok=True)

        # Initialize Materials Project connection
        mpr = MPRester(api_key)

        # Load structure with fallback
        try:
            structure = load_structure(contcar_path)
            print("Loaded structure from CONTCAR")
        except FileNotFoundError:
            print("CONTCAR not found, using Materials Project structure")
            entries = mpr.get_entries(material_formula, 
                                    additional_criteria={"energy_above_hull": 0.0},
                                    conventional_unit_cell=True)
            filtered_entries = [
                e for e in entries
                if SpacegroupAnalyzer(e.structure).get_space_group_symbol() == target_space_group
            ]
            structure = filtered_entries[0].structure
        
        scaling = [[2,0,0],[0,2,0],[0,0,2]]
        structure.make_supercell(scaling)

        # ------------------- Base INCAR Parameters (Common) ----------------------
        base_incar_settings = {
            "SYSTEM": f"{material_formula}",  # Update system name
            "ALGO": "Normal",
            "EDIFF": 1e-7,
            "IBRION": 8,
            "ICHARG": 1,
            "ISIF": 0,
            "ISMEAR": 0,
            "ISTART" : 1,
            "KPAR": 8,
            "LCHARG": True,
            "LMAXMIX": 6,
            "LORBIT": 11,
            "LREAL": True,
            "LWAVE": True,
            "NSW": 1,
            "PREC": "Accurate",
        }

        # Structure analysis
        analyzer = SpacegroupAnalyzer(structure)
        print(f"\nMaterial: {material_formula}")
        print(f"Space group: {analyzer.get_space_group_symbol()}")
        print(f"Lattice parameters: {structure.lattice.parameters}")

        # Element properties (Al is non-magnetic)
        element_properties = {
            "Al": {"charge": 0.0, "magmom": 0.0}
        }
        AFM_species = set()  # No AFM species for Al

        user_potcar_settings = {"Al": "Al"}

        # Generate properties
        magmom_list = assign_magnetic_moments(structure, element_properties, AFM_species)
        charge_list = assign_charges(structure, element_properties)

        # Add properties to structure
        structure.add_site_property("magmom", magmom_list)
        structure.add_site_property("charge", charge_list)
        print(f"Total charge: {sum(charge_list):.2f}")

        # Write CIF file
        cif_path = os.path.join("./", f"{material_formula}_structure.cif")
        CifWriter(structure).write_file(cif_path)
        print(f"Structure saved to {cif_path}")

        # Generate VASP inputs
        vasp_input = MPStaticSet(
            structure,
            user_incar_settings=base_incar_settings,
            user_kpoints_settings={'reciprocal_density': 1500},
            user_potcar_settings=user_potcar_settings,
        )
        vasp_input.write_input("./")

        # Visualization
        atoms = AseAtomsAdaptor.get_atoms(structure)
        vis_path = "Al_structure.png"
        write(vis_path, atoms, format="png")
        print(f"Visualization saved to {vis_path}")

    except Exception as e:
        print(f"\nError: {str(e)}")
        raise

if __name__ == "__main__":
    main()