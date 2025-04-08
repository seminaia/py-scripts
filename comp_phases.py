import os
from doped.chemical_potentials import CompetingPhases
from pymatgen.ext.matproj import MPRester
from pymatgen.analysis.phase_diagram import PhaseDiagram, PDPlotter
from pymatgen.core.composition import Composition
from pymatgen.core.structure import Structure
import doped
import matplotlib.pyplot as plt

# Setup environment
plt.style.use(f"{doped.__path__[0]}/utils/doped.mplstyle")
elements = ["La", "Ni", "O"]
material = "La2NiO4"
target_space_group = "Cm"
output_dir = "CompetingPhases/"
api_key = "7motzZeCOx4TaH26"
os.makedirs(output_dir, exist_ok=True)

# User-defined POTCAR and INCAR settings
user_potcar_settings = {
    "La": "La",
    "Ni": "Ni_pv",
    "O": "O",
}
user_incar_settings = {"ISMEAR": 0, 
                       "KSPACING": 0.2,
                       "KPAR": 4,
                       "NCORE": 8}

# Initialize CompetingPhases with correct parameters
try:
    # Load structure from CIF file
    structure = Structure.from_file(f"{material}_{target_space_group.replace('/', '_')}.cif")
    
    # Initialize CompetingPhases for La₂NiO₄
    cp = CompetingPhases(
        structure,  
        e_above_hull=0.07,  # Increased to include metastable phases
        api_key=api_key,
    )
    entries = cp.entries
    print(f"Found {len(entries)} competing phases:")
    for entry in entries:
        print(f"- {entry.composition.reduced_formula}")
except Exception as e:
    print(f"Error initializing CompetingPhases: {e}")
    entries = []

# Plot phase diagram with proper entries
if entries:
    try:
        pd = PhaseDiagram(entries)
        plotter = PDPlotter(pd, show_unstable=0, backend="matplotlib")  # Show phases up to 0.5 eV/atom above hull
        plt.figure(figsize=(10, 8))
        plotter.get_plot()
        plt.title(f"{material} Phase Diagram")
        plt.savefig(os.path.join(output_dir, f"{material}_phase_diagram.png"), dpi=300)
        plt.close()
        print(f"Phase diagram saved to {output_dir}")
    except Exception as e:
        print(f"Error plotting phase diagram: {e}")
else:
    print("No entries available for phase diagram plotting")

# Define Hubbard U parameters (now with proper element keys and structure)
hubbard_u_settings = {
    'La': {'L': -1, 'U': 0, 'J': 0},  # No U for La
    'Ni': {'L': 2, 'U': 6.2, 'J': 0},  
    'O': {'L': -1, 'U': 0, 'J': 0}    # No U for O
}

# Modified VASP setup section
if entries:
    try:
        from pymatgen.io.vasp.sets import MPScanRelaxSet

        for entry in entries:
            phase_dir = os.path.join(output_dir, entry.composition.reduced_formula)
            os.makedirs(phase_dir, exist_ok=True)
            
            # Get ordered elements from structure (POTCAR order)
            structure = entry.structure
            elements_in_structure = [s.symbol for s in structure.types_of_species]  # Unique elements in structure order
            
            # Check if any element requires Hubbard U corrections
            requires_ldau = any(el in hubbard_u_settings and hubbard_u_settings[el]['U'] > 0 for el in elements_in_structure)
            
            # Prepare LDAU parameters
            ldau_params = {
                'LDAUL': {el: hubbard_u_settings[el]['L'] for el in elements_in_structure},
                'LDAUU': {el: hubbard_u_settings[el]['U'] for el in elements_in_structure},
                'LDAUJ': {el: hubbard_u_settings[el]['J'] for el in elements_in_structure}
            }
            
            # Update INCAR settings
            updated_incar = user_incar_settings.copy()
            if requires_ldau:
                updated_incar.update({
                    'LDAU': True,
                    'LDAUTYPE': 2,
                    **ldau_params  # Unpack dictionaries
                })
            else:
                updated_incar['LDAU'] = False  # Explicitly disable LDAU if not needed
            
            # Write VASP input files
            MPScanRelaxSet(
                structure,
                user_potcar_settings=user_potcar_settings,
                user_incar_settings=updated_incar
            ).write_input(phase_dir)
        
        print("VASP input files generated successfully.")
    except Exception as e:
        print(f"VASP setup failed: {str(e)}")
else:
    print("No entries to process")