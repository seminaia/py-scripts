import os
import numpy as np
import pandas as pd
from monty.serialization import dumpfn, loadfn
from doped.analysis import DefectsParser
from doped.chemical_potentials import CompetingPhasesAnalyzer, CompetingPhases
from pymatgen.analysis.phase_diagram import PhaseDiagram, PDPlotter
from pymatgen.analysis.chempot_diagram import ChemicalPotentialDiagram
from pymatgen.ext.matproj import MPRester
from pymatgen.io.vasp import Vasprun
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.core import Composition
import matplotlib.pyplot as plt

# Set Matplotlib backend to Agg for non-GUI environment
plt.switch_backend('Agg')

# Configuration
material = "La2NiO4"
elements = ["La", "Ni", "O"]
output_dir = f"{material}_results"
ionic_path = os.path.join(material + "_bulk", "Ionic", "vasprun.xml.gz")
optical_path = os.path.join(material + "_bulk", "Optical", "vasprun.xml.gz")
bulk_path = os.path.join(material + "_bulk", "Bulk_R2U")

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

def validate_dielectric_tensors(ionic_vr, optical_vr):
    """Validate and combine dielectric tensors."""
    try:
        epsilon_static = np.array(optical_vr.epsilon_static)
    except AttributeError:
        raise ValueError("Optical vasprun does not contain epsilon_static data.")
    
    try:
        epsilon_ionic = np.array(ionic_vr.epsilon_ionic)
    except AttributeError:
        raise ValueError("Ionic vasprun does not contain epsilon_ionic data.")
    
    if epsilon_static.shape != (3, 3):
        raise ValueError("Epsilon static tensor must be a 3x3 matrix.")
    
    if epsilon_ionic.shape != (3, 3):
        raise ValueError("Epsilon ionic tensor must be a 3x3 matrix.")
    
    total_dielectric = epsilon_static + epsilon_ionic
    return total_dielectric

def fetch_and_validate_entries(bulk_vr, elements, api_key):
    """Fetch entries from Materials Project and add user's bulk entry."""
    with MPRester(api_key=api_key) as mpr:
        entries = mpr.get_entries_in_chemsys(elements)
    
    computed_entries = []
    for entry in entries:
        if isinstance(entry, ComputedStructureEntry):
            computed_entries.append(entry)
        else:
            computed_entry = ComputedStructureEntry(
                structure=entry.structure,
                energy=entry.energy,
            )
            computed_entries.append(computed_entry)
    
    bulk_energy_per_fu = bulk_vr.final_energy / bulk_vr.final_structure.composition.num_atoms
    bulk_entry = ComputedStructureEntry(
        structure=bulk_vr.final_structure,
        energy=bulk_energy_per_fu * bulk_vr.final_structure.composition.num_atoms,
    )
    computed_entries.append(bulk_entry)
    
    return computed_entries

def fetch_terminal_entries(elements, api_key):
    """Fetch terminal entries for the given elements."""
    with MPRester(api_key=api_key) as mpr:
        entries = mpr.get_entries_in_chemsys(elements)
    
    terminal_entries = [entry for entry in entries if entry.composition.is_element]
    
    computed_terminal_entries = []
    for entry in terminal_entries:
        if isinstance(entry, ComputedStructureEntry):
            computed_terminal_entries.append(entry)
        else:
            computed_entry = ComputedStructureEntry(
                structure=entry.structure,
                energy=entry.energy,
            )
            computed_terminal_entries.append(computed_entry)
    
    return computed_terminal_entries

def plot_phase_diagram(mp_entries, output_dir, material):
    """Plot and save the phase diagram."""
    pd = PhaseDiagram(mp_entries)
    plotter = PDPlotter(pd, backend="matplotlib", show_unstable=0.0)
    plot = plotter.get_plot()
    plt.title(f"{material} Phase Diagram")
    plt.savefig(os.path.join(output_dir, f"{material}_phase_diagram.png"))
    plt.close()
    print(f"Phase diagram saved at {output_dir}/{material}_phase_diagram.png")

def main():
    # Step 1: Read dielectric tensors
    print("Reading dielectric tensors...")
    try:
        ionic_vr = Vasprun(ionic_path)
    except Exception as e:
        raise ValueError(f"Error reading ionic vasprun.xml.gz: {e}")
    
    try:
        optical_vr = Vasprun(optical_path)
    except Exception as e:
        raise ValueError(f"Error reading optical vasprun.xml.gz: {e}")
    
    try:
        total_dielectric = validate_dielectric_tensors(ionic_vr, optical_vr)
        print("Dielectric tensor successfully validated.")
    except ValueError as e:
        print(f"Error validating dielectric tensors: {e}")
        return
    
    # Step 2: Parse bulk calculation and fetch entries
    print("Parsing bulk calculation and fetching entries...")
    try:
        bulk_vr = Vasprun(os.path.join(bulk_path, "vasprun.xml.gz"))
    except Exception as e:
        raise ValueError(f"Error reading bulk vasprun.xml.gz: {e}")
    
    api_key = "n8aGzYQW2CXYIsrNvNzUeMsY37hJBtV0"  # Replace with your API key
    entries = fetch_and_validate_entries(bulk_vr, elements, api_key)
    
    # Step 3: Fetch terminal entries for the elements
    print("Fetching terminal entries...")
    terminal_entries = fetch_terminal_entries(elements, api_key)
    entries.extend(terminal_entries)
    
    # Step 4: Construct phase diagram
    print("Constructing phase diagram...")
    pd = PhaseDiagram(entries)
    plot_phase_diagram(entries, output_dir, material)
    
    # Step 5: Check stability of bulk entry
    print("Checking stability of bulk entry...")
    bulk_entry = entries[-1]
    decomp, e_above_hull = pd.get_decomp_and_e_above_hull(bulk_entry)
    if e_above_hull > 0:
        print(f"Warning: Bulk entry is unstable with {e_above_hull:.4f} eV/atom above hull.")
    else:
        print("Bulk entry is stable.")
    
    # Step 6: Chemical potential analysis
    print("Performing chemical potential analysis...")
    comp = Composition(material)
    cp = CompetingPhases(comp, e_above_hull=0.07, api_key=api_key)
    cpa = CompetingPhasesAnalyzer(cp.composition)
    cpa.calculate_chempots()
    
    # Save chemical potential diagram
    cpd = ChemicalPotentialDiagram(cpa.intrinsic_phase_diagram.stable_entries)
    plt.figure(figsize=(10, 8))
    cpd.get_plot()
    plt.title(f"{material} Chemical Potential Diagram")
    plt.savefig(os.path.join(output_dir, f"{material}_chempot_diagram.png"))
    plt.close()
    
    chempots_file = os.path.join(output_dir, f"{material}_chempots.json")
    dumpfn(cpa.chempots, chempots_file)
    print("Chemical potentials saved to:", chempots_file)
    chempots = loadfn(chempots_file)
    
    # Step 7: Defect analysis with corrected directory paths
    print("Performing defect analysis...")
    defect_categories = ['interstitials', 'vacancies']  # Match directory names
    
    for category in defect_categories:
        os.makedirs(os.path.join(output_dir, category), exist_ok=True)

    # Generate combined formation energy plot
    plt.figure(figsize=(12, 8))
    ax = plt.gca()
    
    for defect_type in defect_categories:
        type_defects_path = f"{material}_{defect_type}"  # Corrected path
        
        if not os.path.exists(type_defects_path):
            print(f"Skipping {defect_type} - directory not found")
            continue
        
        print(f"Processing {defect_type}...")
        dp = DefectsParser(
            output_path=type_defects_path,
            dielectric=total_dielectric,
            skip_corrections=False,
            processes=2,
            error_tolerance=1
        )

        try:
            thermo = dp.get_defect_thermodynamics(chempots=chempots, dist_tol=2)
        except Exception as e:
            print(f"Error processing {defect_type}: {str(e)}")
            continue

        form_energy_dfs = thermo.get_formation_energies()
        
        # Save each defect's data
        for i, (defect_name, df) in enumerate(zip(thermo.defect_names, form_energy_dfs)):
            safe_name = defect_name.replace(" ", "_").replace("/", "_").replace("+", "plus").replace("-", "minus")
            type_output_dir = os.path.join(output_dir, defect_type)
            
            csv_filename = os.path.join(type_output_dir, f"{material}_{safe_name}_form_energy.csv")
            df.to_csv(csv_filename, index=False)
            
            plot_filename = os.path.join(type_output_dir, f"{material}_{safe_name}_form_energy.png")
            plt.figure(figsize=(10, 6))
            thermo.plot(chempots=chempots, ax=plt.gca(), auto_labels=True)
            plt.savefig(plot_filename, bbox_inches="tight", dpi=300)
            plt.close()

        # Combine and save
        if form_energy_dfs:
            combined_df = pd.concat(form_energy_dfs)
            combined_filename = os.path.join(output_dir, defect_type, f"{material}_{defect_type}_combined.csv")
            combined_df.to_csv(combined_filename, index=False)
            
            # Plot to combined figure
            if not combined_df.empty:
                # Use actual column names from DataFrame
                if 'fermi_level' in combined_df.columns and 'formation_energy' in combined_df.columns:
                    ax.plot(combined_df['fermi_level'], combined_df['formation_energy'], 
                            label=f'{defect_type.capitalize()}', 
                            marker='o', linestyle='-', markersize=4)
                else:
                    print(f"Columns 'fermi_level' or 'formation_energy' not found in {defect_type} data.")

    # Finalize and save combined plot
    ax.set_xlabel("Fermi Level (eV)")
    ax.set_ylabel("Formation Energy (eV)")
    ax.set_title(f"{material} Defect Formation Energies")
    ax.legend()
    plt.savefig(os.path.join(output_dir, f"{material}_defect_formation_energies.png"), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Defect analysis complete. Results saved in {output_dir}")

if __name__ == '__main__':
    main()