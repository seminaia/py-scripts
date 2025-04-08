from monty.serialization import dumpfn, loadfn
from doped.chemical_potentials import CompetingPhasesAnalyzer
from pymatgen.analysis.chempot_diagram import ChemicalPotentialDiagram
from pymatgen.analysis.phase_diagram import PhaseDiagram, PDPlotter
from pymatgen.core.periodic_table import Element
from pymatgen.core.composition import Composition
from pymatgen.ext.matproj import MPRester
import matplotlib.pyplot as plt
import os
import pandas as pd

# Configuration
elements = ["La", "Ni", "O"]
material = "La2NiO4"
output_dir = f"./{material}_results/"
csv = f"{material}_formation_energies.csv"
os.makedirs(output_dir, exist_ok=True)

try:
    # Step 1: Connect to Materials Project and fetch entries
    with MPRester() as mpr:
        print("Successfully connected to Materials Project!")

        # Query entries for the specified chemical system
        print(f"Querying materials for system: {', '.join(elements)}...")
        entries = mpr.get_entries_in_chemsys(elements)
        entry = entries.sort(key=lambda x: x.energy)
        if not entries:
            raise ValueError("No entries found for the specified chemical system.")
        print(f"Fetched {len(entries)} entries.")

    # Step 2: Create PhaseDiagram and plot
        print("Creating phase diagram...")
        pd = PhaseDiagram(entries)
        chempot_elements = [Element("La"), Element("Ni"), Element("O")]
        plotter = PDPlotter(pd, backend="matplotlib",show_unstable=0)
        plot = plotter.get_plot()        
        plot_file = os.path.join(output_dir, f"{material}_phase_diagram.png")
        plt.savefig(plot_file)
        print(f"Phase diagram saved to {plot_file}")
    # Step 3: Analyze competing phases
    material_composition = Composition(material)
    cpa = CompetingPhasesAnalyzer(material_composition)

    # Load formation energy data from CSV
    cpa.from_vaspruns(path= f"{material}_bulk", folder= "vasp_std")
    cpa.from_csv(csv_path=csv)

    # Calculate and save chemical potential limits
    chempots_csv = os.path.join(output_dir, f"{material}_chem_pots_lim.csv")
    cpa.calculate_chempots(csv_path=chempots_csv,verbose=True)
    print(f"Chemical potentials saved to {chempots_csv}")

    # Save chemical potentials to JSON
    chempots_json = os.path.join(output_dir, f"{material}_chem_pots_lim.json")
    dumpfn(cpa.chempots, fn=chempots_json)
    print(f"Chemical potentials JSON saved to {chempots_json}")

    # Step 4: Visualize chemical potential limits
    chempots = loadfn(chempots_json)
    cpd = ChemicalPotentialDiagram(chempots)
    cpd_plot = cpd.get_plot(formulas_to_draw=["La2NiO4"])
    cpd_plot_file = os.path.join(output_dir, f"{material}_chem_pots_lim.png")
    cpd_plot.write_image(cpd_plot_file)
    print(f"Chemical potential limits diagram saved to {cpd_plot_file}")

except FileNotFoundError as e:
    print(f"File error: {e}")
except ValueError as e:
    print(f"Value error: {e}")
except Exception as e:
    print(f"An unexpected error occurred: {e}")
