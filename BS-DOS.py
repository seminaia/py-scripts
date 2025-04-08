import os
import numpy as np
import matplotlib.pyplot as plt
from pymatgen.io.vasp.outputs import Vasprun
from pymatgen.electronic_structure.plotter import BSDOSPlotter

def read_kpoints(file_path):
    """
    Read k-points from a KPOINTS file and return them as a NumPy ndarray.
    Supports Line-mode, Explicit mode, and Reciprocal mode.
    """
    with open(file_path, 'r') as file:
        lines = file.readlines()
    
    # Determine the mode of the KPOINTS file
    mode = lines[2].strip()  # Third line specifies the mode
    kpoints = []  # List to store the k-points
    
    if mode == "Line-Mode":
        # Line-mode: Extract k-points from the file
        for line in lines[4:]:  # Skip the first 4 lines (header and metadata)
            if line.strip() == "":  # Skip empty lines
                continue
            kpoint = list(map(float, line.split()[:3]))  # Extract the first 3 values (k-point coordinates)
            kpoints.append(kpoint)
    elif mode == "Explicit":
        # Explicit mode: Extract k-points and weights
        num_kpoints = int(lines[1].strip())  # Second line specifies the number of k-points
        for line in lines[3:3 + num_kpoints]:  # Read the specified number of k-points
            kpoint = list(map(float, line.split()[:3]))  # Extract the first 3 values (k-point coordinates)
            kpoints.append(kpoint)
    elif mode == "Reciprocal":
        # Reciprocal mode: Extract k-points in reciprocal lattice coordinates
        for line in lines[3:]:  # Skip the first 3 lines (header and metadata)
            if line.strip() == "":  # Skip empty lines
                continue
            kpoint = list(map(float, line.split()[:3]))  # Extract the first 3 values (k-point coordinates)
            kpoints.append(kpoint)
    else:
        raise ValueError("Unsupported KPOINTS file format. Supported modes: Line-mode, Explicit, Reciprocal.")
    
    # Convert the list of k-points to a NumPy ndarray
    kpoints_array = np.array(kpoints)
    return kpoints_array

# Base directory containing all U directories and HSE directory
base_dir = './'  # Change this to the path where your U directories and HSE directory are located

# Initialize BSDOS plotter
bsd_plotter = BSDOSPlotter(bs_projection='elements', dos_projection='elements', font='DejaVu Sans')

# Create a figure for combined plots
fig, ax = plt.subplots(figsize=(12, 8))

# Loop over each directory (U_* and HSE)
for dir_name in sorted(os.listdir(base_dir)):
    dir_path = os.path.join(base_dir, dir_name)
    
    # Check if the directory is either U_* or HSE
    if os.path.isdir(dir_path) and (dir_name.startswith('UU') or dir_name.startswith('R2UU_')):
        print(f"Processing directory: {dir_name}")
        
        # Paths to vasprun.xml and KPOINTS files
        vasprun_path = os.path.join(dir_path, 'vasprun.xml.gz')
        kpoints_path = os.path.join(dir_path, 'KPATH.in')
        
        try:
            # Load VASP output
            result = Vasprun(vasprun_path, parse_potcar_file=False, separate_spins=True)

            # Get complete DOS and projected DOS
            complete_dos = result.complete_dos
            

            # Get band structure
            kpoints_array = read_kpoints(kpoints_path)
            band_structure = result.get_band_structure(
                kpoints_path,
                efermi=complete_dos.efermi,  # Use the Fermi level from the DOS
                line_mode=True
            )
            # Add band structure and DOS to the plot
            label = f"{dir_name}"  # Use directory name as the label
            bsd_plotter.get_plot(band_structure, complete_dos)
            # Save and show plot
            plt.tight_layout()
            plt.savefig('TDOS.pdf', dpi=300)
            plt.show()

        except Exception as e:
            print(f"Error processing {dir_name}: {e}")

# Customize plot labels and legend
ax.set_title('Combined Band Structure and Density of States for All U Values and HSE')
ax.set_xlabel('Wave Vector')
ax.set_ylabel('Energy (eV)')
