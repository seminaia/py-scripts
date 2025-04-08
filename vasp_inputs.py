import os
from pymatgen.core.structure import Structure
from pymatgen.core import Lattice
from pymatgen.io.vasp.sets import MPRelaxSet, MPStaticSet, MPScanRelaxSet, MPScanStaticSet
from pymatgen.io.vasp.inputs import Poscar
from collections import OrderedDict
from mp_api.client import MPRester
import numpy as np
from scipy.optimize import curve_fit

##############################################################################
#                           Utility Functions
###############################################################################

def extract_elements(structure):
    """
    Return a list of unique elements (species) from a pymatgen Structure.
    """
    unique_elements = OrderedDict()
    for site in structure:
        unique_elements[site.species_string] = None
    return list(unique_elements.keys())

def write_file_safe(filepath, content):
    """
    Safely write content to a file, handling any IO errors.
    """
    try:
        with open(filepath, 'w') as f:
            f.write(content)
    except IOError as e:
        print(f"Error writing to file {filepath}: {e}")

def update_poscar_scaling_factor(poscar_path, scaling_factor):
    """
    Update the second line of a POSCAR file to set the scaling factor.
    """
    if not os.path.exists(poscar_path):
        print(f"Cannot update POSCAR scaling factor. File not found: {poscar_path}")
        return

    with open(poscar_path, "r") as file:
        poscar_lines = file.readlines()
    poscar_lines[1] = f"{scaling_factor}\n"
    with open(poscar_path, "w") as file:
        file.writelines(poscar_lines)

def make_directory(path):
    """
    Create a directory if it does not exist.
    """
    os.makedirs(path, exist_ok=True)

###############################################################################
#                           Magnetic Moment Assignment
##############################################################################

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

################################################################ ###############
#                           Job Script Generation
###############################################################################

def create_job_script_relax(filename, scaling_factor, email):
    """
    Create a Slurm job script for relaxation steps.
    """
    script_content = f"""#!/bin/bash
#SBATCH --job-name=Relax_{scaling_factor}
#SBATCH -o job_relax.out
#SBATCH -e job_relax.err
#SBATCH -p general
#SBATCH -N 4
#SBATCH -n 400
#SBATCH -t 48:00:00
#SBATCH --mail-type=end,fail 
#SBATCH --mail-user={email}

module load vasp/6.4.2/standard
time srun --mpi=pmi2 vasp > vasp.out

# Check if relax (ISIF=2) finished properly
if [ `grep -c "reached required accuracy" vasp.out` -ne "0" ]
then
    rm -f  INCAR POSCAR
    
    cp INCAR_RELAX_ISIF_4 INCAR
    cp OUTCAR OUTCAR_RELAX_ISIF_2
    cp OSZICAR OSZICAR_RELAX_ISIF_2
    cp CONTCAR CONTCAR_RELAX_ISIF_2
    cp CONTCAR POSCAR

    time python update_mag.py
    time srun --mpi=pmi2 vasp > vasp.out
else
    echo "The relax-ISIF=2 calculation did not finish successfully!"
fi
rm -f vasprun.xml W* vk*.sh
"""
    write_file_safe(filename, script_content)

def create_job_script_static(filename, scaling_factor, email):
    """
    Create a Slurm job script for static calculation.
    """
    script_content = f"""#!/bin/bash
#SBATCH --job-name=Static_{scaling_factor}
#SBATCH -o job_static.out
#SBATCH -e job_static.err
#SBATCH --mem=4g
#SBATCH -N 4
#SBATCH -n 320 
#SBATCH -t 48:00:00
#SBATCH --mail-type=end,fail 
#SBATCH --mail-user={email}

module load vasp/6.4.2/standard
time srun --mpi=pmi2 vasp > vasp.out

rm -f vasprun.xml W* vk*.sh
"""
    write_file_safe(filename, script_content)

###############################################################################
#                           Master Submission Script
###############################################################################

def create_master_submission_script(script_path, subfolders_name_relax, subfolders_name_static):
    """
    Create a master submission script that loops over subfolders and submits jobs.
    """
    script_content = f"""#!/bin/bash

for dir in {{FM,AFM,NM,PM}}/{subfolders_name_relax}/lattice_*; do
    folder_name=$(basename "$(dirname "$dir")")
    mag_type=$(basename "$dir")
    
    # Copy update_mag.py if needed
    cp update_mag.py "$dir"
    
    # Navigate to the directory
    cd "$dir"
    
    # If a relax script is found, prepare and submit it
    if [ -f submit_job_relax.sh ]; then
        cp INCAR_RELAX_ISIF_2 INCAR

        sbatch submit_job_relax.sh
    fi

    cd ../../../  # Go back three levels to the base directory
done

for dir in {subfolders_name_static}/lattice_*/{{FM,AFM,PM,NM}}; do
    folder_name=$(basename "$(dirname "$dir")")
    mag_type=$(basename "$dir")
    cp update_mag.py "$dir"
    # Navigate to the directory
    cd "$dir"
    
    # If a static script is found, prepare and submit it
    if [ -f submit_job_static.sh ]; then
        cp INCAR_STATIC_ISIF_4 INCAR
        
        # Copy relaxed OUTCAR and CONTCAR from corresponding relax folder
        cp ../../../eos_relax/"$folder_name"/"$mag_type"/OUTCAR ./
        cp ../../../eos_relax/"$folder_name"/"$mag_type"/CONTCAR ./POSCAR
        
        python update_mag.py     
        sbatch  submit_job_static.sh
    fi

    cd ../../../
done
"""
    write_file_safe(script_path, script_content)

def fetch_structure_from_materials_project(material_id: str) -> Structure:
    """Fetch structure from Materials Project."""
    try:
        with MPRester() as mpr:
            entries = mpr.get_structure_by_material_id(material_id, conventional_unit_cell=True)
            if not entries:
                raise ValueError(f"No entries found for material ID: {material_id}")
            structure = entries
            print(f"Fetched structure for {material_id} successfully.")
            return structure
    except Exception as e:
        print(f"Failed to fetch structure for {material_id}: {e}")
        raise

def birch_murnaghan(v, e0, v0, b0, b_prime):
    V = (v / v0)**(2/3) - 1
    return e0 + 9/16 * b0 * v0 * (V**2 * (V + 1) - (b_prime - 4) * V**3)

def fit_eos(eos_data):
    volumes = np.array([data[0] for data in eos_data])
    energies = np.array([data[1] for data in eos_data])
    
    initial_guess = [energies.min(), volumes[np.argmin(energies)], 100, 4]
    params, _ = curve_fit(birch_murnaghan, volumes, energies, p0=initial_guess)
    
    equilibrium_volume, lowest_energy = params[1], params[0]
    return equilibrium_volume, lowest_energy

if __name__ == "__main__":
    
    # --------------------- Flags to Control Calculations ---------------------
    generate_relax = True
    generate_static = False
    material_id = "mp-8633"  # Valid ID for bcc Fe
    element = "Cr"

    # Fetch structure from Materials Project
    prim_struc = fetch_structure_from_materials_project(material_id)
    structure = prim_struc
    
    # ------------------- Define Element Properties  & Magnetism ---------------
    element_properties = {
        'Cr': {'charge': +3, 'magmom': 2.0, 'LDAUL': -1, 'LDAUU': 0.0, 'LDAUJ': 0.0},
    }
    
    # Magnetic configurations to consider
    magnetic_types = ['FM', 'AFM', 'NM']

    # Extract elements present in the structure
    elements = extract_elements(structure)

    for el in elements:
        if el not in element_properties:
            raise KeyError(f"Element '{el}' not found in element_properties!")
    
    # ------------------- Base INCAR Parameters (Common) ----------------------
    base_incar_params = {
        "SYSTEM": "Cr",  # Update system name
        "ALGO": "Normal",
        "EDIFF": 1e-7,
        "IBRION": 2,
        "ICHARG": 2,
        "ISMEAR": 0,
        "KPAR": 8,
        "LCHARG": False,
        "LMAXMIX": 6,
        "LORBIT": 11,
        "LREAL": 'False',
        "LWAVE": False,
        "NSW": 100,
        "PREC": "Accurate",
        "METAGGA": "R2SCAN",  # Specify R2SCAN
        "LASPH": True,         # Required for R2SCAN
        "GGA_COMPAT": False,   # Required for R2SCAN
    }

    hse_incar = {
        "AEXX": 0.25,
        "HFSCREEN": 0.2,
        "LHFCALC": True,
        "PRECFOCK": "Fast"   
    }
    
    pbe_u_incar = {
        "LDAU": True,
        "LDATYPE": 2,
        "LDAUL": [element_properties[el]["LDAUL"] for el in elements],
        "LDAUU": [element_properties[el]["LDAUU"] for el in elements],
        "LDAUJ": [element_properties[el]["LDAUJ"] for el in elements],
    }
    
    hse_incar_params = base_incar_params.copy()
    hse_incar_params.update(hse_incar)   
    
    pbe_u_incar_params = base_incar_params.copy()
    pbe_u_incar_params.update(pbe_u_incar) 
    
    incar_param = pbe_u_incar_params
    
    # ------------------ Scaling Factors  & Directories ------------------------
    scaling_factors = [0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03]
    local_base_dir = "Cr_FCC"  # Update directory name
    sub_dir_relax = "Bulk_relax"
    sub_dir_static = "Bulk_static"

    # Create base directory
    make_directory(local_base_dir)

    # ------------------ Loop over Magnetic Types ---------------------------
    for magnetic_type in magnetic_types:
        mag_dir = os.path.join(local_base_dir, magnetic_type)
        make_directory(mag_dir)
        
        # Update ISPIN based on magnetic type
        if magnetic_type in ['FM', 'AFM']:
            incar_param["ISPIN"] = 2
        else:
            incar_param["ISPIN"] = 1
        
        # Assign magnetic moments
        magmom = assign_magnetic_moments(structure, magnetic_type, element_properties)
        ordered_structure = structure.copy()
        ordered_structure.add_site_property("magmom", magmom)
        ordered_structure.add_oxidation_state_by_element({el: element_properties[el]["charge"] for el in elements})
        
        # ------------------ Loop over Scaling Factors ---------------------------
        for sf in scaling_factors:
            
            # 1) Relaxation
            if generate_relax:
                scaling_dir_relax = os.path.join(mag_dir, sub_dir_relax, f"lattice_{sf:.3f}")
                make_directory(scaling_dir_relax)

                # Create MPRelaxSet for ISIF=2
                relax_set_isif2 = MPScanRelaxSet(ordered_structure, user_incar_settings={"ISIF": 2, "ISTART": 0}, user_kpoints_settings={'reciprocal_density': 100})
                relax_set_isif2.incar.update(incar_param)  # Update with base INCAR parameters
                relax_set_isif2.write_input(scaling_dir_relax)
                relax_set_isif2.incar.write_file(os.path.join(scaling_dir_relax, "INCAR_RELAX_ISIF_2"))

                # Create MPRelaxSet for ISIF=4
                relax_set_isif4 = MPScanRelaxSet(ordered_structure, user_incar_settings={"ISIF": 4, "ISTART": 0})
                relax_set_isif4.incar.update(incar_param)  # Update with base INCAR parameters
                relax_set_isif4.write_input(scaling_dir_relax)
                relax_set_isif4.incar.write_file(os.path.join(scaling_dir_relax, "INCAR_RELAX_ISIF_4"))
                
                # Update scaling factor in the POSCAR
                poscar_path = os.path.join(scaling_dir_relax, "POSCAR")
                update_poscar_scaling_factor(poscar_path, sf)

                # Create job script
                job_script_relax_path = os.path.join(scaling_dir_relax, "submit_job_relax.sh")
                create_job_script_relax(job_script_relax_path, sf, email="ssem@wpi.edu")

            # 2) Static
            if generate_static:
                scaling_dir_static = os.path.join(mag_dir, sub_dir_static, f"lattice_{sf:.3f}")
                make_directory(scaling_dir_static)

                # Create MPStaticSet
                static_set = MPScanStaticSet(ordered_structure, prev_incar=relax_set_isif2.incar, reciprocal_density=300)
                static_set.incar.update(incar_param)  # Update with base INCAR parameters
                static_set.write_input(scaling_dir_static)
                static_set.incar.write_file(os.path.join(scaling_dir_static, "INCAR_STATIC_ISIF_4"))
                
                # Create job script
                job_script_static_path = os.path.join(scaling_dir_static, "submit_job_static.sh")
                create_job_script_static(job_script_static_path, sf, email="ssem@wpi.edu")

    # ------------------ Create Master Submission Script ---------------------
    master_script_path = os.path.join(local_base_dir, "submit_all_jobs.sh")
    create_master_submission_script(
        master_script_path,
        subfolders_name_relax=sub_dir_relax,
        subfolders_name_static=sub_dir_static
    )
    
    # Make the master script executable
    os.system(f"chmod +x {master_script_path}")

    print("All input files and job scripts have been generated successfully.")