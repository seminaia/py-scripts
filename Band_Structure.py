import pymatgen
from pymatgen.electronic_structure.plotter import BSPlotter, DosPlotter
from pymatgen.io.vasp.outputs import BSVasprun
import matplotlib.pyplot as plt

# Load VASP output
path = 'vasprun.xml'
run = BSVasprun(path, parse_projected_eigen=True, separate_spins=True)
bs = run.get_band_structure("KPOINTS")
fermi_energy = bs.efermi

# Print band structure details
vbm = bs.get_vbm()['energy'] - fermi_energy  # VBM relative to Fermi energy
cbm = bs.get_cbm()['energy'] - fermi_energy  # CBM relative to Fermi energy
band_gap = cbm - vbm

print(f'VBM: {vbm:.3f} eV')
print(f'CBM: {cbm:.3f} eV')
print(f'Band Gap: {band_gap:.3f} eV')
print("Number of Bands:", bs.nb_bands)
print("Number of k-points:", len(bs.kpoints))

# Check if the material is metallic
if bs.is_metal():
    print("The material is metallic.")
else:
    print("The material is semiconducting.")

# Create band structure plot
bsplot = BSPlotter(bs)
bsplot.get_plot(ylim=(-7.5, 5), zero_to_efermi=True, vbm_cbm_marker=True)


# Add title and labels
ax = plt.gca()
ax.set_title("LNO Band Structure", fontsize=20)
xlim = ax.get_xlim()
ax.hlines(0, xlim[0], xlim[1], linestyles="dashed", colors="black")
ax.plot((), (), "b-", label="Spin Up")
ax.plot((), (), "r--", label="Spin Down")
ax.legend(fontsize=16, loc="upper left")

# Fill band gap region
if not bs.is_metal():
    plt.fill_between(
        [0, len(bs.kpoints)],
        vbm,
        cbm,
        color='gray',
        alpha=0.3,
        label='Band Gap'
    )

# Optionally add grid
ax.grid(True, which='both', linestyle='--', linewidth=0.5)

# Save and show plot
plt.savefig('LMO_BS.pdf', dpi=500)
plt.show()