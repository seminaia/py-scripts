import os
from pymatgen.electronic_structure.plotter import DosPlotter
from pymatgen.io.vasp.outputs import Vasprun
from pymatgen.electronic_structure.core import OrbitalType
import matplotlib.pyplot as plt

def plot_dos(vasprun_paths, labels, colors, output_file='TDOS.pdf', xlim=(-2, 2), ylim=(-1, 1)):
    """Plot total and specific orbital-projected density of states from multiple calculations."""
    band_gaps = []  # Initialize list to store band gap information
    
    try:
        plotter = DosPlotter()
        
        for i, vasprun_path in enumerate(vasprun_paths):
            try:
                label = labels[i] if i < len(labels) else f"Calculation {i+1}"
                color = colors[i] if i < len(colors) else None
                
                # Load VASP results
                vr = Vasprun(vasprun_path, parse_potcar_file=False, separate_spins=True)
                
                # Get DOS and Fermi energy
                complete_dos = vr.complete_dos
                fermi_energy = vr.efermi  # Direct access from Vasprun

                # Calculate band gap
                band_structure = vr.get_band_structure()
                bg_info = {
                    'label': label,
                    'fermi': fermi_energy,
                    'energy_gap': None,
                    'transition': None,
                    'error': None
                }
                
                if band_structure:
                    bg = band_structure.get_band_gap()
                    if bg['energy'] > 0:
                        bg_info.update({
                            'energy_gap': bg['energy'],
                            'transition': bg['transition']
                        })
                    else:
                        bg_info['error'] = "No band gap (metallic)"
                else:
                    bg_info['error'] = "No band structure found"
                
                band_gaps.append(bg_info)

                # total DOS
                plotter.add_dos(f'Total DOS ({label})', complete_dos)

                # Element projections (customize as needed)
                elements = complete_dos.structure.composition.elements
                orbital_mapping = {
                    #'O': (OrbitalType.p, f"O p ({label})"),
                    #'Nd': (OrbitalType.f, f"Nd f ({label})"),
                    #'La': (OrbitalType.d, f"La d ({label})"),
                    #'Ni' : (OrbitalType.d, f"Ni d ({label})")
                }
                
                for el in elements:
                    el_symbol = el.symbol
                    if el_symbol in orbital_mapping:
                        orbital, orb_label = orbital_mapping[el_symbol]
                        try:
                            spd_dos = complete_dos.get_element_spd_dos(el)
                            if orbital in spd_dos:
                                plotter.add_dos(orb_label, spd_dos[orbital])
                        except KeyError:
                            print(f"No projected DOS for {el_symbol} in {vasprun_path}")

            except Exception as e:
                print(f"Error processing {vasprun_path}: {str(e)}")
                continue

        # Generate plot
        plt.figure(figsize=(10, 8))
        plotter.get_plot(xlim=xlim, ylim=ylim, beta_dashed=True)

        # Customize plot
        ax = plt.gca()
        ax.set_xlabel('Energy - E$_F$ (eV)', fontsize=14)
        ax.set_ylabel('DOS (states/eV)', fontsize=14)
        ax.axvline(0, color='gray', linestyle='--', alpha=0.7)
        ax.tick_params(axis='both', which='major', labelsize=12)
        
        # Legend formatting
        handles, labels_legend = ax.get_legend_handles_labels()
        ax.legend(handles, labels_legend, loc='upper left', 
                 bbox_to_anchor=(1.05, 1), frameon=False, fontsize=12)
        
        plt.title('Total DOS', fontsize=16, pad=20)
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        
        # Generate and print band gap summary, and save to file
        summary_lines = ["Band Gap Summary:"]
        for bg in band_gaps:
            summary_lines.append(f"\n{bg['label']}:")
            summary_lines.append(f"  Fermi Energy: {bg['fermi']:.3f} eV")
            if bg['error']:
                summary_lines.append(f"  Error: {bg['error']}")
            else:
                summary_lines.append(f"  Band Gap: {bg['energy_gap']:.3f} eV")
                summary_lines.append(f"  Transition: {bg['transition']}")
        summary_text = '\n'.join(summary_lines)
        print(summary_text)
        
        # Write to text file
        txt_filename = os.path.splitext(output_file)[0] + '_bandgaps.txt'
        with open(txt_filename, 'w') as f:
            f.write(summary_text)

    except Exception as e:
        print(f'Critical error: {str(e)}')

if __name__ == '__main__':
    vasprun_paths = [
        'R2U_6/vasprun.xml.gz',
        'R2U_7/vasprun.xml.gz',
        'R2U_8/vasprun.xml.gz',
        'R2U_9/vasprun.xml.gz',
        'R2U_10/vasprun.xml.gz',
        'R2/vasprun.xml.gz',
        'HSE/vasprun.xml.gz'
    ]
    
    labels = ['R2U_6','R2U_7','R2U_8','R2U_9','R2U_10','R2','HSE'] 
    colors = ['blue','red','violet','orange','green','yellow','black']
    
    plot_dos(
        vasprun_paths=vasprun_paths,
        labels=labels,
        colors=colors,
        output_file='R2-TDOS.pdf',
        xlim=(-2, 2),
        ylim=(-5, 5)
    )