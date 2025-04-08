import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
import os

def load_data(file_path):
    """
    Load data from a CSV file, handling potential errors and cleaning the data.
    
    Args:
    - file_path (str): Path to the CSV file.
    
    Returns:
    - DataFrame: Cleaned DataFrame with volume and energy data.
    """
    try:
        data = pd.read_csv(file_path, delimiter=',', header=None, comment='#')
        data.columns = ['Directory', 'Volume (A^3/atom)', 'Energy per atom (eV/atom)']
        
        # Convert columns to numeric and drop NaNs
        data['Volume (A^3/atom)'] = pd.to_numeric(data['Volume (A^3/atom)'], errors='coerce')
        data['Energy per atom (eV/atom)'] = pd.to_numeric(data['Energy per atom (eV/atom)'], errors='coerce')
        data.dropna(inplace=True)

        if data.empty:
            raise ValueError(f"No valid data available after cleaning for {file_path}. Check the input data format.")
        
        return data
    
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_path}")
    except Exception as e:
        raise RuntimeError(f"Error loading data: {e}")

def birch_murnaghan(V, E0, V0, B0, B0_prime):
    """Standard Birch-Murnaghan equation of state."""
    eta = (V0 / V) ** (1/3)
    return E0 + 9 * B0 * V0 / 16 * ((eta**2 - 1)**3 * B0_prime + 
                                    (eta**2 - 1)**2 * (6 - 4 * eta**2))

def fit_data(Vol, energy, scaling_factors):
    """
    Fit the Birch-Murnaghan equation to energy and scaling factor data.
    
    Args:
    - Vol (array): Array of volumes.
    - energy (array): Array of energies.
    - scaling_factors (array): Array of scaling factors.
    
    Returns:
    - tuple: Parameters from energy fit, parameters from scaling factor fit, and minimum energy information.
    """
    # Check if the lengths of Vol and scaling_factors are the same
    if len(Vol) != len(scaling_factors):
        raise ValueError(f"Length mismatch: Vol has {len(Vol)} elements, scaling_factors has {len(scaling_factors)} elements.")
    
    # Initial guesses for parameters
    V0_guess = Vol[np.argmin(energy)]
    E0_guess = np.min(energy)
    B0_guess = 10  # GPa
    B0_prime_guess = 4
    
    try:
        popt_energy, _ = curve_fit(birch_murnaghan, Vol, energy, p0=[E0_guess, V0_guess, B0_guess, B0_prime_guess])
        popt_sf, _ = curve_fit(birch_murnaghan, Vol, scaling_factors, p0=[1, V0_guess, B0_guess, B0_prime_guess])
    except RuntimeError:
        raise RuntimeError("Curve fitting failed. Check the data and initial parameter guesses.")
    
    # Calculate the volume at the minimum energy
    Vol_fine = np.linspace(Vol.min(), Vol.max(), 1000)
    fit_energy = birch_murnaghan(Vol_fine, *popt_energy)
    
    min_energy_index = np.argmin(fit_energy)
    min_energy = fit_energy[min_energy_index]
    min_volume = Vol_fine[min_energy_index]

    # Calculate the corresponding scaling factor at the minimum volume
    fit_scaling_factor = birch_murnaghan(min_volume, *popt_sf)

    return popt_energy, popt_sf, min_volume, min_energy, fit_scaling_factor

def plot_results(Vol, energy, scaling_factors, popt_energy, popt_sf, min_volume, min_energy, fit_scaling_factor, title, ax):
    """
    Plot the fitting results for energy and scaling factors.
    
    Args:
    - Vol (array): Array of volumes.
    - energy (array): Array of energies.
    - scaling_factors (array): Array of scaling factors.
    - popt_energy (array): Fitting parameters for energy.
    - popt_sf (array): Fitting parameters for scaling factors.
    - min_volume (float): Volume at the minimum energy.
    - min_energy (float): Minimum energy value.
    - fit_scaling_factor (float): Scaling factor at the minimum energy and volume.
    - title (str): Title of the plot.
    - ax: Matplotlib axes to plot on.
    """
    # Fitted curve
    Vol_fine = np.linspace(Vol.min(), Vol.max(), 1000)
    fit_energy = birch_murnaghan(Vol_fine, *popt_energy)
    fit_sf = birch_murnaghan(Vol_fine, *popt_sf)
    
    # Plot Energy data
    ax[0].scatter(Vol, energy, label='Energy Data', color='blue')
    ax[0].plot(Vol_fine, fit_energy, label='Birch-Murnaghan Fit', color='red')
    ax[0].scatter(min_volume, min_energy, color='green', label='Min Energy Point', zorder=5)
    
    # Annotate minimum energy point
    ax[0].text(min_volume, min_energy, f'Min E: {min_energy:.4f} eV\nVol: {min_volume:.4f} A³/atom\nSF: {fit_scaling_factor:.4f}', 
                verticalalignment='bottom', horizontalalignment='right', color='green', fontsize=9)
    
    ax[0].set_ylabel('Energy (eV/atom)')
    ax[0].set_xlabel('Volume (A^3/atom)')
    ax[0].set_title(f"{title} - Energy Fit")
    ax[0].legend(loc='upper left')
  
    # Plot Scaling Factor
    ax[1].scatter(Vol, scaling_factors, label='Scaling Factor Data', color='purple')
    ax[1].plot(Vol_fine, fit_sf, label='Scaling Factor Fit', color='black')
    ax[1].scatter(min_volume, fit_scaling_factor, color='green', label='Min Scaling Factor Point', zorder=5)
    
    # Annotate minimum scaling factor point
    ax[1].text(min_volume, fit_scaling_factor, f'Scaling Factor: {fit_scaling_factor:.4f}', 
                verticalalignment='bottom', horizontalalignment='right', color='green', fontsize=9)
    
    ax[1].set_ylabel('Scaling Factor')
    ax[1].set_xlabel('Volume (A^3/atom)')
    ax[1].set_title(f"{title} - Scaling Factor Fit")
    ax[1].legend(loc='upper left')

# Define file paths
file_path_ISIF2 = './energy_vol_isif2.csv'
file_path_ISIF4 = './energy_vol_isif4.csv'

# Load data
data_ISIF2 = load_data(file_path_ISIF2)
data_ISIF4 = load_data(file_path_ISIF4)

# Extract volume and energy data for ISIF2 and ISIF4
Vol_ISIF2 = data_ISIF2['Volume (A^3/atom)'].values
energy_ISIF2 = data_ISIF2['Energy per atom (eV/atom)'].values

Vol_ISIF4 = data_ISIF4['Volume (A^3/atom)'].values
energy_ISIF4 = data_ISIF4['Energy per atom (eV/atom)'].values

# Define scaling factors
scaling_factors_ISIF2 = np.array([0.97, 0.98, 0.99, 1.0, 1.01, 1.02, 1.03])
scaling_factors_ISIF4 = scaling_factors_ISIF2.copy()  # Example scaling factors for ISIF4

# Check and adjust scaling factors to match the length of Vol
if len(Vol_ISIF2) != len(scaling_factors_ISIF2):
    print(f"Length mismatch: Vol_ISIF2 has {len(Vol_ISIF2)} elements, scaling_factors_ISIF2 has {len(scaling_factors_ISIF2)} elements.")
    raise ValueError("Scaling factors must match the number of data points.")

if len(Vol_ISIF4) != len(scaling_factors_ISIF4):
    print(f"Length mismatch: Vol_ISIF4 has {len(Vol_ISIF4)} elements, scaling_factors_ISIF4 has {len(scaling_factors_ISIF4)} elements.")
    raise ValueError("Scaling factors must match the number of data points.")

# Fit data and get minimum energy info
popt_energy_ISIF2, popt_sf_ISIF2, min_volume_ISIF2, min_energy_ISIF2, fit_scaling_factor_ISIF2 = fit_data(Vol_ISIF2, energy_ISIF2, scaling_factors_ISIF2)
popt_energy_ISIF4, popt_sf_ISIF4, min_volume_ISIF4, min_energy_ISIF4, fit_scaling_factor_ISIF4 = fit_data(Vol_ISIF4, energy_ISIF4, scaling_factors_ISIF4)

# Prepare for plotting
fig, ax = plt.subplots(2, 2, figsize=(12, 10))

# Plot results for ISIF2
plot_results(Vol_ISIF2, energy_ISIF2, scaling_factors_ISIF2, popt_energy_ISIF2, popt_sf_ISIF2, min_volume_ISIF2, min_energy_ISIF2, fit_scaling_factor_ISIF2, "ISIF2", ax[0])
    
# Plot results for ISIF4
plot_results(Vol_ISIF4, energy_ISIF4, scaling_factors_ISIF4, popt_energy_ISIF4, popt_sf_ISIF4, min_volume_ISIF4, min_energy_ISIF4, fit_scaling_factor_ISIF4, "ISIF4", ax[1])
plt.tight_layout()
plt.savefig('Cr_FM_EOS.pdf', dpi=200)
plt.show()

# Print minimum energy and scaling factor information
print(f"ISIF2 - Volume at minimum energy: {min_volume_ISIF2:.4f} A^3/atom, Minimum energy: {min_energy_ISIF2:.4f} eV/atom, Scaling factor: {fit_scaling_factor_ISIF2:.4f}")
print(f"ISIF4 - Volume at minimum energy: {min_volume_ISIF4:.4f} A^3/atom, Minimum energy: {min_energy_ISIF4:.4f} eV/atom, Scaling factor: {fit_scaling_factor_ISIF4:.4f}")