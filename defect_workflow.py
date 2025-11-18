"""Unified defect-analysis workflow utilities.

This module consolidates the two standalone scripts that were handling
chemical-potential selection / formation-energy plotting and the broader
defect thermodynamics pipeline.  The shared helpers remove duplicated
CONFIG handling and directory management while exposing two entrypoints:

* ``python defect_workflow.py plot --chempot-source json``
  Uses the combined formation-energy CSV to regenerate a defect-formation
  diagram with the selected chemical potentials.

* ``python defect_workflow.py process``
  Runs the full doped-based defect processing pipeline (dielectric
  extraction, per-category thermodynamics, combined summary, and
  concentration plots).

Both entrypoints share the same configuration and directory setup so the
workflow only has to be defined once.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import logging
import os
import re
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.colors
from matplotlib import colormaps
import numpy as np
import pandas as pd

from monty.serialization import dumpfn, loadfn
from pymatgen.io.vasp.outputs import Outcar, Vasprun

import doped
from doped.analysis import DefectsParser
from doped.core import DefectEntry
from doped.chemical_potentials import CompetingPhases, CompetingPhasesAnalyzer
from doped.thermodynamics import DefectThermodynamics, get_e_h_concs, get_fermi_dos

# --- Configuration -----------------------------------------------------------------

@dataclass
class WorkflowConfig:
    material: str = "La2NiO4"
    elements: List[str] = None
    defect_categories: List[str] = None
    defect_dir: List[str] = None
    e_above_hull: float = 0.09
    processes: int = 1

    def __post_init__(self) -> None:
        if self.elements is None:
            self.elements = ["La", "Ni", "O"]
        if self.defect_categories is None:
            self.defect_categories = ["Interstitial", "Vacancy"]
        if self.defect_dir is None:
            self.defect_dir = ["Interstitial3", "Vacancy3", "Combined3"]


CHEMPOT_SETS = {
    "json": {"values": None, "phase": "JSON Phase"},
    "set1": {
        "values": {"La": -8.820154, "Ni": 1.317339, "O": 0.000000},
        "phase": "La2NiO4-La2O3-O2",
    },
    "set2": {
        "values": {"La": -4.477836, "Ni": 3.870668, "O": -2.846086},
        "phase": "La2NiO4-La2O3-NiO",
    },
}

# --- Logging -----------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler()],
)


# --- Shared helpers ---------------------------------------------------------------

def setup_directories(config: WorkflowConfig) -> Dict[str, Path]:
    """Create directory structure and return paths.

    All workflow steps reuse this helper so directories are created once.
    """
    base_dir = Path(f"{config.material}_results")
    paths: Dict[str, Path | Dict[str, Path]] = {
        "base": base_dir,
        "dielectric": base_dir / "dielectric",
        "phase_diagrams": base_dir / "phase_diagrams",
        "chempot": base_dir / "chemical_potentials3",
        "defects": {cat: base_dir / cat for cat in config.defect_dir},
    }

    for path in paths.values():
        if isinstance(path, dict):
            for p in path.values():
                p.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)
    return paths


def load_chemical_potentials(
    config: WorkflowConfig, paths: Dict[str, Path], source: str
) -> Tuple[Dict[str, float], str]:
    """Load chemical potentials from JSON or a predefined set."""
    source = source.lower()
    if source not in CHEMPOT_SETS:
        raise ValueError(f"Unknown chemical potential source '{source}'.")

    if source == "json":
        chempots = loadfn(paths["chempot"] / "chemical_potentials.json")
        limits_wrt_el_refs = chempots.get("limits_wrt_el_refs", {})
        if limits_wrt_el_refs:
            phase_name, limit_values = next(iter(limits_wrt_el_refs.items()))
            chemical_potentials = {
                element: limit_values.get(element, 0) for element in config.elements
            }
        else:
            chemical_potentials = {
                element: chempots.get(f"μ_{element}", 0) for element in config.elements
            }
            phase_name = "Default JSON"
    else:
        chempot_set = CHEMPOT_SETS[source]
        chemical_potentials = chempot_set["values"]
        phase_name = chempot_set["phase"]

    logger.info("Using %s chemical potentials", source.upper())
    logger.info("Phase: %s", phase_name)
    logger.info("Chemical potentials: %s", chemical_potentials)
    return chemical_potentials, phase_name


def load_bulk_band_properties(config: WorkflowConfig) -> Tuple[Vasprun, float, float, float]:
    """Load bulk Vasprun and extract band gap information."""
    bulk_dir = Path(f"{config.material}_bulk") / "PBE_DOS" / "DOS_8"
    bulk_vasprun_path = bulk_dir / "vasprun.xml"
    bulk_vr = Vasprun(str(bulk_vasprun_path))
    band_gap_info = bulk_vr.eigenvalue_band_properties
    band_gap = band_gap_info[0] if isinstance(band_gap_info[0], (int, float)) else band_gap_info[0][0]
    vbm = 0.0
    cbm = vbm + band_gap
    logger.info("Band gap: %.3f eV | VBM: %.3f eV | CBM: %.3f eV", band_gap, vbm, cbm)
    return bulk_vr, band_gap, vbm, cbm


# --- Defect formation plotting ----------------------------------------------------

def get_composition_changes(defect_name: str, elements: Iterable[str]) -> Dict[str, int]:
    """Automatically determine composition changes for any defect name."""
    comp_changes = {element: 0 for element in elements}

    if defect_name in {"Electrons", "Holes"}:
        return comp_changes

    vacancy_match = re.match(r"^v_([A-Z][a-z]?)", defect_name)
    if vacancy_match:
        element = vacancy_match.group(1)
        if element in comp_changes:
            comp_changes[element] = -1
        return comp_changes

    interstitial_match = re.match(r"^([A-Z][a-z]?)_i", defect_name)
    if interstitial_match:
        element = interstitial_match.group(1)
        if element in comp_changes:
            comp_changes[element] = 1
        return comp_changes

    substitution_match = re.match(r"^([A-Z][a-z]*)_([A-Z][a-z]*)$", defect_name)
    if substitution_match:
        elem1, elem2 = substitution_match.groups()
        if elem1 in comp_changes and elem2 in comp_changes:
            comp_changes[elem1] = 1
            comp_changes[elem2] = -1
        return comp_changes

    for element in elements:
        if element in defect_name:
            if defect_name.startswith(element):
                comp_changes[element] = 1
            elif f"v_{element}" in defect_name:
                comp_changes[element] = -1
            break

    return comp_changes


def get_base_defect_name(defect_name: str) -> str:
    match = re.match(r"^(.*?)_[+-]?\d+$", defect_name)
    return match.group(1) if match else defect_name


def plot_formation_energies_from_csv(
    config: WorkflowConfig, paths: Dict[str, Path], chempots: Dict[str, float], phase_name: str
) -> Path:
    """Generate a defect-formation-energy plot from a combined CSV file."""
    bulk_vr, band_gap, vbm, cbm = load_bulk_band_properties(config)

    csv_path = paths["defects"][config.defect_dir[-1]] / "combined_formation_energies.csv"
    df = pd.read_csv(csv_path)

    base_defects = sorted({get_base_defect_name(defect) for defect in df["Defect"].unique()})
    defect_color = {defect: f"C{i % 10}" for i, defect in enumerate(base_defects)}
    fermi_range = np.linspace(-0.5, band_gap + 0.5, 500)

    plt.figure(figsize=(12, 8))
    for base_defect in base_defects:
        color = defect_color.get(base_defect, "black")
        defect_entries = df[df["Defect"].str.startswith(base_defect)]
        if defect_entries.empty:
            continue

        comp_changes = get_composition_changes(base_defect, config.elements)
        chem_pot_term = sum(comp_changes[element] * chempots[element] for element in config.elements)

        energy_curves = []
        for _, row in defect_entries.iterrows():
            e_0 = row["ΔEʳᵃʷ"] + row["qE_VBM"] + row["E_corr"] - chem_pot_term
            energy_curve = e_0 + row["q"] * fermi_range
            energy_curves.append(energy_curve)

        energy_curves = np.array(energy_curves)
        min_energy = np.min(energy_curves, axis=0)
        plt.plot(fermi_range, min_energy, color=color, linewidth=2, label=base_defect)

        if len(energy_curves) > 1:
            charge_indices = np.argmin(energy_curves, axis=0)
            transition_indices = np.where(np.diff(charge_indices) != 0)[0]
            for idx in transition_indices:
                x1, x2 = fermi_range[idx], fermi_range[idx + 1]
                i = charge_indices[idx]
                i_1 = charge_indices[idx + 1]
                y1_prev, y2_prev = energy_curves[i][idx], energy_curves[i][idx + 1]
                y1_next, y2_next = energy_curves[i_1][idx], energy_curves[i_1][idx + 1]
                denominator = (y2_prev - y1_prev) - (y2_next - y1_next)
                if abs(denominator) > 1e-10:
                    t = (y1_next - y1_prev) / denominator
                    trans_x = x1 + t * (x2 - x1)
                    trans_y = y1_prev + t * (y2_prev - y1_prev)
                    plt.plot(trans_x, trans_y, "o", color=color, markersize=6)

    plt.axvline(x=vbm, color="gray", linestyle="--", alpha=0.7, label="VBM")
    plt.axvline(x=cbm, color="gray", linestyle="--", alpha=0.7, label="CBM")
    plt.axvspan(vbm - 0.5, vbm, color="blue", alpha=0.3)
    plt.axvspan(cbm, cbm + 0.5, color="orange", alpha=0.3)
    plt.xlabel("Fermi Level (eV)")
    plt.ylabel("Formation Energy (eV)")
    plt.title(f"Defect Formation Energies for {config.material} - {phase_name}")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.xlim(fermi_range[0], fermi_range[-1])

    chem_text = f"Phase: {phase_name}\n" + "\n".join(
        [f"μ_{elem} = {chempots[elem]:.3f} eV" for elem in config.elements]
    )
    chem_text += f"\nBand Gap: {band_gap:.3f} eV"
    plt.figtext(0.85, 0.95, chem_text, fontsize=10, bbox=dict(facecolor="white", alpha=0.8))
    plt.tight_layout()

    safe_phase_name = phase_name.replace("/", "-").replace(" ", "_")
    output_path = paths["defects"][config.defect_dir[-1]] / f"defect_formation_energy_{safe_phase_name}.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved defect formation diagram to %s", output_path)
    return output_path


# --- Dopant processing pipeline ---------------------------------------------------

class OutcarParser:
    """Small wrapper to parse dielectric/piezo tensors from OUTCAR."""

    def __init__(self, filename: Path) -> None:
        self.filename = filename

    def read_lepsilon(self):
        try:
            search = []

            def dielectric_section_start(results, match):
                results.dielectric_index = -1

            search.append([r"MACROSCOPIC STATIC DIELECTRIC TENSOR \(", None, dielectric_section_start])

            def dielectric_section_start2(results, match):
                results.dielectric_index = 0

            search.append([r"-------------------------------------", lambda results, _line: results.dielectric_index == -1, dielectric_section_start2])

            def dielectric_data(results, match):
                results.dielectric_tensor[results.dielectric_index, :] = np.array(
                    [float(match[i]) for i in range(1, 4)]
                )
                results.dielectric_index += 1

            search.append(
                [
                    r"^ *([-0-9.Ee+]+) +([-0-9.Ee+]+) +([-0-9.Ee+]+) *$",
                    lambda results, _line: results.dielectric_index >= 0 if results.dielectric_index is not None else None,
                    dielectric_data,
                ]
            )

            def dielectric_section_stop(results, match):
                results.dielectric_index = None

            search.append(
                [
                    r"-------------------------------------",
                    lambda results, _line: results.dielectric_index >= 1 if results.dielectric_index is not None else None,
                    dielectric_section_stop,
                ]
            )

            self.dielectric_index = None
            self.dielectric_tensor = np.zeros((3, 3))

            def piezo_section_start(results, _match):
                results.piezo_index = 0

            search.append([
                r"PIEZOELECTRIC TENSOR  for field in x, y, z        \(C/m\^2\)",
                None,
                piezo_section_start,
            ])

            def piezo_data(results, match):
                results.piezo_tensor[results.piezo_index, :] = np.array([float(match[i]) for i in range(1, 7)])
                results.piezo_index += 1

            search.append(
                [
                    r"^ *[xyz] +([-0-9.Ee+]+) +([-0-9.Ee+]+) +([-0-9.Ee+]+) *([-0-9.Ee+]+) +([-0-9.Ee+]+) +([-0-9.Ee+]+)*$",
                    lambda results, _line: results.piezo_index >= 0 if results.piezo_index is not None else None,
                    piezo_data,
                ]
            )

            def piezo_section_stop(results, _match):
                results.piezo_index = None
            self.born = []

            search.append(
                [
                    r"-------------------------------------",
                    lambda results, _line: results.piezo_index >= 1 if results.piezo_index is not None else None,
                    piezo_section_stop,
                ]
            )

            self.piezo_index = None
            self.piezo_tensor = np.zeros((3, 6))

            def born_section_start(results, _match):
                results.born_ion = -1

            search.append([r"BORN EFFECTIVE CHARGES ", None, born_section_start])

            def born_ion(results, match):
                results.born_ion = int(match[1]) - 1
                results.born.append(np.zeros((3, 3)))

            search.append(
                [
                    r"ion +([0-9]+)",
                    lambda results, _line: results.born_ion is not None,
                    born_ion,
                ]
            )

            def born_data(results, match):
                results.born[results.born_ion][int(match[1]) - 1, :] = np.array([float(match[i]) for i in range(2, 5)])

            search.append(
                [
                    r"^ *([1-3]+) +([-0-9.Ee+]+) +([-0-9.Ee+]+) +([-0-9.Ee+]+)$",
                    lambda results, _line: results.born_ion >= 0 if results.born_ion is not None else results.born_ion,
                    born_data,
                ]
            )

            def born_section_stop(results, _match):
                results.born_ion = None

            search.append(
                [
                    r"-------------------------------------",
                    lambda results, _line: results.born_ion >= 1 if results.born_ion is not None else results.born_ion,
                    born_section_stop,
                ]
            )

            self.born_ion = None
            self.born: np.array = np.array(self.born)

            from pymatgen.util.io_utils import micro_pyawk

            micro_pyawk(self.filename, search, self)

            self.born = np.array(self.born)
            self.dielectric_tensor = self.dielectric_tensor.tolist()
            self.piezo_tensor = self.piezo_tensor.tolist()
            return self.born.copy(), self.dielectric_tensor.copy(), self.piezo_tensor.copy()

        except Exception as exc:  # pragma: no cover - defensive
            raise RuntimeError("LEPSILON OUTCAR could not be parsed.") from exc

    def read_lepsilon_ionic(self):
        try:
            search = []

            def dielectric_section_start(results, _match):
                results.dielectric_ionic_index = -1

            search.append([r"MACROSCOPIC STATIC DIELECTRIC TENSOR IONIC", None, dielectric_section_start])

            def dielectric_section_start2(results, _match):
                results.dielectric_ionic_index = 0

            search.append([
                r"-------------------------------------",
                lambda results, _line: results.dielectric_ionic_index == -1 if results.dielectric_ionic_index is not None else results.dielectric_ionic_index,
                dielectric_section_start2,
            ])

            def dielectric_data(results, match):
                results.dielectric_ionic_tensor[results.dielectric_ionic_index, :] = np.array(
                    [float(match[i]) for i in range(1, 4)]
                )
                results.dielectric_ionic_index += 1

            search.append(
                [
                    r"^ *([-0-9.Ee+]+) +([-0-9.Ee+]+) +([-0-9.Ee+]+) *$",
                    lambda results, _line: results.dielectric_ionic_index >= 0 if results.dielectric_ionic_index is not None else results.dielectric_ionic_index,
                    dielectric_data,
                ]
            )

            def dielectric_section_stop(results, _match):
                results.dielectric_ionic_index = None

            search.append([
                r"-------------------------------------",
                lambda results, _line: results.dielectric_ionic_index >= 1 if results.dielectric_ionic_index is not None else results.dielectric_ionic_index,
                dielectric_section_stop,
            ])

            self.dielectric_ionic_index = None
            self.dielectric_ionic_tensor = np.zeros((3, 3))

            def piezo_section_start(results, _match):
                results.piezo_ionic_index = 0

            search.append([
                "PIEZOELECTRIC TENSOR IONIC CONTR  for field in x, y, z        ",
                None,
                piezo_section_start,
            ])

            def piezo_data(results, match):
                results.piezo_ionic_tensor[results.piezo_ionic_index, :] = np.array(
                    [float(match[i]) for i in range(1, 7)]
                )
                results.piezo_ionic_index += 1

            search.append(
                [
                    r"^ *[xyz] +([-0-9.Ee+]+) +([-0-9.Ee+]+) +([-0-9.Ee+]+) *([-0-9.Ee+]+) +([-0-9.Ee+]+) +([-0-9.Ee+]+)*$",
                    lambda results, _line: results.piezo_ionic_index >= 0 if results.piezo_ionic_index is not None else results.piezo_ionic_index,
                    piezo_data,
                ]
            )

            def piezo_section_stop(results, _match):
                results.piezo_ionic_index = None

            search.append(
                [
                    "-------------------------------------",
                    lambda results, _line: results.piezo_ionic_index >= 1 if results.piezo_ionic_index is not None else results.piezo_ionic_index,
                    piezo_section_stop,
                ]
            )

            self.piezo_ionic_index = None
            self.piezo_ionic_tensor = np.zeros((3, 6))

            from pymatgen.util.io_utils import micro_pyawk

            micro_pyawk(self.filename, search, self)

            self.dielectric_ionic_tensor = self.dielectric_ionic_tensor.tolist()
            self.piezo_ionic_tensor = self.piezo_ionic_tensor.tolist()
            return self.dielectric_ionic_tensor.copy(), self.piezo_ionic_tensor.copy()
        except Exception as exc:  # pragma: no cover - defensive
            raise RuntimeError("ionic part of LEPSILON OUTCAR could not be parsed.") from exc


def validate_dielectric_tensors(outcar_path: Path, output_dir: Path):
    """Extract and save dielectric tensors from OUTCAR."""
    logger.info("Processing dielectric tensors from %s", outcar_path)
    outcar = OutcarParser(outcar_path)
    born, static, piezo = outcar.read_lepsilon()
    ionic, piezo_ionic = outcar.read_lepsilon_ionic()
    static = np.asarray(static, dtype=np.float64).reshape((3, 3))
    ionic = np.asarray(ionic, dtype=np.float64).reshape((3, 3))
    total = np.asarray(static + ionic, dtype=np.float64).reshape((3, 3))
    piezo = np.asarray(piezo, dtype=np.float64).reshape((3, 6))
    piezo_ionic = np.asarray(piezo_ionic, dtype=np.float64).reshape((3, 6))
    born = np.asarray(born, dtype=np.float64).reshape((-1, 3, 3))
    dielectric_data = {
        "static_dielectric_tensor": static.tolist(),
        "ionic_dielectric_tensor": ionic.tolist(),
        "total_dielectric_tensor": total.tolist(),
        "piezoelectric_tensor": piezo.tolist(),
        "piezoelectric_ionic_tensor": piezo_ionic.tolist(),
        "born_effective_charges": born.tolist(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dielectric_tensors.json"
    with open(json_path, "w") as f:
        json.dump(dielectric_data["total_dielectric_tensor"], f, indent=4)
    logger.info("Saved dielectric tensors to %s", json_path)
    return dielectric_data


def plot_concentrations(thermo, temperatures, bulk_dos, output_dir, chempots, conc_cutoff=1e10):
    df_wide = calculate_defect_concentration(thermo, temperatures, bulk_dos, chempots, output_dir)
    if df_wide.empty:
        logger.error("No concentration data to plot")
        return

    fig, (ax_carrier, ax_defect) = plt.subplots(
        2, 1, figsize=(15, 10), sharex=True, gridspec_kw={"hspace": 0.3}
    )

    ax_carrier.plot(
        df_wide["Temperature (K)"],
        df_wide["Electrons (cm^-3)"],
        label="Electrons",
        color="C0",
        lw=2,
    )
    ax_carrier.plot(
        df_wide["Temperature (K)"],
        df_wide["Holes (cm^-3)"],
        label="Holes",
        color="C1",
        lw=2,
    )
    ax_carrier.set_yscale("log")
    ax_carrier.set_ylabel("Carrier conc. (cm⁻³)")
    ax_carrier.legend(frameon=True, fontsize=9)
    ax_carrier.grid(True, which="both", ls="--", alpha=0.4)

    def base_defect(full_name: str) -> str:
        return re.sub(r"_[+-]?\d+$", "", str(full_name))

    defect_cols = [
        col
        for col in df_wide.columns
        if col not in ["Temperature (K)", "Electrons (cm^-3)", "Holes (cm^-3)"]
    ]
    if not defect_cols:
        logger.warning("No defect concentration columns found for plotting")
        return

    base_names = [base_defect(col) for col in defect_cols]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_map = {base: colors[i % len(colors)] for i, base in enumerate(set(base_names))}

    for col in defect_cols:
        base = base_defect(col)
        mask = df_wide[col] >= conc_cutoff
        if mask.any():
            ax_defect.plot(
                df_wide["Temperature (K)"][mask],
                df_wide[col][mask],
                label=col,
                color=color_map.get(base, "gray"),
            )

    ax_defect.set_yscale("log")
    ax_defect.set_xlabel("Temperature (K)")
    ax_defect.set_ylabel("Defect conc. (cm⁻³)")
    ax_defect.grid(True, which="both", ls="--", alpha=0.4)

    handles1, labels1 = ax_carrier.get_legend_handles_labels()
    handles2, labels2 = ax_defect.get_legend_handles_labels()
    fig.legend(
        handles1 + handles2,
        labels1 + labels2,
        bbox_to_anchor=(1.02, 0.5),
        loc="center left",
        fontsize=8,
        frameon=True,
    )

    plt.tight_layout()
    plot_path = output_dir / "defect_and_carrier_concentrations.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved concentration plot to %s", plot_path)


def calculate_defect_concentration(
    thermo: DefectThermodynamics,
    temperatures: np.ndarray,
    fermi_dos,
    chempots: dict,
    output_dir: Path,
    paths=None,
) -> pd.DataFrame:
    k_B = 8.617333262145e-5  # eV/K
    k_e = k_B  # already in eV/K

    lookup = [{"name": entry.name, "charge": entry.charge_state} for entry in thermo.defect_entries]
    n_def = len(lookup)
    n_T = len(temperatures)
    conc = np.zeros((n_T, n_def))
    n_el = np.zeros(n_T)
    n_h = np.zeros(n_T)

    for i, T in enumerate(temperatures):
        try:
            Ef, n_concs, p_concs = thermo.get_equilibrium_fermi_level(
                bulk_dos=fermi_dos, chempots=chempots, temperature=T, return_concs=True
            )
            n_el[i] = float(np.sum(n_concs))
            n_h[i] = float(np.sum(p_concs))
            kT = k_e * T

            for j, _ in enumerate(lookup):
                defect_entry: DefectEntry = thermo.defect_entries[j]
                formation_energy = defect_entry.formation_energy(
                    fermi_level=Ef, chempots=chempots
                )
                degeneracy_factors = getattr(defect_entry, "degeneracy_factors", 1.0)
                g_total = float(degeneracy_factors) if isinstance(degeneracy_factors, (int, float)) else 1.0
                concentration = (
                    defect_entry.bulk_site_concentration * g_total * np.exp(-formation_energy / kT)
                )
                conc[i, j] = concentration
        except Exception as exc:  # pragma: no cover - runtime safety
            logger.warning("Manual calculation failed at T=%sK: %s", T, exc)
            n_el[i] = 0.0
            n_h[i] = 0.0

    rows = []
    for i, T in enumerate(temperatures):
        for j, d in enumerate(lookup):
            rows.append(
                {
                    "Temperature (K)": T,
                    "Defect": d["name"],
                    "Charge": d["charge"],
                    "Concentration (cm^-3)": conc[i, j],
                    "Electrons (cm^-3)": n_el[i],
                    "Holes (cm^-3)": n_h[i],
                }
            )

    df_long = pd.DataFrame(rows)

    try:
        df_wide = df_long.pivot(index="Temperature (K)", columns="Defect", values="Concentration (cm^-3)").reset_index()
        carriers = df_long[["Temperature (K)", "Electrons (cm^-3)", "Holes (cm^-3)"]].drop_duplicates()
        df_wide = df_wide.merge(carriers, on="Temperature (K)", how="left")
        cols = [
            "Temperature (K)",
            "Electrons (cm^-3)",
            "Holes (cm^-3)",
        ] + [c for c in df_wide.columns if c not in {"Temperature (K)", "Electrons (cm^-3)", "Holes (cm^-3)"}]
        df_wide = df_wide[cols]
    except Exception as exc:  # pragma: no cover - safety
        logger.error("Failed to create wide format: %s", exc)
        df_wide = df_long

    output_dir.mkdir(parents=True, exist_ok=True)
    df_long.to_csv(output_dir / "defect_concentrations.csv", index=False, float_format="%.6e")
    if not df_wide.equals(df_long):
        df_wide.to_csv(output_dir / "defect_concentrations_wide.csv", index=False, float_format="%.6e")
    return df_wide


def process_defect_category(
    config: WorkflowConfig,
    defect_type: str,
    output_dir: Path,
    dielectric,
    bulk_vr: Vasprun,
    chempots,
    temperatures,
):
    defect_path = Path(f"{config.material}_defects") / defect_type
    if not defect_path.exists():
        logger.warning("Skipping %s - directory not found", defect_type)
        return None

    logger.info("Processing %s defects in %s", defect_type, defect_path)
    dp = DefectsParser(
        output_path=str(defect_path),
        dielectric=dielectric,
        processes=config.processes,
        bulk_band_gap_vr=bulk_vr,
    )
    thermo = dp.get_defect_thermodynamics(chempots=chempots, check_compatibility=False)
    thermo.get_symmetries_and_degeneracies()

    fe_path = output_dir / f"{defect_type}_formation_energies.png"
    fig = plt.figure(figsize=(12, 10))
    thermo.plot(chempot_table=True, fermi_level=bulk_vr.efermi, colormap=colormaps.get_cmap("tab10"))
    plt.savefig(fe_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", fe_path)

    fe = thermo.get_formation_energies(chempots=chempots)
    fe.to_csv(output_dir / f"{defect_type}_formation_energies.csv", index=False)
    dumpfn(thermo, output_dir / f"{defect_type}_thermodynamics.json")
    plot_concentrations(thermo, temperatures, bulk_vr, output_dir, chempots)
    return thermo.defect_entries


def process_combined_defects(defect_entries, output_dir: Path, bulk_vr: Vasprun, chempots, temperatures):
    logger.info("Processing combined defects")
    combined_thermo = DefectThermodynamics(
        defect_entries=defect_entries,
        chempots=chempots,
        check_compatibility=False,
    )
    dumpfn(combined_thermo, output_dir / "combined_thermodynamics.json")

    fe_path = output_dir / "combined_formation_energies.png"
    fig = plt.figure(figsize=(12, 10))
    combined_thermo.plot(chempot_table=True, colormap=colormaps.get_cmap("tab10"))
    combined_thermo.get_formation_energies(chempots=chempots).to_csv(output_dir / "combined_formation_energies.csv", index=False)
    plt.savefig(fe_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    plot_concentrations(combined_thermo, temperatures, bulk_vr, output_dir, chempots)
    return combined_thermo.defect_entries


# --- Entry points -----------------------------------------------------------------

def run_processing(config: WorkflowConfig, chempot_source: str):
    paths = setup_directories(config)
    chempots, phase_name = load_chemical_potentials(config, paths, chempot_source)
    bulk_vr, _, _, _ = load_bulk_band_properties(config)

    dielectric_path = Path(f"{config.material}_bulk") / "phonopy_FC" / "dfpt" / "OUTCAR"
    dielectric_data = validate_dielectric_tensors(dielectric_path, paths["dielectric"])
    if dielectric_data is None:
        logger.error("Dielectric processing failed. Aborting analysis.")
        return

    temperatures = np.arange(300.0, 2000.0, 100.0)
    combined_defect_entries = []
    for defect_type, defect_dir in zip(config.defect_categories, config.defect_dir):
        out_dir = paths["defects"][defect_dir]
        defect_entries = process_defect_category(
            config,
            defect_type,
            out_dir,
            dielectric_data["total_dielectric_tensor"],
            bulk_vr,
            chempots,
            temperatures,
        )
        if defect_entries:
            combined_defect_entries.extend(defect_entries)

    if combined_defect_entries:
        out_dir = paths["defects"][config.defect_dir[-1]]
        process_combined_defects(combined_defect_entries, out_dir, bulk_vr, chempots, temperatures)


def run_plotting(config: WorkflowConfig, chempot_source: str):
    paths = setup_directories(config)
    chempots, phase_name = load_chemical_potentials(config, paths, chempot_source)
    return plot_formation_energies_from_csv(config, paths, chempots, phase_name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified defect workflow")
    subparsers = parser.add_subparsers(dest="command", required=True)

    plot_parser = subparsers.add_parser("plot", help="Plot formation energies from CSV")
    plot_parser.add_argument(
        "--chempot-source",
        default="json",
        choices=list(CHEMPOT_SETS.keys()),
        help="Chemical potential source to use",
    )

    proc_parser = subparsers.add_parser("process", help="Run full defect processing pipeline")
    proc_parser.add_argument(
        "--chempot-source",
        default="json",
        choices=list(CHEMPOT_SETS.keys()),
        help="Chemical potential source to use",
    )

    return parser.parse_args()


def main():  # pragma: no cover - CLI entrypoint
    args = parse_args()
    config = WorkflowConfig()
    if args.command == "plot":
        run_plotting(config, args.chempot_source)
    elif args.command == "process":
        run_processing(config, args.chempot_source)


if __name__ == "__main__":  # pragma: no cover
    main()
