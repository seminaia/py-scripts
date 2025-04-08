from doped.analysis import DefectsParser
from doped.chemical_potentials import CompetingPhases
from mp_api.client import MPRester
import os

# Set dielectric constant
dielectric = 9.13

# Assuming that DefectsParser requires an output_path
output_path = "CdTe"

# Initialize DefectsParser correctly
dp = DefectsParser("CdTe", dielectric=dielectric)
