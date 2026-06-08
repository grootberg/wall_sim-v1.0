from pathlib import Path

import torch

PACKAGE_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = PACKAGE_DIR / "examples"
REGIONS_H5 = EXAMPLES_DIR / "mesh_regions.h5"
MESH_H5 = EXAMPLES_DIR / "mesh.h5"
HDF5_PATH = EXAMPLES_DIR / "cluster.hdf5"
HDF5_DATASET = "wall"

DEVICE = torch.device('cuda')
MAX_COLLAPSE_PASSES = 64
PBH_MIN_VERTICES = 20
MASS_RESOLUTION_CUT = 1e-4
PBH_CHECK_INTERVAL = 10
PBH_SETTLE_CHECKS = 3
