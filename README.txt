wall_sim package layout

config.py
DEVICE, MAX_COLLAPSE_PASSES, PBH_MIN_VERTICES, MASS_RESOLUTION_CUT,
PBH_CHECK_INTERVAL, PBH_SETTLE_CHECKS, PACKAGE_DIR, EXAMPLES_DIR,
REGIONS_H5, MESH_H5, HDF5_PATH, HDF5_DATASET

geometry.py
scale, compute_geometry (TorchScript)

dynamics.py
calculate_energies, kdk_step

remesh.py
physics_safe_collapse, edge_flip_pass, tangential_smooth

bubbles.py
find_connected_components, per_bubble_stats, snapshot_current_bubbles,
significant_bubbles, match_tracks, track_and_detect_pbhs

mesh_io.py
hdf5_to_mesh, load, load_first_region, load_regions, make_spherical_bubble

pbh_io.py
save_pbh_txt, load_pbh_txt tab-separated values

visualize.py
render_mp4, visualize_simulation, plot_energy_graphs, plot_pbh_spectrum

solver_single.py
solve_wave_equation CUDA graph path, MP4 snapshots, snapshot_min_vertices 1 for PBH

solver_regions.py
solve_wave_equation per region with adaptive settle,
simulate_regions aggregation

main_single.py
MESH_SOURCE selects regions mesh H5, single mesh H5, or HDF5 voxel rebuild

main_regions.py
simulate_regions, energy plot, PBH spectrum, PBH TSV export

examples folder
REGIONS_H5 mesh_regions.h5
MESH_H5 mesh.h5
HDF5_PATH cluster.hdf5
Outputs from mains may write simulation.mp4 pbh_spectrum.png pbh_events.tsv there

Run from repository root with PYTHONPATH including parent of wall_sim or pip install -e .

Verify
.venv\Scripts\python.exe -c "import wall_sim.remesh; import wall_sim.solver_regions"
