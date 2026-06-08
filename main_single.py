from .config import EXAMPLES_DIR, HDF5_DATASET, HDF5_PATH, MESH_H5, REGIONS_H5
from .mesh_io import hdf5_to_mesh, load, load_first_region
from .solver_single import solve_wave_equation
from .visualize import plot_energy_graphs, plot_pbh_spectrum

MESH_SOURCE = "regions"


def _load_mesh():
    src = (MESH_SOURCE or "regions").lower().strip()
    if src in ("hdf5", "cluster", "voxel"):
        return hdf5_to_mesh(str(HDF5_PATH), HDF5_DATASET)
    if src in ("mesh", "mesh_h5", "single"):
        return load(str(MESH_H5))
    return load_first_region(str(REGIONS_H5))


if __name__ == "__main__":
    verts, faces = _load_mesh()
    print(f"Mesh: {verts.shape[0]} vertices, {faces.shape[0]} faces")

    h = 1e-5
    steps = int(5000)
    collapse_interval = 1
    initial_reduction_factor = 1
    reduction_step = steps // 10
    reduction_factor = 0.75

    flip_interval = 1
    flip_passes = 3

    remesh_interval = 10
    remesh_alpha = 0.3

    output_mp4 = str(EXAMPLES_DIR / "simulation.mp4")
    num_frames = 500

    args = (
        verts, faces, h, steps,
        collapse_interval, initial_reduction_factor, reduction_step, reduction_factor,
        flip_interval, flip_passes,
        remesh_interval, remesh_alpha,
        output_mp4, num_frames,
    )

    (verts_final, history_Ek, history_Ep, history_Etotal,
     history_gamma_max, history_mean_edge,
     pbh_records, pbh_event_times) = solve_wave_equation(*args)

    save_interval = max(1, steps // num_frames)
    plot_dt = h * save_interval
    plot_energy_graphs(
        history_Ek, history_Ep, history_Etotal, history_gamma_max,
        dt=plot_dt, pbh_event_times=pbh_event_times,
    )
    plot_pbh_spectrum(
        pbh_records,
        total_sim_time=h * steps,
        save_path=str(EXAMPLES_DIR / "pbh_spectrum.png"),
    )
