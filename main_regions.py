from .config import EXAMPLES_DIR, REGIONS_H5
from .pbh_io import save_pbh_txt
from .solver_regions import simulate_regions
from .visualize import plot_energy_graphs, plot_pbh_spectrum

if __name__ == "__main__":
    regions_h5 = str(REGIONS_H5)

    h = 1e-5
    max_steps = int(5000)
    collapse_interval = 1
    initial_reduction_factor = 1
    reduction_step = max(1, max_steps // 10)
    reduction_factor = 0.75

    flip_interval = 1
    flip_passes = 3

    remesh_interval = 10
    remesh_alpha = 0.3

    energy_save_interval = max(1, max_steps // 200)

    (history_Ek, history_Ep, history_Etotal,
     history_gamma_max, pbh_records, pbh_event_times,
     n_steps) = simulate_regions(
        regions_h5,
        h, max_steps,
        collapse_interval, initial_reduction_factor, reduction_step, reduction_factor,
        flip_interval, flip_passes,
        remesh_interval, remesh_alpha,
        energy_save_interval,
    )

    plot_dt = h * energy_save_interval
    plot_energy_graphs(
        history_Ek, history_Ep, history_Etotal, history_gamma_max,
        dt=plot_dt, pbh_event_times=pbh_event_times,
    )
    plot_pbh_spectrum(
        pbh_records,
        total_sim_time=h * n_steps,
        save_path=str(EXAMPLES_DIR / "pbh_spectrum.png"),
    )
    save_pbh_txt(pbh_records, EXAMPLES_DIR / "pbh_events.tsv")
