from typing import Any, Dict, List

import torch
from tqdm import tqdm

from .bubbles import significant_bubbles, track_and_detect_pbhs
from .config import (
    DEVICE,
    MAX_COLLAPSE_PASSES,
    MASS_RESOLUTION_CUT,
    PBH_CHECK_INTERVAL,
    PBH_MIN_VERTICES,
    PBH_SETTLE_CHECKS,
)
from .dynamics import calculate_energies, kdk_step
from .geometry import scale
from .mesh_io import load_regions
from .remesh import edge_flip_pass, physics_safe_collapse, tangential_smooth


def _add_histories(dst, src):
    n = min(len(dst), len(src))
    for i in range(n):
        dst[i] += src[i]


@torch.no_grad()
def solve_wave_equation(verts_np, faces_np,
                        h, max_steps,
                        collapse_interval, initial_reduction_factor, reduction_step, reduction_factor,
                        flip_interval, flip_passes,
                        remesh_interval, remesh_alpha,
                        energy_save_interval,
                        region_idx: int = -1,
                        pbh_check_interval: int = PBH_CHECK_INTERVAL,
                        pbh_warmup_steps: int = 0,
                        mass_resolution_cut: float = MASS_RESOLUTION_CUT,
                        pbh_settle_checks: int = PBH_SETTLE_CHECKS):
    dtype = torch.float64

    r = torch.tensor(verts_np, dtype=dtype, device=DEVICE).contiguous()
    pi = torch.zeros(r.shape[0], dtype=dtype, device=DEVICE)

    faces_t = torch.tensor(faces_np, dtype=torch.long, device=DEVICE).contiguous()

    eps_thresh = float(scale(r, faces_t).item()) * initial_reduction_factor

    history_Ek: List[float] = []
    history_Ep: List[float] = []
    history_Etotal: List[float] = []
    history_gamma_max: List[float] = []

    pbh_records: List[Dict[str, Any]] = []
    pbh_event_times: List[float] = []
    bubble_tracks: List[Dict[str, Any]] = []
    settle_streak = 0

    stream = torch.cuda.Stream()

    def capture_kdk(current_faces: torch.Tensor) -> torch.cuda.CUDAGraph:
        state_backup = (r.clone(), pi.clone())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.graph(graph):
            kdk_step(r, pi, current_faces, float(h))
        r.copy_(state_backup[0])
        pi.copy_(state_backup[1])
        return graph

    with torch.cuda.stream(stream):
        for _ in range(3):
            kdk_step(r, pi, faces_t, float(h))
        r.zero_().add_(torch.tensor(verts_np, dtype=dtype, device=DEVICE))
        pi.zero_()

    stream.synchronize()
    physics_graph = capture_kdk(faces_t)

    with torch.cuda.stream(stream):
        desc = f"{region_idx}" if region_idx >= 0 else "Simulating"
        step = 0
        pbar = tqdm(total=max_steps, desc=desc, mininterval=0.5)

        while step < max_steps:
            if r.shape[0] == 0 or faces_t.shape[0] == 0:
                tqdm.write(f"[{region_idx}] step {step} mesh empty")
                break

            if step % reduction_step == 0:
                eps_thresh = float(scale(r, faces_t).item()) * reduction_factor

            if flip_interval > 0 and step > 0 and (step % flip_interval == 0):
                for _ in range(flip_passes):
                    edge_flip_pass(r, faces_t)

            if remesh_interval > 0 and step > 0 and (step % remesh_interval == 0):
                tangential_smooth(r, faces_t, float(remesh_alpha))

            mesh_changed = False

            if step % collapse_interval == 0:
                for _ in range(MAX_COLLAPSE_PASSES):
                    if r.shape[0] == 0 or faces_t.shape[0] == 0:
                        break
                    r, pi, faces_t, collapsed = physics_safe_collapse(
                        r, pi, faces_t,
                        base_epsilon=eps_thresh,
                        compact=True,
                    )
                    if not collapsed:
                        break
                    mesh_changed = True

            if (step >= pbh_warmup_steps and step > 0
                    and (step % pbh_check_interval == 0)):
                t_now = step * h
                new_pbhs, bubble_tracks = track_and_detect_pbhs(
                    r, pi, faces_t, bubble_tracks,
                    t_now=float(t_now),
                    region_idx=region_idx,
                )
                if new_pbhs:
                    pbh_records.extend(new_pbhs)
                    pbh_event_times.append(float(t_now))

                n_sig = len(significant_bubbles(
                    r, pi, faces_t, float(t_now),
                    PBH_MIN_VERTICES, mass_resolution_cut,
                ))
                if n_sig == 0:
                    settle_streak += 1
                else:
                    settle_streak = 0

                if settle_streak >= pbh_settle_checks:
                    tqdm.write(
                        f"[{region_idx}] step {step} "
                        f"no bubbles with M >= {mass_resolution_cut:.1e}"
                    )
                    step += 1
                    pbar.update(1)
                    break

            if mesh_changed:
                if r.shape[0] == 0 or faces_t.shape[0] == 0:
                    step += 1
                    pbar.update(1)
                    break
                physics_graph = capture_kdk(faces_t)

            physics_graph.replay()

            if step % energy_save_interval == 0:
                if r.shape[0] > 0 and faces_t.shape[0] > 0:
                    Ek, Ep, Etotal, g_max, _ = calculate_energies(
                        r, pi, faces_t
                    )
                    history_Ek.append(float(Ek.cpu().numpy()))
                    history_Ep.append(float(Ep.cpu().numpy()))
                    history_Etotal.append(float(Etotal.cpu().numpy()))
                    history_gamma_max.append(float(g_max.cpu().numpy()))
                else:
                    history_Ek.append(0.0)
                    history_Ep.append(0.0)
                    history_Etotal.append(0.0)
                    history_gamma_max.append(1.0)

            step += 1
            pbar.update(1)

        pbar.close()

    stream.synchronize()

    return (history_Ek, history_Ep, history_Etotal, history_gamma_max,
            pbh_records, pbh_event_times, step)


def simulate_regions(regions_h5, h, max_steps,
                     collapse_interval, initial_reduction_factor, reduction_step, reduction_factor,
                     flip_interval, flip_passes,
                     remesh_interval, remesh_alpha,
                     energy_save_interval,
                     pbh_check_interval=PBH_CHECK_INTERVAL,
                     pbh_warmup_steps=0,
                     mass_resolution_cut=MASS_RESOLUTION_CUT,
                     pbh_settle_checks=PBH_SETTLE_CHECKS):
    regions = load_regions(regions_h5)
    print(f"[simulate_regions] регионов: {len(regions)}")

    all_pbh: List[Dict[str, Any]] = []
    all_pbh_times: List[float] = []
    sum_Ek: List[float] = []
    sum_Ep: List[float] = []
    sum_Et: List[float] = []
    sum_gamma: List[float] = []
    max_n_steps = 0

    for idx, (_, verts, faces) in enumerate(regions):
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            continue
        print(f"[{idx}] {verts.shape[0]} vertices, {faces.shape[0]} faces")

        Ek, Ep, Et, gamma, pbh, times, n_steps = solve_wave_equation(
            verts, faces,
            h, max_steps,
            collapse_interval, initial_reduction_factor, reduction_step, reduction_factor,
            flip_interval, flip_passes,
            remesh_interval, remesh_alpha,
            energy_save_interval,
            region_idx=idx,
            pbh_check_interval=pbh_check_interval,
            pbh_warmup_steps=pbh_warmup_steps,
            mass_resolution_cut=mass_resolution_cut,
            pbh_settle_checks=pbh_settle_checks,
        )
        max_n_steps = max(max_n_steps, n_steps)

        all_pbh.extend(pbh)
        all_pbh_times.extend(times)

        if not sum_Ek:
            sum_Ek = list(Ek)
            sum_Ep = list(Ep)
            sum_Et = list(Et)
            sum_gamma = list(gamma)
        else:
            _add_histories(sum_Ek, Ek)
            _add_histories(sum_Ep, Ep)
            _add_histories(sum_Et, Et)
            _add_histories(sum_gamma, gamma)

    return sum_Ek, sum_Ep, sum_Et, sum_gamma, all_pbh, all_pbh_times, max_n_steps
