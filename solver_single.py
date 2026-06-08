from typing import Any, Dict, List

import numpy as np
import torch
from tqdm import tqdm

from .bubbles import track_and_detect_pbhs
from .config import DEVICE, MAX_COLLAPSE_PASSES, PBH_CHECK_INTERVAL
from .dynamics import calculate_energies, kdk_step
from .geometry import scale
from .remesh import edge_flip_pass, physics_safe_collapse, tangential_smooth
from .visualize import render_mp4


@torch.no_grad()
def solve_wave_equation(verts_np, faces_np,
                        h, steps,
                        collapse_interval, initial_reduction_factor, reduction_step, reduction_factor,
                        flip_interval, flip_passes,
                        remesh_interval, remesh_alpha,
                        output_mp4, num_frames,
                        pbh_check_interval: int = PBH_CHECK_INTERVAL,
                        pbh_warmup_steps: int = 0):
    dtype = torch.float64

    r = torch.tensor(verts_np, dtype=dtype, device=DEVICE).contiguous()
    pi = torch.zeros(r.shape[0], dtype=dtype, device=DEVICE)

    faces_t = torch.tensor(faces_np, dtype=torch.long, device=DEVICE).contiguous()

    eps_thresh = float(scale(r, faces_t).item()) * initial_reduction_factor

    save_interval = max(1, steps // num_frames)
    snapshots_verts = []
    snapshots_faces = []
    snapshots_steps: List[int] = []
    snapshots_pbh_count: List[int] = []

    history_Ek: List[float] = []
    history_Ep: List[float] = []
    history_Etotal: List[float] = []
    history_gamma_max: List[float] = []
    history_mean_edge: List[float] = []

    pbh_records: List[Dict[str, Any]] = []
    pbh_event_times: List[float] = []
    bubble_tracks: List[Dict[str, Any]] = []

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
        for step in tqdm(range(steps), desc="Simulating", mininterval=0.5):

            if r.shape[0] == 0 or faces_t.shape[0] == 0:
                tqdm.write(f"[step {step}] stop")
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
                    region_idx=-1,
                    min_vertices=1,
                )
                n_pbh = len(new_pbhs)
                if n_pbh > 0:
                    pbh_records.extend(new_pbhs)
                    pbh_event_times.append(float(t_now))

            if mesh_changed:
                if r.shape[0] == 0 or faces_t.shape[0] == 0:
                    break
                physics_graph = capture_kdk(faces_t)

            physics_graph.replay()

            if step % save_interval == 0:
                snapshots_verts.append(r.cpu().numpy())
                snapshots_faces.append(faces_t.cpu().numpy())
                snapshots_steps.append(int(step))
                snapshots_pbh_count.append(len(pbh_records))

                if r.shape[0] > 0 and faces_t.shape[0] > 0:
                    Ek, Ep, Etotal, g_max, _ = calculate_energies(
                        r, pi, faces_t
                    )
                    history_Ek.append(float(Ek.cpu().numpy()))
                    history_Ep.append(float(Ep.cpu().numpy()))
                    history_Etotal.append(float(Etotal.cpu().numpy()))
                    history_gamma_max.append(float(g_max.cpu().numpy()))
                    history_mean_edge.append(float(scale(r, faces_t).cpu().numpy()))
                else:
                    history_Ek.append(0.0)
                    history_Ep.append(0.0)
                    history_Etotal.append(0.0)
                    history_gamma_max.append(1.0)
                    history_mean_edge.append(0.0)

    stream.synchronize()
    if r.shape[0] > 0:
        render_mp4(
            snapshots_verts, snapshots_faces, output_mp4,
            step_numbers=snapshots_steps, dt=float(h),
            pbh_counts=snapshots_pbh_count,
        )

    return (
        r.cpu().numpy() if r.shape[0] > 0 else np.zeros((0, 3)),
        history_Ek,
        history_Ep,
        history_Etotal,
        history_gamma_max,
        history_mean_edge,
        pbh_records,
        pbh_event_times,
    )
