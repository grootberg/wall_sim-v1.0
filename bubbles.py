import numpy as np
import torch
from typing import Any, Dict, List, Optional, Tuple

from .config import PBH_MIN_VERTICES
from .geometry import compute_geometry


@torch.jit.script
def find_connected_components(faces: torch.Tensor, num_verts: int) -> torch.Tensor:
    dev = faces.device
    labels = torch.arange(num_verts, dtype=torch.long, device=dev)

    if faces.shape[0] == 0:
        return labels

    fi = faces[:, 0]
    fj = faces[:, 1]
    fk = faces[:, 2]

    for _ in range(64):
        l_i = labels[fi]
        l_j = labels[fj]
        l_k = labels[fk]
        l_min = torch.minimum(torch.minimum(l_i, l_j), l_k)

        new_labels = labels.clone()
        new_labels.scatter_reduce_(0, fi, l_min, reduce="amin", include_self=True)
        new_labels.scatter_reduce_(0, fj, l_min, reduce="amin", include_self=True)
        new_labels.scatter_reduce_(0, fk, l_min, reduce="amin", include_self=True)

        new_labels = new_labels[new_labels]
        new_labels = new_labels[new_labels]

        if torch.equal(new_labels, labels):
            return new_labels
        labels = new_labels

    return labels


@torch.no_grad()
def per_bubble_stats(r: torch.Tensor, pi: torch.Tensor,
                     faces: torch.Tensor, labels: torch.Tensor
                     ) -> Dict[str, torch.Tensor]:
    num_verts = r.shape[0]
    dev = r.device
    dtype = r.dtype

    _, A_v, n_v = compute_geometry(r, faces)

    E_per_vert = torch.sqrt(A_v * A_v + pi * pi)
    P_per_vert = (pi.unsqueeze(1) * n_v)

    unique_labels, inverse = torch.unique(labels, return_inverse=True)
    n_comp = unique_labels.shape[0]

    E_per_comp = torch.zeros(n_comp, dtype=dtype, device=dev)
    E_per_comp.scatter_add_(0, inverse, E_per_vert)

    P_per_comp = torch.zeros((n_comp, 3), dtype=dtype, device=dev)
    P_per_comp.index_add_(0, inverse, P_per_vert)
    P_mag_sq = (P_per_comp * P_per_comp).sum(dim=1)

    M_rest = torch.sqrt((E_per_comp * E_per_comp - P_mag_sq).clamp(min=0.0))

    A_per_comp = torch.zeros(n_comp, dtype=dtype, device=dev)
    A_per_comp.scatter_add_(0, inverse, A_v)

    ones_v = torch.ones(num_verts, dtype=torch.long, device=dev)
    Nv_per_comp = torch.zeros(n_comp, dtype=torch.long, device=dev)
    Nv_per_comp.scatter_add_(0, inverse, ones_v)

    weighted_pos = r * A_v.unsqueeze(1)
    centroid_num = torch.zeros((n_comp, 3), dtype=dtype, device=dev)
    centroid_num.index_add_(0, inverse, weighted_pos)
    centroid = centroid_num / A_per_comp.unsqueeze(1).clamp(min=1e-18)

    centroid_per_vert = centroid[inverse]
    d_per_vert = torch.norm(r - centroid_per_vert, dim=1)
    R_max_per_comp = torch.zeros(n_comp, dtype=dtype, device=dev)
    R_max_per_comp.scatter_reduce_(0, inverse, d_per_vert, reduce="amax", include_self=True)

    v_COM = P_per_comp / E_per_comp.unsqueeze(1).clamp(min=1e-18)

    R_eff = torch.sqrt(A_per_comp.clamp(min=0.0) / (4.0 * float(np.pi)))

    return {
        'comp_root': unique_labels,
        'inverse': inverse,
        'E_lab': E_per_comp,
        'M_rest': M_rest,
        'P_lab': P_per_comp,
        'v_COM': v_COM,
        'A': A_per_comp,
        'R_max': R_max_per_comp,
        'R_eff': R_eff,
        'centroid': centroid,
        'n_verts': Nv_per_comp,
    }


def snapshot_current_bubbles(r: torch.Tensor, pi: torch.Tensor,
                             faces: torch.Tensor,
                             t_now: float,
                             min_vertices: int) -> List[Dict[str, Any]]:
    num_verts = r.shape[0]
    if num_verts == 0 or faces.shape[0] == 0:
        return []

    labels = find_connected_components(faces, num_verts)
    stats = per_bubble_stats(r, pi, faces, labels)

    n_comp = int(stats['comp_root'].shape[0])
    M_cpu = stats['M_rest'].cpu().numpy()
    E_cpu = stats['E_lab'].cpu().numpy()
    R_cpu = stats['R_max'].cpu().numpy()
    Reff_cpu = stats['R_eff'].cpu().numpy()
    A_cpu = stats['A'].cpu().numpy()
    Nv_cpu = stats['n_verts'].cpu().numpy()
    vCOM_cpu = stats['v_COM'].cpu().numpy()
    cent_cpu = stats['centroid'].cpu().numpy()

    snap: List[Dict[str, Any]] = []
    for k in range(n_comp):
        nv = int(Nv_cpu[k])
        if nv < min_vertices:
            continue
        snap.append({
            'idx': k,
            'mass': float(M_cpu[k]),
            'mass_lab': float(E_cpu[k]),
            'radius_max': float(R_cpu[k]),
            'radius_eff': float(Reff_cpu[k]),
            'area': float(A_cpu[k]),
            'n_verts': nv,
            'v_COM_mag': float(np.linalg.norm(vCOM_cpu[k])),
            'centroid': cent_cpu[k].copy(),
            't_last': float(t_now),
        })
    return snap


def significant_bubbles(r: torch.Tensor, pi: torch.Tensor, faces: torch.Tensor,
                        t_now: float, min_vertices: int,
                        mass_min: float) -> List[Dict[str, Any]]:
    snaps = snapshot_current_bubbles(r, pi, faces, t_now, min_vertices)
    return [b for b in snaps if b['mass_lab'] >= mass_min]


def match_tracks(prev_tracks: List[Dict[str, Any]],
                 curr_tracks: List[Dict[str, Any]],
                 match_dist_floor: float = 0.05,
                 match_dist_factor: float = 3.0
                 ) -> Tuple[List[int], Dict[int, int]]:
    if not prev_tracks or not curr_tracks:
        return list(range(len(prev_tracks))), {}

    prev_c = np.stack([t['centroid'] for t in prev_tracks])
    curr_c = np.stack([t['centroid'] for t in curr_tracks])
    diff = prev_c[:, None, :] - curr_c[None, :, :]
    dist = np.linalg.norm(diff, axis=2)

    P, C = len(prev_tracks), len(curr_tracks)
    pairs = []
    for p in range(P):
        thresh = max(match_dist_factor * prev_tracks[p]['radius_max'], match_dist_floor)
        for c in range(C):
            if dist[p, c] <= thresh:
                pairs.append((dist[p, c], p, c))
    pairs.sort()

    used_p, used_c = set(), set()
    mapping: Dict[int, int] = {}
    for d, p, c in pairs:
        if p in used_p or c in used_c:
            continue
        used_p.add(p)
        used_c.add(c)
        mapping[p] = c

    unmatched_prev = [p for p in range(P) if p not in used_p]
    return unmatched_prev, mapping


@torch.no_grad()
def track_and_detect_pbhs(r: torch.Tensor, pi: torch.Tensor, faces: torch.Tensor,
                          prev_tracks: List[Dict[str, Any]],
                          t_now: float,
                          region_idx: int = -1,
                          min_vertices: Optional[int] = None,
                          ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    mv = PBH_MIN_VERTICES if min_vertices is None else min_vertices
    curr_tracks = snapshot_current_bubbles(r, pi, faces, t_now, mv)
    unmatched_prev, prev_to_curr = match_tracks(prev_tracks, curr_tracks)

    pbh_records: List[Dict[str, Any]] = []
    for p in unmatched_prev:
        prev = prev_tracks[p]
        pbh_records.append({
            't': float(t_now),
            't_first': float(prev.get('t_first', prev['t_last'])),
            't_last': float(prev['t_last']),
            'mass': float(prev['mass_lab']),
            'mass_lab': float(prev['mass_lab']),
            'radius_max': float(prev['radius_max']),
            'radius_eff': float(prev['radius_eff']),
            'area': float(prev['area']),
            'n_verts': int(prev['n_verts']),
            'v_COM_mag': float(prev['v_COM_mag']),
            'centroid': np.asarray(prev['centroid']).tolist(),
            'region': region_idx,
        })

    for p, c in prev_to_curr.items():
        prev = prev_tracks[p]
        curr_tracks[c]['t_first'] = float(prev.get('t_first', prev['t_last']))
    matched_c = set(prev_to_curr.values())
    for c, cur in enumerate(curr_tracks):
        if c not in matched_c:
            cur['t_first'] = float(t_now)

    return pbh_records, curr_tracks
