import torch
from typing import Tuple

from .geometry import compute_geometry


@torch.jit.script
def physics_safe_collapse(r: torch.Tensor, pi: torch.Tensor, faces: torch.Tensor,
                          base_epsilon: float, compact: bool = True
                          ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    n_faces = faces.shape[0]
    if n_faces == 0:
        return r, pi, faces, False

    V = r.shape[0]
    device = r.device
    eps_sq = base_epsilon * base_epsilon

    v = r[faces]
    e0 = v[:, 1] - v[:, 0]
    e1 = v[:, 2] - v[:, 1]
    e2 = v[:, 0] - v[:, 2]
    L_sq = torch.stack(
        (torch.sum(e0 * e0, dim=1), torch.sum(e1 * e1, dim=1), torch.sum(e2 * e2, dim=1)),
        dim=1,
    )
    min_L_sq, min_idx = L_sq.min(dim=1)
    valid_faces_mask = min_L_sq < eps_sq

    if not valid_faces_mask.any():
        return r, pi, faces, False

    target_faces = faces[valid_faces_mask]
    target_edge_idx = min_idx[valid_faces_mask]
    ends_idx = (target_edge_idx + 1) % 3
    u_idx = target_faces.gather(1, target_edge_idx.unsqueeze(1)).squeeze(1)
    v_idx = target_faces.gather(1, ends_idx.unsqueeze(1)).squeeze(1)

    swap = u_idx > v_idx
    merge_min = torch.where(swap, v_idx, u_idx)
    merge_max = torch.where(swap, u_idx, v_idx)

    edge_ids = merge_min * V + merge_max
    sorted_edge_ids, perm = edge_ids.sort()

    n_edges = sorted_edge_ids.shape[0]
    unique_mask = torch.ones(n_edges, dtype=torch.bool, device=device)
    if n_edges > 1:
        unique_mask[1:] = sorted_edge_ids[1:] != sorted_edge_ids[:-1]

    unique_perm = perm[unique_mask]
    unique_u = merge_min[unique_perm]
    unique_v = merge_max[unique_perm]

    edge_vec = r[unique_u] - r[unique_v]
    rank = torch.sum(edge_vec * edge_vec, dim=1)
    edge_id = torch.arange(rank.shape[0], device=device, dtype=rank.dtype)
    rank = rank + edge_id * 1e-12

    best_rank = torch.full((V,), float('inf'), device=device, dtype=rank.dtype)
    best_rank.scatter_reduce_(0, unique_u, rank, reduce="amin", include_self=True)
    best_rank.scatter_reduce_(0, unique_v, rank, reduce="amin", include_self=True)

    valid_edge_mask = (rank == best_rank[unique_u]) & (rank == best_rank[unique_v])

    if not valid_edge_mask.any():
        return r, pi, faces, False

    r_save = r.clone()
    pi_save = pi.clone()

    idx_to = unique_u[valid_edge_mask]
    idx_from = unique_v[valid_edge_mask]

    mid_r = (r[idx_to] + r[idx_from]) * 0.5
    sum_pi = pi[idx_to] + pi[idx_from]
    r[idx_to] = mid_r
    pi[idx_to] = sum_pi

    idx_map = torch.arange(V, dtype=torch.long, device=device)
    idx_map[idx_from] = idx_to
    faces_mapped = idx_map[faces]

    fm_sorted, _ = faces_mapped.sort(dim=1)
    mask_non_degen = (fm_sorted[:, 0] != fm_sorted[:, 1]) & (fm_sorted[:, 1] != fm_sorted[:, 2])

    if not mask_non_degen.any():
        r.copy_(r_save)
        pi.copy_(pi_save)
        return r, pi, faces, False

    valid_faces = faces_mapped[mask_non_degen]
    valid_sort = fm_sorted[mask_non_degen]

    face_id = valid_sort[:, 0] + V * (valid_sort[:, 1] + V * valid_sort[:, 2])

    sorted_id, sort_perm = face_id.sort()
    n_valid = sorted_id.shape[0]
    final_mask = torch.ones(n_valid, dtype=torch.bool, device=device)
    if n_valid > 1:
        final_mask[1:] = sorted_id[1:] != sorted_id[:-1]

    final_faces = valid_faces[sort_perm[final_mask]]

    if not compact:
        return r, pi, final_faces, True

    used_idx = torch.unique(final_faces.reshape(-1))
    new_V = used_idx.shape[0]

    if new_V == V:
        return r, pi, final_faces, True

    new_map = torch.empty(V, dtype=torch.long, device=device)
    new_map[used_idx] = torch.arange(new_V, dtype=torch.long, device=device)

    r_compact = r[used_idx].contiguous()
    pi_compact = pi[used_idx].contiguous()
    final_faces_compact = new_map[final_faces].contiguous()

    return r_compact, pi_compact, final_faces_compact, True


@torch.jit.script
def edge_flip_pass(r_cur: torch.Tensor,
                   faces: torch.Tensor) -> torch.Tensor:
    F = faces.shape[0]
    if F < 2:
        return faces

    dev = faces.device
    dt = r_cur.dtype
    V = r_cur.shape[0]

    src = torch.cat([faces[:, 0], faces[:, 1], faces[:, 2]])
    dst = torch.cat([faces[:, 1], faces[:, 2], faces[:, 0]])
    opp = torch.cat([faces[:, 2], faces[:, 0], faces[:, 1]])
    he_face  = torch.arange(F, device=dev, dtype=torch.long).repeat(3)
    he_local = torch.arange(3, device=dev, dtype=torch.long).repeat_interleave(F)
    n_he = src.shape[0]

    e_min = torch.minimum(src, dst)
    e_max = torch.maximum(src, dst)
    perm = torch.argsort(e_min * V + e_max)
    sid = (e_min * V + e_max)[perm]

    eq = sid[:-1] == sid[1:]
    pad = torch.zeros(1, dtype=torch.bool, device=dev)
    eq_pad = torch.cat([pad, eq, pad])
    is_pair_start = eq_pad[1:n_he] & ~eq_pad[:n_he - 1] & ~eq_pad[2:n_he + 1]
    pair_pos = torch.nonzero(is_pair_start).flatten()
    n_pairs = pair_pos.shape[0]
    if n_pairs == 0:
        return faces

    he1 = perm[pair_pos]
    he2 = perm[pair_pos + 1]
    f1, f2 = he_face[he1], he_face[he2]
    le1 = he_local[he1]
    k_v, l_v = opp[he1], opp[he2]
    i_v, j_v = e_min[he1], e_max[he1]

    ri, rj, rk, rl = r_cur[i_v], r_cur[j_v], r_cur[k_v], r_cur[l_v]
    eki, ekj = ri - rk, rj - rk
    eli, elj = ri - rl, rj - rl
    cot_k = (eki * ekj).sum(dim=1) / (torch.linalg.norm(torch.linalg.cross(eki, ekj), dim=1) + 1e-18)
    cot_l = (eli * elj).sum(dim=1) / (torch.linalg.norm(torch.linalg.cross(eli, elj), dim=1) + 1e-18)
    edge_old_sq = ((ri - rj) ** 2).sum(dim=1)
    edge_new_sq = ((rk - rl) ** 2).sum(dim=1)
    wants = ((cot_k + cot_l) < 0.0) & (edge_new_sq < edge_old_sq)
    if not wants.any():
        return faces

    tiebreak = torch.arange(n_pairs, device=dev, dtype=dt) * 1e-12
    neg_inf = torch.full((n_pairs,), float('-inf'), dtype=dt, device=dev)
    priority = torch.where(wants, -edge_new_sq + tiebreak, neg_inf)

    best = torch.full((F,), float('-inf'), dtype=dt, device=dev)
    best.scatter_reduce_(0, f1, priority, reduce="amax", include_self=True)
    best.scatter_reduce_(0, f2, priority, reduce="amax", include_self=True)

    accepted = wants & (priority == best[f1]) & (priority == best[f2])
    win = torch.nonzero(accepted).flatten()
    if win.shape[0] == 0:
        return faces

    f1_w, f2_w = f1[win], f2[win]
    le1_w = le1[win]
    s_w = faces[f1_w, le1_w]
    t_w = faces[f1_w, (le1_w + 1) % 3]
    k_w, l_w = k_v[win], l_v[win]

    faces[f1_w] = torch.stack([s_w, l_w, k_w], dim=1)
    faces[f2_w] = torch.stack([t_w, k_w, l_w], dim=1)

    return faces


@torch.jit.script
def tangential_smooth(r: torch.Tensor, faces: torch.Tensor, alpha: float) -> None:
    if alpha == 0.0:
        return

    V = r.shape[0]
    dt, dev = r.dtype, r.device

    src = torch.cat([faces[:, 0], faces[:, 1], faces[:, 2]])
    dst = torch.cat([faces[:, 1], faces[:, 2], faces[:, 0]])

    nbr_sum = torch.zeros((V, 3), dtype=dt, device=dev)
    nbr_sum.index_add_(0, src, r[dst])

    valence = torch.bincount(faces.flatten(), minlength=V).to(dt).clamp_min(1.0)
    delta = nbr_sum / valence.unsqueeze(1) - r

    _, _, n = compute_geometry(r, faces)
    delta_tan = delta - (delta * n).sum(dim=1, keepdim=True) * n

    r.add_(alpha * delta_tan)
