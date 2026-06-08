import torch
from typing import Tuple


@torch.jit.script
def scale(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    n_faces = faces.shape[0]
    if n_faces == 0:
        return torch.zeros((), dtype=verts.dtype, device=verts.device)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    d01 = v1 - v0
    d12 = v2 - v1
    d20 = v0 - v2
    l01 = torch.sqrt((d01 * d01).sum(dim=1))
    l12 = torch.sqrt((d12 * d12).sum(dim=1))
    l20 = torch.sqrt((d20 * d20).sum(dim=1))
    return (l01.sum() + l12.sum() + l20.sum()) / (n_faces * 3)


@torch.jit.script
def compute_geometry(r: torch.Tensor, faces: torch.Tensor
                     ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    V = r.shape[0]
    dev = r.device
    dt = r.dtype

    Lr = torch.zeros((V, 3), dtype=dt, device=dev)
    A_per_vert = torch.zeros(V, dtype=dt, device=dev)
    n_per_vert = torch.zeros((V, 3), dtype=dt, device=dev)

    v_faces = r[faces]
    vi, vj, vk = v_faces[:, 0], v_faces[:, 1], v_faces[:, 2]

    e_ij = vi - vj
    e_jk = vj - vk
    e_ki = vk - vi

    cross_prod = torch.linalg.cross(e_ij, -e_ki)
    dbl_area = torch.norm(cross_prod, dim=1)
    inv_dbl = 0.5 / (dbl_area + 1e-18)

    w_ij = ((e_ki * (-e_jk)).sum(1) * inv_dbl).unsqueeze(1)
    w_jk = ((e_ij * (-e_ki)).sum(1) * inv_dbl).unsqueeze(1)
    w_ki = ((e_jk * (-e_ij)).sum(1) * inv_dbl).unsqueeze(1)

    contrib_i = w_ij * (vj - vi) - w_ki * (vi - vk)
    contrib_j = w_jk * (vk - vj) - w_ij * (vj - vi)
    contrib_k = w_ki * (vi - vk) - w_jk * (vk - vj)

    fi, fj, fk = faces[:, 0], faces[:, 1], faces[:, 2]
    Lr.index_add_(0, fi, contrib_i)
    Lr.index_add_(0, fj, contrib_j)
    Lr.index_add_(0, fk, contrib_k)

    area_third = dbl_area * (1.0 / 6.0)
    A_per_vert.index_add_(0, fi, area_third)
    A_per_vert.index_add_(0, fj, area_third)
    A_per_vert.index_add_(0, fk, area_third)

    face_normals = cross_prod / (dbl_area.unsqueeze(1) + 1e-18)
    n_per_vert.index_add_(0, fi, face_normals)
    n_per_vert.index_add_(0, fj, face_normals)
    n_per_vert.index_add_(0, fk, face_normals)
    n_norm = torch.norm(n_per_vert, dim=1, keepdim=True) + 1e-18
    n_per_vert = n_per_vert / n_norm

    return Lr, A_per_vert, n_per_vert
