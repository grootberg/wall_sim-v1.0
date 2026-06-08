import torch
from typing import Tuple

from .geometry import compute_geometry


@torch.jit.script
def calculate_energies(r: torch.Tensor, pi: torch.Tensor,
                       faces: torch.Tensor
                       ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                  torch.Tensor, torch.Tensor]:
    eps = 1e-18

    _, A, _ = compute_geometry(r, faces)
    A_safe = A + eps

    E_per_vert = torch.sqrt(A * A + pi * pi)
    E_total = E_per_vert.sum()
    PE = A.sum()
    KE = E_total - PE

    gamma = torch.sqrt(1.0 + (pi / A_safe) ** 2)
    gamma_max = gamma.max()

    v_perp = pi / torch.sqrt(A * A + pi * pi + eps)
    v_perp_max = v_perp.abs().max()

    return KE, PE, E_total, gamma_max, v_perp_max


@torch.jit.script
def kdk_step(r: torch.Tensor, pi: torch.Tensor, faces: torch.Tensor,
             h: float) -> None:
    eps = 1e-18

    Lr, A, n_vec = compute_geometry(r, faces)
    A_safe = A + eps
    gamma = torch.sqrt(1.0 + (pi / A_safe) ** 2)
    F = (Lr * n_vec).sum(dim=1) / gamma
    pi_half = pi + (0.5 * h) * F

    v_perp = pi_half / torch.sqrt(A * A + pi_half * pi_half + eps)
    r.add_(n_vec * (h * v_perp).unsqueeze(1))

    Lr2, A2, n2 = compute_geometry(r, faces)
    A2_safe = A2 + eps
    gamma2 = torch.sqrt(1.0 + (pi_half / A2_safe) ** 2)
    F2 = (Lr2 * n2).sum(dim=1) / gamma2
    pi.copy_(pi_half + (0.5 * h) * F2)
