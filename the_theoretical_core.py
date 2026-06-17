"""
the_theoretical_core.py
-----------------------
Defines the Neural Hamiltonian Field and Hamilton's equations of motion.

Architecture philosophy
~~~~~~~~~~~~~~~~~~~~~~~
A standard MLP maps phase-space coordinates [q, p] → total energy H.
Hamilton's canonical equations are then derived by exact automatic
differentiation — no finite differences, no approximation:

    dq/dt =  ∂H/∂p      (generalised velocity)
    dp/dt = −∂H/∂q      (generalised force)

``Tanh`` activations are used throughout because they are infinitely
differentiable — a requirement for clean higher-order gradients via autograd.
"""

import torch
import torch.nn as nn
from typing import Tuple

# ── ML / representation constants ────────────────────────────────────────────
SCALE_FACTOR: float = 1000.0   # Divides pixel-space values into ~[0, 1] range
FLOOR_Y:      float = 600.0    # Lower simulation boundary (pixels)
CEIL_Y:       float = 0.0      # Upper simulation boundary (pixels)


class HamiltonianField(nn.Module):
    """
    Neural network that approximates the total energy (Hamiltonian) of the system.

    Input  : [q, p]  — scaled phase-space coordinates  (batch, 2)
    Output : H       — scalar total energy              (batch, 1)

    Architecture  :  2 → 128 → 128 → 64 → 1   (all hidden layers use Tanh)
    Initialisation:  Xavier-normal with Tanh gain — optimal for deep Tanh nets
    Parameters    :  ≈ 25,217  (vs. original 4,481; ~5.6× richer representation)
    """

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2,   128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 64),  nn.Tanh(),
            nn.Linear(64,  1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier-normal initialisation — optimal variance for Tanh activations."""
        gain = nn.init.calculate_gain("tanh")   # ≈ 5/3
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight, gain=gain)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def derive_system(
    model: nn.Module,
    q: torch.Tensor,
    p: torch.Tensor,
    apply_forcefields: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Derive equations of motion from the learned Hamiltonian via autograd.

    Hamilton's canonical equations:
        dq/dt =  ∂H/∂p    (velocity, from momentum gradient of energy)
        dp/dt = −∂H/∂q    (force,    from position gradient of energy, negated)

    An optional smooth repulsive barrier V(q) is added at the simulation
    boundaries (FLOOR_Y, CEIL_Y) to confine the particle without hard walls.
    The barrier uses an inverse-square potential so its gradient is always
    well-defined and differentiable.

    Args:
        model:             Trained HamiltonianField network.
        q:                 Scaled position tensor  — must have requires_grad=True.
        p:                 Scaled momentum tensor  — must have requires_grad=True.
        apply_forcefields: If True, add boundary barrier potentials to H.

    Returns:
        (dq_dt, dp_dt) — time derivatives of q and p in scaled units.
    """
    x = torch.cat([q, p], dim=1)
    H = model(x)

    if apply_forcefields:
        # Smooth inverse-square repulsion from both walls (in scaled coordinates).
        # A small epsilon (1e-3) prevents division by zero and bounds gradients
        # near the wall without perturbing physics in the interior.
        eps = 1e-3
        dist_floor = torch.abs(q - FLOOR_Y / SCALE_FACTOR) + eps
        dist_ceil  = torch.abs(q - CEIL_Y  / SCALE_FACTOR) + eps
        V_barrier  = (0.005 / dist_floor ** 2) + (0.005 / dist_ceil ** 2)
        Total_H    = H + V_barrier
    else:
        Total_H = H

    # ── Exact canonical derivatives via automatic differentiation ────────────
    # create_graph=True is required during training so that loss.backward()
    # can differentiate through these gradient computations.
    dq_dt = torch.autograd.grad(Total_H.sum(), p, create_graph=True)[0]
    dp_dt = -torch.autograd.grad(Total_H.sum(), q, create_graph=True)[0]

    return dq_dt, dp_dt
