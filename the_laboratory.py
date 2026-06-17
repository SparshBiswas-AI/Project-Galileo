"""
the_laboratory.py
-----------------
Training loop and symplectic-integrator validation for the Neural Hamiltonian.

Bug-fix summary (all three bugs from the original are resolved here):
  BUG 1 — dq_target used p[t+1] instead of p[t].
           Hamilton: dq/dt = p(t), so the TARGET must be the CURRENT momentum.

  BUG 2 — dp_target was missing division by DT.
           Δp per frame ≠ dp/dt.  Dividing by DT converts a finite difference
           into a proper time derivative (factor-of-60 correction).

  BUG 3 — The model's dq_dt was silently discarded in the validation loop.
           Position was updated with raw p_next instead of the learned dq/dt,
           bypassing the neural network entirely for the position step.

  BUG 4 — (hidden) Cross-trajectory boundary pairs were included in training.
           Row N*FRAMES-1 (last frame of drop N) was paired with row N*FRAMES
           (first frame of drop N+1), injecting ~2% spurious training pairs.
           Fixed by reading sample_id from the CSV and masking out boundaries.
"""

import time
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from the_theoretical_core import HamiltonianField, derive_system, SCALE_FACTOR
from the_observatory import DT, FRAMES

# ── Runtime device ────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Hyperparameters ───────────────────────────────────────────────────────────
EPOCHS       = 25
BATCH_SIZE   = 256
LR           = 1e-3
LR_MIN       = 1e-5
GRAD_CLIP    = 1.0       # Maximum gradient L2-norm before clipping
WEIGHT_DECAY = 1e-4
WEIGHTS_PATH = "universe_weights.pth"


# ─────────────────────────────────────────────────────────────────────────────
class PhaseSpaceDataset(Dataset):
    """
    Constructs (q[t], p[t]) → (dq/dt, dp/dt) training pairs from the
    analytical ground-truth CSV produced by the Observatory.

    Improvements over the original:
    • Boundary-aware pairing — excludes the 199 cross-trajectory transitions
      that arise when naively indexing a flat array with [:-1] / [1:].
    • BUG 1 fixed — dq_target = p[t]   (current momentum, not next).
    • BUG 2 fixed — dp_target = Δp / DT (true derivative, not raw Δp).
    • Backward-compatible — if sample_id is missing from the CSV the column is
      inferred from the known FRAMES constant.
    """

    def __init__(self, csv_file: str) -> None:
        df = pd.read_csv(csv_file)

        # ── Backward-compatibility: infer sample_id if column is absent ──────
        if "sample_id" not in df.columns:
            df["sample_id"] = df.index // FRAMES
            print("Dataset: 'sample_id' column not found — inferred from FRAMES constant.")

        q_all  = df["q"].values  / SCALE_FACTOR   # scaled position
        p_all  = df["p"].values  / SCALE_FACTOR   # scaled momentum
        ids    = df["sample_id"].values

        # ── Valid-pair mask (exclude cross-trajectory boundaries) ─────────────
        valid_mask = ids[:-1] == ids[1:]
        idx = np.where(valid_mask)[0]

        n_excluded = (~valid_mask).sum()
        print(
            f"Dataset: {len(idx):,} valid training pairs  "
            f"(excluded {n_excluded} cross-trajectory boundary pairs)"
        )

        # ── BUG 1 FIX: dq/dt = p(t) — current momentum, not next momentum ───
        self.q         = q_all[idx    ].reshape(-1, 1).astype(np.float32)
        self.p         = p_all[idx    ].reshape(-1, 1).astype(np.float32)
        self.dq_target = p_all[idx    ].reshape(-1, 1).astype(np.float32)  # p[t]  ← FIX

        # ── BUG 2 FIX: divide by DT to convert Δp → dp/dt ───────────────────
        # In scaled units: (p[t+1] - p[t]) / DT = GRAVITY / SCALE_FACTOR = 1.0
        self.dp_target = (
            (p_all[idx + 1] - p_all[idx]) / DT                             # ÷ DT ← FIX
        ).reshape(-1, 1).astype(np.float32)

    def __len__(self) -> int:
        return len(self.q)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.q        [idx]),
            torch.from_numpy(self.p        [idx]),
            torch.from_numpy(self.dq_target[idx]),
            torch.from_numpy(self.dp_target[idx]),
        )


# ─────────────────────────────────────────────────────────────────────────────
def _header(title: str, width: int = 62) -> None:
    print(f"\n{'─' * width}")
    print(f"  {title}")
    print(f"{'─' * width}")


# ─────────────────────────────────────────────────────────────────────────────
def run_experiment() -> None:
    print(f"\n{'═' * 62}")
    print(f"  LABORATORY  —  Neural Hamiltonian Physics Engine")
    print(f"  Device : {device.type.upper()}")
    print(f"{'═' * 62}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset    = PhaseSpaceDataset("ground_truth.csv")
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # ── Model, optimiser, scheduler ──────────────────────────────────────────
    model     = HamiltonianField().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR_MIN)
    criterion = nn.MSELoss()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n  HamiltonianField  |  parameters: {n_params:,}")
    print(f"  Epochs: {EPOCHS}  |  Batch: {BATCH_SIZE}  |  LR: {LR} → {LR_MIN}  |  Grad-clip: {GRAD_CLIP}")

    # =========================================================================
    # PHASE 1 — TRAINING
    # =========================================================================
    _header("PHASE 1 — Training the Vacuum Field")

    best_loss    = float("inf")
    t_train_start = time.perf_counter()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = total_dq = total_dp = 0.0
        t0 = time.perf_counter()

        for b_q, b_p, t_dq, t_dp in dataloader:
            # Move to device and enable gradient tracking
            b_q = b_q.to(device).requires_grad_(True)
            b_p = b_p.to(device).requires_grad_(True)
            t_dq = t_dq.to(device)
            t_dp = t_dp.to(device)

            pred_dq, pred_dp = derive_system(model, b_q, b_p, apply_forcefields=False)

            loss_dq = criterion(pred_dq, t_dq)
            loss_dp = criterion(pred_dp, t_dp)
            loss    = loss_dq + loss_dp

            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping prevents exploding gradients through the
            # second-order autograd graph (grad-of-grad computation).
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

            optimizer.step()
            total_loss += loss.item()
            total_dq   += loss_dq.item()
            total_dp   += loss_dp.item()

        scheduler.step()

        n          = len(dataloader)
        avg_loss   = total_loss / n
        avg_dq     = total_dq   / n
        avg_dp     = total_dp   / n
        dt_epoch   = time.perf_counter() - t0
        lr_now     = scheduler.get_last_lr()[0]

        # Save best checkpoint
        saved = ""
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), WEIGHTS_PATH)
            saved = "  ✓ saved"

        print(
            f"  Epoch {epoch + 1:02d}/{EPOCHS}  |  "
            f"loss {avg_loss:.6f}  "
            f"[dq {avg_dq:.6f}  dp {avg_dp:.6f}]  "
            f"lr {lr_now:.2e}  "
            f"({dt_epoch:.1f}s){saved}"
        )

    elapsed = time.perf_counter() - t_train_start
    print(f"\n  Training complete in {elapsed:.1f}s  |  Best loss: {best_loss:.6f}")

    # =========================================================================
    # PHASE 2 — HEADLESS VALIDATION  (Symplectic Euler Integrator)
    # =========================================================================
    _header("PHASE 2 — Headless Validation  (Symplectic Euler Integrator)")

    # Load the best checkpoint so validation reflects the best-trained weights
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    model.eval()

    # Initial phase-space state (in scaled units)
    q_val = torch.tensor([[500.0 / SCALE_FACTOR]], dtype=torch.float32).to(device).requires_grad_(True)
    p_val = torch.tensor([[0.0   / SCALE_FACTOR]], dtype=torch.float32).to(device).requires_grad_(True)

    print(f"\n  Initial state  →  q = 500.00 px  |  p = 0.00 px/s\n")
    print(
        f"  {'Step':<6}  {'q (px)':>10}  {'p (px/s)':>10}  "
        f"{'Force (px/s²)':>14}  {'ΔH (%)':>8}"
    )
    print(f"  {'─'*6}  {'─'*10}  {'─'*10}  {'─'*14}  {'─'*8}")

    H_init: float | None = None
    energy_errors: list[float] = []

    for i in range(30):
        # ── Step A: compute ∂H/∂p and ∂H/∂q at the CURRENT state (qₙ, pₙ) ──
        _, dp_dt = derive_system(model, q_val, p_val, apply_forcefields=True)

        with torch.no_grad():
            # ── BUG 3 FIX: Symplectic Euler — momentum update FIRST ──────────
            p_next = p_val + dp_dt * DT

        # ── Step B: compute dq/dt at (qₙ, p_new) for TRUE Symplectic Euler ──
        # Re-running derive_system with p_next is the mathematically correct
        # second stage: position is advanced using the UPDATED momentum, which
        # is what gives the symplectic (energy-preserving) property.
        p_next_rg = p_next.detach().requires_grad_(True)
        dq_dt_new, _ = derive_system(model, q_val, p_next_rg, apply_forcefields=True)

        with torch.no_grad():
            # ── BUG 3 FIX: use model's learned dq_dt, not raw momentum ───────
            q_next = q_val + dq_dt_new * DT

            # ── Energy conservation diagnostics ───────────────────────────────
            x_curr = torch.cat([q_val, p_val], dim=1)
            H_curr = model(x_curr).item()           # raw H without barrier
            if H_init is None:
                H_init = H_curr
            pct_err = abs(H_curr - H_init) / (abs(H_init) + 1e-8) * 100.0
            energy_errors.append(pct_err)

            real_q = q_next.item() * SCALE_FACTOR
            real_p = p_next.item() * SCALE_FACTOR
            force  = dp_dt.item()  * SCALE_FACTOR

            print(
                f"  t+{i + 1:<4}  {real_q:>10.2f}  {real_p:>10.2f}  "
                f"{force:>14.2f}  {pct_err:>7.3f}%"
            )

        # Detach to cut autograd graph — prevents memory accumulation over steps
        q_val = q_next.clone().detach().requires_grad_(True)
        p_val = p_next.clone().detach().requires_grad_(True)

    mean_err = float(np.mean(energy_errors))
    max_err  = float(np.max(energy_errors))
    print(f"\n  Hamiltonian drift  →  mean: {mean_err:.4f}%   max: {max_err:.4f}%")
    print(f"\n{'═' * 62}")
    print(f"  Simulation complete.  Weights saved → '{WEIGHTS_PATH}'")
    print(f"{'═' * 62}\n")


if __name__ == "__main__":
    run_experiment()
