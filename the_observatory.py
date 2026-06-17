"""
the_observatory.py
------------------
Generates analytically exact ground-truth kinematic data for training.

Physics model: constant-acceleration free-fall in 1-D (generalised coordinate q,
               generalised momentum p = mass * velocity, mass = 1).

    q(t) = q₀ + p₀·t + ½·g·t²
    p(t) = p₀ + g·t

All constants defined here are importable by the other modules so that a
single source of truth is maintained across the project.
"""

import time
import numpy as np
import pandas as pd

# ── Physical / simulation constants (import these elsewhere) ─────────────────
GRAVITY: float = 1000.0    # Downward acceleration          (pixels / s²)
DT:      float = 1.0 / 60  # Simulation time-step  ≈ 16.7 ms (s)
SAMPLES: int   = 200        # Independent trajectories to generate
FRAMES:  int   = 50         # Frames recorded per trajectory


def generate_exact_kinematics(seed: int = 42) -> pd.DataFrame:
    """
    Generate ground-truth phase-space data using closed-form kinematics.

    Each trajectory is an independent drop with a random initial position and
    momentum.  A ``sample_id`` column is stored so that the Laboratory can
    efficiently exclude the spurious cross-trajectory boundaries that arise
    when indexing a flat array with ``[:-1]`` / ``[1:]``.

    Args:
        seed: NumPy random seed for full reproducibility.  Default: 42.

    Returns:
        DataFrame that has been written to ``ground_truth.csv``.
    """
    np.random.seed(seed)
    t0 = time.perf_counter()

    print("Observatory: Generating analytical ground-truth data …")
    print(
        f"  Config  → {SAMPLES} trajectories × {FRAMES} frames | "
        f"g = {GRAVITY} px/s²  |  dt = {DT * 1e3:.4f} ms"
    )

    rows: list[dict] = []
    for sample_id in range(SAMPLES):
        q_0 = np.random.uniform(100.0, 400.0)    # initial position  (px)
        p_0 = np.random.uniform(-200.0, 200.0)   # initial momentum  (px/s)

        for frame in range(FRAMES):
            t = frame * DT
            # Closed-form solution — zero numerical drift
            q_t = q_0 + p_0 * t + 0.5 * GRAVITY * t ** 2
            p_t = p_0 + GRAVITY * t
            rows.append({"q": q_t, "p": p_t, "sample_id": sample_id})

    df = pd.DataFrame(rows)

    # ── Integrity checks ─────────────────────────────────────────────────────
    assert not df[["q", "p"]].isna().any().any(), "NaN detected in generated data!"
    assert np.isfinite(df[["q", "p"]].values).all(), "Inf detected in generated data!"

    df.to_csv("ground_truth.csv", index=False)

    elapsed = time.perf_counter() - t0
    print(f"Observatory: Saved {len(df):,} frames → 'ground_truth.csv'  [{elapsed:.3f}s]")
    print(f"  q  ∈ [{df['q'].min():8.2f},  {df['q'].max():8.2f}]  px")
    print(f"  p  ∈ [{df['p'].min():8.2f},  {df['p'].max():8.2f}]  px/s")
    return df


if __name__ == "__main__":
    generate_exact_kinematics()
