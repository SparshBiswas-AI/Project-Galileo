# 🌌 Neural Hamiltonian Physics Engine

A physics simulation engine that learns the laws of motion from data using a **Neural Hamiltonian Field** — a neural network trained to represent total energy (the Hamiltonian `H`). Gradients of `H` are then used to derive exact, physics-consistent equations of motion via PyTorch autograd.

---

## ✨ How It Works

This project is built around three components:

| Module | Role |
|---|---|
| `the_observatory.py` | Generates perfect analytical ground-truth kinematic data |
| `the_theoretical_core.py` | Defines the `HamiltonianField` neural network and Hamilton's equations |
| `the_laboratory.py` | Trains the network and runs a symplectic integrator for validation |

### The Physics

The system models a particle in 1D phase space `(q, p)` under constant acceleration (gravity). Instead of hardcoding `F = ma`, the network learns the **Hamiltonian** `H(q, p)` — total energy — from data. Hamilton's equations then give:

```
dq/dt =  ∂H/∂p      (position rate)
dp/dt = −∂H/∂q      (force)
```

Both derivatives are computed with zero approximation using `torch.autograd.grad`.

### Symplectic Integration

The validation phase uses a **Symplectic Euler** integrator, which updates momentum before position. This preserves the geometric structure of Hamiltonian mechanics and gives near-perfect long-term energy conservation — something standard Euler methods cannot achieve.

---

## 🚀 Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/SparshBiswas-AI/<repo-name>.git
cd <repo-name>
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> A CUDA-capable GPU is optional but recommended. The code automatically falls back to CPU.

### 3. Generate training data

```bash
python the_observatory.py
```

This creates `ground_truth.csv` with 10,000 frames of analytically exact kinematics (200 drops × 50 frames each).

### 4. Train the model

```bash
python the_laboratory.py
```

This runs two phases:

**Phase 1 — Training (15 epochs)**
```
LABORATORY: Initializing on CPU
--- PHASE 1: Training the Vacuum Field ---
Epoch 01 | Symplectic Loss: 0.0031842
...
```

**Phase 2 — Headless Validation**
```
--- PHASE 2: Headless Validation (Symplectic Integrator) ---
Time   | Position (q)    | Momentum (p)    | Force (dp/dt)
------------------------------------------------------------
t+1    |  508.33 px      |   16.67 px/s    |   16.67
...
```

The trained weights are saved to `universe_weights.pth`.

---

## 📁 Project Structure

```
.
├── the_observatory.py       # Data generation (exact analytical kinematics)
├── the_theoretical_core.py  # Neural network + Hamilton's equations
├── the_laboratory.py        # Training loop + symplectic validation
├── requirements.txt
└── README.md
```

> `ground_truth.csv` and `universe_weights.pth` are generated at runtime and excluded from version control via `.gitignore`.

---

## 🧠 Architecture

```
Input: [q, p]  →  HamiltonianField (MLP, Tanh)  →  H (scalar energy)
                                                         │
                              ┌──────────────────────────┘
                              ↓
                    ∂H/∂p  →  dq/dt   (velocity)
                   −∂H/∂q  →  dp/dt   (force)
```

The network uses `Tanh` activations throughout, which are infinitely differentiable — a requirement for computing clean higher-order gradients via autograd.

An optional **barrier potential** `V(q)` is added during inference to prevent the particle from escaping the simulation bounds (`CEIL_Y = 0`, `FLOOR_Y = 600` pixels).

---

## ⚙️ Key Constants

| Constant | Value | Description |
|---|---|---|
| `GRAVITY` | 1000.0 px/s² | Downward acceleration |
| `DT` | 1/60 s | Simulation time step (60 FPS) |
| `SCALE_FACTOR` | 1000.0 | Normalises pixel values into [~0, 1] for the network |
| `SAMPLES` | 200 | Number of unique drops in training data |
| `FRAMES` | 50 | Frames recorded per drop |

---

## 📦 Requirements

- Python 3.9+
- PyTorch 2.0+
- pandas 1.5+
- NumPy 1.23+

---

## 📄 License

MIT License — feel free to use, modify, and build on this project.
