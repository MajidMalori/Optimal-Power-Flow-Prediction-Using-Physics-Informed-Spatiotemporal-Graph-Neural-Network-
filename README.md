# Optimal Power Flow Prediction Using Physics-Informed Spatiotemporal Graph Neural Networks

This repository studies Physics-Informed Spatiotemporal Graph Neural Network (PISTGNN) architectures for **AC Power Flow (AC-PF)** and **AC Optimal Power Flow (AC-OPF)** prediction and solver warm-starting on IEEE distribution and transmission grids (`case33`, `case57`, `case118`) under dynamic topology switching and stochastic renewable energy variability.

It trains and benchmarks **9 main neural architectures** (built from a single configurable `GridModel` in `src/models/base.py`, plus `NodeMLP` for local ablation) — ranging from static/dynamic GCNs and physics-informed MLPs to physics-informed spatiotemporal residual GCN-LSTM/GRU models — across accuracy, constraint satisfaction (pre-solve and post-solve), solver-in-the-loop warm-starting, Predict-then-Repair, component ablations, renewable stress tests, and computational break-even cost.

> **Branch note:** The original pre-revision codebase is preserved on the [`v1-original`](https://github.com/MajidMalori/Optimal-Power-Flow-Prediction-Using-Physics-Informed-Spatiotemporal-Graph-Neural-Network-/tree/v1-original) branch. Full revision notes are tracked in [docs/revision_log.md](docs/revision_log.md).

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Mathematical Formulation](#mathematical-formulation)
  - [AC Power Flow & AC-OPF Equations](#ac-power-flow--ac-opf-equations)
  - [Physics-Informed Loss Function](#physics-informed-loss-function)
  - [Admittance-Weighted Graph Convolution & Architecture Enhancements](#admittance-weighted-graph-convolution--architecture-enhancements)
  - [Per-Unit & Per-Bus Normalization](#per-unit--per-bus-normalization)
- [Model Architectures](#model-architectures)
- [Data Pipeline](#data-pipeline)
  - [Test Cases](#test-cases)
  - [20-Dimensional Feature Vector & Leakage Prevention](#20-dimensional-feature-vector--leakage-prevention)
  - [Load, Renewable Profiles & Configuration Switching](#load-renewable-profiles--configuration-switching)
  - [Preprocessing & Per-Task Layout](#preprocessing--per-task-layout)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [End-to-End Pipeline (OPF & PF)](#end-to-end-pipeline-opf--pf)
  - [Warm-Start, Ablation, Stress & Cost Benchmarks](#warm-start-ablation-stress--cost-benchmarks)
  - [Defense & Cost Figure Generation](#defense--cost-figure-generation)
- [Configuration](#configuration)
- [Evaluation, Warm-Start & Predict-then-Repair](#evaluation-warm-start--predict-then-repair)
- [Hyperparameter Optimization (MoSOA)](#hyperparameter-optimization-mosoa)
- [Testing](#testing)
- [Experiment Tracking](#experiment-tracking)

---

## Problem Statement

Solving AC Power Flow (Newton-Raphson) and AC Optimal Power Flow (interior-point PIPS) repeatedly under high-frequency renewable variability and topology reconfiguration is computationally expensive.

This project investigates two operational questions across both **AC-PF (`--task pf`)** and **AC-OPF (`--task opf`)**:
1. **Direct Surrogate Prediction:** Does combining dynamic admittance-weighted graph convolution, residual skip connections, temporal recurrence (LSTM/GRU), and differentiable AC physics penalties improve voltage/dispatch accuracy and physical feasibility under nominal and stressed renewable regimes?
2. **Solver-in-the-Loop Acceleration:** Does using neural predictions as an **interiorized warm-start** for exact AC-PF / AC-OPF solvers (or as set-points for a fast **Predict-then-Repair** NR projection) reduce solver iterations, wall-clock time, and total computational cost including data generation and training?

---

## Mathematical Formulation

### AC Power Flow & AC-OPF Equations

For bus $i$ in an $N$-bus network:

**Complex Voltage Phasor:**

$$V_i = |V_i| e^{j\theta_i}$$

where $|V_i|$ is the voltage magnitude (p.u.) and $\theta_i$ is the voltage angle (radians).

**Bus Current & Complex Power Injection:**

$$I_i = \sum_{k=1}^{N} Y_{ik} V_k, \qquad S_i = V_i I_i^* = P_i + j Q_i$$

Expanding into real and reactive components ($Y_{ik} = G_{ik} + j B_{ik}$):

$$\begin{aligned}
P_i &= |V_i| \sum_{k=1}^{N} |V_k| \left(G_{ik}\cos(\theta_i - \theta_k) + B_{ik}\sin(\theta_i - \theta_k)\right) \\
Q_i &= |V_i| \sum_{k=1}^{N} |V_k| \left(G_{ik}\sin(\theta_i - \theta_k) - B_{ik}\cos(\theta_i - \theta_k)\right)
\end{aligned}$$

**Net Bus Power Injection:**

$$\begin{aligned}
P_{\text{net},i} &= P_{\text{ext},i} + P_{\text{conv},i} + P_{\text{ren},i} - P_{\text{load},i} \\
Q_{\text{net},i} &= Q_{\text{ext},i} + Q_{\text{conv},i} + Q_{\text{ren},i} - Q_{\text{load},i}
\end{aligned}$$

In **AC-OPF**, generation dispatch $(P_{\text{gen},i}, Q_{\text{gen},i})$ is co-optimized with bus voltages $(|V_i|, \theta_i)$ to minimize quadratic generation cost $\sum_g (c_{0,g} + c_{1,g} P_g + c_{2,g} P_g^2)$ subject to AC power balance, bus voltage limits, generator P/Q limits, and branch thermal ratings.

### Physics-Informed Loss Function

The total training loss for physics-informed models is:

$$L_{\text{total}} = L_{\text{data}} + w(e)\left(\lambda_P L_{\text{power}} + \lambda_V L_{\text{voltage}} + \lambda_S L_{\text{branch}}\right)$$

where $w(e) \in [0, 1]$ is an optional linear physics warm-up ramp over `physics_warmup_epochs` ($w(e) = 1$ when `physics_warmup_epochs = 0`).

#### 1. Task-Aware Data Loss ($L_{\text{data}}$)

Computed in per-bus standardized space (when `target_norm: "per_bus"`) using MSE (or L1 via `model.data_loss`):

- **AC-PF (`--task pf`, 2 outputs per bus):**

$$L_{\text{data}}^{\text{PF}} = \frac{1}{NB}\sum_{b=1}^{B}\sum_{i=1}^{N}\left[(\hat{V}_{m,b,i} - V_{m,b,i})^2 + (\hat{\theta}_{b,i} - \theta_{b,i})^2\right]$$

- **AC-OPF (`--task opf`, 4 outputs per bus):**

$$L_{\text{data}}^{\text{OPF}} = \frac{1}{NB}\sum_{b=1}^{B}\sum_{i=1}^{N}\left[(\hat{V}_{m,b,i} - V_{m,b,i})^2 + (\hat{\theta}_{b,i} - \theta_{b,i})^2 + (\hat{P}_{g,b,i} - P_{g,b,i})^2 + (\hat{Q}_{g,b,i} - Q_{g,b,i})^2\right]$$

> **Fair Model Selection:** Early stopping and checkpoint selection always monitor `val_data_loss` (not total `val_loss`), ensuring physics-informed and purely data-driven models are selected by the exact same validation criterion.

#### 2. Power Balance Loss ($L_{\text{power}}$, Equality Constraint)

$$L_{\text{power}} = \frac{1}{NB} \sum_{b=1}^{B}\sum_{i=1}^{N} \left[(P_{\text{calc},b,i} - P_{\text{net},b,i})^2 + (Q_{\text{calc},b,i} - Q_{\text{net},b,i})^2\right]$$

Each sample gathers its own active topology's bus admittance matrix $Y_{\text{bus}}^{(k)}$ (`k = 0` for base topology, `k > 0` for switched topologies):
- **PF mode:** $P_{\text{net}}, Q_{\text{net}}$ come from the solved ground-truth injections.
- **OPF mode:** $P_{\text{net}}, Q_{\text{net}}$ use the model's **own predicted dispatch** $(\hat{P}_g, \hat{Q}_g)$ minus bus load, enforcing self-consistent AC physics without target leakage.

#### 3. Voltage Limit Loss ($L_{\text{voltage}}$, Inequality Constraint)

$$L_{\text{voltage}} = \frac{1}{NB} \sum_{b=1}^{B}\sum_{i=1}^{N} \left[\text{ReLU}(|V_{b,i}| - V_{\max})^2 + \text{ReLU}(V_{\min} - |V_{b,i}|)^2\right]$$

| System | $V_{\min}$ (p.u.) | $V_{\max}$ (p.u.) | $S_{\text{base}}$ (MVA) |
| :--- | :---: | :---: | :---: |
| `case33` (Baran & Wu) | 0.85 | 1.15 | 10 |
| `case57` (MATPOWER) | 0.90 | 1.10 | 100 |
| `case118` (MATPOWER) | 0.90 | 1.10 | 100 |

#### 4. Exact $\pi$-Model Branch Thermal Capacity Loss ($L_{\text{branch}}$, Inequality Constraint)

Branch apparent power flows use the **exact MATPOWER $\pi$-model** per topology `(y_ff, y_ft, y_tf, y_tt)` extracted from `pandapower` (capturing line shunt charging, transformer tap ratios, phase shifts, and parallel branches):

$$\begin{aligned}
I_{\text{from},k} &= y_{ff,k} V_{\text{from},k} + y_{ft,k} V_{\text{to},k}, \qquad I_{\text{to},k} = y_{tf,k} V_{\text{from},k} + y_{tt,k} V_{\text{to},k} \\
S_{\text{from},k} &= V_{\text{from},k} I_{\text{from},k}^*, \qquad S_{\text{to},k} = V_{\text{to},k} I_{\text{to},k}^*
\end{aligned}$$

$$L_{\text{branch}} = \frac{1}{LB}\sum_{b=1}^{B}\sum_{k=1}^{L} \text{ReLU}\!\left(\max(|S_{\text{from},b,k}|, |S_{\text{to},b,k}|) - S_{k,\max}\right)^2$$

#### Default Loss Weights (`configs/training.yaml`)

| Parameter | Symbol | Default |
| :--- | :---: | :---: |
| `lambda_power_balance` | $\lambda_P$ | `0.1` |
| `lambda_voltage_limit` | $\lambda_V$ | `0.01` |
| `lambda_branch_capacity` | $\lambda_S$ | `0.01` |

### Admittance-Weighted Graph Convolution & Architecture Enhancements

Graph encoders use the Kipf & Welling (2017) normalized graph convolution with optional admittance edge weighting:

$$H^{(l+1)} = \sigma\!\left(\tilde{D}^{-1/2} \tilde{A}_w \tilde{D}^{-1/2} H^{(l)} W^{(l)}\right)$$

where $\tilde{A}_w = A_w + I$ weights each active line $(i, j)$ by its series admittance magnitude $|y_{ij}|$ (`edge_weights: "admittance"`). By default (`configs/training.yaml`), GCN encoders also include:
- **Per-bus learned embedding** (`node_embedding: 16`) appended to node features.
- **Whole-grid global context** (`global_context: true`) broadcasting a pooled grid summary to every bus after each layer (mitigating limited receptive field on large networks like `case118`).
- **Jumping Knowledge** (`jk: true`) concatenating input and intermediate layer representations into the output head.
- **Residual GCN blocks** (`ResidualGCNBlock`) for `PIResnetGCLSTM` and `PIResnetGCGRU`.

### Per-Unit & Per-Bus Normalization

- Power quantities (MW, MVar) are normalized by $S_{\text{base}}$: $x_{\text{pu}} = x_{\text{MW}} / S_{\text{base}}$.
- Voltage magnitudes are centered around nominal: $V_{m,\text{feat}} = |V|_{\text{pu}} - 1.0$.
- Voltage angles are stored in radians; bus degree is normalized by the maximum base-topology degree.
- **Per-bus target scaling (`target_norm: "per_bus"`):** Targets are standardized per bus using training-split mean and standard deviation so small-variance voltage magnitudes and larger-variance angles/dispatches are trained on balanced scales.

---

## Model Architectures

All architectures are implemented as named presets of a single configurable `GridModel` in [src/models/base.py](src/models/base.py) and registered in [src/models/__init__.py](src/models/__init__.py).

### Spatial & MLP Baselines (Input shape: `(B, N, F)`)

| # | Preset | Encoder | Graph | Physics Loss | Description |
|:-:|--------|---------|-------|:------------:|-------------|
| 1 | `StandardGCN` | GCN | Static | No | Fixed base-topology GCN baseline (ignores switching). |
| 2 | `DynamicGCN` | GCN | Dynamic | No | Topology-aware GCN updated per switching event. |
| 3 | `PIGCN` | GCN | Dynamic | Yes | Physics-informed dynamic GCN. |
| 4 | `MLP` | Global MLP | — | No | Whole-grid flattened MLP baseline (sees all buses simultaneously). |
| 5 | `PIMLP` | Global MLP | — | Yes | Whole-grid flattened MLP with physics-informed loss. |
| — | `NodeMLP` | Per-node MLP | — | No | Local per-bus MLP (optional ablation baseline). |

### Spatiotemporal Models (Input shape: `(B, T, N, F)`, default `T = 4`)

| # | Preset | Encoder | Temporal Layer | Physics Loss | Description |
|:-:|--------|---------|----------------|:------------:|-------------|
| 6 | `PIGCLSTM` | GCN | LSTM | Yes | Dynamic GCN spatial encoder + per-node LSTM. |
| 7 | `PIGCGRU` | GCN | GRU | Yes | Dynamic GCN spatial encoder + per-node GRU. |
| 8 | `PIResnetGCLSTM` | Residual GCN | LSTM | Yes | Residual GCN blocks + per-node LSTM. |
| 9 | `PIResnetGCGRU` | Residual GCN | GRU | Yes | Residual GCN blocks + per-node GRU. |

All models use Adam (`lr = 0.001`), `ReduceLROnPlateau` (`patience = 10`, `factor = 0.5`), and `EarlyStopping` (`patience = 20`) monitoring `val_data_loss`.

---

## Data Pipeline

### Test Cases

| Case | Buses | Lines | Grid Type | Base MVA | Source |
|---|---:|---:|---|:---:|---|
| `case33` | 33 | 37 | Radial distribution (with tie-lines) | 10 | `pandapower` (Baran & Wu) |
| `case57` | 57 | 80 | Meshed transmission | 100 | MATPOWER JSON (`src/processing/networks/`) |
| `case118` | 118 | 186 | Meshed transmission | 100 | MATPOWER JSON (`src/processing/networks/`) |

### 20-Dimensional Feature Vector & Leakage Prevention

Each bus at each timestep has **20 features** (`src/constants.py: FeatureIndices`):

| Indices | Features | Description |
|:-------:|----------|-------------|
| `0–1` | `p_load`, `q_load` | Active & reactive bus load (p.u.) |
| `2–3` | `p_ext_grid`, `q_ext_grid` | External/slack grid injection (masked in OPF) |
| `4–5` | `p_conv`, `q_conv` | Conventional generator injection (masked in OPF) |
| `6–7` | `p_ren`, `q_ren` | Renewable injection (PF) or available renewable forecast (OPF) |
| `8–9` | `vm`, `va` | Noisy PMU voltage magnitude deviation & angle (masked in OPF) |
| `10` | `degree` | Normalized active bus degree |
| `11–14` | `pg_max`, `pg_min`, `qg_max`, `qg_min` | Static bus generator P/Q capability limits (p.u.) |
| `15–16` | `cost_c1`, `cost_c2` | Linear & quadratic generator cost coefficients |
| `17–19` | `is_slack`, `is_pv`, `vm_set` | Bus-type flags & PV voltage set-point deviation |

- **Leakage prevention (`configs/data_generation.yaml`):** In `--task opf`, `include_pmu`, `include_slack`, and `include_dispatch` are all `false`, so the model only observes pre-dispatch loads, renewable forecasts, topology, limits, and costs.
- **Strict validity filtering (`strict_limits: true`):** Timesteps that fail convergence or violate voltage/angle limits are marked invalid and excluded from training/evaluation.

### Load, Renewable Profiles & Configuration Switching

- **Load:** 24-hour camel demand curve (morning peak 9:00, evening peak 18:00) with ±5% random perturbation.
- **Solar & Wind:** Diurnal bell-curve (solar) and night-peaking coastal curve (wind) modulated by seasonal variation and a 4-state first-order Markov weather chain (`Clear/Partly Cloudy/Cloudy/Storm` and `Calm/Breezy/Windy/Storm`).
- **Configuration switching (`configuration_rate = 0.10`):** Radial grids close a tie-line and open a loop line; meshed grids open/reroute lines along cycles via `networkx.cycle_basis()`. Every unique topology's $Y_{\text{bus}}$ and exact $\pi$-model branch admittances `branch_y` are saved.

### Preprocessing & Per-Task Layout

`scripts/preprocess_data.py --task <pf|opf> --case <33|57|118>` concatenates renewable fractions, normalizes by `S_base`, splits chronologically (**70% train / 15% val / 15% test** per fraction segment), and writes PyTorch tensors to `data/prep/<task>/<case>/`, including `ybus_base.pt`, `ybus_contingencies.pt`, `branch_y.pt`, `test_objective.pt`, `test_segment_ids.pt`, `test_valid.pt`, and `normalization.json`.

---

## Project Structure

```text
.
├── configs/
│   ├── data_generation.yaml          # Per-task PF & OPF simulation parameters
│   ├── training.yaml                 # GridModel, physics loss, trainer & eval config
│   └── warmstart.yaml                # Warm-start benchmark defaults
├── data/
│   ├── scenarios/<case>/             # Shared cached demand/renewable/switching scenarios
│   ├── raw/<task>/<case>/            # Raw .npy labels and data quality audits (pf | opf)
│   └── prep/<task>/<case>/           # Normalized PyTorch tensors & normalization.json
├── docs/
│   ├── revision_log.md               # Peer-review revision tracking log
│   ├── setup_guide.md                # Environment, CUDA & W&B setup guide
│   ├── warmstart_benchmark.md        # Warm-start theory & protocol
│   ├── mosoa.md                      # MoSOA hyperparameter optimization guide
│   └── pandapower/                   # Pandapower PF/OPF reference notes
├── scripts/
│   ├── generate_data.py              # PF / OPF scenario labeling & raw data plots
│   ├── preprocess_data.py            # Per-task normalization, splits & prep plots
│   ├── generate_topology_shift.py    # Unseen-topology OOD test set generator
│   ├── train.py                      # Model training (supports --task, --keep-existing)
│   ├── evaluate.py                   # Accuracy, physics gap & classical solver benchmarks
│   ├── analyze_uncertainty.py        # Test-Time Augmentation spatial/temporal uncertainty
│   ├── benchmark_warmstart.py        # Unified PF/OPF warm-start & Predict-then-Repair
│   ├── run_ablation.py               # Systematic component ablation (+ optional warm-start)
│   ├── benchmark_stress.py           # Renewable variability & extreme-load stress tests
│   ├── loss_sensitivity.py           # Physics loss-weight (lambda) sensitivity sweep
│   ├── plot_opf_defense.py           # 7 defense figures + 3 dedicated cost charts (OPF & PF)
│   ├── quick_compare.py              # Multi-seed rapid model comparison & shift eval
│   ├── hybrid_compare.py             # PF vs. OPF hybrid label & chained repair study
│   └── cost_table.py                 # Computational cost & break-even table builder
├── src/
│   ├── constants.py                  # 20 feature indices, SYSTEM_PHYSICS, load/ren profiles
│   ├── benchmarks/
│   │   └── opf_warmstart.py          # Interiorized PIPS OPF warm-start solver wrapper
│   ├── models/
│   │   ├── __init__.py               # Preset registry (10 presets + GridModel)
│   │   ├── base.py                   # Unified GridModel & all named presets
│   │   ├── layers.py                 # ResidualGCNBlock & admittance graph utilities
│   │   ├── physics_loss.py           # Differentiable AC physics loss (exact pi-model)
│   │   └── data_module.py            # Task-aware spatial/temporal Lightning DataModule
│   ├── processing/
│   │   ├── cases.py                  # Unified IEEE 33/57/118 network loader
│   │   ├── features.py               # 20-feature builder & OPF leakage masking
│   │   ├── labelers.py               # AC-PF (NR) & AC-OPF (PIPS) scenario labelers
│   │   ├── scenarios.py              # Shared scenario caching
│   │   ├── topology.py               # Switching & exact Ybus / branch_y extraction
│   │   └── validation.py             # Physical validity checks
│   └── visualization/                # Raw, prep, training, benchmark, uncertainty plots
├── tests/
│   ├── test_models.py                # Preset & GridModel architecture unit tests
│   ├── test_physics_loss.py          # Exact pi-model physics loss tests
│   ├── test_data_physics.py          # Generated data physical validity tests
│   ├── test_warmstart_e2e.py         # PF/OPF warm-start & interiorization tests
│   ├── test_revision_e2e.py          # Reviewer-revision end-to-end verification suite
│   └── ...                           # Topology, preprocessing, evaluation tests
├── reports/<task>/                   # data, training, evaluation, uncertainty, warmstart,
│                                     # ablation, stress, cost, defense_figures
├── Makefile
├── run_pipeline.sh
├── requirements-cpu.txt
├── requirements-gpu.txt
└── requirements-lock.txt
```

---

## Installation

For detailed setup instructions (CUDA, W&B, troubleshooting), see [docs/setup_guide.md](docs/setup_guide.md).

### Prerequisites
- Python **3.12** (exact tested environment in `requirements-lock.txt`)
- CUDA 12.x (optional; CPU-only is fully supported)

### Setup

```bash
git clone https://github.com/MajidMalori/Optimal-Power-Flow-Prediction-Using-Physics-Informed-Spatiotemporal-Graph-Neural-Network-.git
cd Optimal-Power-Flow-Prediction-Using-Physics-Informed-Spatiotemporal-Graph-Neural-Network-

python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .\.venv\Scripts\Activate.ps1     # Windows PowerShell

pip install -r requirements-gpu.txt   # GPU (CUDA 12.x)
# or
pip install -r requirements-cpu.txt   # CPU-only
```

---

## Usage

### End-to-End Pipeline (OPF & PF)

Pass `--task opf` (AC Optimal Power Flow) or `--task pf` (AC Power Flow) to every script:

```bash
MODELS="StandardGCN,DynamicGCN,PIGCN,PIGCLSTM,PIGCGRU,PIResnetGCLSTM,PIResnetGCGRU,MLP,PIMLP"

# 1. Generate labeled scenarios (e.g., case33 OPF)
python scripts/generate_data.py --task opf --case 33 --timesteps 336

# 2. Preprocess into normalized per-task tensors
python scripts/preprocess_data.py --task opf --case 33

# 3. Train all 9 models (use --keep-existing when adding models to an existing run)
python scripts/train.py --task opf --case 33 --epochs 30 --models $MODELS

# 4. Evaluate accuracy, physics gap, and classical solver speed
python scripts/evaluate.py --task opf --case 33 --model $MODELS

# 5. Test-Time Augmentation uncertainty analysis
python scripts/analyze_uncertainty.py --task opf --case 33 --model $MODELS
```

### Warm-Start, Ablation, Stress & Cost Benchmarks

```bash
# 6. Solver-in-the-loop warm-start & Predict-then-Repair benchmark
python scripts/benchmark_warmstart.py --task opf --case 33 --models $MODELS --samples 20 --trials 1

# 7. Systematic component ablation (full vs. no_physics, no_recurrent, no_residual, static_graph)
python scripts/run_ablation.py --task opf --case 33 --seeds 0 --epochs 20 --warmstart --ws-samples 15

# 8. Renewable variability & extreme-load stress benchmark
python scripts/benchmark_stress.py --task opf --case 33 --models $MODELS

# 9. Physics loss-weight sensitivity sweep (optional)
python scripts/loss_sensitivity.py --task opf --case 33 --epochs 20
```

### Defense & Cost Figure Generation

Generates all 7 publication-grade defense figures in `reports/<task>/defense_figures/<case>/` **plus** 3 dedicated cost charts (`cost_breakeven.png`, `upfront_cost_breakdown.png`, `per_solve_time_comparison.png`) in `reports/<task>/cost/<case>/`:

```bash
python scripts/plot_opf_defense.py --task opf --case 33
python scripts/plot_opf_defense.py --task pf --case 33
```

---

## Configuration

### `configs/data_generation.yaml`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `task` | `"pf"` | Default task (`pf` or `opf`; override via `--task`) |
| `time_steps` | `2880` | Default simulation timesteps per renewable fraction |
| `renewable_fractions_to_run` | `[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]` | Renewable penetration levels |
| `configuration_rate` | `0.10` | Per-timestep switching probability |
| `strict_limits` | `true` | Reject steps breaking voltage/angle bounds |
| `pmu_coverage` | `0.3` | PMU bus observability fraction (PF mode only) |
| `voltage_error_std` / `power_error_std` / `angle_error_std` | `0.005` / `0.01` / `0.02` | Gaussian sensor noise std |

### `configs/training.yaml`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `batch_size` / `seq_len` | `32` / `4` | Mini-batch size and spatiotemporal sequence length |
| `in_channels` | `20` | Input features per bus (auto-synced from `normalization.json`) |
| `gcn_hidden` / `lstm_hidden` / `gru_hidden` | `64` | Hidden layer widths |
| `num_layers` | `4` | GCN layers or Residual blocks |
| `global_context` / `edge_weights` / `jk` | `true` / `"admittance"` / `true` | GCN architectural enhancements |
| `node_embedding` / `target_norm` | `16` / `"per_bus"` | Per-bus embeddings and standardized per-bus targets |
| `learning_rate` / `max_epochs` | `0.001` / `30` | Adam LR and uniform max epochs across all cases |
| `early_stopping.monitor` | `"val_data_loss"` | Fair data-only model selection criterion |
| `lambda_power_balance` / `lambda_voltage_limit` / `lambda_branch_capacity` | `0.1` / `0.01` / `0.01` | Physics penalty weights |

---

## Evaluation, Warm-Start & Predict-then-Repair

`scripts/benchmark_warmstart.py` evaluates every model on the **exact same rebuilt test scenarios** (verified against stored labels before timing):

- **AC-PF (`--task pf`):** Compares `flat`, `dc`, and `learned` neural warm-starts for Newton-Raphson (`pp.runpp`).
- **AC-OPF (`--task opf`):** Compares classical `flat`, `pf`, and `dcopf` starts against:
  - **Learned OPF Warm-Start (`learned`):** Passes neural predictions into PIPS with **interiorized primal clamping** (`interior_margin = 0.05` in `src/benchmarks/opf_warmstart.py`) so starting points stay strictly inside inequality bounds for barrier-method convergence.
  - **Predict-then-Repair (`repair`):** Fixes predicted generator dispatch/voltages and runs a single fast Newton-Raphson AC power flow, checking voltage, thermal, and generator P/Q feasibility and cost optimality gap vs. exact AC-OPF.
- **Reported Metrics (`summary.csv`, `summary_by_frac.csv`, `samples.csv`):** Convergence rate (±95% CI), solver iterations (±95% CI), paired Wilcoxon signed-rank test vs. flat start (`p_iter_vs_flat`), median solve time (ms), neural inference overhead (`infer_ms`), median per-sample speedup vs. flat start, **pre-solve vs. post-solve voltage CSR**, cost optimality gap (%), and computational break-even solves (`cost.csv`).

---

## Hyperparameter Optimization (MoSOA)

The repository also includes the **Modified Seagull Optimization Algorithm (MoSOA)** for hyperparameter search. See [docs/mosoa.md](docs/mosoa.md) for the mathematical formulation and `Makefile` targets (`make math`, `make tune-33`, `make landscapes`).

---

## Testing

```bash
pytest                          # Run the full test suite
pytest tests/test_models.py     # Unit tests for all presets and GridModel
pytest tests/test_physics_loss.py
pytest tests/test_warmstart_e2e.py
pytest tests/test_revision_e2e.py
```

---

## Experiment Tracking

Training logs are managed by [Weights & Biases](https://wandb.ai/) in `offline` mode by default (no network dependency). Sync offline runs later with `make sync`, or train live with `--online`:

```bash
python scripts/train.py --task opf --case 33 --models all --online
```
