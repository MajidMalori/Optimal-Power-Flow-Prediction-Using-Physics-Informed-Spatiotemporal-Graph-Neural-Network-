# Revision log: Frontiers in Energy Research manuscript 2016506

Running record of what we found while addressing the reviews, what changed in the
code, and the measurements behind each decision. Newest entries at the bottom of each
section. Reviewer comment numbers refer to the review PDF (R1 = Reviewer 1, R2 = Reviewer 2;
Reviewer 3 left only the checklist).

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-11-16 | The repo supports three papers: **PF** (AC power-flow warm start), **OPF** (true AC-OPF), **hybrid** (both on the same scenarios). | Answers R1.1 / R1.2 / R2.1 (OPF vs power flow mixed up) without dropping either line of work. |
| 2026-11-16 | One `task: pf \| opf` switch through the pipeline; scenarios are generated once and labelled by either solver. | Same operating conditions for both tasks, so hybrid comparisons are one-to-one. |
| 2026-11-16 | Upgrade to Python 3.12, numpy 2.x, current numba / pandapower 3.x. | Old pins (numpy 1.26, numba 0.60) block newer Python; all data is being regenerated anyway. |
| 2026-11-16 | Default dataset length 2,880 hourly steps (120 days) per renewable fraction, instead of 10,008. | OPF is 15-35x slower than PF (see timings); 120 days still covers many daily cycles. |
| 2026-11-16 | Labels that break voltage limits or have a branch angle difference > 45 deg are **rejected** (`strict_limits: true`). | R1.3: stored labels were outside the voltage limits of Eq. (13). |

## Findings in the submitted pipeline

| # | Finding | Evidence | Reviewer | Status |
|---|---|---|---|---|
| F1 | Labels come from `pp.runpp` (AC power flow + curtailment heuristics), not an OPF; Eq. (6) is never solved. | `scripts/generate_data.py` (old) calls only `runpp`. | R1.1, R1.2, R2.1 | Addressed by the `opf` task. |
| F2 | Stored labels violate voltage limits: case33 down to 0.66 p.u.; case57 0.58-1.32 p.u.; case118 angles up to 3.1 rad. | Regenerated 240 steps/fraction with the old code. case57: 153-240 of 240 samples per fraction violate limits. | R1.3 | Fixed (F3, F4, strict validation). |
| F3 | `validate_power_flow_outputs` only *flags* voltage-limit violations and keeps the sample. | `src/processing/validation.py` | R1.3 | Fixed: rejected in strict mode. |
| F4 | pandapower's built-in `case57` is wrong: plain PF gives 0.72 p.u. at bus 31 (MATPOWER: 0.936) and `runopp` does not converge. Same in pandapower 2.14 and 3.5. | Compared with PYPOWER `runpf(case57)`. | R1.3 | Fixed: network rebuilt from MATPOWER data (`scripts/tools/build_matpower_cases.py`): PF matches PYPOWER to 2e-13 p.u., OPF cost 41,770 (MATPOWER 41,737.8). Root cause is a pandapower converter bug, reported upstream as issue #3185 (fix in PR #3186, not merged). |
| F5 | Sensor noise used `abs(N(0, s))`, i.e. always positive bias, while the README says zero-mean. | old `generate_data.py` | R1.3 | Fixed: zero-mean; multiplicative on P/Q and abs V, additive on angle. |
| F6 | Inputs include noisy abs V / angle at 30 % of buses (PMU) and the solved slack injection. Closer to state estimation than OPF prediction. | feature builder | R1.3, R1.4 | Now per-task flags (`include_pmu`, `include_slack`, `include_dispatch`); OPF defaults to off. Ablation planned. |
| F7 | Topology ids were numbered per fraction but Ybus matrices were concatenated across fractions in preprocessing, so ids from fraction 0.2 onward pointed at the wrong Ybus in the physics loss. | `scripts/preprocess_data.py` (old) | R1.4 | Fixed: one topology registry per case, shared by all fractions. |
| F8 | Branch limits converted with S_base = 100 MVA for every case; case33 uses 10 MVA, so its limits were off by 10x. Transformers were left out of the branch list. | old `generate_data.py` | R1.2 | Fixed: `branch_table()` uses each case's S_base and includes transformers. |
| F9 | Base adjacency used lines only, but switched topologies rebuilt edges from Ybus (lines + transformers), so the graph changed shape between base and switched samples. | `src/models/data_module.py` | R1.10 | Fixed: every graph (base and switched) is built from its Ybus. |
| F9b | Temporal windows could span two renewable fractions (fractions are concatenated per split). | `SpatioTemporalDataset` | R1.3 | Fixed: windows must be inside one fraction and contain only valid steps. |
| F10 | Failed timesteps were left as all-zero rows in the dataset. | old `generate_data.py` (`continue` without masking) | R1.3 | Fixed: `valid` mask saved per step. |
| F11 | Paper vs code mismatches: L1 loss in Eq. (33) vs MSE in code; exponential LR decay / 500 epochs / patience 50 in paper vs ReduceLROnPlateau / 50 epochs / patience 20 in config; Eq. (32) unweighted vs lambda = 0.1 / 0.01 / 0.01. | `configs/training.yaml`, model files | R1.2 | Pending (manuscript + config). |
| F12 | CSR in the benchmark is computed on the solved network after NR converges, not on the predicted state. | `src/benchmarks/feasibility_runtime.py` | R1.5 | Fixed: `benchmark_warmstart.py` reports both `pre_v_csr_pct` (predicted state) and `post_v_csr_pct` (post-solve), and `base.py`/`quick_compare.py` log both scenario-level `csr_sample` and constraint-level `csr_constraint`. |
| F13 | Stressed-rescue benchmark defaults to 10 states, `max_iter=4`; CSR values look like n = 12. | `scripts/benchmark_ws_stressed_rescue.py` | R1.6 | Fixed in tooling: `benchmark_warmstart.py` adds 95 % CIs (`converged_ci95`, `iterations_ci95`, `time_ms_ci95`), paired Wilcoxon test vs. flat (`p_iter_vs_flat`), and per-renewable-fraction `summary_by_frac.csv`. |
| F14 | PF labels: conventional generators keep fixed setpoints while load swings 0.3-1.0, so the slack absorbs the mismatch and case118 angle spread reaches about 1.5 rad even at 0 % renewables (base case: 0.57 rad). | Regenerated PF data, 96 steps/fraction | R1.3 | Fixed: generators re-dispatched in proportion to net demand (`tasks.pf.redispatch`); case118 spread at 0 % is now 0.60 rad. |
| F16 | PF labels at night-time light load hit over-voltage (> 1.10 p.u.) on case57 once generators follow load; ~25 % of steps were rejected. | case57 PF smoke run | R1.3 | Fixed: the PF labeller tries uniform voltage set-points (1.00, 0.98, 1.02, 0.96, 1.04 p.u.) before rejecting a step; all steps now valid. |
| F17 | Two tests already failed before any change: `test_models.py::test_standard_gcn` (optimizer gets a parameter with no gradient) and `test_warmstart_e2e.py`. | Ran the suite on the untouched `main` with the new environment. | - | `test_standard_gcn` fixed by the model refactor; `test_warmstart_e2e` pending (benchmark update). |
| F18 | `StandardGCN` loaded its static graph from the hard-coded default `data/prep/case33/adjacency.pt` (train.py never passed `data_dir`). On case57 / case118 it therefore used the **33-bus graph**: message passing only touched buses 0-32. This is a likely cause of its near-total failure on the larger systems reported in the paper. | old `src/models/gcn.py`, `scripts/train.py` | R1.4, R1.10 | Fixed: the static graph comes from the case's own base Ybus. |
| F19 | The physics weights in `training.yaml` (`physics_loss.lambda_*`) never reached the models: `build_model` did not pass them, so every run used the hard-coded defaults 0.1 / 0.01 / 0.01. | old `scripts/train.py::build_model` | R1.2, R1.4 | Fixed: all `model`, `physics_loss` and `ablation` keys are passed through. |
| F20 | The voltage-limit loss always used 0.90 / 1.10 p.u., including case33 (limits 0.85 / 1.15). | old model classes never passed `v_min` / `v_max` | R1.2 | Fixed: limits come from `SYSTEM_PHYSICS` per case. |
| F21 | The seven model files were near-copies with small, undocumented differences (e.g. StandardGCN / PIGCN built `num_layers - 1` GCN layers, the recurrent models `num_layers`). | `src/models/*.py` | R1.4, minor (architecture table) | Replaced by one `GridModel` with presets; every model uses `num_layers` layers. |
| F22 | pandapower's `runopp` ignores any starting point unless `init="pf"` (PIPS resets x0 to the bound midpoint). Using the exact optimum as a warm start (injected via `src/benchmarks/opf_warmstart.py`) helps on case57 (12 vs 16 iterations, flat) but hurts on case118 (33 vs 18; noisy prediction 51). Likely cause: interior-point methods need an interior x0 and duals are not warm-started. | `src/benchmarks/opf_warmstart.py`, one-sample test per case | R1.5, R1.6 | Open: try pushing the point into the interior, or a solver with proper warm start (e.g. Ipopt). Affects the OPF paper's speed-up claim. |
| F23 | The same converter bug (#3185) affects pandapower's built-in `case118`: max voltage error vs PYPOWER `runpf(case118)` is 0.014 p.u. | Compared `pn.case118()` with PYPOWER. | R1.3 | Fixed before the full data run: case118 also rebuilt from MATPOWER data; PF matches to 1e-10 p.u., OPF cost 129,693 (MATPOWER 129,660.7). 4 tap-free transformers become lines (same impedance). All scripts now load networks through `src/processing/cases.py`. |
| F24 | The branch-limit penalty used only the series admittance (`-Ybus[f,t]`): no line charging, no transformer tap, and parallel branches merged. Error vs pandapower flows up to 0.84 p.u. (case57) and 2.0 p.u. (case118). | `tests/test_physics_loss.py`, comparison with `res_line` / `res_trafo` | R1.2, R1.5 | Fixed: exact pi-model per branch and topology (`branch_y_topologies`), matches pandapower to 1e-14. Needs regenerated data. |
| F25 | The feasibility metric (CSR) checked OPF power balance against the *true* dispatch, not the predicted one, so OPF CSR was optimistic. | `PhysicsLoss.evaluate_constraints` | R1.5 | Fixed: predicted dispatch is used for OPF. |
| F26 | Checkpoints, early stopping and the LR schedule used `val_loss`, which includes the physics penalty for PI models only, so models were selected by different criteria. | `configs/training.yaml`, `base.py` | R1.4 | Fixed: all use `val_data_loss`. |
| F27 | Spatial models were tested on every valid step, temporal models only on steps that end a full window, so test sets differed. | `data_module.py` | R1.4, R1.6 | Fixed: spatial models use the same target steps (`align_seq_len`). |
| F28 | Overfit check: on OPF case118 every node-wise model (all GNNs, NodeMLP) fails to fit even one batch (loss stays at 30-45 % of start); only the global MLP can. The OPF inputs carry load and available renewables but nothing about the generators (which buses have one, their limits or costs), so a node-local model cannot tell where dispatch goes. | `scripts/quick_compare.py --overfit-only` | R1.3, R1.4 | Fixed: 9 generator columns added (P/Q limits, capacity-weighted cost c1/c2 for OPF, slack/PV flags, voltage set-point for PF); 20 input features. After the fix every GNN passes the overfit check on OPF case118 (NodeMLP still cannot, as expected without neighbours). Needs regenerated data. |
| F29 | After 2 epochs on the smoke data every model was worse than predicting each bus's training-mean voltage (e.g. PF case33 Vm MAE 0.024-0.025 vs 0.021). Results must be reported next to trivial baselines, over several seeds. | smoke run, `quick_compare.py` | R1.6 | Tooling added (`quick_compare.py`: overfit check, baselines, seeds, 95 % CI, skill score). |
| F30 | In the 2-epoch smoke runs the physics models cut the power-balance error (case118 PF: 34 -> 0.8) but their voltage error was 2-10x worse than without physics (ResNet variants up to 0.3 p.u.). The power-balance term dominates the loss early in training. | smoke run, case57 / case118 | R1.4 | Two switches added for testing with `quick_compare.py`: `physics_warmup_epochs` (ramp the weight from 0) and `physics_relative` (mismatch relative to load size). Default off until measured. |
| F31 | case57, 336 steps x 3 fractions, 3 seeds, 30 epochs: the whole-grid MLP beats every GNN by 3-5x (PF Vm MAE 0.0046 vs 0.018 best GNN; OPF Pg 0.020 vs 0.044). With 4 GCN layers a bus sees 4 hops, but case57 is 12 hops across and 28 of 57 buses are more than 4 hops from the slack bus, so they never see the voltage reference. The physics term at weight 0.1 also costs accuracy (DynamicGCN vs PIGCN: Va 0.024 -> 0.059). The warm-up / relative switches (F30) made it worse (Va 0.078). | `quick_compare.py`, logs/qc_*57*.log | R1.4, R1.8 | Added `global_context` (whole-grid summary added to every bus after each layer) and `edge_weights: admittance` (messages weighted by \|y_ij\|). Context + `lambda_power_balance` 0.01 bring PIResnetGCLSTM on PF case57 from Vm 0.0195 / Va 0.038 to 0.0125 / 0.018 (skill +0.34 / +0.79). MLP is still ahead on in-distribution data with 15x more parameters. |
| F32 | The test set uses the same few topologies as training (about 90 % of steps on the base network), so it cannot show what a topology-aware model is for. | topology counts in `data/raw/*/case*/` | R1.8, R2.4 | Added an unseen-topology test set (`scripts/generate_topology_shift.py`): the test scenarios solved on switching events absent from the whole dataset, never islanding a bus. `quick_compare.py --shift` scores every model on it. |
| F33 | PF case118: every GNN is 3x worse on \|V\| than the per-bus training mean (0.0128 vs 0.0044), while its angle error is good. The data loss is an unscaled MSE over all outputs: per-bus \|V\| varies by ~0.005 p.u., the angle by ~0.16 rad, so \|V\| contributes ~0.1 % of the loss and is effectively not trained. | logs/qc_pf118_shift.log, target statistics | R1.4, R1.6 | Added `target_norm: per_bus` (predict each output as a deviation from the bus's training mean in units of its std; loss in those units). Short check on the smoke data, DynamicGCN PF case118, 2 seeds: Vm 0.0141 -> 0.0018 (baseline 0.0042). |
| F34 | With per-bus target scaling the best physics weight moves from 0.01 to 0.1: power balance PF case57 0.035 -> 0.019, OPF case57 0.075 -> 0.030, with no loss of accuracy (CIs overlap). The physics loss also helps the whole-grid MLP: PIMLP vs MLP on OPF case57 cuts power balance 5x (0.0233 -> 0.0045) and lowers the angle error (0.0056 -> 0.0043); on PF the two tie. | `quick_compare` runs `l01`, `pimlp` | R1.2, R1.5 | Physics weight 0.1 with `target_norm: per_bus`; PIMLP reported next to MLP so the physics effect is shown on both model families. |
| F35 | The warm-start benchmark read the old data layout, used only the first sample of each batch, and rebuilt each network from the *noisy* input features, so the "true" solution it compared against was not the labelled one; its end-to-end test failed. | `scripts/benchmark_warmstart.py` | R1.3, R2.4 | Rewritten: each test step is rebuilt with the dataset labeller from the cached scenarios and checked against its stored label; PF NR from flat / DC / learned, OPF from flat / pf / dcopf / learned, plus the predict-then-repair route (predicted set-points, one NR, feasibility and optimality gap). Same test steps for every model. |
| F15 | Renewable "penetration" changes both installed capacity and the *number* of renewable buses (`int(N * fraction)`). | `configure_renewables` | R1.6, R2.3 | To document in the paper (or decouple). |

## Measurements

### Solver time per solve (cloud workspace, pandapower 3.5.6, warm cache, mean of 10)

| Case | AC power flow (`runpp`) | AC OPF (`runopp`, flat init) |
|---|---|---|
| case33 | ~9 ms | ~250 ms |
| case57 (MATPOWER data) | ~19 ms | ~290 ms |
| case118 | ~18 ms | ~340-750 ms (depends on init) |

Full original grid (10,008 steps x 6 fractions x 3 cases) with OPF: roughly 20 h on one core.
At 2,880 steps on 8 cores: about 1 h.

### PF dataset after fixes (96 steps per fraction, smoke run)

All stored samples are within voltage limits and all steps are valid on case33 / case57 / case118.
Max angle spread (rad) by renewable fraction 0.0 -> 1.0: case57 0.36 -> 0.75, case118 0.60 -> 1.42.

### OPF dataset (48 steps per fraction, smoke run)

100 % of steps solved on all three cases; all labels within limits. Mean objective falls with
penetration as expected, e.g. case118: 84,059 (0 %) -> 24,804 (100 %); case57: 26,943 -> 8,689.
Runtime about 0.75 s per case118 step including overhead, so 2,880 steps x 6 fractions x 3 cases
is about 2 h on 6 workers.

### Environment

Python 3.12.3, torch 2.10.0, torch-geometric 2.8.1, lightning 2.6.6, numpy 2.5.5, numba 0.68.1,
pandapower 3.3.3 (`requirements-lock.txt`). Test suite: 192 passed, 2 failed (both failed before
the changes, see F17).

### Long runs

Decided 2026-11-16: long runs go in the cloud workspace (4 cores, no GPU). Full PF + OPF data
generation started 10:17 UTC.

## Code changes (branch `refactor/reviewer-revisions`)

- `src/processing/cases.py`: one place to load networks, apply operating limits, ensure costs, and build the branch table.
- `src/processing/networks/case57_matpower.json`, `case118_matpower.json` + `scripts/tools/build_matpower_cases.py`: IEEE 57- and 118-bus from MATPOWER data (F4, F23).
- `src/processing/scenarios.py`: scenario generation (loads, available renewables, switching), cached in `data/scenarios/`.
- `src/processing/labelers.py`: `PowerFlowLabeler` (original heuristics, strict limits) and `OPFLabeler` (`runopp`, dispatchable renewables).
- `src/processing/features.py`: task-specific inputs, zero-mean noise, Ybus per topology.
- `scripts/generate_data.py`: `--task pf|opf`, parallel workers, outputs to `data/raw/<task>/<case>/`.
- `configs/data_generation.yaml`: `task`, `tasks.pf/opf`, `strict_limits`, `time_steps: 2880`.
- `scripts/preprocess_data.py`: `--task`, writes `data/prep/<task>/<case>/` with `valid`, `segment_ids`, `objective`, the topology Ybus stack and the branch table.
- `src/models/data_module.py`: `task` argument, valid-window indexing, graphs from Ybus.
- `scripts/train.py`: `--task`; checkpoints under `checkpoints/<task>/`.
- `requirements-cpu.txt`, `requirements-gpu.txt`, `requirements-lock.txt`: Python 3.12 stack.
- `tests/test_data_physics.py`: power balance checked on solved targets; new test that every label is within voltage limits.
- `src/models/base.py`: one configurable `GridModel` (encoder gcn / resgcn / mlp / mlp_global, static or dynamic graph, temporal none / lstm / gru, physics on / off, task pf / opf, input mask, L1 or MSE). The 7 paper models are presets; `MLP` and `NodeMLP` baselines added. All B x T graphs of a batch are merged into one graph (no Python loops per sample).
- `src/models/physics_loss.py`: OPF mode (power balance against predicted dispatch minus load).
- `configs/training.yaml`: `data.task`, `model.data_loss`, `ablation:` overrides.
- `tests/test_models.py`: every preset, ablation switches, OPF outputs, input mask, legacy argument names.
- `src/benchmarks/opf_warmstart.py`: AC-OPF from flat / pf / dcopf / learned starting points (see F22).
- `src/models/physics_loss.py`: exact pi-model branch flows, batched Ybus per topology, OPF-aware feasibility metric.
- `src/processing/features.py::compute_admittances`, `scripts/generate_data.py`, `scripts/preprocess_data.py`: per-topology branch admittances (`branch_y_topologies`).
- `scripts/quick_compare.py`: overfit check, trivial baselines, multi-seed training with 95 % CIs.
- `tests/test_physics_loss.py`: physics loss is ~0 on true labels (all cases, PF and OPF); branch flows match pandapower.
- `src/constants.py`, `src/processing/features.py`: 20 input features (generator limits, cost, bus type, voltage set-point).
- `src/models/base.py`, `physics_loss.py`: `physics_warmup_epochs`, `physics_relative` switches.
- `scripts/quick_compare.py --set section.key=value --tag name`: compare config variants.
- `src/models/base.py`: `global_context` and `edge_weights` switches for the GCN encoders.
- `src/models/base.py`: `target_norm: per_bus` switch.
- `scripts/generate_topology_shift.py`, `scripts/quick_compare.py --shift`: unseen-topology test set and scoring; parameter counts in the summary.
- `src/models/__init__.py`: `PIMLP` preset; `src/models/base.py`: `node_embedding` and `jk` switches.
- `scripts/benchmark_warmstart.py`, `tests/test_warmstart_e2e.py`: warm-start and predict-then-repair benchmark on the new layout (F35).
- `src/benchmarks/opf_warmstart.py`: interiorized primal warm-start clamping (`interior_margin`) to prevent PIPS stalls on boundary/out-of-bounds starts (F22).
- `src/models/base.py`, `scripts/quick_compare.py`, `scripts/benchmark_warmstart.py`: pre-solve & post-solve CSR (`csr_sample`, `csr_constraint`, `pre_v_csr_pct`, `post_v_csr_pct`), 95 % CIs, paired Wilcoxon test vs. flat, and `summary_by_frac.csv` (F12, F13, R1.5, R1.6).
- `scripts/run_ablation.py`: added `--warmstart` / `--ws-samples` and CSR columns so every ablated variant reports accuracy, CSR, and NR/OPF convergence (R2.4).
- `scripts/benchmark_stress.py`: renewable variability stress benchmark (`nominal`, `ramp_drop`, `forecast_error`, `extreme_load`) (R2.3).
- `scripts/loss_sensitivity.py`: physics-loss weight sensitivity sweep wrapper (R1.2).
- `tests/test_revision_e2e.py`: fast end-to-end verification of all revision scripts on minimal `case33` data.
