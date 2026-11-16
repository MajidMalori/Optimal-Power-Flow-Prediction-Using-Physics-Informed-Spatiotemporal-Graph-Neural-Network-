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
| F4 | pandapower's built-in `case57` is wrong: plain PF gives 0.72 p.u. at bus 31 (MATPOWER: 0.936) and `runopp` does not converge. Same in pandapower 2.14 and 3.5. | Compared with PYPOWER `runpf(case57)`. | R1.3 | Fixed: network rebuilt from MATPOWER data (`scripts/tools/build_case57.py`): PF min 0.9359 p.u., OPF cost 41,770 (MATPOWER 41,737.8). |
| F5 | Sensor noise used `abs(N(0, s))`, i.e. always positive bias, while the README says zero-mean. | old `generate_data.py` | R1.3 | Fixed: zero-mean; multiplicative on P/Q and abs V, additive on angle. |
| F6 | Inputs include noisy abs V / angle at 30 % of buses (PMU) and the solved slack injection. Closer to state estimation than OPF prediction. | feature builder | R1.3, R1.4 | Now per-task flags (`include_pmu`, `include_slack`, `include_dispatch`); OPF defaults to off. Ablation planned. |
| F7 | Topology ids were numbered per fraction but Ybus matrices were concatenated across fractions in preprocessing, so ids from fraction 0.2 onward pointed at the wrong Ybus in the physics loss. | `scripts/preprocess_data.py` (old) | R1.4 | Fixed: one topology registry per case, shared by all fractions. |
| F8 | Branch limits converted with S_base = 100 MVA for every case; case33 uses 10 MVA, so its limits were off by 10x. Transformers were left out of the branch list. | old `generate_data.py` | R1.2 | Fixed: `branch_table()` uses each case's S_base and includes transformers. |
| F9 | Base adjacency used lines only, but switched topologies rebuilt edges from Ybus (lines + transformers), so the graph changed shape between base and switched samples. | `src/models/data_module.py` | R1.10 | Pending: data module to build every graph from Ybus. |
| F10 | Failed timesteps were left as all-zero rows in the dataset. | old `generate_data.py` (`continue` without masking) | R1.3 | Fixed: `valid` mask saved per step. |
| F11 | Paper vs code mismatches: L1 loss in Eq. (33) vs MSE in code; exponential LR decay / 500 epochs / patience 50 in paper vs ReduceLROnPlateau / 50 epochs / patience 20 in config; Eq. (32) unweighted vs lambda = 0.1 / 0.01 / 0.01. | `configs/training.yaml`, model files | R1.2 | Pending (manuscript + config). |
| F12 | CSR in the benchmark is computed on the solved network after NR converges, not on the predicted state. | `src/benchmarks/feasibility_runtime.py` | R1.5 | Pending: report both. |
| F13 | Stressed-rescue benchmark defaults to 10 states, `max_iter=4`; CSR values look like n = 12. | `scripts/benchmark_ws_stressed_rescue.py` | R1.6 | Pending: larger test sets, seeds, CIs. |
| F14 | PF labels: conventional generators keep fixed setpoints while load swings 0.3-1.0, so the slack absorbs the mismatch and case118 angle spread reaches about 1.5 rad even at 0 % renewables (base case: 0.57 rad). | Regenerated PF data, 96 steps/fraction | R1.3 | In progress: proportional re-dispatch of conventional units in the PF labeller. |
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

All stored samples are within voltage limits. Valid share per fraction: case33 100 %, case57
92.7-100 %, case118 100 %. Angle spread is still too large on case118 (F14).

## Code changes (branch `claude/project-thread-cue97p`)

- `src/processing/cases.py`: one place to load networks, apply operating limits, ensure costs, and build the branch table.
- `src/processing/networks/case57_matpower.json` + `scripts/tools/build_case57.py`: corrected IEEE 57-bus.
- `src/processing/scenarios.py`: scenario generation (loads, available renewables, switching), cached in `data/scenarios/`.
- `src/processing/labelers.py`: `PowerFlowLabeler` (original heuristics, strict limits) and `OPFLabeler` (`runopp`, dispatchable renewables).
- `src/processing/features.py`: task-specific inputs, zero-mean noise, Ybus per topology.
- `scripts/generate_data.py`: `--task pf|opf`, parallel workers, outputs to `data/raw/<task>/<case>/`.
- `configs/data_generation.yaml`: `task`, `tasks.pf/opf`, `strict_limits`, `time_steps: 2880`.
