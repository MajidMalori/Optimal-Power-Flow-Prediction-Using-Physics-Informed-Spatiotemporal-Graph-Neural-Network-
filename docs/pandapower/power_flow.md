# Power flow: `pp.runpp`

Official docs: https://pandapower.readthedocs.io/en/latest/powerflow/ac.html

## Signature (pandapower 3.5.6)

```python
pp.runpp(net, algorithm="nr", calculate_voltage_angles=True, init="auto",
         max_iteration="auto", tolerance_mva=1e-08, trafo_model="t",
         trafo_loading="current", enforce_p_lims=False, enforce_q_lims=False,
         check_connectivity=True, voltage_depend_loads=True,
         consider_line_temperature=False, run_control=False,
         distributed_slack=False, tdpf=False, tdpf_delay_s=None, **kwargs)
```

Results are written to the `net.res_*` tables (see [networks_and_results.md](networks_and_results.md)). On failure it raises `pp.LoadflowNotConverged` (defined in `pandapower.auxiliary`).

## Main parameters

| Parameter | Default | Meaning |
|---|---|---|
| `algorithm` | `"nr"` | `"nr"` Newton-Raphson, `"iwamoto_nr"` (NR with Iwamoto multiplier, more robust, maybe slower), `"bfsw"` backward/forward sweep (radial or weakly meshed), `"gs"` Gauss-Seidel, `"fdbx"` / `"fdxb"` fast-decoupled, `"helm"` holomorphic embedding |
| `calculate_voltage_angles` | `True` | Consider ext_grid angles and transformer phase shifts. `"auto"` means True if the max bus voltage connected to a line is above 70 kV |
| `init` | `"auto"` | Starting point, see below |
| `max_iteration` | `"auto"` | 10 for `nr`, 100 for `bfsw`, 1000 for `gs`, 30 for `fdbx`/`fdxb`, 30 for `nr` with `tdpf`, 40 for `helm` |
| `tolerance_mva` | `1e-8` | Stop when the P/Q node mismatch is below this, in MVA |
| `enforce_q_lims` | `False` | Respect `min_q_mvar`/`max_q_mvar` of `gen` (and `sgen`). For `gen` this re-runs the power flow after converting violating PV buses, so it is slower. Only works for `gen` with `algorithm="nr"` |
| `enforce_p_lims` | `False` | Respect `min_p_mw`/`max_p_mw` of `gen` and `sgen` |
| `distributed_slack` | `False` | Share slack power across ext_grids and gens by their `slack_weight` |
| `voltage_depend_loads` | `True` | Use ZIP load columns (`const_z_*_percent`, `const_i_*_percent`); False treats loads as constant power |
| `check_connectivity` | `True` | Sets unsupplied (islanded) buses out of service internally. Relevant after line switching in `apply_configuration_switch` |
| `trafo_model` | `"t"` | `"t"` or `"pi"` transformer equivalent circuit |
| `run_control` | `False` | Run controllers in `net.controller` |

Useful keyword arguments:

| Kwarg | Meaning |
|---|---|
| `numba=True` | Use numba JIT for the Jacobian (large speed-up). Without numba installed pandapower prints a warning and falls back |
| `lightsim2grid="auto"` | Use the lightsim2grid C++ backend when installed and compatible |
| `init_vm_pu`, `init_va_degree` | Per-bus starting values, see below |
| `recycle` | Dict (`bus_pq`, `trafo`, `gen`) to reuse internal structures across time steps |
| `delta_q` | Reactive power tolerance for `enforce_q_lims` |
| `v_debug=True` | Store the voltage at each NR iteration in the ppc |

## Initialisation (the warm-start benchmark)

`init` options:

- `"auto"`: `"dc"` if `calculate_voltage_angles` is True, otherwise `"flat"`.
- `"flat"`: 1.0 pu and 0° at PQ buses, 0° at PV buses, slack from `net.ext_grid`.
- `"dc"`: a DC power flow gives the starting angles. Magnitudes are still flat.
- `"results"`: the last solution in `net.res_bus` is the starting point.

`init_vm_pu` and `init_va_degree` set magnitudes and angles separately. **The docstring says they only work with `init="auto"`**, which matches how `warm_start_evaluator.py` calls it (it sets `solver_init = "auto"` when passing GNN predictions). Accepted values:

- `"auto"`, `"flat"`, `"dc"` (angles only), `"results"`
- a float for all buses
- an array with one value per bus, **in the order of `net.bus`**
- a `pandas.Series` indexed like `net.bus.index`

Gotchas for the GNN warm start:

- Array order must match `net.bus` row order, not the internal ppc order. If you pass predictions sorted by bus index, make sure `net.bus` is also sorted (`net.bus.index` is sorted for the stock test cases). A `pd.Series` indexed by bus index is the safest form.
- Angles are in **degrees**; the model works in radians. Convert with `np.rad2deg`.
- Iterations used are in `net._ppc["iterations"]` after the call. On case118, starting from a converged solution gives 0 iterations, and a flat start gives 4 (3.5.6, `numba=False`, our check).
- Out-of-service buses and buses fused by closed bus-bus switches are handled internally, but the input array still needs one entry per row of `net.bus`.

```python
import numpy as np, pandas as pd, pandapower as pp
vm0 = pd.Series(pred_vm_pu, index=net.bus.index)
va0 = pd.Series(np.rad2deg(pred_va_rad), index=net.bus.index)
pp.runpp(net, algorithm="nr", init="auto", init_vm_pu=vm0, init_va_degree=va0,
         max_iteration=10, tolerance_mva=1e-8)
iterations = net._ppc["iterations"]
```

## Persistent options: `pp.set_user_pf_options`

```python
pp.set_user_pf_options(net, overwrite=False, **kwargs)
```

Stores default options on the net (for example `numba=False`, `tolerance_mva=1e-6`). Arguments passed directly to `runpp` still win. Call with `overwrite=True` and no kwargs to clear them. Used in `warm_start_evaluator.py`.

## Handling non-convergence

```python
try:
    pp.runpp(net)
except pp.LoadflowNotConverged:
    ...
```

`pandapower.diagnostic(net)` runs a set of checks (disconnected areas, impedance values, inconsistent voltages, overloads, etc.) and is the first thing to try when a case stops converging. Common causes in this repo's pipeline: very high renewable injection, a line switch that islands buses, and Q limits with `enforce_q_lims=True`.

## Other power flow functions

- `pp.rundcpp(net)`: DC power flow (angles only, no losses).
- `pp.runpp_3ph(net)`: three-phase unbalanced power flow.
- `pandapower.timeseries.run_timeseries(net, time_steps)`: pandapower's own time-series loop with `ConstControl` profiles and an `OutputWriter`. The repo uses its own loop in `scripts/generate_data.py` instead. Docs: https://pandapower.readthedocs.io/en/latest/timeseries.html
