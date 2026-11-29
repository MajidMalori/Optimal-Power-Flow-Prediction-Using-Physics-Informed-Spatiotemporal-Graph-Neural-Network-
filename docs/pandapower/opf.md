# Optimal power flow: `pp.runopp`, `pp.rundcopp`, `pp.runpm_*`

Official docs:
- PYPOWER-based OPF (`runopp`, `rundcopp`): https://pandapower.readthedocs.io/en/latest/opf/pypower_run.html
- Problem formulation and cost functions: https://pandapower.readthedocs.io/en/latest/opf/formulation.html
- PandaModels.jl / PowerModels.jl (`runpm_*`): https://pandapower.readthedocs.io/en/latest/opf/pandamodels.html

## Power flow labels vs OPF labels

`pp.runpp` solves the power flow equations for **given** injections: generator P set points, generator voltage set points and loads are inputs, and only the slack bus balances losses. Nothing is optimised.

`pp.runopp` chooses the **controllable** injections and voltage set points to minimise a cost, subject to the power flow equations and operating limits (bus voltage limits, line and trafo loading, generator P/Q limits).

So a dataset labelled with `runpp` gives the feasible operating point for a fixed dispatch, and a dataset labelled with `runopp` gives the cost-optimal operating point. On case118 (pandapower 3.5.6) the OPF solution moved bus voltages by up to 0.086 pu compared with the power flow solution of the stock case, so the two label sets are materially different. On case33bw they are identical, because the only source is the ext_grid and there is nothing to optimise.

## `pp.runopp` (AC OPF, PYPOWER interior point)

```python
pp.runopp(net, verbose=False, calculate_voltage_angles=True, check_connectivity=True,
          suppress_warnings=True, switch_rx_ratio=2, delta=1e-10, init="flat",
          numba=True, trafo3w_losses="hv", consider_line_temperature=False, **kwargs)
```

- `init`: `"flat"` (default, midpoint of bounds), `"pf"` (run a power flow first and start from it), or `"results"` (start from `net.res_bus`).
- Solver kwargs: `OPF_VIOLATION` (5e-6), `PDIPM_COSTTOL` (1e-6), `PDIPM_GRADTOL` (1e-6), `PDIPM_COMPTOL` (1e-6), `PDIPM_FEASTOL`, `PDIPM_MAX_IT` (150), `SCPDIPM_RED_IT` (20).
- Raises `pp.OPFNotConverged` on failure. Sets `net.OPF_converged`, writes `net.res_cost` and the usual `net.res_*` tables.

### Flexibilities (decision variables)

An element is a decision variable only if `controllable=True`. Then these limits apply:

- `net.gen.min_p_mw / max_p_mw`, `min_q_mvar / max_q_mvar`
- `net.sgen.min_p_mw / max_p_mw`, `min_q_mvar / max_q_mvar`
- `net.ext_grid.min_p_mw / max_p_mw`, `min_q_mvar / max_q_mvar`
- `net.load.min_p_mw / max_p_mw`, `min_q_mvar / max_q_mvar` (controllable loads)
- `net.storage.*`, `net.dcline.*`

Voltage set points of controllable gens and the ext_grid are optimised within the bus voltage limits.

Important for this repo: renewables are added with `pp.create_sgen(..., p_mw=0, q_mvar=0)` and no `controllable` flag, so in an OPF they would be fixed injections. To let the OPF curtail them (replacing the curtailment heuristic in `validation.py`), create them with `controllable=True, min_p_mw=0, max_p_mw=<available power>, min_q_mvar=..., max_q_mvar=...` and give them a cost.

### Constraints

- `net.bus.min_vm_pu / max_vm_pu`
- `net.line.max_loading_percent`
- `net.trafo.max_loading_percent`, `net.trafo3w.max_loading_percent`

### Costs

```python
pp.create_poly_cost(net, element, et, cp1_eur_per_mw, cp0_eur=0, cq1_eur_per_mvar=0,
                    cq0_eur=0, cp2_eur_per_mw2=0, cq2_eur_per_mvar2=0, ...)
pp.create_pwl_cost(net, element, et, points, power_type="p", ...)
# et in {"gen", "sgen", "ext_grid", "load", "dcline", "storage"}
# points: [[p0, p1, c01], [p1, p2, c12], ...]  (c is the slope on each interval)
```

Costs live in `net.poly_cost` and `net.pwl_cost`. A negative linear cost on a controllable sgen rewards its output, which is a simple way to make the OPF curtail renewables only when needed.

## `pp.rundcopp`

DC OPF: same idea, active power only, no voltage magnitudes or reactive power. Constraints: line/trafo loading. Fast, but not a match for an AC model's voltage/angle labels.

## `pp.runpm_ac_opf` and the PowerModels.jl interface

```python
pp.runpm_ac_opf(net, calculate_voltage_angles=True, trafo_model="t", delta=1e-8,
                pm_solver="ipopt", opf_flow_lim="S", pm_tol=1e-8,
                init_vm_pu="flat", init_va_degree="flat", init_pq="flat", ...)
```

Runs the AC OPF from PowerModels.jl through PandaModels.jl, solved by Ipopt by default. It needs a Julia install plus the PandaModels.jl package (see the docs page above for setup). Often more robust than the PYPOWER interior point on hard cases. Other variants in 3.5.6: `runpm`, `runpm_dc_opf`, `runpm_pf`, `runpm_ots` (optimal transmission switching), `runpm_tnep`, `runpm_storage_opf`, `runpm_vstab`, `runpm_qflex`, `runpm_ploss`, `runpm_loading`, `runpm_redispatch`, `runpm_multi_qflex`, `runpm_multi_vstab`.

## What we saw on the stock test cases (pandapower 3.5.6, `numba=False`)

| Case | Cost entries | `runopp` result |
|---|---|---|
| case33bw | 1 (ext_grid) | Converged in 0.3 s, cost 78.35, same voltages as the power flow |
| case57 | 7 | **Did not converge** with `init="flat"` or `init="pf"`, or with line limits relaxed. Investigate limits, or try `runpm_ac_opf` |
| case118 | 54 | Converged in 0.5 s, cost 129,704.74, max voltage change 0.086 pu vs power flow |

These were single runs on the unmodified cases. With added renewables and switched lines, OPF convergence needs its own fallback handling (catch `pp.OPFNotConverged`), much like the existing power flow heuristics.

## Sketch: OPF labels for a time step

```python
import pandapower as pp

# renewables as controllable, curtailable sgens
for i in net.sgen.index:
    net.sgen.loc[i, ["controllable", "min_p_mw", "max_p_mw"]] = [True, 0.0, available_p[i]]
    net.sgen.loc[i, ["min_q_mvar", "max_q_mvar"]] = [-q_cap[i], q_cap[i]]
    pp.create_poly_cost(net, i, "sgen", cp1_eur_per_mw=-1.0)  # reward renewable output

try:
    pp.runopp(net, init="pf")
except pp.OPFNotConverged:
    ...  # fallback: retry with init="flat", relax limits, or skip the sample

vm = net.res_bus.vm_pu.values
va = np.deg2rad(net.res_bus.va_degree.values)
```
