# Networks, tables and results

Official docs:
- Test cases: https://pandapower.readthedocs.io/en/latest/networks/power_system_test_cases.html
- Element tables: https://pandapower.readthedocs.io/en/latest/elements/bus.html (and `gen.html`, `sgen.html`, `load.html`, `ext_grid.html`, `line.html`)
- Topology graphs: https://pandapower.readthedocs.io/en/latest/topology/create_graph.html

## Test cases used here

```python
import pandapower.networks as pn
net = pn.case33bw()   # Baran & Wu 33-bus radial distribution feeder (MATPOWER data)
net = pn.case57()     # IEEE 57-bus (PYPOWER data); vn_kv per area is assumed, see docstring
net = pn.case118()    # IEEE 118-bus (PYPOWER data), Vm of buses 68 and 116 corrected
```

Element counts in pandapower 3.5.6:

| Case | bus | line | trafo | gen | sgen | load | ext_grid | poly_cost | sn_mva | bus Vm limits |
|---|---|---|---|---|---|---|---|---|---|---|
| case33bw | 33 | 37 | 0 | 0 | 0 | 32 | 1 | 1 | 10 | 0.90 to 1.10 |
| case57 | 57 | 63 | 17 | 6 | 0 | 42 | 1 | 7 | 100 | 0.94 to 1.06 |
| case118 | 118 | 173 | 13 | 53 | 0 | 99 | 1 | 54 | 100 | 0.94 to 1.06 |

Notes: case33bw has 37 lines, 5 of them out of service (the tie lines used for reconfiguration studies). Bus indices are 0-based in pandapower, while the IEEE case documents number buses from 1. The `gen` tables of case57 and case118 come with `controllable=True` and costs, so they are ready for `runopp`.

Other cases available the same way: `case4gs`, `case5`, `case6ww`, `case9`, `case14`, `case24_ieee_rts`, `case30`, `case39`, `case89pegase`, `case145`, `case300`, `case1354pegase`, `case1888rte`, `case2848rte`, `case2869pegase`, `case3120sp`, `case6470rte`, `case6495rte`, `case6515rte`, `case9241pegase`, `GBnetwork`, `GBreducednetwork`, `iceland`.

## Creating elements

```python
pp.create_sgen(net, bus, p_mw, q_mvar=0, sn_mva=nan, name=None, type=None,
               in_service=True, max_p_mw=nan, min_p_mw=nan, max_q_mvar=nan,
               min_q_mvar=nan, controllable=None, ...)
```

`sgen` is a constant PQ injection (positive = generation). For a voltage-controlled (PV) unit use `pp.create_gen(net, bus, p_mw, vm_pu=1.0, ...)`. Other creators: `create_bus`, `create_line`, `create_line_from_parameters`, `create_load`, `create_ext_grid`, `create_switch`, `create_poly_cost`, `create_pwl_cost`.

## Sign conventions

- `load`, `res_load`, `res_bus`: **consumer** convention. `res_bus.p_mw` is positive when the bus consumes net power.
- `gen`, `sgen`, `ext_grid` and their result tables: **generator** convention. Positive `p_mw` is injection.

`create_opf_targets` in `src/processing/topology.py` reads each table with its own sign, so loads are positive consumption and generators positive injection.

## Result tables

| Table | Columns |
|---|---|
| `net.res_bus` | `vm_pu`, `va_degree`, `p_mw`, `q_mvar` |
| `net.res_gen` | `p_mw`, `q_mvar`, `va_degree`, `vm_pu` |
| `net.res_sgen`, `net.res_load`, `net.res_ext_grid` | `p_mw`, `q_mvar` |
| `net.res_line` | `p_from_mw`, `q_from_mvar`, `p_to_mw`, `q_to_mvar`, `pl_mw`, `ql_mvar`, `i_from_ka`, `i_to_ka`, `i_ka`, `vm_from_pu`, `va_from_degree`, `vm_to_pu`, `va_to_degree`, `loading_percent` |
| `net.res_trafo` | similar, with `hv`/`lv` sides and `loading_percent` |
| `net.res_cost` | scalar objective value after an OPF |

Result tables share the index of their element table. Angles are in degrees. Out-of-service or unsupplied elements get NaN.

## Internal PYPOWER case (`net._ppc`) and Ybus

After a power flow, pandapower keeps the internal PYPOWER-format case on the net:

- `net._ppc["internal"]["Ybus"]`: sparse admittance matrix in internal bus order, in per unit on `net.sn_mva`.
- `net._pd2ppc_lookups["bus"]`: maps pandapower bus index to internal ppc bus index. Buses fused by closed bus-bus switches map to the same internal bus.
- `net._ppc["iterations"]`, `net._ppc["et"]`: NR iterations and elapsed time.

`calculate_ybus_from_net` uses these. They are private (underscore) attributes and the fallback imports (`pandapower.pd2ppc._pd2ppc`, `pandapower.pf.makeYbus.makeYbus`) are internal modules, so they can change between versions without notice. In 3.5.6, `net._ppc["internal"]["Ybus"]` and `_pd2ppc` work as the code expects, but **`pandapower.pf.makeYbus` does not exist**: the function lives at `pandapower.pypower.makeYbus.makeYbus` (with a numba variant in `pandapower.pf.makeYbus_numba`). So the fallback branch of `calculate_ybus_from_net` (only reached when `runpp` fails) would raise `ModuleNotFoundError` on 3.5.6.

## Topology graphs

```python
import pandapower.topology as top
g = top.create_nxgraph(net, respect_switches=True, include_out_of_service=False,
                       multi=True, calc_branch_impedances=False)
```

Nodes are in-service buses; edges are lines, trafos and impedances. `multi=True` returns a `MultiGraph` with parallel edges. Use `multi=False` for a simple `Graph`. Useful searches: `top.connected_components(g)`, `top.unsupplied_buses(net)`, `top.calc_distance_to_bus(net, bus)`.
