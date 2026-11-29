# pandapower reference notes

Reference notes on the parts of [pandapower](https://www.pandapower.org/) that this repository uses, or is likely to need. They are written for this codebase: each page says where the feature is used and what to watch out for.

| Page | Covers |
|---|---|
| [power_flow.md](power_flow.md) | `pp.runpp`, its options, initialisation (`init`, `init_vm_pu`, `init_va_degree`), convergence errors, `set_user_pf_options` |
| [opf.md](opf.md) | `pp.runopp`, `pp.rundcopp`, `pp.runpm_ac_opf`, cost functions, OPF constraints, and how an OPF label differs from a power flow label |
| [networks_and_results.md](networks_and_results.md) | Test cases (`case33bw`, `case57`, `case118`), element and result tables, sign conventions, the internal `_ppc` / Ybus, topology graphs |

## Version

- `requirements-*.txt` pins `pandapower>=2.14.0`. A fresh install today resolves to **pandapower 3.5.6** (checked 2026-11-16 with `pip install pandapower`). The online docs at `en/latest` already show **4.0.0**.
- Signatures and defaults quoted in these notes were read from the installed 3.5.6 source (`inspect.signature` / docstrings), and the small experiments were run on 3.5.6 with `numba=False`.
- Check your own version with `python -c "import pandapower; print(pandapower.__version__)"`. If you depend on exact behaviour (for example for a paper's reproducibility section), pin the version in the requirements files, for example `pandapower==3.5.6`.

## Official documentation

- Docs home: https://pandapower.readthedocs.io/en/latest/
- Run a power flow: https://pandapower.readthedocs.io/en/latest/powerflow/run.html
- AC power flow (`runpp`): https://pandapower.readthedocs.io/en/latest/powerflow/ac.html
- OPF with PYPOWER (`runopp`, `rundcopp`): https://pandapower.readthedocs.io/en/latest/opf/pypower_run.html
- OPF problem formulation and cost functions: https://pandapower.readthedocs.io/en/latest/opf/formulation.html
- OPF with PandaModels.jl / PowerModels.jl (`runpm_*`): https://pandapower.readthedocs.io/en/latest/opf/pandamodels.html
- Power system test cases: https://pandapower.readthedocs.io/en/latest/networks/power_system_test_cases.html
- Element tables: https://pandapower.readthedocs.io/en/latest/elements/bus.html (also `gen.html`, `sgen.html`, `load.html`, `ext_grid.html`, `line.html` in the same folder)
- Topology / networkx: https://pandapower.readthedocs.io/en/latest/topology/create_graph.html
- Time series: https://pandapower.readthedocs.io/en/latest/timeseries.html
- Source and changelog: https://github.com/e2nIEE/pandapower

## Where this repo uses pandapower

| File | What it does |
|---|---|
| `src/processing/topology.py` | Loads `case33bw` / `case57` / `case118`, adds renewables with `pp.create_sgen`, switches lines, builds Ybus from `net._ppc`, builds targets from `res_*` tables (`create_opf_targets`) |
| `src/processing/validation.py` | `pp.runpp(..., enforce_q_lims=True, tolerance_mva=1e-8)` inside the curtailment / reset / trip-generator heuristics; catches `pp.LoadflowNotConverged` |
| `src/processing/profiles.py` | Reads `net.res_bus.vm_pu` for voltage-dependent renewable Q |
| `scripts/generate_data.py` | Time-series data generation loop; relaxed fallback `pp.runpp(..., enforce_q_lims=False, tolerance_mva=1e-6, max_iteration=20)`; reads `res_bus`, `res_gen` |
| `src/benchmarks/warm_start_evaluator.py`, `scripts/benchmark_warmstart.py` | Newton-Raphson warm-start benchmark using `init="flat"/"dc"/"results"` and `init_vm_pu` / `init_va_degree` |
| `scripts/evaluate.py` | Runs `pp.runpp` per algorithm for evaluation |
| `src/visualization/plot_uncertainty.py`, `scripts/animate_grid_dynamics.py` | Network loading and `pandapower.topology` graphs for plots |

Note: every call in the repo is `pp.runpp` (AC power flow). None calls `pp.runopp` or `pp.runpm_*`, so the labels in the generated datasets are power flow solutions, not OPF solutions. See [opf.md](opf.md) for what changes if you want OPF labels.
