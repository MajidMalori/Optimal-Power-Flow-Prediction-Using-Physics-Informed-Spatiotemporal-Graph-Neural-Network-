"""
Warm-starting pandapower's AC OPF (PIPS primal-dual interior point).

Why this module exists
----------------------
``pp.runopp(net, init="results")`` and ``init="flat"`` do **not** pass a
starting point to the solver: for any ``init`` other than ``"pf"``,
``pandapower.pypower.pipsopf_solver`` overwrites ``x0`` with the midpoint of the
variable bounds. Only ``init="pf"`` keeps ``x0``, and it fills it by running a
Newton-Raphson power flow first.

To start the OPF from a *given* point (a neural prediction, or a DC-OPF
solution) we use that same ``"pf"`` code path but replace the power-flow step
with a function that writes the supplied |V|, theta, Pg, Qg into the
internal case. Everything else (constraints, costs, solver options) is the
unmodified pandapower OPF.

Initialisations compared in the OPF benchmark:

* ``flat``    - pandapower default: midpoint of the variable bounds
* ``pf``      - Newton-Raphson power flow of the current set-points
* ``dcopf``   - DC-OPF dispatch and angles, |V| = 1
* ``learned`` - model prediction of |V|, theta, Pg, Qg
"""
from __future__ import annotations

import contextlib
import copy
import time
from dataclasses import dataclass

import numpy as np
import pandapower as pp
import pandapower.optimal_powerflow as _ppopf
from pandapower.pypower.idx_bus import VA, VM, VMAX, VMIN
from pandapower.pypower.idx_gen import GEN_BUS, PG, PMAX, PMIN, QG, QMAX, QMIN

OPF_INITS = ("flat", "pf", "dcopf", "learned")


@dataclass
class OPFRun:
    init: str
    converged: bool
    iterations: int
    time_ms: float
    cost: float
    vm: np.ndarray | None = None
    va_rad: np.ndarray | None = None


def _clamp_interior(values: np.ndarray, lo: np.ndarray, hi: np.ndarray, margin: float) -> np.ndarray:
    """Push primal variables strictly inside [lo, hi] by ``margin`` of the bound width.

    Interior-point solvers (PIPS) penalize or reject starting points that lie on
    or outside box constraints. Handles infinite / one-sided / degenerate bounds safely.
    """
    vals = np.asarray(values, dtype=float).copy()
    if margin <= 0.0:
        return vals
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    m = float(np.clip(margin, 0.0, 0.49))

    both_fin = np.isfinite(lo) & np.isfinite(hi)
    valid_span = both_fin & (hi > lo)
    degenerate = both_fin & (hi <= lo)
    lo_only = np.isfinite(lo) & ~np.isfinite(hi)
    hi_only = ~np.isfinite(lo) & np.isfinite(hi)

    if np.any(valid_span):
        pad = m * (hi[valid_span] - lo[valid_span])
        vals[valid_span] = np.clip(vals[valid_span], lo[valid_span] + pad, hi[valid_span] - pad)
    if np.any(degenerate):
        vals[degenerate] = 0.5 * (lo[degenerate] + hi[degenerate])
    if np.any(lo_only):
        vals[lo_only] = np.maximum(vals[lo_only], lo[lo_only] + m)
    if np.any(hi_only):
        vals[hi_only] = np.minimum(vals[hi_only], hi[hi_only] - m)
    return vals


@contextlib.contextmanager
def _start_point_injector(point: dict, interior_margin: float = 0.05):
    """Temporarily replace pandapower's PF-before-OPF step with one that writes
    ``point`` (bus-indexed arrays, pandapower bus order) into ``ppci``."""
    original = _ppopf._run_pf_before_opf

    def inject(net, ppci):
        lookup = net._pd2ppc_lookups["bus"]
        ppc_idx = np.array([lookup[b] for b in net.bus.index])
        nb = ppci["bus"].shape[0]
        keep = ppc_idx < nb
        bus_rows = ppc_idx[keep]
        vm_vals = _clamp_interior(
            np.asarray(point["vm"][keep], dtype=float),
            ppci["bus"][bus_rows, VMIN],
            ppci["bus"][bus_rows, VMAX],
            interior_margin,
        )
        ppci["bus"][bus_rows, VM] = vm_vals
        ppci["bus"][bus_rows, VA] = np.rad2deg(point["va_rad"][keep])
        if point.get("pg_mw") is not None:
            # Split each bus's predicted injection evenly over its generators.
            gbus = ppci["gen"][:, GEN_BUS].astype(int)
            inv = np.full(nb, -1)
            inv[bus_rows] = np.where(keep)[0]
            pd_bus = inv[gbus]
            counts = np.bincount(gbus, minlength=nb)
            ok = pd_bus >= 0
            pg_raw = np.asarray(point["pg_mw"][pd_bus[ok]], dtype=float) / counts[gbus[ok]]
            qg_raw = np.asarray(point["qg_mvar"][pd_bus[ok]], dtype=float) / counts[gbus[ok]]
            ppci["gen"][ok, PG] = _clamp_interior(
                pg_raw, ppci["gen"][ok, PMIN], ppci["gen"][ok, PMAX], interior_margin
            )
            ppci["gen"][ok, QG] = _clamp_interior(
                qg_raw, ppci["gen"][ok, QMIN], ppci["gen"][ok, QMAX], interior_margin
            )
        return ppci

    _ppopf._run_pf_before_opf = inject
    try:
        yield
    finally:
        _ppopf._run_pf_before_opf = original


def _iterations(net) -> int:
    raw = (net._ppc or {}).get("raw") if hasattr(net, "_ppc") else None
    try:
        return int(raw["output"]["iterations"])
    except Exception:
        return -1


def dcopf_point(net) -> dict | None:
    """DC-OPF solution as a starting point (|V| = 1)."""
    m = copy.deepcopy(net)
    try:
        pp.rundcopp(m)
    except Exception:
        return None
    va = np.deg2rad(m.res_bus.va_degree.values)
    pg = np.zeros(len(m.bus))
    for tbl, res in (("ext_grid", "res_ext_grid"), ("gen", "res_gen"), ("sgen", "res_sgen")):
        if len(m[tbl]):
            np.add.at(pg, m[tbl].bus.values, m[res].p_mw.values)
    return {"vm": np.ones(len(m.bus)), "va_rad": va, "pg_mw": pg, "qg_mvar": np.zeros(len(m.bus))}


def solve_opf(net, init: str, point: dict | None = None, interior_margin: float = 0.05, **opf_kwargs) -> OPFRun:
    """Solve the AC OPF of ``net`` (a copy is solved) from initialisation ``init``.

    ``point`` (for ``learned``): bus-indexed ``vm`` (p.u.), ``va_rad``,
    and optionally ``pg_mw`` / ``qg_mvar`` (total generation per bus, MW / MVAr).
    ``interior_margin`` pushes primal variables strictly inside box bounds so
    interior-point solvers (PIPS) do not stall on boundary starts.
    """
    if init not in OPF_INITS:
        raise ValueError(f"init must be one of {OPF_INITS}")
    m = copy.deepcopy(net)
    kwargs = dict(calculate_voltage_angles=True)
    kwargs.update(opf_kwargs)
    t0 = time.perf_counter()
    try:
        if init in ("flat", "pf"):
            pp.runopp(m, init=init, **kwargs)
        else:
            if init == "dcopf":
                point = dcopf_point(net)
                if point is None:
                    raise RuntimeError("DC-OPF failed")
            with _start_point_injector(point, interior_margin=interior_margin):
                pp.runopp(m, init="pf", **kwargs)
        ok = bool(m.OPF_converged)
    except Exception:
        ok = False
    dt = (time.perf_counter() - t0) * 1e3
    if not ok:
        return OPFRun(init, False, _iterations(m), dt, float("nan"))
    return OPFRun(init, True, _iterations(m), dt, float(m.res_cost),
                  m.res_bus.vm_pu.values.copy(), np.deg2rad(m.res_bus.va_degree.values))
