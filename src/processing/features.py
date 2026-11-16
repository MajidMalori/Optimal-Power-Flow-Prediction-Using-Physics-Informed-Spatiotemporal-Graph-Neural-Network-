"""
Feature / target extraction from a solved network.

Targets (10 columns, same schema for every task) are the solved operating
point: load, slack, conventional and renewable P/Q per bus, plus |V| and theta.

Features (11 columns) are what the model is allowed to see *before* solving.
Which columns are populated depends on the task:

=============  ======================================  ===========================
column         PF task                                  OPF task
=============  ======================================  ===========================
P/Q load       measured load                            measured load
P/Q ext grid   measured slack injection (optional)      0 (decision variable)
P/Q conv       measured generator output                0 (decision variable)
P/Q ren        measured renewable output                available renewable P, Q=0
VM / VA        PMU measurement at PMU buses (optional)  PMU measurement (optional)
DEGREE         bus degree in the current topology       same
PG/QG limits   limits of slack + conventional units     same
COST c1, c2    0                                         capacity-weighted cost of those units
IS_SLACK/IS_PV bus type flags                           same
VM_SET         voltage set-point - 1 at PV/slack buses   0 (decision variable)
=============  ======================================  ===========================

The generator columns are what a bus-level model needs to know *where* the
dispatch can go. Without them a GNN cannot fit the OPF targets at all (it has
no way to tell a generator bus from a load bus); see revision log F28.

Measurement noise is zero-mean Gaussian: multiplicative on powers and |V|
(``x * (1 + N(0, s))``), additive on angles (``theta + N(0, s)``). The
original generator used ``abs(N(0, s))``, which biased every measurement
upward.
"""
from __future__ import annotations

import numpy as np
import pandapower as pp
import pandapower.topology as top

from src.constants import FeatureIndices as FI
from src.processing.topology import create_opf_targets, identify_bus_types

TASK_FEATURE_DEFAULTS = {
    "pf": {"include_pmu": True, "include_slack": True, "include_dispatch": True},
    "opf": {"include_pmu": False, "include_slack": False, "include_dispatch": False},
}


def feature_options(task: str, config: dict) -> dict:
    opts = dict(TASK_FEATURE_DEFAULTS[task])
    opts.update((config.get("tasks", {}).get(task, {}) or {}).get("features", {}) or {})
    return opts


def bus_degree(net: pp.pandapowerNet) -> np.ndarray:
    mg = top.create_nxgraph(net, respect_switches=True, include_trafos=True)
    return np.array([mg.degree(n) if n in mg.nodes else 0 for n in net.bus.index], dtype=np.float32)


def pmu_buses(bus_types: np.ndarray, coverage: float, rng: np.random.Generator) -> np.ndarray:
    """Generator and slack buses always have PMUs; load buses are added at
    random until ``coverage`` of all buses is reached."""
    n = len(bus_types)
    n_pmu = max(1, int(n * coverage))
    chosen = set(np.where(bus_types > 0)[0].tolist())
    if len(chosen) < n_pmu:
        pq = np.where(bus_types == 0)[0]
        extra = rng.choice(pq, size=min(len(pq), n_pmu - len(chosen)), replace=False)
        chosen.update(extra.tolist())
    return np.array(sorted(chosen), dtype=np.int64)


def extract_sample(
    net: pp.pandapowerNet,
    task: str,
    config: dict,
    rng: np.random.Generator,
    ren_avail_by_bus: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(features [N, NUM_FEATURES], targets [N, 10], bus_types [N])``."""
    n = len(net.bus)
    opts = feature_options(task, config)
    bus_types = identify_bus_types(net)
    targets = create_opf_targets(net, bus_types)

    sp = float(config.get("power_error_std", 0.01))
    sv = float(config.get("voltage_error_std", 0.005))
    sa = float(config.get("angle_error_std", 0.02))

    def noisy_power(x):
        return x * (1.0 + rng.normal(0.0, sp, n))

    feats = np.zeros((n, FI.NUM_FEATURES), dtype=np.float32)
    feats[:, FI.P_LOAD] = noisy_power(targets[:, 0])
    feats[:, FI.Q_LOAD] = noisy_power(targets[:, 1])
    if opts["include_slack"]:
        feats[:, FI.P_EXT_GRID] = noisy_power(targets[:, 2])
        feats[:, FI.Q_EXT_GRID] = noisy_power(targets[:, 3])
    if opts["include_dispatch"]:
        feats[:, FI.P_CONV] = noisy_power(targets[:, 4])
        feats[:, FI.Q_CONV] = noisy_power(targets[:, 5])
        feats[:, FI.P_REN] = noisy_power(targets[:, 6])
        feats[:, FI.Q_REN] = noisy_power(targets[:, 7])
    else:
        avail = ren_avail_by_bus if ren_avail_by_bus is not None else targets[:, 6]
        feats[:, FI.P_REN] = noisy_power(avail)

    if opts["include_pmu"]:
        idx = pmu_buses(bus_types, float(config.get("pmu_coverage", 0.3)), rng)
        vm, va = targets[:, 8], targets[:, 9]
        feats[idx, FI.VM] = vm[idx] * (1.0 + rng.normal(0.0, sv, len(idx)))
        feats[idx, FI.VA] = va[idx] + rng.normal(0.0, sa, len(idx))

    feats[:, FI.DEGREE] = bus_degree(net)
    _generator_columns(net, task, feats, bus_types)
    return feats, targets.astype(np.float32), bus_types


def _generator_columns(net: pp.pandapowerNet, task: str, feats: np.ndarray, bus_types: np.ndarray) -> None:
    """Per-bus limits, cost and type of the dispatchable (slack + conventional) units."""
    pos = {b: i for i, b in enumerate(net.bus.index)}
    costs = {}
    if len(net.poly_cost):
        for et, el, c1, c2 in net.poly_cost[["et", "element", "cp1_eur_per_mw", "cp2_eur_per_mw2"]].itertuples(index=False):
            costs[(et, int(el))] = (float(c1), float(c2))
    weight = np.zeros(len(pos))
    for et, frame in (("ext_grid", net.ext_grid), ("gen", net.gen)):
        if not len(frame):
            continue
        for idx, row in frame.iterrows():
            if not bool(row.get("in_service", True)):
                continue
            i = pos[row["bus"]]
            pmax = float(row.get("max_p_mw", np.nan))
            pmax = 0.0 if not np.isfinite(pmax) else pmax
            pmin = float(row.get("min_p_mw", 0.0)) if np.isfinite(row.get("min_p_mw", np.nan)) else 0.0
            qmax = float(row.get("max_q_mvar", 0.0)) if np.isfinite(row.get("max_q_mvar", np.nan)) else 0.0
            qmin = float(row.get("min_q_mvar", 0.0)) if np.isfinite(row.get("min_q_mvar", np.nan)) else 0.0
            feats[i, FI.PG_MAX] += pmax
            feats[i, FI.PG_MIN] += pmin
            feats[i, FI.QG_MAX] += qmax
            feats[i, FI.QG_MIN] += qmin
            c1, c2 = costs.get((et, int(idx)), (0.0, 0.0))
            w = max(pmax, 1e-6)
            feats[i, FI.COST_C1] += w * c1
            feats[i, FI.COST_C2] += w * c2
            weight[i] += w
            if task == "pf":
                feats[i, FI.VM_SET] = float(row["vm_pu"]) - 1.0
    has = weight > 0
    feats[has, FI.COST_C1] /= weight[has]
    feats[has, FI.COST_C2] /= weight[has]
    if task != "opf":
        feats[:, FI.COST_C1] = 0.0
        feats[:, FI.COST_C2] = 0.0
    feats[:, FI.IS_SLACK] = (bus_types == 2).astype(np.float32)
    feats[:, FI.IS_PV] = (bus_types == 1).astype(np.float32)


def _solved_probe(net: pp.pandapowerNet) -> pp.pandapowerNet:
    """Copy of ``net`` with loads and renewables off, solved by an easy power
    flow so that pandapower's internal case (``net._ppc``) is built."""
    import copy
    from src.processing.validation import SuppressPrints

    probe = copy.deepcopy(net)
    probe.load["p_mw"] = 0.0
    probe.load["q_mvar"] = 0.0
    if len(probe.sgen):
        probe.sgen["p_mw"] = 0.0
        probe.sgen["q_mvar"] = 0.0
    probe._ppc = None
    with SuppressPrints():
        pp.runpp(probe, algorithm="nr", calculate_voltage_angles=True, init="flat", numba=False)
    return probe


def compute_ybus(net: pp.pandapowerNet) -> np.ndarray:
    """Dense bus admittance matrix (p.u., ordered by ``net.bus.index``) of the
    network's *current* topology.

    Ybus does not depend on the operating point, so it is built from a copy
    with loads and renewables switched off (an easy power flow), which avoids
    depending on pandapower internals that change between versions.
    """
    return compute_admittances(net)[0]


def compute_admittances(net: pp.pandapowerNet) -> tuple[np.ndarray, np.ndarray]:
    """Ybus and the per-branch pi-model admittances of the current topology.

    Returns ``(ybus [N, N], branch_y [L, 4])`` with ``branch_y[k] =
    (y_ff, y_ft, y_tf, y_tt)`` in the order of ``cases.branch_table`` (lines,
    then transformers), so that the branch currents are

        I_from = y_ff * V_from + y_ft * V_to,   I_to = y_tf * V_from + y_tt * V_to.

    This is MATPOWER's branch model: it includes line charging, transformer
    tap ratio and phase shift, and keeps parallel branches separate. Branches
    that are out of service get zeros.
    """
    from pandapower.pypower.idx_brch import F_BUS, T_BUS
    from pandapower.pypower.makeYbus import makeYbus
    from src.processing.cases import branch_table
    from src.processing.topology import calculate_ybus_from_net

    probe = _solved_probe(net)
    ybus = calculate_ybus_from_net(probe)

    ppc = probe._ppc
    _, yf, yt = makeYbus(ppc["baseMVA"], ppc["bus"], ppc["branch"])
    yf, yt = yf.tocsr(), yt.tocsr()
    bus_lookup = probe._pd2ppc_lookups["bus"]
    br_lookup = probe._pd2ppc_lookups["branch"]
    table = branch_table(probe, 1.0)
    out = np.zeros((len(table["branch_from"]), 4), dtype=np.complex128)
    for k, (kind, elem, f, t) in enumerate(zip(table["branch_kind"], table["branch_element"],
                                                 table["branch_from"], table["branch_to"])):
        name = "line" if kind == 0 else "trafo"
        frame = probe.line if kind == 0 else probe.trafo
        if name not in br_lookup or not bool(frame.at[elem, "in_service"]):
            continue
        row = br_lookup[name][0] + frame.index.get_loc(elem)
        pf, pt = int(ppc["branch"][row, F_BUS].real), int(ppc["branch"][row, T_BUS].real)
        bf, bt = int(bus_lookup[f]), int(bus_lookup[t])
        if (pf, pt) == (bf, bt):
            out[k] = (yf[row, pf], yf[row, pt], yt[row, pf], yt[row, pt])
        elif (pf, pt) == (bt, bf):          # stored the other way round in ppc
            out[k] = (yt[row, pt], yt[row, pf], yf[row, pt], yf[row, pf])
    return ybus, out
