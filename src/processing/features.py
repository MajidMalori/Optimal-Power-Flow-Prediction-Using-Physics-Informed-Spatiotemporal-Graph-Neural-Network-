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
=============  ======================================  ===========================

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
    """Return ``(features [N, 11], targets [N, 10], bus_types [N])``."""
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
    return feats, targets.astype(np.float32), bus_types


def compute_ybus(net: pp.pandapowerNet) -> np.ndarray:
    """Dense bus admittance matrix (p.u., ordered by ``net.bus.index``) of the
    network's *current* topology.

    Ybus does not depend on the operating point, so it is built from a copy
    with loads and renewables switched off (an easy power flow), which avoids
    depending on pandapower internals that change between versions.
    """
    import copy
    from src.processing.topology import calculate_ybus_from_net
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
    return calculate_ybus_from_net(probe)
