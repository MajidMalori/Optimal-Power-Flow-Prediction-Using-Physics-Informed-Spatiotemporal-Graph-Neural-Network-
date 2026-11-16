"""
Test-network loading shared by every task (power flow, OPF, hybrid).

All three papers use the same networks and the same operating limits, so they
are defined once here:

* ``case33``  - Baran & Wu 33-bus radial feeder (pandapower ``case33bw``)
* ``case57``  - IEEE 57-bus, built from the original MATPOWER data
* ``case118`` - IEEE 118-bus, built from the original MATPOWER data

pandapower's built-in case57 / case118 carry a converter bug (transformer taps on
the wrong winding, pandapower issue #3185); see
``scripts/tools/build_matpower_cases.py``.

The voltage limits in ``SYSTEM_PHYSICS`` are written into ``net.bus`` so that
the OPF constraints, the label validation and the physics-informed loss all use
the same bounds.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandapower as pp
import pandapower.networks as pn

from src.constants import SYSTEM_PHYSICS

NETWORK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "networks")
SUPPORTED_CASES = ("case33", "case57", "case118")


def _load_raw(case_name: str) -> pp.pandapowerNet:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        if case_name == "case33":
            return pn.case33bw()
        if case_name == "case57":
            return pp.from_json(os.path.join(NETWORK_DIR, "case57_matpower.json"))
        if case_name == "case118":
            return pp.from_json(os.path.join(NETWORK_DIR, "case118_matpower.json"))
    raise ValueError(f"Unknown test case: {case_name}. Supported: {SUPPORTED_CASES}")


def apply_operating_limits(net: pp.pandapowerNet, case_name: str) -> pp.pandapowerNet:
    """Write the case's voltage limits into the network and make sure every
    branch has a loading limit, so OPF, validation and loss agree."""
    physics = SYSTEM_PHYSICS.get(case_name, SYSTEM_PHYSICS["default"])
    net.bus["min_vm_pu"] = physics["v_min"]
    net.bus["max_vm_pu"] = physics["v_max"]
    if "max_loading_percent" not in net.line or net.line.max_loading_percent.isna().any():
        net.line["max_loading_percent"] = net.line.get("max_loading_percent", 100.0)
        net.line["max_loading_percent"] = net.line["max_loading_percent"].fillna(100.0)
    if len(net.trafo):
        if "max_loading_percent" not in net.trafo:
            net.trafo["max_loading_percent"] = 100.0
        net.trafo["max_loading_percent"] = net.trafo["max_loading_percent"].fillna(100.0)
    return net


def ensure_costs(net: pp.pandapowerNet) -> pp.pandapowerNet:
    """Make sure every dispatchable conventional unit has a cost, so ``runopp``
    solves an economic dispatch. Existing MATPOWER costs are kept."""
    have = set(zip(net.poly_cost.et, net.poly_cost.element)) if len(net.poly_cost) else set()
    for idx in net.ext_grid.index:
        if ("ext_grid", idx) not in have:
            pp.create_poly_cost(net, idx, "ext_grid", cp1_eur_per_mw=20.0)
    for idx in net.gen.index:
        if ("gen", idx) not in have:
            pp.create_poly_cost(net, idx, "gen", cp1_eur_per_mw=30.0)
    return net


def load_network(case_name: str) -> pp.pandapowerNet:
    """Load a test case with consistent limits and costs."""
    if case_name.endswith("bw"):
        case_name = case_name[:-2]
    net = _load_raw(case_name)
    net.name = case_name
    apply_operating_limits(net, case_name)
    ensure_costs(net)
    return net


def branch_table(net: pp.pandapowerNet, s_base_mva: float) -> dict:
    """Branches (lines + transformers) with their thermal limit in per unit of
    the case's own S_base.

    Lines: S_max = sqrt(3) * V_n * I_max * loading%/100
    Trafos: S_max = S_n * loading%/100
    """
    lines = net.line
    v_kv = net.bus.vn_kv.loc[lines.from_bus.values].values
    line_smax_mva = np.sqrt(3) * v_kv * lines.max_i_ka.values * lines.max_loading_percent.values / 100.0
    frm = [lines.from_bus.values.astype(np.int64)]
    to = [lines.to_bus.values.astype(np.int64)]
    smax = [line_smax_mva]
    kind = [np.zeros(len(lines), dtype=np.int8)]
    elem = [lines.index.values.astype(np.int64)]
    if len(net.trafo):
        tr = net.trafo
        frm.append(tr.hv_bus.values.astype(np.int64))
        to.append(tr.lv_bus.values.astype(np.int64))
        smax.append(tr.sn_mva.values * tr.max_loading_percent.values / 100.0)
        kind.append(np.ones(len(tr), dtype=np.int8))
        elem.append(tr.index.values.astype(np.int64))
    return {
        "branch_from": np.concatenate(frm),
        "branch_to": np.concatenate(to),
        "branch_max_s_pu": (np.concatenate(smax) / s_base_mva).astype(np.float32),
        "branch_kind": np.concatenate(kind),      # 0 = line, 1 = trafo
        "branch_element": np.concatenate(elem),   # index in net.line / net.trafo
    }
