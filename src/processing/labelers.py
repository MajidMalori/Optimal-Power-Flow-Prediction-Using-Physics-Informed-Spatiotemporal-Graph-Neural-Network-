"""
Labellers: turn a scenario into a solved operating point.

* ``PowerFlowLabeler``  - AC power flow (Newton-Raphson). Renewable output is
  taken as available; if the result is not admissible the generator curtails
  renewables, reverts the switching event, or trips renewables (the original
  heuristics, kept so the PF dataset stays comparable to the submitted one).
* ``OPFLabeler``        - AC optimal power flow (pandapower ``runopp``,
  primal-dual interior point). Conventional units are dispatched at minimum
  cost; renewables are dispatchable between 0 and their available output at
  zero cost, so curtailment is decided by the optimiser, not by a heuristic.

Both return a ``LabelResult``; a failed step is marked ``success=False`` and
is stored with ``valid = False`` instead of being silently zero-filled.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandapower as pp

from src.processing.profiles import calculate_renewable_reactive_power
from src.processing.scenarios import ScenarioSet, apply_scenario_step
from src.processing.topology import restore_configuration
from src.processing.validation import (
    SuppressPrints,
    apply_curtailment_with_retry,
    hard_reset_system,
    trip_renewable_generators,
    validate_power_flow_inputs,
    validate_power_flow_outputs,
)

# Maximum reactive capability of renewable inverters as a share of P (same as
# the PF generator's Q_max = 0.33 * P, i.e. a power factor of ~0.95).
INVERTER_Q_RATIO = 0.33


@dataclass
class LabelResult:
    success: bool
    method: str = ""
    switch_info: dict | None = None      # switching event actually kept
    objective: float = float("nan")      # OPF cost (NaN for PF)
    flags: dict = field(default_factory=dict)


def _new_stats(num_steps: int) -> dict:
    return {
        "total_timesteps": num_steps, "successful": 0, "failed": 0,
        "switching_events": [], "reverted_contingencies": 0,
        "resolution_methods": {},
        "validation_stats": {
            "consecutive_failures": 0, "curtailment_attempts": 0, "curtailment_successful": 0,
            "generator_trips": 0, "hard_resets": 0, "voltage_violations": 0,
            "angle_violations": 0, "line_loading_violations": 0,
        },
    }


class PowerFlowLabeler:
    task = "pf"

    def __init__(self, case_name: str, config: dict):
        self.case_name = case_name
        self.config = config

    @staticmethod
    def redispatch_proportional(net: pp.pandapowerNet, base_gen_p: np.ndarray, base_total_load: float):
        """Scale conventional set-points with the net demand (load minus
        available renewables), clipped to unit limits; the slack covers the
        rest. Without this the generators keep their peak-load set-points at
        30 % load and the slack absorbs the whole mismatch, which produced the
        very large angle spreads in the submitted case118 labels."""
        net_demand = max(0.0, float(net.load.p_mw.sum() - (net.sgen.p_mw.sum() if len(net.sgen) else 0.0)))
        p = base_gen_p * net_demand / base_total_load
        lo = net.gen.min_p_mw.values if "min_p_mw" in net.gen else np.zeros_like(p)
        hi = net.gen.max_p_mw.values if "max_p_mw" in net.gen else np.full_like(p, np.inf)
        net.gen["p_mw"] = np.clip(p, np.nan_to_num(lo, nan=0.0), np.nan_to_num(hi, nan=np.inf))

    @staticmethod
    def adjust_voltage_setpoints(net: pp.pandapowerNet, case: str, cfg: dict,
                                 levels=(1.0, 0.98, 1.02, 0.96, 1.04)):
        """Operator-style voltage control: when a step only fails on voltage
        limits (typically over-voltage at night-time light load), try uniform
        generator / slack voltage set-points before giving up on the step."""
        for v in levels:
            if len(net.gen):
                net.gen["vm_pu"] = v
            net.ext_grid["vm_pu"] = v
            try:
                with SuppressPrints():
                    pp.runpp(net, numba=True, enforce_q_lims=True, algorithm="nr", tolerance_mva=1e-8)
            except Exception:
                continue
            valid, _, flags = validate_power_flow_outputs(net, {}, case, cfg)
            if valid:
                return True, flags
        return False, {}

    def iterate(self, net: pp.pandapowerNet, scen: ScenarioSet, stats: dict):
        """Yield ``(t, LabelResult)``; when success is True ``net`` holds the
        solved state for step ``t``."""
        cfg, case = self.config, self.case_name
        base_load_p = net.load.p_mw.copy()
        base_load_q = net.load.q_mvar.copy()
        vstats = stats["validation_stats"]
        methods = stats["resolution_methods"]
        redispatch = ((cfg.get("tasks", {}) or {}).get("pf", {}) or {}).get("redispatch", "proportional")
        base_gen_p = net.gen.p_mw.values.astype(float).copy() if len(net.gen) else None
        base_total_load = float(base_load_p.sum())
        base_gen_vm = net.gen.vm_pu.values.astype(float).copy() if len(net.gen) else None
        base_ext_vm = net.ext_grid.vm_pu.values.astype(float).copy()

        for t in range(scen.num_steps):
            switch_info = apply_scenario_step(net, scen, t)
            has_switch = switch_info is not None
            if base_gen_vm is not None:
                net.gen["vm_pu"] = base_gen_vm
            net.ext_grid["vm_pu"] = base_ext_vm
            if redispatch == "proportional" and base_gen_p is not None and base_total_load > 0:
                self.redispatch_proportional(net, base_gen_p, base_total_load)
            for i in net.sgen.index:
                net.sgen.at[i, "q_mvar"] = calculate_renewable_reactive_power(
                    net.sgen.at[i, "p_mw"], net.sgen.at[i, "bus"], net, t > 0)

            success, method, flags = False, None, {}

            if vstats["consecutive_failures"] >= 3:
                base_ren = {i: net.sgen.at[i, "p_mw"] for i in net.sgen.index}
                ok, _ = hard_reset_system(net, base_load_p, base_load_q, base_ren, stats, switch_info, case, cfg)
                if ok:
                    switch_info, has_switch = None, False
                    vstats["consecutive_failures"] = 0
                    success, method = True, "hard_reset"

            if not success:
                valid_in, _ = validate_power_flow_inputs(net)
                if not valid_in and trip_renewable_generators(net, stats, case, cfg):
                    success, method = True, "trip_generators"

            base_ren = {i: net.sgen.at[i, "p_mw"] for i in net.sgen.index} if not success else {}
            if not success:
                ok, _, flags = apply_curtailment_with_retry(net, base_ren, cfg.get("curtailment_max_attempts", 10),
                                                            stats, has_switch, case, cfg)
                if ok:
                    success, method = True, "strict_switch" if has_switch else "strict_normal"
                elif has_switch:
                    restore_configuration(net, switch_info)
                    stats["reverted_contingencies"] += 1
                    switch_info, has_switch = None, False
                    for i, p in base_ren.items():
                        net.sgen.at[i, "p_mw"] = p
                    ok, _, flags = apply_curtailment_with_retry(net, base_ren, cfg.get("curtailment_max_attempts", 10),
                                                                stats, False, case, cfg)
                    if ok:
                        success, method = True, "restored_curtailment"
                    elif trip_renewable_generators(net, stats, case, cfg):
                        success, method = True, "trip_after_restore"
                if not success:
                    ok, flags = self.adjust_voltage_setpoints(net, case, cfg)
                    if ok:
                        success, method = True, "voltage_setpoints"
                if not success and not has_switch:
                    if trip_renewable_generators(net, stats, case, cfg):
                        success, method = True, "trip_normal"

            if success:
                stats["successful"] += 1
                vstats["consecutive_failures"] = 0
                methods[method] = methods.get(method, 0) + 1
                if has_switch:
                    stats["switching_events"].append(
                        {"t": t, "closed": switch_info["closed_idx"], "opened": switch_info["opened_idx"]})
                for k in ("voltage_violation", "angle_violation", "line_loading_violation"):
                    if flags.get(k):
                        vstats[k + "s"] += 1
            else:
                stats["failed"] += 1
                vstats["consecutive_failures"] += 1

            yield t, LabelResult(success, method or "failed", switch_info if success else None, flags=flags)

            # Leave the network in its base configuration for the next step.
            if switch_info is not None:
                restore_configuration(net, switch_info)


class OPFLabeler:
    task = "opf"

    def __init__(self, case_name: str, config: dict):
        self.case_name = case_name
        self.config = config
        self.opf_kwargs = dict(((config.get("tasks", {}) or {}).get("opf", {}) or {}).get("solver_kwargs", {}) or {})
        self.opf_kwargs.setdefault("init", "flat")
        self.opf_kwargs.setdefault("calculate_voltage_angles", True)

    @staticmethod
    def make_renewables_dispatchable(net: pp.pandapowerNet):
        if not len(net.sgen):
            return
        net.sgen["controllable"] = True
        net.sgen["min_p_mw"] = 0.0
        have = set(zip(net.poly_cost.et, net.poly_cost.element)) if len(net.poly_cost) else set()
        for i in net.sgen.index:
            if ("sgen", i) not in have:
                pp.create_poly_cost(net, i, "sgen", cp1_eur_per_mw=0.0)

    def _set_renewable_bounds(self, net: pp.pandapowerNet):
        if not len(net.sgen):
            return
        avail = net.sgen.p_mw.values.astype(float)
        q_cap = INVERTER_Q_RATIO * np.maximum(avail, 0.0)
        net.sgen["max_p_mw"] = avail
        net.sgen["min_q_mvar"] = -q_cap
        net.sgen["max_q_mvar"] = q_cap
        net.sgen["q_mvar"] = 0.0

    def _solve(self, net) -> bool:
        try:
            with SuppressPrints():
                pp.runopp(net, **self.opf_kwargs)
            return bool(net.OPF_converged)
        except Exception:
            return False

    def iterate(self, net: pp.pandapowerNet, scen: ScenarioSet, stats: dict):
        self.make_renewables_dispatchable(net)
        methods = stats["resolution_methods"]
        cfg = dict(self.config)
        for t in range(scen.num_steps):
            switch_info = apply_scenario_step(net, scen, t)
            self._set_renewable_bounds(net)
            ok = self._solve(net)
            method = "opf_switch" if switch_info else "opf"
            if not ok and switch_info is not None:
                restore_configuration(net, switch_info)
                stats["reverted_contingencies"] += 1
                switch_info = None
                ok = self._solve(net)
                method = "opf_reverted_switch"

            flags = {}
            if ok:
                # Same admissibility check as the PF labels (OPF should already
                # satisfy it; this catches solver tolerance issues).
                net["converged"] = True  # validate_* reads the PF flag; runopp sets OPF_converged
                valid, _, flags = validate_power_flow_outputs(net, stats, self.case_name, cfg)
                ok = valid

            if ok:
                stats["successful"] += 1
                methods[method] = methods.get(method, 0) + 1
                if switch_info:
                    stats["switching_events"].append(
                        {"t": t, "closed": switch_info["closed_idx"], "opened": switch_info["opened_idx"]})
                yield t, LabelResult(True, method, switch_info, objective=float(net.res_cost), flags=flags)
            else:
                stats["failed"] += 1
                yield t, LabelResult(False, "failed", None)

            if switch_info is not None:
                restore_configuration(net, switch_info)


LABELERS = {"pf": PowerFlowLabeler, "opf": OPFLabeler}


def get_labeler(task: str, case_name: str, config: dict):
    if task not in LABELERS:
        raise ValueError(f"Unknown task '{task}'. Choose from {sorted(LABELERS)}")
    return LABELERS[task](case_name, config)


new_stats = _new_stats
