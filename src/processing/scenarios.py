"""
Operating-scenario generation, shared by every labelling task.

A *scenario* is everything that is known before the grid is solved:

* bus loads (P, Q) from the daily load profile,
* the *available* renewable output of every solar / wind unit (weather driven),
* the switching event (if any) applied at that timestep.

Scenarios are generated once per (case, renewable fraction) and then solved by
a labeller (``src.processing.labelers``): AC power flow for the PF paper, AC
OPF for the OPF paper. Because both tasks label the *same* scenarios, the
hybrid paper can compare PF and OPF solutions one-to-one.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandapower as pp

from src.processing.profiles import (
    get_daily_load_profile,
    get_solar_generation_profile,
    get_wind_generation_profile,
    simulate_weather_sequence,
)
from src.processing.topology import (
    apply_configuration_switch,
    configure_renewables,
    restore_configuration,
)

NO_SWITCH = -1


@dataclass
class ScenarioSet:
    case_name: str
    renewable_fraction: float
    sgen_bus: np.ndarray        # [S]   bus of each renewable unit
    sgen_type: np.ndarray       # [S]   'solar' | 'wind'
    sgen_sn_mva: np.ndarray     # [S]   inverter rating
    load_p_mw: np.ndarray       # [T, L]
    load_q_mvar: np.ndarray     # [T, L]
    ren_avail_mw: np.ndarray    # [T, S] available (uncurtailed) renewable power
    switch_closed: np.ndarray   # [T]   line closed by the switching event, -1 if none
    switch_opened: np.ndarray   # [T]   line opened by the switching event, -1 if none
    hour: np.ndarray            # [T]
    day: np.ndarray             # [T]

    @property
    def num_steps(self) -> int:
        return len(self.hour)

    def to_npz_dict(self) -> dict:
        d = dict(self.__dict__)
        d["sgen_type"] = d["sgen_type"].astype("U5")
        return d

    @classmethod
    def from_npz(cls, data) -> "ScenarioSet":
        kw = {k: data[k] for k in data.files}
        kw["case_name"] = str(kw["case_name"])
        kw["renewable_fraction"] = float(kw["renewable_fraction"])
        return cls(**kw)


def size_renewables(net: pp.pandapowerNet, renewable_fraction: float) -> tuple[float, float]:
    """Install capacity so that the *expected* renewable energy is roughly
    ``renewable_fraction`` of the base load (same rule as the original code)."""
    num_buses = len(net.bus)
    is_solar = (net.sgen.type == "solar").values if len(net.sgen) else np.array([], bool)
    num_solar, num_wind = int(is_solar.sum()), int((~is_solar).sum())
    num_ren = num_solar + num_wind
    if num_ren == 0:
        return 0.0, 0.0
    total_load = net.load.p_mw.sum()
    # Capacity factor of the profiles: ~0.3 for the radial feeder, ~0.6 for the
    # transmission cases (kept from the original generator for continuity).
    capacity_factor = 0.3 if num_buses < 50 else 0.6
    max_total = total_load * renewable_fraction / capacity_factor
    max_solar = (max_total * num_solar / num_ren) / num_solar if num_solar else 0.0
    max_wind = (max_total * num_wind / num_ren) / num_wind if num_wind else 0.0
    for i in net.sgen.index:
        net.sgen.at[i, "sn_mva"] = (max_solar if net.sgen.at[i, "type"] == "solar" else max_wind) * 1.1
    return max_solar, max_wind


def generate_scenarios(
    base_net: pp.pandapowerNet,
    case_name: str,
    renewable_fraction: float,
    time_steps: int,
    config: dict,
    seed: int,
) -> tuple[ScenarioSet, pp.pandapowerNet]:
    """Generate ``time_steps`` scenarios. Returns the scenarios and the network
    with the renewable units installed (needed by the labellers)."""
    np.random.seed(seed)
    net = copy.deepcopy(base_net)
    configure_renewables(net, renewable_fraction, config)
    max_solar, max_wind = size_renewables(net, renewable_fraction)

    base_p = net.load.p_mw.values.copy()
    base_q = net.load.q_mvar.values.copy()
    hours_per_day = config.get("hours_per_day", 24)
    weather = simulate_weather_sequence(time_steps, hours_per_day, config.get("random_seed", seed))

    T, L, S = time_steps, len(net.load), len(net.sgen)
    load_p = np.zeros((T, L), np.float32)
    load_q = np.zeros((T, L), np.float32)
    ren = np.zeros((T, S), np.float32)
    closed = np.full(T, NO_SWITCH, np.int32)
    opened = np.full(T, NO_SWITCH, np.int32)
    hours = np.zeros(T, np.int16)
    days = np.zeros(T, np.int32)

    is_solar = (net.sgen.type == "solar").values if S else np.array([], bool)
    rate = config.get("configuration_rate", 0.10)

    for t in range(T):
        hour, day = t % hours_per_day, t // hours_per_day
        hours[t], days[t] = hour, day
        mult = get_daily_load_profile(hour)
        load_p[t] = base_p * mult
        load_q[t] = base_q * mult

        if S:
            solar_w, wind_w = weather[t] if weather else (None, None)
            solar = get_solar_generation_profile(hour, 180 + day % 180, solar_w, config)
            wind = get_wind_generation_profile(hour, day, wind_w, config)
            ren[t] = np.where(is_solar, solar * max_solar, wind * max_wind)

        if np.random.random() < rate:
            info = apply_configuration_switch(net)
            if info is not None:
                closed[t], opened[t] = info["closed_idx"], info["opened_idx"]
                restore_configuration(net, info)

    scen = ScenarioSet(
        case_name=case_name,
        renewable_fraction=float(renewable_fraction),
        sgen_bus=net.sgen.bus.values.astype(np.int64),
        sgen_type=net.sgen.type.values.astype("U5") if S else np.array([], "U5"),
        sgen_sn_mva=net.sgen.sn_mva.values.astype(np.float32) if S else np.array([], np.float32),
        load_p_mw=load_p,
        load_q_mvar=load_q,
        ren_avail_mw=ren,
        switch_closed=closed,
        switch_opened=opened,
        hour=hours,
        day=days,
    )
    return scen, net


def apply_scenario_step(net: pp.pandapowerNet, scen: ScenarioSet, t: int) -> dict | None:
    """Write step ``t`` into ``net`` (loads, available renewables, switching).
    Returns the switch info so the caller can restore it, or None."""
    net.load["p_mw"] = scen.load_p_mw[t].astype(float)
    net.load["q_mvar"] = scen.load_q_mvar[t].astype(float)
    if len(net.sgen):
        net.sgen["p_mw"] = scen.ren_avail_mw[t].astype(float)
    if scen.switch_closed[t] == NO_SWITCH:
        return None
    info = {"closed_idx": int(scen.switch_closed[t]), "opened_idx": int(scen.switch_opened[t])}
    net.line.loc[info["closed_idx"], "in_service"] = True
    net.line.loc[info["opened_idx"], "in_service"] = False
    return info


def topology_key(switch_info: dict | None) -> tuple:
    """Hashable identifier of the network topology at a timestep."""
    if switch_info is None:
        return ()
    return (switch_info["closed_idx"], switch_info["opened_idx"])
