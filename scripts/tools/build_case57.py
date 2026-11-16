"""
Build a corrected IEEE 57-bus pandapower network from the original MATPOWER data.

Why: pandapower's built-in ``pandapower.networks.case57()`` gives a power-flow
solution that does not match MATPOWER (|V| = 0.72 p.u. at bus 31 instead of
0.936 p.u.), and ``runopp`` does not converge on it. Converting the MATPOWER case
directly (with a nominal base kV, since case57 ships with baseKV = 0) reproduces
the reference power flow (min |V| = 0.936 p.u.) and the reference OPF cost
(~41,770 $/h vs. 41,737.8 $/h in MATPOWER).

Run once (requires ``pip install pypower``); the result is committed as
``src/processing/networks/case57_matpower.json`` so normal runs need no pypower.
"""
import os
import sys
import warnings

import pandapower as pp
from pandapower.toolbox import reindex_buses
from pandapower.converter.pypower.from_ppc import from_ppc
from pypower.api import case57

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "src", "processing", "networks", "case57_matpower.json")

NOMINAL_KV = 110.0  # case57 has baseKV = 0 for every bus; any consistent value works in p.u.


def build():
    ppc = case57()
    ppc["bus"][:, 9] = NOMINAL_KV
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = from_ppc(ppc, f_hz=60)
    net.name = "case57_matpower"
    # The rest of the code indexes arrays by bus id, so buses must be 0..N-1
    # (from_ppc keeps MATPOWER's 1-based numbering).
    reindex_buses(net, {old: new for new, old in enumerate(net.bus.index)})
    pp.runpp(net)
    print(f"PF check: min |V| = {net.res_bus.vm_pu.min():.4f} p.u. (MATPOWER: 0.9360)")
    pp.runopp(net)
    print(f"OPF check: cost = {net.res_cost:.1f} (MATPOWER: 41737.8)")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pp.to_json(net, OUT)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    sys.exit(build())
