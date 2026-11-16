"""
Build IEEE 57-bus and 118-bus pandapower networks from the original MATPOWER data.

Why: pandapower's converter (``from_ppc`` / ``from_mpc``) puts a transformer's tap
ratio and phase shift on the wrong winding when the MATPOWER branch is entered
from its low-voltage bus (pandapower issue #3185, fix pending in PR #3186). The
built-in networks inherit the error:

* ``pandapower.networks.case57()``: |V| = 0.72 p.u. at bus 31 instead of 0.936
  (max |dVm| vs. PYPOWER runpf = 0.216 p.u.), and ``runopp`` does not converge.
* ``pandapower.networks.case118()``: max |dVm| vs. PYPOWER runpf = 0.014 p.u.

Converting with one nominal base kV for every bus means no branch has a
"low-voltage" FROM side, so the tap stays at the FROM bus as in MATPOWER. All
quantities are used in per unit, so the nominal kV value does not matter.
Checks (printed when run): case57 max |dVm| ~1e-10, OPF cost 41,770 (MATPOWER
41,737.8); case118 max |dVm| ~1e-10.

Run once (needs pypower); the results are committed under
``src/processing/networks/`` so normal runs need no pypower.
"""
import os
import sys
import warnings

import numpy as np
import pandapower as pp
from pandapower.converter.pypower.from_ppc import from_ppc
from pandapower.toolbox import reindex_buses
from pypower.api import case57, case118, ppoption, runpf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "src", "processing", "networks")

# name -> (pypower case function, nominal kV, MATPOWER OPF cost for reference)
CASES = {
    "case57": (case57, 110.0, 41737.8),
    "case118": (case118, 138.0, 129660.7),
}


def build(name: str):
    case_fn, kv, ref_cost = CASES[name]
    ref, _ = runpf(case_fn(), ppoption(VERBOSE=0, OUT_ALL=0))
    ppc = case_fn()
    ppc["bus"][:, 9] = kv
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = from_ppc(ppc, f_hz=60)
    net.name = f"{name}_matpower"
    # The rest of the code indexes arrays by bus id, so buses must be 0..N-1
    # (from_ppc keeps MATPOWER's 1-based numbering).
    reindex_buses(net, {old: new for new, old in enumerate(net.bus.index)})
    pp.runpp(net)
    dvm = np.abs(net.res_bus.vm_pu.values - ref["bus"][:, 7]).max()
    print(f"{name}: PF max |dVm| vs PYPOWER = {dvm:.2e} p.u., min |V| = {net.res_bus.vm_pu.min():.4f}")
    pp.runopp(net)
    print(f"{name}: OPF cost = {net.res_cost:.1f} (MATPOWER: {ref_cost})")
    out = os.path.join(OUT_DIR, f"{name}_matpower.json")
    os.makedirs(OUT_DIR, exist_ok=True)
    pp.to_json(net, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    for n in names:
        build(n)
