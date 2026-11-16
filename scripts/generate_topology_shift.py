"""
Unseen-topology test set: the same operating scenarios as the regular test
split, solved on network topologies that never occur in the training data.

A model that only memorises the input -> output map of the topologies it was
trained on (e.g. a whole-grid MLP, which has no notion of which lines are in
service) should degrade here; a topology-aware model should not. This answers
"why a graph model rather than an MLP?" with a measurement.

For every renewable fraction of the dataset the script

1. takes the test block of the cached scenarios (the last 15 % of the time steps,
   the same block the regular test split uses),
2. picks ``--outages`` switching events that are absent from the whole dataset:
   a single line outage on meshed grids, or close-a-tie / open-a-loop-line on
   radial feeders, never islanding a bus,
3. solves every test step on each of those topologies with the dataset's own
   labeller (AC power flow or AC OPF) and keeps the steps that were solved on
   that topology (a reverted switching event is dropped, not relabelled),
4. normalises them exactly like the training data and saves a test-only
   dataset to ``data/prep/<task>/<case>/topology_shift``.

``scripts/quick_compare.py --shift`` then scores every trained model on it.

Usage:
    python scripts/generate_topology_shift.py --task pf --case 57
    python scripts/generate_topology_shift.py --task opf --case 118 --outages 6 --steps 24 --workers 3
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.generate_data import build_topologies, get_scenarios, job_seed, load_config  # noqa: E402
from src.constants import TRAIN_RATIO, VAL_RATIO, FeatureIndices, SYSTEM_PHYSICS  # noqa: E402
from src.processing.cases import load_network  # noqa: E402
from src.processing.features import extract_sample  # noqa: E402
from src.processing.labelers import get_labeler, new_stats  # noqa: E402
from src.processing.scenarios import topology_key  # noqa: E402

warnings.filterwarnings("ignore")
SHIFT_DIR = "topology_shift"


# ------------------------------------------------------------ candidates
def _connected(net) -> bool:
    import pandapower.topology as top
    return len(top.unsupplied_buses(net)) == 0


def candidate_switches(net) -> list[tuple[int, int]]:
    """All (closed_line, opened_line) events that keep every bus supplied.
    Meshed grids: single outages (l, l). Radial feeders: close a normally open
    tie t and open another line l of the loop it forms, (t, l)."""
    import networkx as nx
    import pandapower.topology as top

    out = []
    ties = list(net.line.index[~net.line.in_service])
    if not ties:
        for l in net.line.index[net.line.in_service]:
            net.line.loc[l, "in_service"] = False
            if _connected(net):
                out.append((int(l), int(l)))
            net.line.loc[l, "in_service"] = True
        return out
    for t in ties:
        net.line.loc[t, "in_service"] = True
        g = nx.Graph(top.create_nxgraph(net, include_trafos=True))
        loop_buses = set()
        for cyc in nx.cycle_basis(g):
            loop_buses |= set(cyc)
        for l in net.line.index[net.line.in_service]:
            if l == t:
                continue
            if net.line.at[l, "from_bus"] in loop_buses and net.line.at[l, "to_bus"] in loop_buses:
                net.line.loc[l, "in_service"] = False
                if _connected(net):
                    out.append((int(t), int(l)))
                net.line.loc[l, "in_service"] = True
        net.line.loc[t, "in_service"] = False
    return out


def seen_switches(raw_case_dir: str, case: str) -> set[tuple[int, int]]:
    with open(os.path.join(raw_case_dir, f"{case}_topologies.json")) as fh:
        topo = json.load(fh)
    return {(int(t["closed_line"]), int(t["opened_line"])) for t in topo if t["closed_line"] is not None}


# ------------------------------------------------------------- one job
def run_fraction(task: str, case: str, frac: float, T: int, steps: int, switches: list, cfg: dict) -> dict:
    """Solve the test block of one renewable fraction on every unseen topology."""
    t0 = time.time()
    seed = job_seed(cfg.get("random_seed", 42), case, frac) + 7
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    base_net = load_network(case)
    scen, net0, _ = get_scenarios(case, frac, T, cfg, base_net)
    start = int(T * (TRAIN_RATIO + VAL_RATIO))
    sl = slice(start, min(T, start + steps))
    n_bus = len(net0.bus)

    blocks = []
    for key in switches:
        n = sl.stop - sl.start
        sub = replace(
            scen,
            load_p_mw=scen.load_p_mw[sl], load_q_mvar=scen.load_q_mvar[sl], ren_avail_mw=scen.ren_avail_mw[sl],
            hour=scen.hour[sl], day=scen.day[sl],
            switch_closed=np.full(n, key[0], np.int32), switch_opened=np.full(n, key[1], np.int32),
        )
        net = copy.deepcopy(net0)
        feats = np.zeros((n, n_bus, FeatureIndices.NUM_FEATURES), np.float32)
        targs = np.zeros((n, n_bus, 10), np.float32)
        valid = np.zeros(n, bool)
        objective = np.full(n, np.nan)
        labeler = get_labeler(task, case, cfg)
        for t, res in labeler.iterate(net, sub, new_stats(n)):
            # Keep only steps actually solved on the unseen topology.
            if not res.success or topology_key(res.switch_info) != tuple(key):
                continue
            avail = None
            if len(sub.sgen_bus):
                avail = np.bincount(sub.sgen_bus, weights=sub.ren_avail_mw[t], minlength=n_bus).astype(np.float32)
            feats[t], targs[t], _ = extract_sample(net, task, cfg, rng, avail)
            valid[t] = True
            objective[t] = res.objective
        blocks.append({"key": tuple(key), "features": feats, "targets": targs, "valid": valid,
                       "objective": objective})
    return {"frac": frac, "blocks": blocks, "seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["pf", "opf"], required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--outages", type=int, default=8, help="Unseen topologies per fraction")
    p.add_argument("--steps", type=int, default=24, help="Test time steps solved per topology")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seed", type=int, default=0, help="Which unseen topologies are drawn")
    args = p.parse_args()

    case = args.case if args.case.startswith("case") else f"case{args.case}"
    cfg = load_config()
    task_cfg = (cfg.get("tasks", {}) or {}).get(args.task, {}) or {}
    cfg["strict_limits"] = bool(task_cfg.get("strict_limits", cfg.get("strict_limits", True)))
    raw_dir = os.path.join(ROOT, cfg.get("output_dir", "data/raw"), args.task, case)
    prep_dir = os.path.join(ROOT, "data", "prep", args.task, case)
    for need in (os.path.join(raw_dir, f"{case}_dataset_meta.json"), os.path.join(prep_dir, "normalization.json")):
        if not os.path.exists(need):
            sys.exit(f"Missing {os.path.relpath(need, ROOT)}: run generate_data.py and preprocess_data.py first.")
    with open(os.path.join(raw_dir, f"{case}_dataset_meta.json")) as fh:
        meta_raw = json.load(fh)
    with open(os.path.join(prep_dir, "normalization.json")) as fh:
        norm = json.load(fh)
    T, fractions = int(meta_raw["time_steps"]), [float(f) for f in meta_raw["fractions"]]

    seen = seen_switches(raw_dir, case)
    cands = [c for c in candidate_switches(load_network(case)) if c not in seen]
    if not cands:
        sys.exit("No unseen topology that keeps every bus supplied.")
    pick = np.random.default_rng(args.seed).permutation(len(cands))[: args.outages]
    switches = [cands[i] for i in sorted(pick)]
    print(f"Topology shift | task={args.task} case={case} | {len(cands)} unseen candidates, using "
          f"{len(switches)}: {switches} | fractions={fractions} | {args.steps} steps each")

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_fraction, args.task, case, f, T, args.steps, switches, cfg) for f in fractions]
        for fut in as_completed(futs):
            r = fut.result()
            ok = sum(int(b["valid"].sum()) for b in r["blocks"])
            tot = sum(len(b["valid"]) for b in r["blocks"])
            print(f"  frac={r['frac']:.1f}: solved on the unseen topology {ok}/{tot} steps, {r['seconds']}s")
            results.append(r)
    results.sort(key=lambda r: r["frac"])

    # Topology ids: 0 = base, then the unseen events in a fixed order.
    key_to_id, ybus_stack, branch_y_stack = build_topologies(case, set(switches))
    from scripts.preprocess_data import edge_index_from_ybus, per_unit_normalize
    import torch

    parts = {k: [] for k in ("features", "targets", "topology_ids", "valid", "segment_ids", "objective")}
    seg = 0
    per_topology = {}
    for r in results:
        for b in r["blocks"]:
            f, y = per_unit_normalize(b["features"], b["targets"], norm["s_base"], norm["max_degree"],
                                      norm.get("cost_scale"))
            n = len(b["valid"])
            parts["features"].append(f)
            parts["targets"].append(y)
            parts["topology_ids"].append(np.full(n, key_to_id[b["key"]], np.int32))
            parts["valid"].append(b["valid"])
            # One segment per (fraction, topology): time windows never mix them.
            parts["segment_ids"].append(np.full(n, seg, np.int16))
            parts["objective"].append(b["objective"])
            per_topology[str(b["key"])] = per_topology.get(str(b["key"]), 0) + int(b["valid"].sum())
            seg += 1

    out = os.path.join(prep_dir, SHIFT_DIR)
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    for name, arrs in parts.items():
        torch.save(torch.from_numpy(np.ascontiguousarray(np.concatenate(arrs))), os.path.join(out, f"test_{name}.pt"))
    torch.save(torch.from_numpy(ybus_stack), os.path.join(out, "ybus_topologies.pt"))
    torch.save(torch.from_numpy(ybus_stack[0]), os.path.join(out, "ybus_base.pt"))
    torch.save(torch.from_numpy(ybus_stack[1:]), os.path.join(out, "ybus_contingencies.pt"))
    torch.save(torch.from_numpy(edge_index_from_ybus(ybus_stack[0])), os.path.join(out, "adjacency.pt"))
    torch.save(torch.from_numpy(branch_y_stack), os.path.join(out, "branch_y_topologies.pt"))
    for name in ("branch_from", "branch_to", "branch_max_s_pu", "branch_kind"):
        src = os.path.join(prep_dir, f"{name}.pt")
        if os.path.exists(src):
            shutil.copy(src, out)
    norm = dict(norm)
    valid_total = int(np.concatenate(parts["valid"]).sum())
    norm.update({
        "splits": {"test": int(sum(len(v) for v in parts["valid"]))},
        "valid_samples": {"test": valid_total},
        "num_topologies": int(len(ybus_stack)),
        "topology_shift": {"switches": [list(k) for k in switches], "seen_in_training": sorted(list(k) for k in seen),
                           "steps_per_topology": args.steps, "solved_per_topology": per_topology,
                           "seed": args.seed},
    })
    with open(os.path.join(out, "normalization.json"), "w") as fh:
        json.dump(norm, fh, indent=2)
    print(f"Saved {valid_total} solved samples on {len(switches)} unseen topologies -> {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
