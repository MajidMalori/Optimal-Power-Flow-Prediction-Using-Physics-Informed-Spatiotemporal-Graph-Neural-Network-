"""
Generate labelled spatio-temporal datasets.

    python scripts/generate_data.py --task pf  --case 33,57,118 --timesteps 2880
    python scripts/generate_data.py --task opf --case 118 --workers 6

Pipeline (one job per case x renewable fraction, run in parallel):

1. ``generate_scenarios``  - loads, available renewables, switching events.
   Cached in ``data/scenarios/<case>/`` so the PF and OPF datasets are labelled
   on exactly the same operating conditions.
2. labeller (``--task``)   - AC power flow (``pf``) or AC OPF (``opf``).
3. ``extract_sample``      - task-specific model inputs + solved targets.

Output: ``data/raw/<task>/<case>/`` with, per fraction,
``<case>_{features,targets,bus_types,topology_ids,valid,objective}_frac<f>.npy``
and, per case, the topology Ybus stack, branch table and audit JSONs.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import sys
import time
import traceback
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.constants import SYSTEM_PHYSICS, FeatureIndices  # noqa: E402
from src.processing.cases import branch_table, load_network  # noqa: E402
from src.processing.features import compute_admittances, extract_sample  # noqa: E402
from src.processing.labelers import get_labeler, new_stats  # noqa: E402
from src.processing.scenarios import ScenarioSet, generate_scenarios, topology_key  # noqa: E402

warnings.filterwarnings("ignore")
TASKS = ("pf", "opf")


def load_config(path=os.path.join(ROOT, "configs", "data_generation.yaml")) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def job_seed(base_seed: int, case: str, frac: float) -> int:
    return (int(base_seed) * 1_000_003 + zlib.crc32(f"{case}:{frac:.2f}".encode())) % (2**31 - 1)


def scenario_path(cfg: dict, case: str, frac: float, T: int) -> str:
    d = os.path.join(ROOT, cfg.get("scenario_dir", "data/scenarios"), case)
    return os.path.join(d, f"{case}_scenarios_T{T}_frac{frac:.1f}.npz")


def get_scenarios(case: str, frac: float, T: int, cfg: dict, base_net):
    """Load cached scenarios (and rebuild the renewable units) or generate them."""
    path = scenario_path(cfg, case, frac, T)
    seed = job_seed(cfg.get("random_seed", 42), case, frac)
    if os.path.exists(path) and not cfg.get("_regenerate_scenarios", False):
        scen = ScenarioSet.from_npz(np.load(path, allow_pickle=False))
        net = copy.deepcopy(base_net)
        net.sgen.drop(net.sgen.index, inplace=True)
        import pandapower as pp
        for bus, typ, sn in zip(scen.sgen_bus, scen.sgen_type, scen.sgen_sn_mva):
            pp.create_sgen(net, bus=int(bus), p_mw=0.0, q_mvar=0.0, sn_mva=float(sn), type=str(typ),
                           name=f"{str(typ).capitalize()}@{int(bus)}")
        return scen, net, "cached"
    scen, net = generate_scenarios(base_net, case, frac, T, cfg, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **scen.to_npz_dict())
    return scen, net, "generated"


def run_job(task: str, case: str, frac: float, T: int, cfg: dict) -> dict:
    """Generate + label one (case, fraction). Runs in a worker process."""
    t0 = time.time()
    np.random.seed(job_seed(cfg.get("random_seed", 42), case, frac) + 1)
    rng = np.random.default_rng(job_seed(cfg.get("random_seed", 42), case, frac) + 2)
    base_net = load_network(case)
    scen, net, origin = get_scenarios(case, frac, T, cfg, base_net)

    n_bus = len(net.bus)
    feats = np.zeros((T, n_bus, FeatureIndices.NUM_FEATURES), np.float32)
    targs = np.zeros((T, n_bus, 10), np.float32)
    btypes = np.zeros((T, n_bus), np.int32)
    valid = np.zeros(T, bool)
    objective = np.full(T, np.nan, np.float64)
    topo_keys: list[tuple] = [()] * T

    stats = new_stats(T)
    labeler = get_labeler(task, case, cfg)
    for t, res in labeler.iterate(net, scen, stats):
        if not res.success:
            continue
        avail = None
        if len(scen.sgen_bus):
            avail = np.bincount(scen.sgen_bus, weights=scen.ren_avail_mw[t], minlength=n_bus).astype(np.float32)
        f, y, bt = extract_sample(net, task, cfg, rng, avail)
        feats[t], targs[t], btypes[t] = f, y, bt
        valid[t] = True
        objective[t] = res.objective
        topo_keys[t] = topology_key(res.switch_info)

    stats["valid_fraction"] = float(valid.mean()) if T else 0.0
    stats["scenario_origin"] = origin
    stats["seconds"] = round(time.time() - t0, 1)
    return {"task": task, "case": case, "frac": frac, "features": feats, "targets": targs,
            "bus_types": btypes, "valid": valid, "objective": objective,
            "topo_keys": topo_keys, "stats": stats}


def build_topologies(case: str, keys: set[tuple]) -> tuple[dict, np.ndarray, np.ndarray]:
    """Assign an id to every topology seen in any fraction (0 = base) and
    compute its Ybus and per-branch admittances. Ids are shared across fractions of a case, fixing the
    original per-fraction numbering that pointed into the wrong Ybus after
    preprocessing concatenated the fractions."""
    net = load_network(case)
    ordered = [()] + sorted(k for k in keys if k != ())
    ybus, branch_y = [], []
    for key in ordered:
        n = copy.deepcopy(net)
        if key:
            n.line.loc[key[0], "in_service"] = True
            n.line.loc[key[1], "in_service"] = False
        y, by = compute_admittances(n)
        ybus.append(y)
        branch_y.append(by)
    return {k: i for i, k in enumerate(ordered)}, np.stack(ybus), np.stack(branch_y)


def save_case(task: str, case: str, results: list[dict], cfg: dict) -> str:
    out_dir = os.path.join(ROOT, cfg.get("output_dir", "data/raw"), task, case)
    os.makedirs(out_dir, exist_ok=True)
    for f in glob.glob(os.path.join(out_dir, f"{case}_*")):
        os.remove(f)

    all_keys = set(k for r in results for k in r["topo_keys"])
    key_to_id, ybus_stack, branch_y_stack = build_topologies(case, all_keys)
    np.save(os.path.join(out_dir, f"{case}_ybus_topologies.npy"), ybus_stack)
    # [K, L, 4] (y_ff, y_ft, y_tf, y_tt) per topology, for exact branch flows
    np.save(os.path.join(out_dir, f"{case}_branch_y_topologies.npy"), branch_y_stack)
    with open(os.path.join(out_dir, f"{case}_topologies.json"), "w") as fh:
        json.dump([{"id": i, "closed_line": (k[0] if k else None), "opened_line": (k[1] if k else None)}
                   for k, i in key_to_id.items()], fh, indent=2)

    s_base = SYSTEM_PHYSICS.get(case, SYSTEM_PHYSICS["default"])["base_mva"]
    branches = branch_table(load_network(case), s_base)
    for k, v in branches.items():
        np.save(os.path.join(out_dir, f"{case}_{k}.npy"), v)

    for r in sorted(results, key=lambda r: r["frac"]):
        tag = f"frac{r['frac']:.1f}"
        topo_ids = np.array([key_to_id[k] for k in r["topo_keys"]], np.int32)
        for name in ("features", "targets", "bus_types", "valid", "objective"):
            np.save(os.path.join(out_dir, f"{case}_{name}_{tag}.npy"), r[name])
        np.save(os.path.join(out_dir, f"{case}_topology_ids_{tag}.npy"), topo_ids)
        with open(os.path.join(out_dir, f"{case}_data_quality_audit_{tag}.json"), "w") as fh:
            json.dump(r["stats"], fh, indent=2, default=int)

    meta = {"task": task, "case": case, "s_base_mva": s_base, "time_steps": int(results[0]["valid"].shape[0]),
            "fractions": sorted(r["frac"] for r in results), "num_topologies": int(len(ybus_stack)),
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")}}
    with open(os.path.join(out_dir, f"{case}_dataset_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    return out_dir


def parse_cases(arg: str | None, cfg: dict) -> list[str]:
    if not arg or arg.lower() == "all":
        return list(cfg.get("test_cases", ["case33", "case57", "case118"]))
    return [c.strip() if c.strip().startswith("case") else f"case{c.strip()}" for c in arg.split(",")]


def main():
    p = argparse.ArgumentParser(description="Generate labelled PF / OPF datasets")
    p.add_argument("--task", choices=TASKS, default=None, help="Labelling task (default: config 'task')")
    p.add_argument("--case", "--cases", "--buses", dest="cases", default=None, help="e.g. '33,57' or 'all'")
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--fractions", default=None, help="Comma list, e.g. '0.0,0.5,1.0'")
    p.add_argument("--workers", type=int, default=None, help="Parallel worker processes (default: CPUs - 1)")
    p.add_argument("--regenerate-scenarios", action="store_true", help="Ignore cached scenarios")
    p.add_argument("--no-plots", action="store_true", help="Skip the data plots in reports/<task>/data/raw")
    args = p.parse_args()

    cfg = load_config()
    task = args.task or cfg.get("task", "pf")
    T = args.timesteps or cfg.get("time_steps", 2880)
    fracs = [float(x) for x in args.fractions.split(",")] if args.fractions else cfg["renewable_fractions_to_run"]
    cases = parse_cases(args.cases, cfg)
    cfg["_regenerate_scenarios"] = args.regenerate_scenarios
    task_cfg = (cfg.get("tasks", {}) or {}).get(task, {}) or {}
    cfg["strict_limits"] = bool(task_cfg.get("strict_limits", cfg.get("strict_limits", True)))
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)

    print(f"Task={task} | cases={cases} | T={T} | fractions={fracs} | workers={workers} "
          f"| strict_limits={cfg['strict_limits']}")
    jobs = [(task, c, f, T, cfg) for c in cases for f in fracs]
    results: dict[str, list] = {c: [] for c in cases}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_job, *j): j for j in jobs}
        for fut in as_completed(futs):
            _, c, f, _, _ = futs[fut]
            try:
                r = fut.result()
            except Exception:
                print(f"  [FAILED] {c} frac={f:.1f}")
                traceback.print_exc()
                continue
            s = r["stats"]
            print(f"  {c} frac={f:.1f}: valid {s['valid_fraction']*100:5.1f}% "
                  f"({s['successful']}/{s['total_timesteps']}), switches kept {len(s['switching_events'])}, "
                  f"reverted {s['reverted_contingencies']}, {s['seconds']}s [{s['scenario_origin']} scenarios]")
            results[c].append(r)

    for c in cases:
        if results[c]:
            out = save_case(task, c, results[c], cfg)
            print(f"Saved {c} -> {os.path.relpath(out, ROOT)}")

    saved = [c for c in cases if results[c]]
    if saved and not args.no_plots:
        try:
            from src.visualization.plot_consolidator import generate_all_data_plots
            plot_cfg = dict(cfg)
            plot_cfg["output_dir"] = os.path.join(ROOT, cfg.get("output_dir", "data/raw"), task)
            buses = [int(c.replace("case", "")) for c in saved]
            generate_all_data_plots(plot_cfg, buses, os.path.join(ROOT, "reports", task, "data", "raw"))
        except Exception as e:
            print(f"Plot generation error: {e}")


if __name__ == "__main__":
    main()
