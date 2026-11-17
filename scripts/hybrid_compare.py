"""
Hybrid study: power flow and optimal power flow on the same scenarios.

Both datasets of a case are generated from the same cached scenarios (loads,
available renewables, switching), so every time step exists twice: as the
operating point the PF labeller solved (conventional set-points redispatched
in proportion to net demand) and as the economic optimum the OPF labeller
found. This script compares them step by step.

``labels``  (no trained model needed)
    Per renewable share: generation cost of the PF operating point against the
    OPF optimum (the cost of not optimising), renewable energy used against
    available (curtailment), voltage range and how often each labeller had to
    fall back. Only steps valid in both datasets and on the same topology are
    compared. The cost of both states is computed with the same polynomial
    costs; for OPF it is checked against the solver's own objective.

``chain``   (one PF and one OPF checkpoint)
    A two-model pipeline: the OPF model predicts the dispatch and voltage
    set-points, and a single Newton-Raphson power flow turns them into a
    physical state (the predict-then-repair route of
    ``benchmark_warmstart.py``). The power flow is started from flat, from
    the OPF model's own |V| and theta, or from the PF model's prediction for
    the same step. Reported: convergence, iterations, time, feasibility and
    the cost gap to the optimum.

Usage:
    python scripts/hybrid_compare.py labels --case 57
    python scripts/hybrid_compare.py chain --case 57 --pf-model PIResnetGCGRU --opf-model PIMLP \\
        --pf-ckpt-root checkpoints/pf/qc_case57_final/s0 --opf-ckpt-root checkpoints/opf/qc_case57_final/s0

Outputs: reports/hybrid/<case>/{labels_steps.csv, labels_summary.csv, chain_samples.csv, chain_summary.csv}
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.benchmark_warmstart import (  # noqa: E402
    PROCESSED_DIR, find_checkpoint, load_model, predict_test, rebuild_steps, repair, test_positions,
)
from scripts.generate_data import get_scenarios, load_config as load_data_config  # noqa: E402
from src.constants import TargetIndices as TI  # noqa: E402
from src.processing.cases import load_network  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw")


# ---------------------------------------------------------------- helpers
def bus_cost_table(net) -> dict:
    """Polynomial cost of each bus's conventional generation (gen and
    ext_grid), as ``bus -> list of (cp0, cp1, cp2, n_units_at_bus)``."""
    table = {}
    for _, c in net.poly_cost.iterrows():
        if c.et not in ("gen", "ext_grid"):
            continue
        bus = int(net[c.et].at[int(c.element), "bus"])
        table.setdefault(bus, []).append((float(c.cp0_eur), float(c.cp1_eur_per_mw), float(c.cp2_eur_per_mw2)))
    return table


def state_cost(targets: np.ndarray, costs: dict) -> float:
    """Cost of a labelled state [N, 10] (MW). A bus's conventional output is
    split evenly over its units, the same rule the OPF warm start uses."""
    total = 0.0
    for bus, units in costs.items():
        p = float(targets[bus, TI.P_EXT_GRID] + targets[bus, TI.P_CONV]) / len(units)
        total += sum(c0 + c1 * p + c2 * p * p for c0, c1, c2 in units)
    return total


def load_raw(task: str, case: str, frac: float) -> dict:
    d = os.path.join(RAW, task, case)
    tag = f"frac{frac:.1f}"
    out = {k: np.load(os.path.join(d, f"{case}_{k}_{tag}.npy")) for k in ("targets", "valid", "topology_ids", "objective")}
    with open(os.path.join(d, f"{case}_topologies.json")) as fh:
        keys = {t["id"]: (t["closed_line"], t["opened_line"]) for t in json.load(fh)}
    out["topo_key"] = np.array([str(keys[int(i)]) for i in out["topology_ids"]])
    return out


def meta_of(task: str, case: str) -> dict:
    with open(os.path.join(RAW, task, case, f"{case}_dataset_meta.json")) as fh:
        return json.load(fh)


# ----------------------------------------------------------------- labels
def cmd_labels(args, case: str, out_dir: str):
    mpf, mopf = meta_of("pf", case), meta_of("opf", case)
    if mpf["time_steps"] != mopf["time_steps"]:
        sys.exit(f"PF has {mpf['time_steps']} steps per share, OPF {mopf['time_steps']}: generate both with the same --timesteps")
    T = int(mpf["time_steps"])
    fracs = sorted(set(map(float, mpf["fractions"])) & set(map(float, mopf["fractions"])))
    net = load_network(case)
    costs = bus_cost_table(net)
    cfg = load_data_config()
    rows = []
    for frac in fracs:
        pf, opf = load_raw("pf", case, frac), load_raw("opf", case, frac)
        scen, _, _ = get_scenarios(case, frac, T, cfg, net)
        n_bus = len(net.bus)
        both = pf["valid"] & opf["valid"]
        same = both & (pf["topo_key"] == opf["topo_key"])
        for t in np.where(same)[0]:
            yp, yo = pf["targets"][t], opf["targets"][t]
            avail = float(scen.ren_avail_mw[t].sum()) if scen.ren_avail_mw.size else 0.0
            c_pf, c_opf = state_cost(yp, costs), state_cost(yo, costs)
            rows.append({
                "frac": frac, "t": int(t),
                "cost_pf": c_pf, "cost_opf": c_opf, "cost_opf_solver": float(opf["objective"][t]),
                "ren_avail_mw": avail, "ren_used_pf_mw": float(yp[:, TI.P_REN].sum()),
                "ren_used_opf_mw": float(yo[:, TI.P_REN].sum()),
                "load_mw": float(yp[:, TI.P_LOAD].sum()),
                "vm_min_pf": float(yp[:, TI.VM].min()), "vm_max_pf": float(yp[:, TI.VM].max()),
                "vm_min_opf": float(yo[:, TI.VM].min()), "vm_max_opf": float(yo[:, TI.VM].max()),
                "loss_pf_mw": float(yp[:, [TI.P_EXT_GRID, TI.P_CONV, TI.P_REN]].sum() - yp[:, TI.P_LOAD].sum()),
                "loss_opf_mw": float(yo[:, [TI.P_EXT_GRID, TI.P_CONV, TI.P_REN]].sum() - yo[:, TI.P_LOAD].sum()),
            })
        print(f"  frac={frac:.1f}: PF valid {int(pf['valid'].sum())}/{T}, OPF valid {int(opf['valid'].sum())}/{T}, "
              f"both {int(both.sum())}, same topology {int(same.sum())}")
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("No step is valid in both datasets.")
    # The cost function must reproduce the OPF solver's objective.
    rel = (df.cost_opf - df.cost_opf_solver).abs() / df.cost_opf_solver.abs().clip(lower=1e-6)
    df["cost_check_ok"] = rel < 1e-3
    floor = 0.05 * df.cost_opf.abs().mean()
    df["cost_gap_pct"] = 100.0 * (df.cost_pf - df.cost_opf) / np.maximum(df.cost_opf.abs(), floor)
    df["curtail_pf_pct"] = 100.0 * (1 - df.ren_used_pf_mw / df.ren_avail_mw.where(df.ren_avail_mw > 0))
    df["curtail_opf_pct"] = 100.0 * (1 - df.ren_used_opf_mw / df.ren_avail_mw.where(df.ren_avail_mw > 0))
    df.to_csv(os.path.join(out_dir, "labels_steps.csv"), index=False)

    g = df.groupby("frac")
    summ = pd.DataFrame({
        "steps": g.size(),
        "cost_pf_mean": g.cost_pf.mean(), "cost_opf_mean": g.cost_opf.mean(),
        "cost_gap_pct_mean": g.cost_gap_pct.mean(), "cost_gap_pct_p95": g.cost_gap_pct.quantile(0.95),
        "curtail_pf_pct": g.curtail_pf_pct.mean(), "curtail_opf_pct": g.curtail_opf_pct.mean(),
        "loss_pf_mw": g.loss_pf_mw.mean(), "loss_opf_mw": g.loss_opf_mw.mean(),
        "vm_min_pf": g.vm_min_pf.min(), "vm_min_opf": g.vm_min_opf.min(),
        "vm_max_pf": g.vm_max_pf.max(), "vm_max_opf": g.vm_max_opf.max(),
        "cost_check_ok_pct": 100.0 * g.cost_check_ok.mean(),
    }).reset_index()
    summ.to_csv(os.path.join(out_dir, "labels_summary.csv"), index=False)
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if not df.cost_check_ok.all():
        print(f"  warning: the cost function differs from the OPF objective on {int((~df.cost_check_ok).sum())} steps "
              "(e.g. several units at one bus with different costs)")
    return summ


# ------------------------------------------------------------------ chain
def cmd_chain(args, case: str, out_dir: str):
    with open(os.path.join(ROOT, "configs", "training.yaml")) as fh:
        seq_cfg = int(yaml.safe_load(fh)["data"]["seq_len"])
    norms, models, preds, pos = {}, {}, {}, {}
    for task, name, ckpt, root in (("pf", args.pf_model, args.pf_ckpt, args.pf_ckpt_root),
                                   ("opf", args.opf_model, args.opf_ckpt, args.opf_ckpt_root)):
        root = root or os.path.join(ROOT, "checkpoints", task)
        ckpt = ckpt or find_checkpoint(root, name, case)
        if not ckpt:
            sys.exit(f"No {task} checkpoint for {name} under {os.path.relpath(root, ROOT)}")
        prep = os.path.join(PROCESSED_DIR, task, case)
        with open(os.path.join(prep, "normalization.json")) as fh:
            norms[task] = json.load(fh)
        idx, out = predict_test(load_model(name, ckpt), task, case, seq_cfg, float(norms[task]["s_base"]))
        T = int(meta_of(task, case)["time_steps"])
        seg, tpos = test_positions(prep, T)
        # (fraction, step) -> row of the predictions
        pos[task] = {(float(norms[task]["fractions"][seg[r]]), int(tpos[r])): k for k, r in enumerate(idx)}
        preds[task] = out
        print(f"  {task}: {name} ({os.path.relpath(ckpt, ROOT)}), {len(idx)} test predictions")

    common = sorted(set(pos["pf"]) & set(pos["opf"]))
    if not common:
        sys.exit("The PF and OPF test sets share no step: generate both datasets with the same time steps and shares.")
    pick = [common[i] for i in np.unique(np.linspace(0, len(common) - 1, min(args.samples, len(common))).astype(int))]
    T = int(meta_of("opf", case)["time_steps"])
    cfg = load_data_config()
    cfg["strict_limits"] = bool(((cfg.get("tasks", {}) or {}).get("opf", {}) or {}).get(
        "strict_limits", cfg.get("strict_limits", True)))
    obj = torch.load(os.path.join(PROCESSED_DIR, "opf", case, "test_objective.pt"), weights_only=True).numpy()
    floor = 0.05 * float(np.nanmean(np.abs(obj)))
    rows = []
    for frac in sorted({f for f, _ in pick}):
        steps = sorted(t for f, t in pick if f == frac)
        for t, net, res in rebuild_steps("opf", case, frac, T, steps, cfg):
            ref = float(res.objective)
            ko, kp = pos["opf"][(frac, t)], pos["pf"][(frac, t)]
            point = {k: preds["opf"][k][ko] for k in ("vm", "va_rad", "pg_mw", "qg_mvar")}
            starts = {"flat": None,
                      "opf_model": {"vm": point["vm"], "va_rad": point["va_rad"]},
                      "pf_model": {"vm": preds["pf"]["vm"][kp], "va_rad": preds["pf"]["va_rad"][kp]}}
            for sname, start in starts.items():
                r = repair(net, point, args.max_iter, start=start)
                cost = r.get("cost")
                rows.append({"frac": frac, "t": t, "start": sname, **r,
                             "gap_pct": 100.0 * (cost - ref) / max(abs(ref), floor) if cost is not None else np.nan})
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("No test step could be rebuilt.")
    df.to_csv(os.path.join(out_dir, "chain_samples.csv"), index=False)
    g = df.groupby("start", sort=False)
    summ = pd.DataFrame({
        "samples": g.size(),
        "converged_pct": 100.0 * g.converged.mean(),
        "iterations_mean": g.apply(lambda x: x.loc[x.converged, "iterations"].mean()),
        "time_ms_median": g.time_ms.median(),
        "feasible_pct": 100.0 * g.apply(lambda x: (x.get("feasible") == True).mean()),  # noqa: E712
        "gap_pct_feasible_mean": g.apply(lambda x: x.loc[x.get("feasible") == True, "gap_pct"].mean()),  # noqa: E712
    }).reset_index()
    summ.insert(1, "pf_model", args.pf_model)
    summ.insert(2, "opf_model", args.opf_model)
    summ["infer_ms_pf"], summ["infer_ms_opf"] = preds["pf"]["infer_ms"], preds["opf"]["infer_ms"]
    summ.to_csv(os.path.join(out_dir, "chain_summary.csv"), index=False)
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    return summ


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("labels", help="Compare the PF and OPF labels of the same scenarios")
    pl.add_argument("--case", required=True)
    pc = sub.add_parser("chain", help="OPF model dispatch + one power flow started from the PF model")
    pc.add_argument("--case", required=True)
    pc.add_argument("--pf-model", required=True)
    pc.add_argument("--opf-model", required=True)
    pc.add_argument("--pf-ckpt", default=None)
    pc.add_argument("--opf-ckpt", default=None)
    pc.add_argument("--pf-ckpt-root", default=None, help="Default: checkpoints/pf")
    pc.add_argument("--opf-ckpt-root", default=None, help="Default: checkpoints/opf")
    pc.add_argument("--samples", type=int, default=50)
    pc.add_argument("--max-iter", type=int, default=100)
    for q in (pl, pc):
        q.add_argument("--out", default=None)
    args = p.parse_args()

    case = args.case if args.case.startswith("case") else f"case{args.case}"
    out_dir = args.out or os.path.join(ROOT, "reports", "hybrid", case)
    os.makedirs(out_dir, exist_ok=True)
    pd.set_option("display.width", 220)
    print(f"Hybrid | {args.cmd} | {case}")
    result = cmd_labels(args, case, out_dir) if args.cmd == "labels" else cmd_chain(args, case, out_dir)
    print(f"Saved to {os.path.relpath(out_dir, ROOT)}")
    return result


if __name__ == "__main__":
    main()
