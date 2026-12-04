"""
Component ablation: the full model with one component removed at a time.

Every variant is trained and scored by ``scripts/quick_compare.py`` (same
seeds, epochs, test samples and baselines), then the summaries are collected
into one table with the change against the full model.

Variants (full model = PIResnetGCGRU: residual GCN, dynamic graph, GRU, physics loss):

    full          PIResnetGCGRU
    no_physics    same, physics loss off
    no_recurrent  same, no GRU (one time step)
    no_residual   plain GCN layers instead of residual blocks
    static_graph  base-network graph for every step (switching events not shown)

Usage:
    python scripts/run_ablation.py --task pf --case 57 --seeds 0,1,2,3,4 --epochs 100 --shift
    python scripts/run_ablation.py --task opf --case 118 --variants full,no_physics

Outputs: reports/<task>/ablation/<case>/{ablation.csv[, ablation_shift.csv]}
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FULL = dict(encoder="resgcn", graph="dynamic", temporal="gru", physics=True)
VARIANTS = {
    "full":         ("PIResnetGCGRU", {}),
    "no_physics":   ("GridModel", {**FULL, "physics": False}),
    "no_recurrent": ("GridModel", {**FULL, "temporal": "none"}),
    "no_residual":  ("GridModel", {**FULL, "encoder": "gcn"}),
    "static_graph": ("GridModel", {**FULL, "graph": "static"}),
}
METRICS = ("mae_vm", "mae_va", "mae_pg", "mae_qg", "power_balance", "csr_sample", "csr_constraint")


def run_variant_warmstart(args, name: str, out_dir: str) -> dict:
    """Evaluate a variant's saved seed-0 checkpoint with benchmark_warmstart.py (R2.4)."""
    model, _ = VARIANTS[name]
    case = args.case if args.case.startswith("case") else f"case{args.case}"
    tag = f"abl_{name}" + (f"_{args.tag}" if args.tag else "")
    first_seed = args.seeds.split(",")[0].strip()
    ckpt_root = os.path.join(ROOT, "checkpoints", args.task, f"qc_{case}_{tag}", f"s{first_seed}")
    ws_out = os.path.join(out_dir, f"ws_{name}")
    ws_summary = os.path.join(ws_out, "summary.csv")
    if getattr(args, "resume", False) and os.path.isfile(ws_summary):
        print(f"  [resume] reusing warm-start summary for {name}: {os.path.relpath(ws_summary, ROOT)}", flush=True)
    else:
        cmd = [
            sys.executable, "-u", os.path.join(ROOT, "scripts", "benchmark_warmstart.py"),
            "--task", args.task, "--case", case, "--models", model,
            "--ckpt-root", ckpt_root, "--samples", str(args.ws_samples),
            "--trials", "1", "--out", ws_out,
        ]
        subprocess.run(cmd, check=True)
    ws_df = pd.read_csv(ws_summary)
    info = {}
    learned = ws_df[(ws_df.model == model) & (ws_df.init == "learned")]
    if not learned.empty:
        row = learned.iloc[0]
        info["ws_converged_pct"] = float(row["converged_pct"])
        info["ws_iterations_mean"] = float(row["iterations_mean"])
        info["ws_speedup_vs_flat"] = float(row["speedup_vs_flat"])
        if "pre_v_csr_pct" in row:
            info["ws_pre_v_csr_pct"] = float(row["pre_v_csr_pct"])
    rep = ws_df[(ws_df.model == model) & (ws_df.init == "repair")]
    if not rep.empty:
        row = rep.iloc[0]
        info["repair_feasible_pct"] = float(row.get("feasible_pct", np.nan))
        info["repair_gap_pct_mean"] = float(row.get("gap_pct_mean", np.nan))
    return info


def run_variant(args, name: str) -> str:
    model, ab = VARIANTS[name]
    tag = f"abl_{name}" + (f"_{args.tag}" if args.tag else "")
    cmd = [sys.executable, "-u", os.path.join(ROOT, "scripts", "quick_compare.py"), "--task", args.task,
           "--case", args.case, "--models", model, "--seeds", args.seeds, "--epochs", str(args.epochs),
           "--skip-overfit", "--tag", tag]
    for k, v in ab.items():
        cmd += ["--set", f"ablation.{k}={str(v).lower() if isinstance(v, bool) else v}"]
    for item in args.set:
        cmd += ["--set", item]
    if args.shift:
        cmd.append("--shift")
    if args.keep_ckpt or args.warmstart:
        cmd.append("--keep-ckpt")
    print(f"\n=== {name}: {' '.join(cmd[2:])}", flush=True)
    subprocess.run(cmd, check=True)
    case = args.case if args.case.startswith("case") else f"case{args.case}"
    return os.path.join(ROOT, "reports", args.task, "quick_compare", f"{case}_{tag}")


def collect(dirs: dict, fname: str) -> pd.DataFrame:
    rows = []
    for name, d in dirs.items():
        path = os.path.join(d, fname)
        if not os.path.exists(path):
            continue
        r = pd.read_csv(path).iloc[0].to_dict()
        r["variant"] = name
        rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    keep = ["variant", "n_seeds", "params"]
    for m in METRICS:
        if m in df:
            keep += [m, f"{m}_ci95"]
    df = df[keep]
    if "full" in set(df.variant):
        full = df[df.variant == "full"].iloc[0]
        for m in METRICS:
            if m in df:
                # Relative change against the full model (+ = worse without the component).
                df[f"{m}_vs_full_pct"] = 100.0 * (df[m] - full[m]) / full[m]
                # Outside both 95 % CIs = a real difference; inside = a tie.
                gap = (df[m] - full[m]).abs()
                df[f"{m}_significant"] = gap > (df[f"{m}_ci95"].fillna(np.inf) + full[f"{m}_ci95"])
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["pf", "opf"], default="pf")
    p.add_argument("--case", required=True)
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--tag", default="")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    p.add_argument("--shift", action="store_true")
    p.add_argument("--keep-ckpt", action="store_true")
    p.add_argument("--warmstart", action="store_true",
                   help="Also evaluate each ablated variant's warm-start NR/OPF convergence & CSR (R2.4)")
    p.add_argument("--ws-samples", type=int, default=20, help="Number of test samples for --warmstart")
    p.add_argument("--collect-only", action="store_true", help="Only rebuild the table from earlier runs")
    p.add_argument("--resume", action="store_true",
                   help="Skip variants whose quick_compare summary (and seed-0 checkpoint if --warmstart) already exist")
    args = p.parse_args()

    case = args.case if args.case.startswith("case") else f"case{args.case}"
    names = [v.strip() for v in args.variants.split(",")]
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        sys.exit(f"Unknown variants {unknown}; choose from {list(VARIANTS)}")
    first_seed = args.seeds.split(",")[0].strip()
    dirs = {}
    for n in names:
        tag = f"abl_{n}" + (f"_{args.tag}" if args.tag else "")
        qc_dir = os.path.join(ROOT, "reports", args.task, "quick_compare", f"{case}_{tag}")
        if args.collect_only:
            dirs[n] = qc_dir
            continue
        if args.resume and os.path.isfile(os.path.join(qc_dir, "summary.csv")):
            model, _ = VARIANTS[n]
            ckpt_glob = os.path.join(ROOT, "checkpoints", args.task, f"qc_{case}_{tag}", f"s{first_seed}", f"{model}_{case}", "*.ckpt")
            if (not args.warmstart) or glob.glob(ckpt_glob):
                print(f"\n=== [resume] {n}: reusing {os.path.relpath(qc_dir, ROOT)}", flush=True)
                dirs[n] = qc_dir
                continue
        dirs[n] = run_variant(args, n)

    out = os.path.join(ROOT, "reports", args.task, "ablation", case + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(out, exist_ok=True)
    ws_metrics = {}
    if args.warmstart:
        for n in names:
            ws_metrics[n] = run_variant_warmstart(args, n, out)

    pd.set_option("display.width", 220)
    for fname, title, dest in (("summary.csv", "Ablation (test set)", "ablation.csv"),
                               ("shift_summary.csv", "Ablation (unseen topologies)", "ablation_shift.csv")):
        df = collect(dirs, fname)
        if df.empty:
            continue
        if dest == "ablation.csv" and ws_metrics:
            ws_df = pd.DataFrame([{"variant": k, **v} for k, v in ws_metrics.items()])
            df = df.merge(ws_df, on="variant", how="left")
        df.to_csv(os.path.join(out, dest), index=False)
        print(f"\n{title}")
        print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nSaved to {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
