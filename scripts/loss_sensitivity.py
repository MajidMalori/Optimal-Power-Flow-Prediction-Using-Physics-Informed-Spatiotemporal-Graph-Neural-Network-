"""
Physics-informed loss weight sensitivity analysis (R1.2).

Sweeps ``physics_loss.lambda_power_balance`` (and optionally voltage/branch
weights) using ``scripts/quick_compare.py`` on the same seeds and epochs, then
collects accuracy, physics mismatch, and pre-solve CSR into one summary table.

Usage:
    python scripts/loss_sensitivity.py --task pf --case 33 --model PIResnetGCGRU \\
        --weights 0.0,0.01,0.05,0.1,0.5 --seeds 0,1,2 --epochs 50

Outputs: reports/<task>/loss_sensitivity/<case>/sensitivity.csv
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["pf", "opf"], default="pf")
    p.add_argument("--case", required=True)
    p.add_argument("--model", default="PIResnetGCGRU")
    p.add_argument("--param", default="lambda_power_balance",
                   choices=["lambda_power_balance", "lambda_voltage_limit", "lambda_branch_capacity"])
    p.add_argument("--weights", default="0.0,0.01,0.05,0.1,0.5")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--tag", default="")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    case = args.case if args.case.startswith("case") else f"case{args.case}"
    weights = [float(w.strip()) for w in args.weights.split(",") if w.strip()]

    rows = []
    for w in weights:
        w_tag = f"sens_{args.param}_{str(w).replace('.', 'p')}" + (f"_{args.tag}" if args.tag else "")
        cmd = [
            sys.executable, "-u", os.path.join(ROOT, "scripts", "quick_compare.py"),
            "--task", args.task, "--case", case, "--models", args.model,
            "--seeds", args.seeds, "--epochs", str(args.epochs),
            "--skip-overfit", "--tag", w_tag,
            "--set", f"physics_loss.{args.param}={w}",
        ]
        print(f"\n=== {args.param}={w}", flush=True)
        subprocess.run(cmd, check=True)
        summary_path = os.path.join(ROOT, "reports", args.task, "quick_compare", f"{case}_{w_tag}", "summary.csv")
        df_w = pd.read_csv(summary_path)
        row = df_w[df_w.model == args.model].iloc[0].to_dict()
        row["param"] = args.param
        row["weight"] = w
        rows.append(row)

    out_dir = args.out or os.path.join(ROOT, "reports", args.task, "loss_sensitivity", case)
    os.makedirs(out_dir, exist_ok=True)
    out_df = pd.DataFrame(rows)
    cols = ["param", "weight", "model", "n_seeds"] + [
        c for c in out_df.columns if c not in ("param", "weight", "model", "n_seeds")
    ]
    out_df = out_df[cols]
    out_df.to_csv(os.path.join(out_dir, "sensitivity.csv"), index=False)
    pd.set_option("display.width", 220)
    print("\nPhysics-loss weight sensitivity:")
    print(out_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"Saved -> {os.path.relpath(out_dir, ROOT)}")


if __name__ == "__main__":
    main()
