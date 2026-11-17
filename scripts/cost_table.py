"""
Cost of the learned approach against the solver time it saves (R1.7, R2.5).

For one task and case it collects

* label generation: solver wall time summed over the renewable shares, from
  the data-quality audits written by ``generate_data.py`` (``seconds``),
* training time per model: mean over seeds, from a ``quick_compare.py``
  summary (``--qc-dir``),
* inference time and solver time per solve, from a ``benchmark_warmstart.py``
  summary (``--ws-dir``),

and reports the time saved per solve against the cold start and the number of
solves after which data generation plus training are paid back.

Usage:
    python scripts/cost_table.py --task pf --case 57 --qc-tag final
    python scripts/cost_table.py --task opf --case 118 --qc-dir reports/opf/quick_compare/case118_final

Output: reports/<task>/cost/<case>/cost.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def label_cost(task: str, case: str) -> dict:
    audits = glob.glob(os.path.join(ROOT, "data", "raw", task, case, f"{case}_data_quality_audit_frac*.json"))
    secs, steps, ok = 0.0, 0, 0
    for a in audits:
        with open(a) as fh:
            d = json.load(fh)
        secs += float(d.get("seconds", np.nan))
        steps += int(d.get("total_timesteps", 0))
        ok += int(d.get("successful", 0))
    return {"label_s_total": secs, "steps": steps, "labelled": ok,
            "label_s_per_step": secs / steps if steps else np.nan}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["pf", "opf"], default="pf")
    p.add_argument("--case", required=True)
    p.add_argument("--qc-tag", default="", help="Tag of the quick_compare run (reports/<task>/quick_compare/<case>_<tag>)")
    p.add_argument("--qc-dir", default=None)
    p.add_argument("--ws-dir", default=None, help="Default: reports/<task>/warmstart/<case>")
    args = p.parse_args()

    case = args.case if args.case.startswith("case") else f"case{args.case}"
    qc_dir = args.qc_dir or os.path.join(ROOT, "reports", args.task, "quick_compare",
                                         case + (f"_{args.qc_tag}" if args.qc_tag else ""))
    ws_dir = args.ws_dir or os.path.join(ROOT, "reports", args.task, "warmstart", case)
    lab = label_cost(args.task, case)
    qc = pd.read_csv(os.path.join(qc_dir, "summary.csv"))
    qc = qc[~qc.model.str.startswith("baseline")]
    ws = pd.read_csv(os.path.join(ws_dir, "summary.csv"))

    cold = float(ws[(ws.model == "-") & (ws.init == "flat")].time_ms_median.iloc[0])
    learned_inits = ("learned", "repair") if args.task == "opf" else ("learned",)
    rows = []
    for _, q in qc.iterrows():
        for init in learned_inits:
            w = ws[(ws.model == q.model) & (ws.init == init)]
            if w.empty:
                continue
            w = w.iloc[0]
            infer = float(w.get("infer_ms", np.nan))
            total_ms = float(w.time_ms_median) + (0.0 if np.isnan(infer) else infer)
            saved_ms = cold - total_ms
            upfront_s = lab["label_s_total"] + float(q.train_s)
            rows.append({
                "model": q.model, "route": init, "params": int(q.params),
                "label_s_total": lab["label_s_total"], "labelled_steps": lab["labelled"],
                "train_s": float(q.train_s), "infer_ms": infer,
                "cold_start_ms": cold, "route_ms": total_ms, "saved_ms_per_solve": saved_ms,
                "converged_pct": float(w.converged_pct),
                "break_even_solves": upfront_s * 1e3 / saved_ms if saved_ms > 0 else np.inf,
            })
    out = os.path.join(ROOT, "reports", args.task, "cost", case)
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "cost.csv"), index=False)
    pd.set_option("display.width", 220)
    print(f"Label generation: {lab['label_s_total']:.0f} s for {lab['steps']} steps "
          f"({lab['label_s_per_step']:.2f} s/step, {lab['labelled']} labelled)")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"Saved to {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
