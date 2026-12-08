"""
Generate publication-grade OPF defense & cost figures from pipeline outputs.

Reads existing OPF dataset objectives and experiment CSVs under ``reports/opf/``
and writes 300-DPI PNG figures into ``reports/opf/defense_figures/<case>/``:

    01_opf_cost_vs_renewables.png           Generation cost vs. renewable penetration (%)
    02_opf_optimality_gap_and_feasibility.png  Cost optimality gap (%) & feasibility (%)
    03_opf_warmstart_speed_and_iterations.png  Solve time (ms), iterations & speedup vs. flat
    04_opf_csr_pre_vs_post.png              Pre-solve vs. post-solve voltage CSR (%)
    05_opf_ablation_study.png               Component ablation (accuracy, physics, CSR ±95% CI)
    06_opf_renewable_stress.png             Renewable ramps, forecast error & extreme load
    07_opf_cost_breakeven.png               Solver time saved & break-even solves
    08_opf_warmstart_by_renewable_fraction.png  Warm-start convergence, iterations & time by renewable share
    09_opf_statistical_significance.png     Solver iteration distributions & Wilcoxon p-values vs. flat start

Any plot whose source CSV is not present yet is cleanly skipped with a notice.

Usage:
    python scripts/plot_opf_defense.py --case 33
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]


def _save(fig, out_dir: str, name: str) -> str:
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [saved] {os.path.relpath(path, ROOT)}")
    return path


def plot_cost_vs_renewables(case: str, out_dir: str) -> str | None:
    """01: True AC-OPF generation cost vs. renewable penetration (%)."""
    prep = os.path.join(ROOT, "data", "prep", "opf", case)
    norm_path = os.path.join(prep, "normalization.json")
    obj_path = os.path.join(prep, "test_objective.pt")
    seg_path = os.path.join(prep, "test_segment_ids.pt")
    val_path = os.path.join(prep, "test_valid.pt")
    if not (os.path.exists(norm_path) and os.path.exists(obj_path) and os.path.exists(seg_path)):
        print("  [skip] 01_opf_cost_vs_renewables: OPF test_objective.pt not found")
        return None

    with open(norm_path) as fh:
        meta = json.load(fh)
    fracs = [float(f) for f in meta.get("fractions", [])]
    obj = torch.load(obj_path, weights_only=True).numpy().astype(float)
    seg = torch.load(seg_path, weights_only=True).numpy().astype(int)
    valid = torch.load(val_path, weights_only=True).numpy().astype(bool) if os.path.exists(val_path) else np.ones(len(obj), bool)

    xs, means, cis, dists = [], [], [], []
    for i, f in enumerate(fracs):
        vals = obj[(seg == i) & valid & np.isfinite(obj)]
        if len(vals) == 0:
            continue
        xs.append(int(round(f * 100)))
        means.append(float(vals.mean()))
        cis.append(1.96 * float(vals.std(ddof=1)) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
        dists.append(vals)

    if not xs:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.errorbar(xs, means, yerr=cis, marker="o", linewidth=2.2, markersize=7, capsize=5, color="#1f77b4")
    ax1.fill_between(xs, np.array(means) - np.array(cis), np.array(means) + np.array(cis), alpha=0.15, color="#1f77b4")
    ymax = max(np.array(means) + np.array(cis))
    ax1.set_ylim(0, ymax * 1.16)
    for i, (x, m, ci) in enumerate(zip(xs, means, cis)):
        ha = "left" if i == 0 else ("right" if i == len(xs) - 1 else "center")
        dx = 6 if i == 0 else (-6 if i == len(xs) - 1 else 0)
        ax1.annotate(f"{m:,.1f}", (x, m + ci), textcoords="offset points", xytext=(dx, 6), ha=ha, fontsize=9)
    ax1.set_title(f"{case.upper()} AC-OPF Mean Generation Cost (±95% CI)")
    ax1.set_xlabel("Renewable Penetration (%)")
    ax1.set_ylabel("Optimal Generation Cost ($/h)")
    ax1.set_xticks(xs)

    bp = ax2.boxplot(dists, tick_labels=[f"{x}%" for x in xs], patch_artist=True, showmeans=True)
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax2.set_title(f"{case.upper()} AC-OPF Cost Distribution Across Test Scenarios")
    ax2.set_xlabel("Renewable Penetration (%)")
    ax2.set_ylabel("Optimal Generation Cost ($/h)")
    return _save(fig, out_dir, "01_opf_cost_vs_renewables.png")


def _short_label(model: str, init: str) -> str:
    if model == "-":
        return init.upper()
    short = (model.replace("PIResnetGCLSTM", "PIResLSTM")
                  .replace("PIResnetGCGRU", "PIResGRU")
                  .replace("StandardGCN", "StdGCN")
                  .replace("DynamicGCN", "DynGCN"))
    tag = "rep" if init == "repair" else "ws"
    return f"{short} ({tag})"


def plot_optimality_gap_and_feasibility(case: str, ws_dir: str, out_dir: str) -> str | None:
    """02: OPF cost optimality gap (%) and feasibility (%) for learned & repair routes."""
    path = os.path.join(ws_dir, "summary.csv")
    if not os.path.exists(path):
        print("  [skip] 02_opf_optimality_gap_and_feasibility: warmstart summary.csv not found")
        return None
    df = pd.read_csv(path)
    samples_path = os.path.join(ws_dir, "samples.csv")
    samples = pd.read_csv(samples_path) if os.path.exists(samples_path) else None

    # Fill repair cost gap from converged NR repair samples when strict feasibility is 0%,
    # so the panel is never empty and honestly shows converged repair cost vs. exact OPF (0.00%).
    if samples is not None and "gap_pct" in samples.columns:
        rep_conv = samples[(samples["init"] == "repair") & (samples["converged"] == True)]  # noqa: E712
        conv_gap = rep_conv.groupby("model")["gap_pct"].mean().to_dict()
        for idx, row in df.iterrows():
            if row["init"] == "repair" and pd.isna(row.get("gap_pct_mean")) and row["model"] in conv_gap:
                df.at[idx, "gap_pct_mean"] = conv_gap[row["model"]]

    df["label"] = [_short_label(m, i) for m, i in zip(df["model"], df["init"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))
    gap_df = df[df["gap_pct_mean"].notna()].copy() if "gap_pct_mean" in df else pd.DataFrame()
    if not gap_df.empty:
        gap_df = gap_df.iloc[::-1]
        y = np.arange(len(gap_df))
        vals = np.array([0.0 if abs(v) < 0.005 else float(v) for v in gap_df["gap_pct_mean"].values])
        colors = ["#2ca02c" if i == "repair" else ("#7f7f7f" if m == "-" else "#1f77b4")
                  for m, i in zip(gap_df["model"], gap_df["init"])]
        bars = ax1.barh(y, vals, color=colors, alpha=0.85)
        ax1.set_yticks(y)
        ax1.set_yticklabels(gap_df["label"], fontsize=8.5)
        ax1.set_xlabel("Mean Cost Optimality Gap vs. Exact AC-OPF (%)")
        ax1.set_title(f"{case.upper()} OPF Cost Optimality Gap (Converged Solutions)")
        ax1.axvline(0.0, color="black", linewidth=0.8)
        xmax = max(float(np.max(vals)), 1.0)
        xmin = min(0.0, float(np.min(vals)) * 1.15)
        ax1.set_xlim(xmin, xmax * 1.24)
        for b, v, init_kind in zip(bars, vals, gap_df["init"].values):
            txt = f"{v:.2f}% (exact)" if (v == 0.0 and init_kind != "repair") else f"{v:.2f}%"
            ax1.text(max(v, 0.0) + xmax * 0.015, b.get_y() + b.get_height() / 2, txt,
                     va="center", ha="left", fontsize=8)
    else:
        ax1.text(0.5, 0.5, "No optimality gap data", ha="center", va="center")

    rep_df = df[df["init"] == "repair"].copy()
    if not rep_df.empty and "feasible_pct" in rep_df:
        x = np.arange(len(rep_df))
        vt_pct = None
        if samples is not None and {"max_v_violation_pu", "max_loading_pct"}.issubset(samples.columns):
            rep_s = samples[samples["init"] == "repair"]
            vt_map = rep_s.groupby("model").apply(
                lambda g: 100.0 * ((g["converged"] == True) & (g["max_v_violation_pu"].fillna(99) <= 0.005)  # noqa: E712
                                   & (g["max_loading_pct"].fillna(999) <= 100.0 + 1e-3)).mean(),
                include_groups=False,
            ).to_dict()
            vt_pct = [vt_map.get(m, 0.0) for m in rep_df["model"]]

        if vt_pct is not None:
            w = 0.27
            b1 = ax2.bar(x - w, rep_df["converged_pct"].values, w, label="NR Converged (%)", color="#1f77b4", alpha=0.85)
            b2 = ax2.bar(x, vt_pct, w, label="V & Thermal Feasible (%)", color="#ff7f0e", alpha=0.85)
            b3 = ax2.bar(x + w, rep_df["feasible_pct"].values, w, label="All Strict OPF Feasible (%)", color="#2ca02c", alpha=0.85)
            for bars_grp in (b1, b2, b3):
                for bar in bars_grp:
                    h = bar.get_height()
                    ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}",
                             ha="center", va="bottom", fontsize=6.8)
        else:
            w = 0.36
            b1 = ax2.bar(x - w / 2, rep_df["converged_pct"].values, w, label="NR Converged (%)", color="#1f77b4", alpha=0.85)
            b2 = ax2.bar(x + w / 2, rep_df["feasible_pct"].values, w, label="All Strict OPF Feasible (%)", color="#2ca02c", alpha=0.85)
            for bars_grp in (b1, b2):
                for bar in bars_grp:
                    h = bar.get_height()
                    ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%",
                             ha="center", va="bottom", fontsize=7)
        ax2.set_xticks(x)
        ax2.set_xticklabels(rep_df["model"], rotation=30, ha="right", fontsize=8.5)
        ax2.set_ylim(0, 122)
        ax2.set_ylabel("Rate (%)")
        ax2.set_title(f"{case.upper()} Predict-then-Repair: Convergence & Feasibility")
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, fontsize=8)
    else:
        ax2.bar(range(len(df)), df["converged_pct"].values, color="#1f77b4", alpha=0.85)
        ax2.set_xticks(range(len(df)))
        ax2.set_xticklabels(df["label"], rotation=45, ha="right", fontsize=8)
        ax2.set_ylim(0, 115)
        ax2.set_ylabel("Convergence Rate (%)")
        ax2.set_title(f"{case.upper()} OPF Convergence Rate")
    return _save(fig, out_dir, "02_opf_optimality_gap_and_feasibility.png")


def plot_warmstart_speed_and_iterations(case: str, ws_dir: str, out_dir: str, task: str = "opf") -> str | None:
    """03: Wall time (ms), iteration count, and speedup vs. flat start (horizontal bars)."""
    path = os.path.join(ws_dir, "summary.csv")
    if not os.path.exists(path):
        print(f"  [skip] 03_{task}_warmstart_speed_and_iterations: warmstart summary.csv not found")
        return None
    df = pd.read_csv(path)
    df["label"] = [ _short_label(m, i) for m, i in zip(df["model"], df["init"]) ]
    df = df.iloc[::-1].reset_index(drop=True)
    colors = ["#2ca02c" if i == "repair" else ("#7f7f7f" if m == "-" else "#1f77b4")
              for m, i in zip(df["model"], df["init"])]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, max(5.8, 0.34 * len(df))), sharey=True)
    y = np.arange(len(df))

    ax1.barh(y, df["time_ms_median"].values, color=colors, alpha=0.85)
    t_vals = df["time_ms_median"].dropna().values
    use_log = len(t_vals) > 0 and (np.max(t_vals) / max(np.min(t_vals), 1e-6) > 4.0)
    if use_log:
        ax1.set_xscale("log")
        ax1.set_xlabel("Median Solve Time (ms, log)")
    else:
        ax1.set_xlabel("Median Solve Time (ms)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["label"], fontsize=8.5)
    ax1.set_title(f"{case.upper()} Solver Wall Time")

    xerr = df["iterations_ci95"].fillna(0).values if "iterations_ci95" in df else None
    ax2.barh(y, df["iterations_mean"].fillna(0).values, xerr=xerr, capsize=3, color=colors, alpha=0.85)
    ax2.set_xlabel("Mean Iterations (±95% CI)")
    ax2.set_title(f"{case.upper()} Solver Iterations")

    ax3.barh(y, df["speedup_vs_flat"].fillna(0).values, color=colors, alpha=0.85)
    ax3.axvline(1.0, color="red", linestyle="--", linewidth=1.2, label="Flat Start (1.0x)")
    ax3.set_xlabel("Speedup vs. Flat Start (x)")
    ax3.set_title(f"{case.upper()} Speedup vs. Flat Start")
    ax3.legend(loc="lower right", fontsize=8.5)

    from matplotlib.patches import Patch
    t_upper = task.upper()
    handles = []
    if (df["init"] == "repair").any():
        handles.append(Patch(facecolor="#2ca02c", alpha=0.85, label="Predict-then-Repair (NR)"))
    handles.append(Patch(facecolor="#1f77b4", alpha=0.85, label=f"Learned {t_upper} Warm-Start"))
    handles.append(Patch(facecolor="#7f7f7f", alpha=0.85, label=f"Classical {t_upper} Baseline"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=len(handles), frameon=True, fontsize=9)
    return _save(fig, out_dir, f"03_{task}_warmstart_speed_and_iterations.png")


def plot_csr_pre_vs_post(case: str, ws_dir: str, out_dir: str, task: str = "opf") -> str | None:
    """04: Pre-solve (predicted state) vs. post-solve voltage CSR (F12 / R1.5)."""
    path = os.path.join(ws_dir, "summary.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    sub = df[df["init"] == "learned"].copy()
    if sub.empty or "pre_v_csr_pct" not in sub or "post_v_csr_pct" not in sub:
        print(f"  [skip] 04_{task}_csr_pre_vs_post: pre/post CSR columns missing")
        return None

    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    x = np.arange(len(sub))
    w = 0.36
    ax.bar(x - w / 2, sub["pre_v_csr_pct"].fillna(0).values, w, label="Pre-Solve Prediction CSR (%)", color="#ff7f0e", alpha=0.85)
    ax.bar(x + w / 2, sub["post_v_csr_pct"].fillna(0).values, w, label=f"Post-Solve {task.upper()} CSR (%)", color="#1f77b4", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(sub["model"], rotation=25, ha="right")
    ax.set_ylim(0, 118)
    ax.set_ylabel("Voltage Constraint Satisfaction Rate (%)")
    ax.set_title(f"{case.upper()} Pre-Solve vs. Post-Solve Voltage CSR ({task.upper()})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)
    return _save(fig, out_dir, f"04_{task}_csr_pre_vs_post.png")


def plot_ablation(case: str, abl_dir: str, out_dir: str, task: str = "opf") -> str | None:
    """05: Component ablation study with ±95% CI error bars and significance markers (R1.4 / R2.4)."""
    path = os.path.join(abl_dir, "ablation.csv")
    if not os.path.exists(path):
        print(f"  [skip] 05_{task}_ablation_study: ablation.csv not found")
        return None
    df = pd.read_csv(path)
    x = np.arange(len(df))
    colors = ["#2ca02c" if v == "full" else "#1f77b4" for v in df["variant"]]

    def _bar_ci(ax, col: str, ylabel: str, title: str, ylim_top: float | None = None):
        vals = df[col].fillna(0).values.astype(float)
        ci_col = f"{col}_ci95"
        sig_col = f"{col}_significant"
        yerr = df[ci_col].fillna(0).values.astype(float) if ci_col in df else None
        has_err = yerr is not None and np.any(yerr > 0)
        bars = ax.bar(x, vals, yerr=yerr if has_err else None, capsize=4 if has_err else 0,
                      color=colors, alpha=0.85, error_kw={"elinewidth": 1.2, "ecolor": "#333333"})
        ax.set_xticks(x)
        ax.set_xticklabels(df["variant"], rotation=25, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title + ("\n(±95% CI)" if has_err else ""), fontsize=10.5, pad=6)
        top_vals = vals + (yerr if has_err else 0.0)
        vmax = float(np.max(top_vals)) if len(top_vals) else 1.0
        if ylim_top is not None:
            ax.set_ylim(0, ylim_top)
        else:
            ax.set_ylim(0, vmax * 1.22 if vmax > 0 else 1.0)
        if sig_col in df:
            for b, tv, is_sig in zip(bars, top_vals, df[sig_col].fillna(False).values):
                if bool(is_sig):
                    ax.text(b.get_x() + b.get_width() / 2, tv + (ax.get_ylim()[1] * 0.02),
                            "*", ha="center", va="bottom", fontsize=13, fontweight="bold", color="#d62728")

    has_pg = "mae_pg" in df and df["mae_pg"].notna().any()
    has_pb = "power_balance" in df and df["power_balance"].notna().any()
    panels = [("mae_vm", "Voltage Magnitude MAE (p.u.)", "Voltage MAE (Lower = Better)", None)]
    if has_pg:
        panels.append(("mae_pg", "Active Dispatch Pg MAE (p.u.)", "OPF Dispatch Pg MAE (Lower = Better)", None))
    if has_pb:
        panels.append(("power_balance", "Power Balance Residual", "Physics Violation (Lower = Better)", None))
    if "csr_constraint" in df and df["csr_constraint"].notna().any():
        panels.append(("csr_constraint", "Pre-Solve CSR (%)", "Constraint Satisfaction (Higher = Better)", 110.0))
    elif "ws_converged_pct" in df:
        panels.append(("ws_converged_pct", "Warm-Start Convergence (%)", "Solver Convergence", 110.0))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4.9))
    if len(panels) == 1:
        axes = [axes]
    for ax, (col, ylab, title, ytop) in zip(axes, panels):
        _bar_ci(ax, col, ylab, title, ytop)

    fig.suptitle(f"{case.upper()} {task.upper()} Component Ablation (Full PIResnetGCGRU vs. Variants; * = non-overlapping 95% CI)",
                 fontweight="bold", y=1.03)
    return _save(fig, out_dir, f"05_{task}_ablation_study.png")


def plot_stress(case: str, stress_dir: str, out_dir: str, task: str = "opf") -> str | None:
    """06: Renewable variability & extreme-load stress benchmark (R2.3)."""
    path = os.path.join(stress_dir, "stress_summary.csv")
    if not os.path.exists(path):
        print(f"  [skip] 06_{task}_renewable_stress: stress_summary.csv not found")
        return None
    df = pd.read_csv(path)
    regimes = list(dict.fromkeys(df["regime"]))
    models = list(dict.fromkeys(df["model"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9))
    x = np.arange(len(regimes))
    w = 0.8 / max(len(models), 1)
    handles = []
    for i, m in enumerate(models):
        sub = df[df["model"] == m].set_index("regime").reindex(regimes)
        b1 = ax1.bar(x + (i - (len(models) - 1) / 2) * w, sub["mae_vm"].values, w, label=m, color=PALETTE[i % len(PALETTE)], alpha=0.85)
        ax2.bar(x + (i - (len(models) - 1) / 2) * w, sub["csr_constraint_pct"].values, w, label=m, color=PALETTE[i % len(PALETTE)], alpha=0.85)
        handles.append(b1)

    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=15)
    ax1.set_ylabel("Voltage Magnitude MAE (p.u.)")
    ax1.set_title(f"{case.upper()} {task.upper()} Accuracy Under Renewable Variability")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Constraint Satisfaction Rate (%)")
    ax2.set_title(f"{case.upper()} {task.upper()} Physics CSR Under Renewable Variability")
    ncol = min(len(models), 5) if len(models) > 7 else min(len(models), 7)
    anchor_y = 1.08 if len(models) > 7 else 1.04
    fig.legend(handles, models, loc="upper center", bbox_to_anchor=(0.5, anchor_y), ncol=ncol, frameon=True, fontsize=8.5)
    return _save(fig, out_dir, f"06_{task}_renewable_stress.png")


def _build_cost_df_from_training(task: str, case: str, ws_dir: str) -> pd.DataFrame | None:
    """Compute cost/break-even table directly from training logs + warmstart summary + data audits."""
    import glob
    ws_path = os.path.join(ws_dir, "summary.csv")
    if not os.path.exists(ws_path):
        return None
    ws = pd.read_csv(ws_path)
    flat_rows = ws[(ws.model == "-") & (ws.init == "flat")]
    if flat_rows.empty:
        return None
    cold = float(flat_rows.time_ms_median.iloc[0])

    audits = glob.glob(os.path.join(ROOT, "data", "raw", task, case, f"{case}_data_quality_audit_frac*.json"))
    label_s = 0.0
    for a in audits:
        with open(a) as fh:
            d = json.load(fh)
        label_s += float(d.get("seconds", 0.0))

    rows = []
    for _, w in ws[ws.model != "-"].iterrows():
        m = str(w.model)
        train_csv = os.path.join(ROOT, "reports", task, "training", case, m, "csv", "metrics_epoch.csv")
        if not os.path.exists(train_csv):
            continue
        tdf = pd.read_csv(train_csv)
        train_s = float(tdf["epoch_time_s"].sum()) if "epoch_time_s" in tdf else 0.0
        infer = float(w.get("infer_ms", 0.0)) if pd.notna(w.get("infer_ms", np.nan)) else 0.0
        total_ms = float(w.time_ms_median) + infer
        saved_ms = cold - total_ms
        upfront_s = label_s + train_s
        rows.append({
            "model": m, "route": str(w.init),
            "label_s_total": label_s, "train_s": train_s, "infer_ms": infer,
            "cold_start_ms": cold, "route_ms": total_ms, "saved_ms_per_solve": saved_ms,
            "break_even_solves": (upfront_s * 1e3 / saved_ms) if saved_ms > 0 else np.inf,
        })
    return pd.DataFrame(rows) if rows else None


def plot_cost_breakeven(task: str, case: str, cost_dir: str, ws_dir: str, out_dir: str) -> str | None:
    """07: Computational time saved per solve and break-even solves (R1.7 / R2.5)."""
    path = os.path.join(cost_dir, "cost.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        df = _build_cost_df_from_training(task, case, ws_dir)
        if df is not None and not df.empty:
            os.makedirs(cost_dir, exist_ok=True)
            df.to_csv(path, index=False)
    if df is None or df.empty:
        print("  [skip] 07_cost_breakeven: cost.csv and training logs not found")
        return None
    df["label"] = [_short_label(m, r) for m, r in zip(df["model"], df["route"])]
    df = df.iloc[::-1].reset_index(drop=True)
    colors = ["#2ca02c" if r == "repair" else "#1f77b4" for r in df["route"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, max(5.2, 0.34 * len(df))))
    y = np.arange(len(df))
    ax1.barh(y, df["saved_ms_per_solve"].values, color=colors, alpha=0.85)
    ax1.axvline(0.0, color="black", linewidth=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["label"], fontsize=8.5)
    ax1.set_xlabel(f"Time Saved per Solve vs. Flat {task.upper()} (ms)")
    ax1.set_title(f"{case.upper()} Net Time Saved per Solve (Incl. Inference)")

    finite = df[np.isfinite(df["break_even_solves"])]
    if not finite.empty:
        yf = np.arange(len(finite))
        cf = ["#2ca02c" if r == "repair" else "#1f77b4" for r in finite["route"]]
        bars = ax2.barh(yf, finite["break_even_solves"].values, color=cf, alpha=0.85)
        ax2.set_xscale("log")
        ax2.set_yticks(yf)
        ax2.set_yticklabels(finite["label"], fontsize=8.5)
        ax2.set_xlabel("Solves to Pay Back Data Gen + Training (log)")
        ax2.set_title(f"{case.upper()} Computational Break-Even Solves")
        for b, v in zip(bars, finite["break_even_solves"].values):
            ax2.text(v * 1.12, b.get_y() + b.get_height() / 2, f"{int(round(v)):,}", va="center", ha="left", fontsize=8)
        ax2.set_xlim(right=float(finite["break_even_solves"].max()) * 3.5)
    else:
        ax2.text(0.5, 0.5, "No route faster than flat start", ha="center", va="center")
    out_path = _save(fig, out_dir, f"07_{task}_cost_breakeven.png")

    # Also write dedicated cost charts directly inside reports/<task>/cost/<case>/ alongside cost.csv
    os.makedirs(cost_dir, exist_ok=True)
    import shutil
    shutil.copy2(out_path, os.path.join(cost_dir, "cost_breakeven.png"))

    # Chart A: Upfront Computational Cost Breakdown (Data Generation vs. Model Training)
    unique_models = df.drop_duplicates(subset=["model"]).iloc[::-1].reset_index(drop=True)
    fig_up, ax_up = plt.subplots(figsize=(10.5, 4.8))
    xm = np.arange(len(unique_models))
    lbl_s = unique_models["label_s_total"].values
    trn_s = unique_models["train_s"].values
    ax_up.bar(xm, lbl_s, label="Data Generation (Labeling)", color="#1f77b4", alpha=0.85)
    ax_up.bar(xm, trn_s, bottom=lbl_s, label="Model Training", color="#ff7f0e", alpha=0.85)
    totals = lbl_s + trn_s
    for idx_m, tot in enumerate(totals):
        ax_up.text(idx_m, tot + max(totals) * 0.015, f"{tot:.0f}s", ha="center", va="bottom", fontsize=8)
    ax_up.set_xticks(xm)
    ax_up.set_xticklabels(unique_models["model"], rotation=25, ha="right")
    ax_up.set_ylim(0, max(totals) * 1.16 if len(totals) else 1.0)
    ax_up.set_ylabel("Upfront Wall-Clock Time (seconds)")
    ax_up.set_title(f"{case.upper()} {task.upper()} Upfront Cost Breakdown (Data Generation + Training)")
    ax_up.legend(loc="upper right", frameon=True)
    _save(fig_up, cost_dir, "upfront_cost_breakdown.png")

    # Chart B: Per-Solve Wall-Clock Time (Cold Start vs. Inference + Solver Route)
    fig_st, ax_st = plt.subplots(figsize=(11.0, max(5.2, 0.34 * len(df))))
    ys = np.arange(len(df))
    inf_ms = df["infer_ms"].fillna(0).values
    sol_ms = np.maximum(df["route_ms"].values - inf_ms, 0.0)
    ax_st.barh(ys, sol_ms, color=colors, alpha=0.85, label="Solver Time (ms)")
    ax_st.barh(ys, inf_ms, left=sol_ms, color="#d62728", alpha=0.85, label="Neural Inference Overhead (ms)")
    cold_ms = float(df["cold_start_ms"].iloc[0])
    ax_st.axvline(cold_ms, color="black", linestyle="--", linewidth=1.4, label=f"Cold Flat Start ({cold_ms:.1f} ms)")
    ax_st.set_yticks(ys)
    ax_st.set_yticklabels(df["label"], fontsize=8.5)
    ax_st.set_xlabel("Median Wall-Clock Time per Solve (ms)")
    ax_st.set_title(f"{case.upper()} {task.upper()} Per-Solve Cost: Solver + Inference vs. Cold Start")
    ax_st.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=True, fontsize=8.5)
    _save(fig_st, cost_dir, "per_solve_time_comparison.png")

    return out_path


def plot_pf_state_vs_renewables(case: str, out_dir: str) -> str | None:
    """01 (PF): Voltage magnitude spread & max angle spread vs. renewable penetration (%)."""
    prep = os.path.join(ROOT, "data", "prep", "pf", case)
    norm_path = os.path.join(prep, "normalization.json")
    tgt_path = os.path.join(prep, "test_targets.pt")
    seg_path = os.path.join(prep, "test_segment_ids.pt")
    val_path = os.path.join(prep, "test_valid.pt")
    if not (os.path.exists(norm_path) and os.path.exists(tgt_path) and os.path.exists(seg_path)):
        print("  [skip] 01_pf_state_vs_renewables: PF test_targets.pt not found")
        return None
    with open(norm_path) as fh:
        meta = json.load(fh)
    fracs = [float(f) for f in meta.get("fractions", [])]
    tgt = torch.load(tgt_path, weights_only=True).numpy().astype(float)
    seg = torch.load(seg_path, weights_only=True).numpy().astype(int)
    valid = torch.load(val_path, weights_only=True).numpy().astype(bool) if os.path.exists(val_path) else np.ones(len(tgt), bool)

    vm = tgt[:, :, 8] + 1.0
    va = tgt[:, :, 9]
    xs, vm_mean, vm_ci, va_spread_mean, va_spread_ci = [], [], [], [], []
    for i, f in enumerate(fracs):
        sel = (seg == i) & valid
        if not sel.any():
            continue
        xs.append(int(round(f * 100)))
        v_sub = vm[sel].mean(axis=1)
        a_sub = np.ptp(va[sel], axis=1)
        vm_mean.append(float(v_sub.mean()))
        vm_ci.append(1.96 * float(v_sub.std(ddof=1)) / np.sqrt(len(v_sub)) if len(v_sub) > 1 else 0.0)
        va_spread_mean.append(float(a_sub.mean()))
        va_spread_ci.append(1.96 * float(a_sub.std(ddof=1)) / np.sqrt(len(a_sub)) if len(a_sub) > 1 else 0.0)
    if not xs:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.errorbar(xs, vm_mean, yerr=vm_ci, marker="o", linewidth=2.2, markersize=6, capsize=4, color="#1f77b4")
    ax1.set_title(f"{case.upper()} AC-PF Mean Bus Voltage (±95% CI)")
    ax1.set_xlabel("Renewable Penetration (%)")
    ax1.set_ylabel("Mean Voltage Magnitude (p.u.)")
    ax1.set_xticks(xs)

    ax2.errorbar(xs, va_spread_mean, yerr=va_spread_ci, marker="s", linewidth=2.2, markersize=6, capsize=4, color="#ff7f0e")
    ax2.set_title(f"{case.upper()} AC-PF Max Bus Angle Spread (±95% CI)")
    ax2.set_xlabel("Renewable Penetration (%)")
    ax2.set_ylabel("Max Angle Spread (rad)")
    ax2.set_xticks(xs)
    return _save(fig, out_dir, "01_pf_state_vs_renewables.png")


def plot_pf_convergence_and_error(case: str, ws_dir: str, out_dir: str) -> str | None:
    """02 (PF): NR convergence rate (%) and max voltage error vs. ground truth."""
    path = os.path.join(ws_dir, "summary.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["label"] = [_short_label(m, i) for m, i in zip(df["model"], df["init"])]
    df = df.iloc[::-1].reset_index(drop=True)
    colors = ["#7f7f7f" if m == "-" else "#1f77b4" for m in df["model"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    y = np.arange(len(df))
    b1 = ax1.barh(y, df["converged_pct"].values, color=colors, alpha=0.85)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["label"], fontsize=8.5)
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Newton-Raphson Convergence Rate (%)")
    ax1.set_title(f"{case.upper()} AC-PF NR Convergence Rate")
    for b, v in zip(b1, df["converged_pct"].values):
        ax1.text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=8)

    if "solution_err_vm_max" in df and df["solution_err_vm_max"].notna().any():
        vals = np.maximum(df["solution_err_vm_max"].fillna(0).values, 1e-16)
        ax2.barh(y, vals, color=colors, alpha=0.85)
        ax2.set_xscale("log")
        lo_exp = int(np.floor(np.log10(np.min(vals)))) - 1
        hi_exp = max(lo_exp + 2, int(np.ceil(np.log10(np.max(vals)))) + 1)
        ax2.set_xlim(10 ** lo_exp, 10 ** hi_exp)
        ax2.set_yticks(y)
        ax2.set_yticklabels(df["label"], fontsize=8.5)
        ax2.set_xlabel("Max |V| Distance from Ground Truth (p.u., log)")
        ax2.set_title(f"{case.upper()} Converged Solution Verification")
    else:
        ax2.text(0.5, 0.5, "No solution error data", ha="center", va="center")
    return _save(fig, out_dir, "02_pf_convergence_and_error.png")


def plot_warmstart_by_fraction(case: str, ws_dir: str, out_dir: str, task: str = "opf") -> str | None:
    """08: Warm-start convergence, iterations (±95% CI), and median solve time vs. renewable penetration."""
    path = os.path.join(ws_dir, "summary_by_frac.csv")
    if not os.path.exists(path):
        print(f"  [skip] 08_{task}_warmstart_by_renewable_fraction: summary_by_frac.csv not found")
        return None
    df = pd.read_csv(path)
    if df.empty or "frac" not in df.columns:
        return None

    # Focus on learned warm-starts + flat/dcopf baselines so lines stay readable
    sub = df[(df["init"] == "learned") | ((df["model"] == "-") & (df["init"].isin(["flat", "dcopf", "dc"])))].copy()
    if sub.empty:
        sub = df.copy()
    sub["label"] = [_short_label(m, i) for m, i in zip(sub["model"], sub["init"])]
    labels = list(dict.fromkeys(sub["label"]))
    fracs_pct = sorted({int(round(float(f) * 100)) for f in sub["frac"].unique()})

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9))
    for i, lbl in enumerate(labels):
        g = sub[sub["label"] == lbl].sort_values("frac")
        xs = [int(round(float(f) * 100)) for f in g["frac"].values]
        is_base = g["model"].iloc[0] == "-"
        ls = "--" if is_base else "-"
        mk = "s" if is_base else "o"
        lw = 2.2 if is_base else 1.7
        col = "#222222" if lbl == "FLAT" else ("#7f7f7f" if is_base else PALETTE[i % len(PALETTE)])
        ax1.plot(xs, g["converged_pct"].values, linestyle=ls, marker=mk, linewidth=lw, markersize=5, label=lbl, color=col)
        yerr = g["iterations_ci95"].fillna(0).values if "iterations_ci95" in g else None
        ax2.errorbar(xs, g["iterations_mean"].values, yerr=yerr, linestyle=ls, marker=mk, linewidth=lw,
                     markersize=4.5, capsize=3, label=lbl, color=col, alpha=0.9)
        ax3.plot(xs, g["time_ms_median"].values, linestyle=ls, marker=mk, linewidth=lw, markersize=5, label=lbl, color=col)

    for ax in (ax1, ax2, ax3):
        ax.set_xticks(fracs_pct)
        ax.set_xlabel("Renewable Penetration (%)")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Convergence Rate (%)")
    ax1.set_title(f"{case.upper()} Convergence vs. Renewables")
    ax2.set_ylabel("Mean Solver Iterations (±95% CI)")
    ax2.set_title(f"{case.upper()} Iterations vs. Renewables")
    ax3.set_ylabel("Median Solve Time (ms)")
    ax3.set_title(f"{case.upper()} Solve Time vs. Renewables")

    handles, leg_labels = ax1.get_legend_handles_labels()
    ncol = min(len(leg_labels), 6)
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=ncol, frameon=True, fontsize=8)
    return _save(fig, out_dir, f"08_{task}_warmstart_by_renewable_fraction.png")


def plot_statistical_significance(case: str, ws_dir: str, out_dir: str, task: str = "opf") -> str | None:
    """09: Per-scenario iteration distributions (boxplots) & paired Wilcoxon significance vs. flat start."""
    sum_path = os.path.join(ws_dir, "summary.csv")
    smp_path = os.path.join(ws_dir, "samples.csv")
    if not (os.path.exists(sum_path) and os.path.exists(smp_path)):
        print(f"  [skip] 09_{task}_statistical_significance: warmstart summary.csv or samples.csv not found")
        return None
    df = pd.read_csv(sum_path)
    smp = pd.read_csv(smp_path)
    if df.empty or smp.empty:
        return None

    df["label"] = [_short_label(m, i) for m, i in zip(df["model"], df["init"])]
    smp["label"] = [_short_label(m, i) for m, i in zip(smp["model"], smp["init"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, max(5.4, 0.34 * len(df))))

    # Panel 1: Boxplots of converged solver iterations per method
    order = df["label"].tolist()[::-1]
    conv = smp[smp["converged"] == True]  # noqa: E712
    dists, valid_labels, box_colors = [], [], []
    init_map = dict(zip(df["label"], df["init"]))
    model_map = dict(zip(df["label"], df["model"]))
    for lbl in order:
        vals = conv.loc[conv["label"] == lbl, "iterations"].dropna().values.astype(float)
        if len(vals) == 0:
            continue
        dists.append(vals)
        valid_labels.append(lbl)
        ini, mod = init_map.get(lbl, ""), model_map.get(lbl, "")
        box_colors.append("#2ca02c" if ini == "repair" else ("#7f7f7f" if mod == "-" else "#1f77b4"))

    if dists:
        bp = ax1.boxplot(dists, orientation="horizontal", tick_labels=valid_labels, patch_artist=True, showmeans=True)
        for patch, col in zip(bp["boxes"], box_colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.65)
        ax1.set_xlabel("Solver Iterations Across Converged Test Scenarios")
        ax1.set_title(f"{case.upper()} {task.upper()} Iteration Distribution (Median, IQR & Mean)")
    else:
        ax1.text(0.5, 0.5, "No converged iteration samples", ha="center", va="center")

    # Panel 2: Paired Wilcoxon signed-rank test (-log10 p-value vs. flat start)
    if "p_iter_vs_flat" in df.columns:
        p_df = df[df["p_iter_vs_flat"].notna()].copy()
        if not p_df.empty:
            p_df = p_df.iloc[::-1].reset_index(drop=True)
            pvals = np.clip(p_df["p_iter_vs_flat"].values.astype(float), 1e-16, 1.0)
            neg_log_p = -np.log10(pvals)
            y = np.arange(len(p_df))
            cols = ["#2ca02c" if i == "repair" else ("#7f7f7f" if m == "-" else "#1f77b4")
                    for m, i in zip(p_df["model"], p_df["init"])]
            bars = ax2.barh(y, neg_log_p, color=cols, alpha=0.85)
            ax2.axvline(-np.log10(0.05), color="#ff7f0e", linestyle="--", linewidth=1.3, label="p = 0.05")
            ax2.axvline(-np.log10(0.01), color="#d62728", linestyle=":", linewidth=1.4, label="p = 0.01")
            ax2.set_yticks(y)
            ax2.set_yticklabels(p_df["label"], fontsize=8.5)
            ax2.set_xlabel("-log10(Paired Wilcoxon p-value vs. Flat Start)")
            ax2.set_title(f"{case.upper()} {task.upper()} Statistical Significance vs. Flat Start")
            xmax = max(float(np.max(neg_log_p)), 2.5)
            ax2.set_xlim(0, xmax * 1.28)
            for b, pv, nlp in zip(bars, pvals, neg_log_p):
                txt = f"p={pv:.1e}" if pv < 0.001 else f"p={pv:.3f}"
                ax2.text(nlp + xmax * 0.015, b.get_y() + b.get_height() / 2, txt, va="center", ha="left", fontsize=7.8)
            ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
        else:
            ax2.text(0.5, 0.5, "No Wilcoxon p-values available", ha="center", va="center")
    else:
        ax2.text(0.5, 0.5, "p_iter_vs_flat column missing", ha="center", va="center")

    return _save(fig, out_dir, f"09_{task}_statistical_significance.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["opf", "pf"], default="opf")
    p.add_argument("--case", default="33")
    p.add_argument("--ws-dir", default=None)
    p.add_argument("--abl-dir", default=None)
    p.add_argument("--stress-dir", default=None)
    p.add_argument("--cost-dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--strict", action="store_true", help="Exit non-zero if any defense figure is skipped")
    args = p.parse_args()

    task = args.task
    case = args.case if args.case.startswith("case") else f"case{args.case}"
    ws_dir = args.ws_dir or os.path.join(ROOT, "reports", task, "warmstart", case)
    abl_dir = args.abl_dir or os.path.join(ROOT, "reports", task, "ablation", case)
    stress_dir = args.stress_dir or os.path.join(ROOT, "reports", task, "stress", case)
    cost_dir = args.cost_dir or os.path.join(ROOT, "reports", task, "cost", case)
    out_dir = args.out or os.path.join(ROOT, "reports", task, "defense_figures", case)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Generating {task.upper()} defense figures for {case} -> {os.path.relpath(out_dir, ROOT)}")
    if task == "opf":
        saved = [
            plot_cost_vs_renewables(case, out_dir),
            plot_optimality_gap_and_feasibility(case, ws_dir, out_dir),
            plot_warmstart_speed_and_iterations(case, ws_dir, out_dir, task=task),
            plot_csr_pre_vs_post(case, ws_dir, out_dir, task=task),
            plot_ablation(case, abl_dir, out_dir, task=task),
            plot_stress(case, stress_dir, out_dir, task=task),
            plot_cost_breakeven(task, case, cost_dir, ws_dir, out_dir),
            plot_warmstart_by_fraction(case, ws_dir, out_dir, task=task),
            plot_statistical_significance(case, ws_dir, out_dir, task=task),
        ]
    else:
        saved = [
            plot_pf_state_vs_renewables(case, out_dir),
            plot_pf_convergence_and_error(case, ws_dir, out_dir),
            plot_warmstart_speed_and_iterations(case, ws_dir, out_dir, task=task),
            plot_csr_pre_vs_post(case, ws_dir, out_dir, task=task),
            plot_ablation(case, abl_dir, out_dir, task=task),
            plot_stress(case, stress_dir, out_dir, task=task),
            plot_cost_breakeven(task, case, cost_dir, ws_dir, out_dir),
            plot_warmstart_by_fraction(case, ws_dir, out_dir, task=task),
            plot_statistical_significance(case, ws_dir, out_dir, task=task),
        ]
    n_ok = sum(s is not None for s in saved)
    print(f"Done: {n_ok}/{len(saved)} defense figures generated.")
    if args.strict and n_ok < len(saved):
        sys.exit(f"ERROR (--strict): Only {n_ok}/{len(saved)} defense figures were generated for {case}.")


if __name__ == "__main__":
    main()
