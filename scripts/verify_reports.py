#!/usr/bin/env python3
"""
Verify completeness and visual non-blank integrity of pipeline reports.

Checks every expected CSV and PNG across all stages for the requested cases
and models, verifies that all expected models/variants appear in summary CSVs,
and inspects every PNG's pixel data to ensure no plot is corrupt, empty, or blank.

Usage:
    python scripts/verify_reports.py --task opf --cases 33,57,118
    python scripts/verify_reports.py --task opf --cases 57 --models "StandardGCN,DynamicGCN,..."
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_MODELS = [
    "StandardGCN",
    "DynamicGCN",
    "PIGCN",
    "PIGCLSTM",
    "PIGCGRU",
    "PIResnetGCLSTM",
    "PIResnetGCGRU",
    "MLP",
    "PIMLP",
]
ABLATION_VARIANTS = ["full", "no_physics", "no_recurrent", "no_residual", "static_graph"]
STRESS_REGIMES = ["nominal", "ramp_drop", "forecast_error", "extreme_load"]


def check_png_not_blank(
    path: str,
    min_bytes: int = 4096,
    min_width: int = 400,
    min_height: int = 200,
    min_std: float = 0.015,
    min_non_bg_ratio: float = 0.01,
    min_colors: int = 4,
) -> tuple[bool, str]:
    """Validate that a PNG file exists, decodes cleanly, and contains real visual plot content."""
    if not os.path.isfile(path):
        return False, "file missing"
    size = os.path.getsize(path)
    if size < min_bytes:
        return False, f"file too small ({size} bytes < {min_bytes})"
    try:
        img = mpimg.imread(path)
    except Exception as e:
        return False, f"unreadable PNG ({type(e).__name__}: {e})"
    if img.ndim not in (2, 3):
        return False, f"unexpected image dimensions: {img.shape}"
    h, w = img.shape[0], img.shape[1]
    if w < min_width or h < min_height:
        return False, f"image too small ({w}x{h} < {min_width}x{min_height})"

    arr = img.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    if not np.isfinite(arr).all():
        return False, "non-finite pixel values"

    rgb = arr[..., :3] if arr.ndim == 3 else np.stack([arr, arr, arr], axis=-1)
    # Downsample very large 300-DPI figures for fast pixel statistics while preserving visual density
    step = max(1, min(h, w) // 400)
    rgb_s = rgb[::step, ::step]
    std = float(rgb_s.std())
    if std < min_std:
        return False, f"plot appears blank/flat (pixel std={std:.4f} < {min_std})"

    # Compare against top-left corner background color (typically white [1, 1, 1])
    bg = rgb[0, 0]
    diff = np.abs(rgb_s - bg).max(axis=-1)
    non_bg_ratio = float((diff > 0.05).mean())
    if non_bg_ratio < min_non_bg_ratio:
        return False, f"too little plotted content ({non_bg_ratio*100:.2f}% non-bg < {min_non_bg_ratio*100:.1f}%)"

    # Quantize to 4 bits per channel and require multiple distinct colors (catches empty gray/black axes)
    q = np.clip((rgb_s * 15.0).round().astype(np.int32), 0, 15)
    packed = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
    n_colors = int(np.unique(packed).size)
    if n_colors < min_colors:
        return False, f"too few distinct colors ({n_colors} < {min_colors}; likely empty axes)"

    return True, f"ok ({w}x{h}, {size//1024}KB, ink={non_bg_ratio*100:.1f}%, std={std:.3f}, colors={n_colors})"


def _check_csv_contains(path: str, col: str, expected: Iterable[str]) -> list[str]:
    errs = []
    if not os.path.isfile(path):
        return [f"missing CSV: {os.path.relpath(path, ROOT)}"]
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return [f"unreadable CSV {os.path.relpath(path, ROOT)}: {e}"]
    if df.empty:
        return [f"empty CSV: {os.path.relpath(path, ROOT)}"]
    if col not in df.columns:
        return [f"missing column '{col}' in {os.path.relpath(path, ROOT)}"]
    present = set(df[col].astype(str))
    missing = [x for x in expected if str(x) not in present]
    if missing:
        errs.append(f"{os.path.relpath(path, ROOT)} missing {col}: {', '.join(missing)}")
    return errs


def verify_case(
    task: str,
    case: str,
    models: list[str],
    reports_root: str | None = None,
    check_data_plots: bool = True,
) -> tuple[int, list[str]]:
    """Verify all expected PNGs and CSVs for one case. Returns (pngs_checked, errors)."""
    case = case if case.startswith("case") else f"case{case}"
    num = case.replace("case", "")
    base = reports_root or os.path.join(ROOT, "reports", task)
    errors: list[str] = []
    expected_pngs: list[str] = []

    # 1. Raw & prep data plots
    if check_data_plots:
        for fn in (
            f"data_profile_{num}bus.png",
            f"physics_health_{num}bus.png",
            f"system_efficiency_{num}bus.png",
            f"topology_{num}bus.png",
        ):
            expected_pngs.append(os.path.join(base, "data", "raw", case, fn))
        for fn in (
            f"feature_distribution_{num}bus.png",
            f"correlation_heatmap_{num}bus.png",
            f"split_distribution_{num}bus.png",
            f"temporal_continuity_{num}bus.png",
        ):
            expected_pngs.append(os.path.join(base, "data", "prep", case, fn))

    # 2. Training per-model plots + summary plots + CSV
    tr_dir = os.path.join(base, "training", case)
    for m in models:
        for fn in ("loss_curves.png", "lr.png", "timing.png", "test_metrics.png"):
            expected_pngs.append(os.path.join(tr_dir, m, "figures", fn))
        for fn in ("metrics_epoch.csv", "test_metrics.csv"):
            p = os.path.join(tr_dir, m, "csv", fn)
            if not os.path.isfile(p) or os.path.getsize(p) == 0:
                errors.append(f"missing/empty CSV: {os.path.relpath(p, ROOT)}")
    for fn in ("loss_overlay.png", "data_loss_overlay.png", "test_loss_comparison.png", "publication_summary.png"):
        expected_pngs.append(os.path.join(tr_dir, "summary", fn))
    errors.extend(_check_csv_contains(os.path.join(tr_dir, "csv", f"{case}_training_metrics.csv"), "model", models))

    # 3. Evaluation benchmarks
    ev_dir = os.path.join(base, "evaluation", case)
    for fn in ("accuracy.png", "physics_gap.png", "efficiency.png", "solver_comparison.png"):
        expected_pngs.append(os.path.join(ev_dir, fn))
    errors.extend(_check_csv_contains(os.path.join(ev_dir, "csv", f"{case}_gnn_benchmark.csv"), "Model", models))

    # 4. Uncertainty
    unc_dir = os.path.join(base, "uncertainty", case)
    for m in models:
        expected_pngs.append(os.path.join(unc_dir, f"uncertainty_spatial_{m}.png"))
        expected_pngs.append(os.path.join(unc_dir, f"uncertainty_temporal_{m}.png"))
    errors.extend(_check_csv_contains(os.path.join(unc_dir, "csv", f"{case}_spatial_uncertainty.csv"), "Model", models))
    errors.extend(_check_csv_contains(os.path.join(unc_dir, "csv", f"{case}_temporal_uncertainty.csv"), "Model", models))

    # 5. Warm-start
    ws_dir = os.path.join(base, "warmstart", case)
    errors.extend(_check_csv_contains(os.path.join(ws_dir, "summary.csv"), "model", models))
    errors.extend(_check_csv_contains(os.path.join(ws_dir, "summary_by_frac.csv"), "model", models))
    errors.extend(_check_csv_contains(os.path.join(ws_dir, "samples.csv"), "model", models))

    # 6. Ablation
    abl_dir = os.path.join(base, "ablation", case)
    errors.extend(_check_csv_contains(os.path.join(abl_dir, "ablation.csv"), "variant", ABLATION_VARIANTS))

    # 7. Stress
    st_dir = os.path.join(base, "stress", case)
    errors.extend(_check_csv_contains(os.path.join(st_dir, "stress_summary.csv"), "model", models))
    errors.extend(_check_csv_contains(os.path.join(st_dir, "stress_summary.csv"), "regime", STRESS_REGIMES))

    # 8. Cost
    cost_dir = os.path.join(base, "cost", case)
    errors.extend(_check_csv_contains(os.path.join(cost_dir, "cost.csv"), "model", models))
    for fn in ("cost_breakeven.png", "upfront_cost_breakdown.png", "per_solve_time_comparison.png"):
        expected_pngs.append(os.path.join(cost_dir, fn))

    # 9. Defense figures
    def_dir = os.path.join(base, "defense_figures", case)
    if task == "opf":
        def_figs = [
            "01_opf_cost_vs_renewables.png",
            "02_opf_optimality_gap_and_feasibility.png",
            "03_opf_warmstart_speed_and_iterations.png",
            "04_opf_csr_pre_vs_post.png",
            "05_opf_ablation_study.png",
            "06_opf_renewable_stress.png",
            "07_opf_cost_breakeven.png",
            "08_opf_warmstart_by_renewable_fraction.png",
            "09_opf_statistical_significance.png",
        ]
    else:
        def_figs = [
            "01_pf_state_vs_renewables.png",
            "02_pf_convergence_and_error.png",
            "03_pf_warmstart_speed_and_iterations.png",
            "04_pf_csr_pre_vs_post.png",
            "05_pf_ablation_study.png",
            "06_pf_renewable_stress.png",
            "07_pf_cost_breakeven.png",
            "08_pf_warmstart_by_renewable_fraction.png",
            "09_pf_statistical_significance.png",
        ]
    for fn in def_figs:
        expected_pngs.append(os.path.join(def_dir, fn))

    checked = 0
    for png in expected_pngs:
        checked += 1
        ok, msg = check_png_not_blank(png)
        if not ok:
            errors.append(f"PNG failed [{msg}]: {os.path.relpath(png, ROOT)}")

    return checked, errors


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["opf", "pf"], default="opf")
    p.add_argument("--cases", default="33,57,118", help="Comma-separated cases (e.g. '33,57,118')")
    p.add_argument("--models", default=",".join(DEFAULT_MODELS), help="Comma-separated model names")
    p.add_argument("--reports-root", default=None, help="Override reports/<task> root directory")
    p.add_argument("--skip-data-plots", action="store_true", help="Skip checking data/raw and data/prep plots")
    args = p.parse_args()

    cases = [c.strip() if c.strip().startswith("case") else f"case{c.strip()}" for c in args.cases.split(",") if c.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    total_pngs = 0
    all_errors: list[str] = []
    for case in cases:
        n_pngs, errs = verify_case(
            args.task,
            case,
            models,
            reports_root=args.reports_root,
            check_data_plots=not args.skip_data_plots,
        )
        total_pngs += n_pngs
        if errs:
            print(f"[FAIL] {args.task}/{case}: {len(errs)} issue(s) across {n_pngs} PNG checks")
            for e in errs:
                print(f"  - {e}")
            all_errors.extend(errs)
        else:
            print(f"[PASS] {args.task}/{case}: all {n_pngs} PNGs non-blank & all {len(models)} models present in CSVs")

    if all_errors:
        print(f"\nVERIFICATION FAILED: {len(all_errors)} total issue(s).")
        sys.exit(1)
    print(f"\nALL VERIFICATION CHECKS PASSED ({total_pngs} PNGs verified non-blank across {len(cases)} case(s)).")


if __name__ == "__main__":
    main()
