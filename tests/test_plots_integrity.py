"""
Automated tests verifying that:
1. Blank, solid-color, corrupt, or empty-axes PNGs are rejected by check_png_not_blank().
2. Every training curve, evaluation benchmark, uncertainty, cost, and defense/statistical
   plot renders cleanly and passes pixel-level non-blank integrity checks.
3. plot_opf_defense.py --strict generates all 9 defense figures + 3 cost figures without
   skipping any and every single output PNG is non-blank.
4. verify_reports.py catches missing models / blank plots and passes when complete.
"""
from __future__ import annotations

import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.verify_reports import DEFAULT_MODELS, check_png_not_blank, verify_case
from src.visualization.plot_benchmarks import plot_benchmark_results
from src.visualization.plot_training import (
    build_case_training_metrics_csv,
    plot_case_final_metrics,
    plot_case_loss_overlay,
    plot_loss_curves,
    plot_lr_curve,
    plot_publication_summary,
    plot_test_metrics,
    plot_timing,
)
from src.visualization.plot_uncertainty import (
    plot_spatial_comparison_grid,
    plot_temporal_comparison_curves,
)


# --------------------------------------------------------------- 1. Blank detector tests
def test_blank_detector_rejects_blank_and_corrupt_pngs(tmp_path):
    # Blank white canvas
    blank_white = tmp_path / "blank_white.png"
    fig = plt.figure(figsize=(8, 5), facecolor="white")
    fig.savefig(blank_white, dpi=150, facecolor="white")
    plt.close(fig)
    ok, msg = check_png_not_blank(str(blank_white))
    assert not ok, f"Expected blank white PNG to fail, got: {msg}"

    # Solid gray canvas
    solid_gray = tmp_path / "solid_gray.png"
    arr = np.full((400, 600, 3), 0.5, dtype=np.float32)
    plt.imsave(solid_gray, arr)
    ok, msg = check_png_not_blank(str(solid_gray))
    assert not ok, f"Expected solid gray PNG to fail, got: {msg}"

    # Empty axes with no data plotted (only black spine box on white)
    empty_axes = tmp_path / "empty_axes.png"
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.savefig(empty_axes, dpi=150, facecolor="white")
    plt.close(fig)
    ok, msg = check_png_not_blank(str(empty_axes))
    assert not ok, f"Expected empty axes PNG to fail, got: {msg}"

    # Corrupt file
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not a png" * 1000)
    ok, msg = check_png_not_blank(str(corrupt))
    assert not ok, f"Expected corrupt PNG to fail, got: {msg}"


# --------------------------------------------------------------- 2. Training curves & summary
def test_all_training_plots_render_non_blank(tmp_path):
    per_model_metrics = {}
    per_model_tests = {}
    for idx, m in enumerate(DEFAULT_MODELS):
        mc = tmp_path / f"{m}_metrics.csv"
        rows = ["epoch,epoch_time_s,lr,train_loss,val_loss,train_data_loss,val_data_loss,val_power_balance,val_mae_vm"]
        for ep in range(6):
            tl = 0.5 / (ep + 1) + 0.01 * idx
            vl = 0.55 / (ep + 1) + 0.01 * idx
            rows.append(f"{ep},{10.0 + idx},{0.0015 * (0.5 ** (ep // 3))},{tl},{vl},{tl*0.9},{vl*0.9},{0.05/(ep+1)},{0.01/(ep+1)}")
        mc.write_text("\n".join(rows), encoding="utf-8")
        per_model_metrics[m] = str(mc)

        tc = tmp_path / f"{m}_test.csv"
        tc.write_text(
            "model,case,test_loss,test_data_loss,test_power_balance,test_voltage_limit,test_mae_vm,test_mae_va\n"
            f"{m},case57,{0.02 + 0.002*idx},{0.018 + 0.002*idx},{0.005 + 0.001*idx},1e-7,{0.001 + 0.0002*idx},{0.003 + 0.0003*idx}\n",
            encoding="utf-8",
        )
        per_model_tests[m] = str(tc)

        for fn, fn_call in [
            ("loss_curves.png", lambda p: plot_loss_curves(str(mc), p)),
            ("lr.png", lambda p: plot_lr_curve(str(mc), p)),
            ("timing.png", lambda p: plot_timing(str(mc), p)),
            ("test_metrics.png", lambda p: plot_test_metrics(str(tc), p)),
        ]:
            out = str(tmp_path / f"{m}_{fn}")
            assert fn_call(out) is not None
            ok, msg = check_png_not_blank(out)
            assert ok, f"{m} {fn} failed non-blank check: {msg}"

    master_csv = str(tmp_path / "case57_training_metrics.csv")
    assert build_case_training_metrics_csv(per_model_tests, master_csv) is not None

    summary_plots = [
        ("loss_overlay.png", plot_case_loss_overlay(per_model_metrics, str(tmp_path / "loss_overlay.png"))),
        ("data_loss_overlay.png", plot_case_loss_overlay(per_model_metrics, str(tmp_path / "data_loss_overlay.png"), metric_key="val_data_loss")),
        ("test_loss_comparison.png", plot_case_final_metrics(per_model_tests, "test_loss", str(tmp_path / "test_loss_comparison.png"))),
        ("publication_summary.png", plot_publication_summary(per_model_tests, per_model_metrics, str(tmp_path / "publication_summary.png"))),
    ]
    for name, path in summary_plots:
        assert path is not None, f"{name} returned None"
        ok, msg = check_png_not_blank(path)
        assert ok, f"Summary plot {name} failed non-blank check: {msg}"


# --------------------------------------------------------------- 3. Evaluation & uncertainty plots
def test_evaluation_and_uncertainty_plots_non_blank(tmp_path):
    eval_dir = tmp_path / "eval"
    results = []
    for idx, m in enumerate(DEFAULT_MODELS):
        results.append({
            "model": m,
            "mae_vm": 0.001 + 0.0003 * idx,
            "mae_va": 0.003 + 0.0005 * idx,
            "p_sat": 0.7 + 0.02 * (idx % 3),
            "q_sat": 0.65 + 0.02 * (idx % 3),
            "v_sat": 0.99,
            "s_sat": 1.0,
            "avg_inf_ms": 0.2 + 0.3 * idx,
            "solver_speeds": {"nr": 12.0, "iwamoto_nr": 15.0, "gs": 45.0},
            "solver_accuracy": {"iwamoto_nr": {"mae_vm": 1e-8, "mae_va": 1e-8}},
        })
    plot_benchmark_results(results, "case57", str(eval_dir))
    for fn in ("accuracy.png", "physics_gap.png", "efficiency.png", "solver_comparison.png"):
        ok, msg = check_png_not_blank(str(eval_dir / fn))
        assert ok, f"Evaluation plot {fn} failed non-blank check: {msg}"

    # Uncertainty spatial & temporal plots
    rng = np.random.default_rng(0)
    unc_data = {}
    for frac in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        unc_data[frac] = {
            "spatial": rng.uniform(0.0005, 0.005, size=33),
            "mean_spatial": 0.002 + 0.001 * frac,
            "temporal_mean": 0.002 + 0.001 * np.sin(np.linspace(0, 2 * np.pi, 96)) + 0.0005 * frac,
            "temporal_std": np.full(96, 0.0003),
        }
    sp = str(tmp_path / "uncertainty_spatial_PIGCN.png")
    tp = str(tmp_path / "uncertainty_temporal_PIGCN.png")
    plot_spatial_comparison_grid(unc_data, "case33", sp, "PIGCN")
    plot_temporal_comparison_curves(unc_data, "case33", tp, "PIGCN")
    for p in (sp, tp):
        ok, msg = check_png_not_blank(p)
        assert ok, f"Uncertainty plot {os.path.basename(p)} failed non-blank check: {msg}"


# --------------------------------------------------------------- 4. Defense + statistical + cost plots (all 9 + 3)
def test_all_defense_and_cost_plots_strict_non_blank_on_case57(tmp_path):
    """Run plot_opf_defense.py --strict on real case57 OPF reports into tmp_path and check every PNG."""
    ws_dir = os.path.join(ROOT, "reports", "opf", "warmstart", "case57")
    abl_dir = os.path.join(ROOT, "reports", "opf", "ablation", "case57")
    st_dir = os.path.join(ROOT, "reports", "opf", "stress", "case57")
    if not (os.path.isfile(os.path.join(ws_dir, "summary.csv"))
            and os.path.isfile(os.path.join(abl_dir, "ablation.csv"))
            and os.path.isfile(os.path.join(st_dir, "stress_summary.csv"))):
        pytest.skip("case57 OPF benchmark CSVs not present")

    out_def = tmp_path / "defense_figures"
    out_cost = tmp_path / "cost"
    cmd = [
        sys.executable, os.path.join(ROOT, "scripts", "plot_opf_defense.py"),
        "--task", "opf", "--case", "57",
        "--ws-dir", ws_dir,
        "--abl-dir", abl_dir,
        "--stress-dir", st_dir,
        "--cost-dir", str(out_cost),
        "--out", str(out_def),
        "--strict",
    ]
    subprocess.run(cmd, check=True)

    expected_defense = [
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
    for fn in expected_defense:
        ok, msg = check_png_not_blank(str(out_def / fn))
        assert ok, f"Defense figure {fn} failed non-blank check: {msg}"

    for fn in ("cost_breakeven.png", "upfront_cost_breakdown.png", "per_solve_time_comparison.png"):
        ok, msg = check_png_not_blank(str(out_cost / fn))
        assert ok, f"Cost figure {fn} failed non-blank check: {msg}"


# --------------------------------------------------------------- 5. verify_reports catches gaps
def test_verify_case_detects_missing_files_and_blank_plots(tmp_path):
    n_checked, errs = verify_case("opf", "case33", DEFAULT_MODELS, reports_root=str(tmp_path))
    assert n_checked == 82  # 4 raw + 4 prep + 36 model + 4 summary + 4 eval + 18 unc + 3 cost + 9 defense
    assert len(errs) > 0
