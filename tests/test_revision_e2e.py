"""
Fast end-to-end verification of all reviewer-revision fixes and experiment scripts.

Uses the smallest available dataset (case33), 1-epoch tiny models, and 2-sample
benchmarks so the entire suite completes quickly on a standard CPU laptop while
exercising every pipeline stage end-to-end:

1. Interiorized OPF primal warm start (F22 / R1.5)
2. Warm-start benchmark with pre-/post-solve CSR, CIs, and per-fraction summary (F12, F13, R1.5, R1.6)
3. Component ablation with pre-solve CSR and NR warm-start convergence (R1.4, R2.4)
4. Computational cost & break-even table (R1.7, R2.5)
5. Hybrid PF vs. OPF comparison & chained repair route (R1.1)
6. Renewable variability & extreme-load stress benchmark (R2.3)
7. Physics-loss weight sensitivity sweep (R1.2)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.benchmarks.opf_warmstart import _clamp_interior, solve_opf  # noqa: E402
from src.processing.cases import load_network  # noqa: E402


def _has_case33(task: str) -> bool:
    prep = os.path.join(ROOT, "data", "prep", task, "case33", "normalization.json")
    raw = os.path.join(ROOT, "data", "raw", task, "case33", "case33_dataset_meta.json")
    return os.path.exists(prep) and os.path.exists(raw)


def _train_tiny_ckpt(task: str, model_name: str, ckpt_dir: str) -> str:
    import lightning as L
    import yaml
    from lightning.pytorch.callbacks import ModelCheckpoint
    from scripts.train import PROCESSED_DIR, build_model
    from src.models import PowerFlowDataModule

    with open(os.path.join(ROOT, "configs", "training.yaml")) as fh:
        cfg = yaml.safe_load(fh)
    cfg["data"].update(case_name="case33", task=task)
    cfg["model"].update(name=model_name, gcn_hidden=16, lstm_hidden=16, gru_hidden=16, num_layers=2)
    L.seed_everything(0, verbose=False)
    dm = PowerFlowDataModule(
        data_dir=PROCESSED_DIR, case_name="case33", task=task,
        batch_size=32, seq_len=1, align_seq_len=int(cfg["data"]["seq_len"]),
    )
    dm.setup("fit")
    model = build_model(cfg, num_nodes=int(dm.ybus_base.shape[0]), in_channels=int(dm.meta["num_features"]))
    cb = ModelCheckpoint(dirpath=ckpt_dir, monitor="val_data_loss", mode="min", save_top_k=1)
    L.Trainer(
        max_epochs=1, limit_train_batches=2, limit_val_batches=1,
        logger=False, callbacks=[cb], enable_progress_bar=False,
        enable_model_summary=False, num_sanity_val_steps=0, accelerator="cpu",
    ).fit(model, datamodule=dm)
    return cb.best_model_path


# ---------------------------------------------------------------- 1. OPF warm start (F22)
def test_clamp_interior_bounds():
    lo = np.array([0.85, 0.0, 5.0])
    hi = np.array([1.15, 10.0, 5.0])
    raw = np.array([1.50, -3.0, 9.0])
    clamped = _clamp_interior(raw, lo, hi, margin=0.05)
    assert np.isclose(clamped[0], 1.15 - 0.05 * 0.30)
    assert np.isclose(clamped[1], 0.0 + 0.05 * 10.0)
    assert np.isclose(clamped[2], 5.0)


def test_opf_warmstart_interiorized_case33():
    net = load_network("case33")
    n = len(net.bus)
    flat = solve_opf(net, "flat")
    assert flat.converged
    dcopf = solve_opf(net, "dcopf")
    assert dcopf.converged
    # Noisy prediction with generator P/Q pushed past box bounds and perturbed voltages:
    # interior clamping should keep PIPS strictly inside box bounds and converge.
    noisy_oob = {
        "vm": flat.vm + 0.01,
        "va_rad": flat.va_rad.copy(),
        "pg_mw": np.full(n, 25.0),     # above ext_grid max_p_mw (10.0)
        "qg_mvar": np.full(n, -25.0),  # below ext_grid min_q_mvar (-10.0)
    }
    learned = solve_opf(net, "learned", point=noisy_oob, interior_margin=0.05)
    assert learned.converged
    assert np.isfinite(learned.cost)


# ---------------------------------------------------------------- 2. Warm-start CSR + CIs + by_frac (F12, F13)
@pytest.mark.parametrize("task", ["pf", "opf"])
def test_benchmark_warmstart_csr_and_by_frac(task, tmp_path):
    if not _has_case33(task):
        pytest.skip(f"case33 {task} data not generated")
    ckpt = _train_tiny_ckpt(task, "PIGCN", str(tmp_path / f"ckpt_{task}"))
    out_dir = tmp_path / f"ws_{task}"
    cmd = [
        sys.executable, os.path.join(ROOT, "scripts", "benchmark_warmstart.py"),
        "--task", task, "--case", "33", "--models", "PIGCN",
        "--ckpt", ckpt, "--samples", "2", "--trials", "1", "--out", str(out_dir),
    ]
    subprocess.run(cmd, check=True)
    summary = pd.read_csv(out_dir / "summary.csv")
    by_frac = pd.read_csv(out_dir / "summary_by_frac.csv")
    for col in ("converged_pct", "converged_ci95", "iterations_mean", "iterations_ci95",
                "time_ms_median", "time_ms_ci95", "pre_v_csr_pct", "post_v_csr_pct"):
        assert col in summary.columns, f"Missing column {col} in summary.csv"
    assert "frac" in by_frac.columns and len(by_frac) > 0


# ---------------------------------------------------------------- 3. Ablation + CSR + Warm-start (R1.4, R2.4)
def test_run_ablation_with_warmstart_e2e():
    if not _has_case33("pf"):
        pytest.skip("case33 pf data not generated")
    tag = "pytest_e2e"
    cmd = [
        sys.executable, os.path.join(ROOT, "scripts", "run_ablation.py"),
        "--task", "pf", "--case", "33",
        "--variants", "full,no_physics",
        "--seeds", "0", "--epochs", "1",
        "--tag", tag,
        "--set", "model.gcn_hidden=16",
        "--set", "model.gru_hidden=16",
        "--set", "model.num_layers=2",
        "--warmstart", "--ws-samples", "2",
    ]
    abl_dir = os.path.join(ROOT, "reports", "pf", "ablation", f"case33_{tag}")
    qc_dirs = [os.path.join(ROOT, "reports", "pf", "quick_compare", f"case33_abl_{v}_{tag}")
               for v in ("full", "no_physics")]
    ckpt_dirs = [os.path.join(ROOT, "checkpoints", "pf", f"qc_case33_abl_{v}_{tag}")
                 for v in ("full", "no_physics")]
    try:
        subprocess.run(cmd, check=True)
        df = pd.read_csv(os.path.join(abl_dir, "ablation.csv"))
        assert set(df["variant"]) == {"full", "no_physics"}
        for col in ("mae_vm", "mae_va", "power_balance", "csr_sample", "csr_constraint",
                    "ws_converged_pct", "ws_iterations_mean", "ws_speedup_vs_flat"):
            assert col in df.columns, f"Missing ablation column {col}"
    finally:
        for d in [abl_dir, *qc_dirs, *ckpt_dirs]:
            shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- 4. Cost & break-even table (R1.7, R2.5)
def test_cost_table_e2e(tmp_path):
    if not _has_case33("pf"):
        pytest.skip("case33 pf data not generated")
    qc_dir = tmp_path / "qc"
    ws_dir = tmp_path / "ws"
    qc_dir.mkdir()
    ws_dir.mkdir()
    pd.DataFrame([
        {"model": "PIGCN", "params": 1234, "train_s": 10.0},
        {"model": "baseline_mean", "params": 0, "train_s": 0.0},
    ]).to_csv(qc_dir / "summary.csv", index=False)
    pd.DataFrame([
        {"model": "-", "init": "flat", "time_ms_median": 20.0, "converged_pct": 100.0, "infer_ms": np.nan},
        {"model": "PIGCN", "init": "learned", "time_ms_median": 12.0, "converged_pct": 100.0, "infer_ms": 1.0},
    ]).to_csv(ws_dir / "summary.csv", index=False)
    cmd = [
        sys.executable, os.path.join(ROOT, "scripts", "cost_table.py"),
        "--task", "pf", "--case", "33",
        "--qc-dir", str(qc_dir), "--ws-dir", str(ws_dir),
    ]
    subprocess.run(cmd, check=True)
    cost_csv = os.path.join(ROOT, "reports", "pf", "cost", "case33", "cost.csv")
    assert os.path.exists(cost_csv)
    df = pd.read_csv(cost_csv)
    assert len(df) == 1
    assert np.isclose(df.loc[0, "saved_ms_per_solve"], 7.0)
    assert np.isfinite(df.loc[0, "break_even_solves"])


# ---------------------------------------------------------------- 5. Hybrid PF vs. OPF study (R1.1)
def test_hybrid_cost_helper_case33():
    from scripts.hybrid_compare import bus_cost_table, state_cost
    from src.constants import TargetIndices as TI

    net = load_network("case33")
    costs = bus_cost_table(net)
    assert len(costs) >= 1
    y = np.zeros((len(net.bus), 10), dtype=float)
    y[0, TI.P_EXT_GRID] = 3.7
    assert state_cost(y, costs) > 0.0


def test_hybrid_compare_e2e(tmp_path):
    import json
    if not (_has_case33("pf") and _has_case33("opf")):
        pytest.skip("case33 pf and opf data required")
    with open(os.path.join(ROOT, "data", "raw", "pf", "case33", "case33_dataset_meta.json")) as fh:
        mpf = json.load(fh)
    with open(os.path.join(ROOT, "data", "raw", "opf", "case33", "case33_dataset_meta.json")) as fh:
        mopf = json.load(fh)
    if mpf["time_steps"] != mopf["time_steps"]:
        pytest.skip(f"case33 pf ({mpf['time_steps']}) and opf ({mopf['time_steps']}) have mismatched time_steps")
    pf_root = tmp_path / "pf_ckpts"
    opf_root = tmp_path / "opf_ckpts"
    _train_tiny_ckpt("pf", "PIGCN", str(pf_root / "PIGCN_case33"))
    _train_tiny_ckpt("opf", "PIGCN", str(opf_root / "PIGCN_case33"))
    out_dir = tmp_path / "hybrid"

    subprocess.run([
        sys.executable, os.path.join(ROOT, "scripts", "hybrid_compare.py"),
        "labels", "--case", "33", "--out", str(out_dir),
    ], check=True)
    assert (out_dir / "labels_summary.csv").exists()

    subprocess.run([
        sys.executable, os.path.join(ROOT, "scripts", "hybrid_compare.py"),
        "chain", "--case", "33", "--pf-model", "PIGCN", "--opf-model", "PIGCN",
        "--pf-ckpt-root", str(pf_root), "--opf-ckpt-root", str(opf_root),
        "--samples", "2", "--out", str(out_dir),
    ], check=True)
    chain_df = pd.read_csv(out_dir / "chain_summary.csv")
    assert len(chain_df) == 3  # flat, opf_model, pf_model


# ---------------------------------------------------------------- 6. Renewable variability stress benchmark (R2.3)
def test_benchmark_stress_e2e(tmp_path):
    if not _has_case33("pf"):
        pytest.skip("case33 pf data not generated")
    ckpt = _train_tiny_ckpt("pf", "PIGCN", str(tmp_path / "ckpt_stress"))
    out_dir = tmp_path / "stress"
    cmd = [
        sys.executable, os.path.join(ROOT, "scripts", "benchmark_stress.py"),
        "--task", "pf", "--case", "33", "--models", "PIGCN",
        "--ckpt", ckpt, "--max-batches", "2", "--out", str(out_dir),
    ]
    subprocess.run(cmd, check=True)
    df = pd.read_csv(out_dir / "stress_summary.csv")
    assert set(df["regime"]) == {"nominal", "ramp_drop", "forecast_error", "extreme_load"}
    for col in ("mae_vm", "mae_va", "power_balance", "csr_sample_pct", "csr_constraint_pct"):
        assert df[col].notna().all()


# ---------------------------------------------------------------- 7. Physics-loss sensitivity sweep (R1.2)
def test_loss_sensitivity_e2e(tmp_path):
    if not _has_case33("pf"):
        pytest.skip("case33 pf data not generated")
    tag = "pytest_sens"
    out_dir = tmp_path / "sens"
    cmd = [
        sys.executable, os.path.join(ROOT, "scripts", "loss_sensitivity.py"),
        "--task", "pf", "--case", "33", "--model", "PIGCN",
        "--weights", "0.0,0.1", "--seeds", "0", "--epochs", "1",
        "--tag", tag, "--out", str(out_dir),
    ]
    qc_dirs = [os.path.join(ROOT, "reports", "pf", "quick_compare", f"case33_sens_lambda_power_balance_{w}_{tag}")
               for w in ("0p0", "0p1")]
    try:
        subprocess.run(cmd, check=True)
        df = pd.read_csv(out_dir / "sensitivity.csv")
        assert list(df["weight"]) == [0.0, 0.1]
        assert "power_balance" in df.columns and "csr_sample" in df.columns
    finally:
        for d in qc_dirs:
            shutil.rmtree(d, ignore_errors=True)
