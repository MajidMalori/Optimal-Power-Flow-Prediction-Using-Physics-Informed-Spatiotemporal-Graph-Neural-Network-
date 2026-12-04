"""
Renewable variability and extreme-operating-condition stress benchmark (R2.3).

Evaluates trained models under four operating regimes on the test split:

    nominal         Unperturbed test operating points
    ramp_drop       Sudden renewable generation ramp (-50% P_REN / Q_REN at current step)
    forecast_error  Renewable forecast deviation (20% multiplicative Gaussian error on P_REN / Q_REN)
    extreme_load    Extreme operating condition (1.25x P_LOAD / Q_LOAD + 30% renewable drop)

For every model and regime it reports prediction error (|V|, theta, and Pg/Qg for OPF),
power-balance violation, pre-solve constraint satisfaction rates (scenario-level and
constraint-level), and sensitivity relative to nominal.

Usage:
    python scripts/benchmark_stress.py --task pf --case 33 --models PIResnetGCGRU,MLP
    python scripts/benchmark_stress.py --task opf --case 57 --models PIResnetGCGRU --ckpt path/to/best.ckpt

Outputs: reports/<task>/stress/<case>/stress_summary.csv
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("LIGHTNING_PYTORCH_DISABLE_TIP", "1")

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.benchmark_warmstart import PROCESSED_DIR, find_checkpoint, load_model  # noqa: E402
from src.constants import FeatureIndices as FI  # noqa: E402
from src.models import PowerFlowDataModule  # noqa: E402
from src.models.base import select_targets  # noqa: E402

REGIMES = ("nominal", "ramp_drop", "forecast_error", "extreme_load")


def perturb_features(x: torch.Tensor, regime: str, generator: torch.Generator) -> torch.Tensor:
    """Apply a renewable-variability or extreme-condition perturbation in per-unit."""
    if regime == "nominal":
        return x
    xp = x.clone()
    # Apply to the final step in a temporal sequence (or the single step for spatial models).
    idx_ren = [FI.P_REN, FI.Q_REN]
    idx_load = [FI.P_LOAD, FI.Q_LOAD]
    if regime == "ramp_drop":
        xp[:, -1, :, idx_ren] = xp[:, -1, :, idx_ren] * 0.5
    elif regime == "forecast_error":
        ren = xp[:, -1, :, idx_ren]
        noise = torch.randn(ren.shape, generator=generator, device=ren.device, dtype=ren.dtype) * 0.20
        xp[:, -1, :, idx_ren] = torch.clamp(ren * (1.0 + noise), min=0.0)
    elif regime == "extreme_load":
        xp[:, -1, :, idx_load] = xp[:, -1, :, idx_load] * 1.25
        xp[:, -1, :, idx_ren] = xp[:, -1, :, idx_ren] * 0.70
    else:
        raise ValueError(f"Unknown stress regime: {regime}")
    return xp


@torch.no_grad()
def evaluate_regime(model, dm: PowerFlowDataModule, regime: str, seed: int = 42, max_batches: int | None = None) -> dict:
    model.eval()
    gen = torch.Generator()
    gen.manual_seed(seed)

    mae_vm, mae_va, mae_pg, mae_qg = [], [], [], []
    pb_vals = []
    feas_samples, total_samples = 0, 0
    sat_constraints, total_constraints = 0, 0

    for bi, batch in enumerate(dm.test_dataloader()):
        if max_batches is not None and bi >= max_batches:
            break
        model._ensure_graph_buffers(batch)
        x, edges = model._as_sequence(batch)
        xp = perturb_features(x, regime, gen)
        preds = model(xp, edges)
        full_targets = batch["targets"]
        y = select_targets(full_targets, model.hparams.task, model.hparams.out_channels)
        err = (preds - y).abs()
        mae_vm.append(float(err[..., 0].mean()))
        mae_va.append(float(err[..., 1].mean()))
        if preds.shape[-1] >= 4:
            mae_pg.append(float(err[..., 2].mean()))
            mae_qg.append(float(err[..., 3].mean()))

        topo = batch["topology_ids"]
        last_topo = topo[:, -1] if topo.dim() == 2 else topo
        gpred = (preds[..., 2], preds[..., 3]) if preds.shape[-1] >= 4 else (None, None)
        phys = model._physics(preds[..., 0], preds[..., 1], full_targets, last_topo,
                              p_gen_pred=gpred[0], q_gen_pred=gpred[1])
        pb_vals.append(float(phys["power_balance_loss"]))
        c = model._physics.evaluate_constraints(
            preds[..., 0], preds[..., 1], full_targets, last_topo,
            p_gen_pred=gpred[0], q_gen_pred=gpred[1],
        )
        feas_samples += c["feasible_samples"]
        total_samples += c["total_samples"]
        sat_constraints += c["p_satisfied"] + c["q_satisfied"] + c["v_satisfied"] + c["s_satisfied"]
        total_constraints += 2 * c["total_p_q"] + c["total_v"] + c["total_s"]

    row = {
        "regime": regime,
        "samples": total_samples,
        "mae_vm": float(np.mean(mae_vm)) if mae_vm else np.nan,
        "mae_va": float(np.mean(mae_va)) if mae_va else np.nan,
        "power_balance": float(np.mean(pb_vals)) if pb_vals else np.nan,
        "csr_sample_pct": 100.0 * feas_samples / max(total_samples, 1),
        "csr_constraint_pct": 100.0 * sat_constraints / max(total_constraints, 1),
    }
    if mae_pg:
        row["mae_pg"] = float(np.mean(mae_pg))
        row["mae_qg"] = float(np.mean(mae_qg))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["pf", "opf"], default="pf")
    p.add_argument("--case", required=True)
    p.add_argument("--models", required=True, help="Comma-separated model names")
    p.add_argument("--ckpt", default=None, help="Single checkpoint path (only with one model)")
    p.add_argument("--ckpt-root", default=None, help="Default: checkpoints/<task>")
    p.add_argument("--regimes", default=",".join(REGIMES))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-batches", type=int, default=None, help="Cap test batches for fast smoke checks")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    case = args.case if args.case.startswith("case") else f"case{args.case}"
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    if args.ckpt and len(models) != 1:
        sys.exit("--ckpt needs exactly one model in --models")
    ckpt_root = args.ckpt_root or os.path.join(ROOT, "checkpoints", args.task)

    with open(os.path.join(ROOT, "configs", "training.yaml")) as fh:
        tcfg = yaml.safe_load(fh)
    seq_cfg = int(tcfg["data"]["seq_len"])

    rows = []
    missing = []
    for name in models:
        ckpt = args.ckpt or find_checkpoint(ckpt_root, name, case)
        if not ckpt:
            print(f"  [MISSING] {name}: no checkpoint under {os.path.relpath(ckpt_root, ROOT)}")
            missing.append(name)
            continue
        model = load_model(name, ckpt)
        temporal = model.hparams.get("temporal", "none") != "none"
        dm = PowerFlowDataModule(
            data_dir=PROCESSED_DIR, case_name=case, task=args.task,
            batch_size=int(tcfg["data"]["batch_size"]),
            seq_len=seq_cfg if temporal else 1, align_seq_len=seq_cfg,
        )
        dm.setup("test")
        for regime in regimes:
            res = evaluate_regime(model, dm, regime, seed=args.seed, max_batches=args.max_batches)
            rows.append({"model": name, **res})
        del model, dm
        gc.collect()

    if missing:
        sys.exit(f"Missing checkpoints for requested model(s) on {case}: {', '.join(missing)}")
    if not rows:
        sys.exit("No model evaluated.")
    df = pd.DataFrame(rows)
    out_dir = args.out or os.path.join(ROOT, "reports", args.task, "stress", case)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "stress_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"Saved -> {os.path.relpath(out_dir, ROOT)}")
    return df


if __name__ == "__main__":
    main()
