"""
Quick, statistically honest model comparison for development work.

For one case and task it

1. runs an **overfit check**: every model must drive the data loss on a single
   batch far below its start; one that cannot has a bug or cannot represent the mapping;
2. trains every model with several **seeds** (no W&B, no plots, checkpoint
   chosen on ``val_data_loss`` like ``train.py``);
3. scores all of them on the **same test samples**, next to two trivial
   **baselines** (flat start and per-bus training mean);
4. reports mean +/- std and a 95 % confidence interval over seeds, plus a
   *skill score* ``1 - MAE / MAE(per-bus mean)`` (> 0 means better than the
   trivial guess);
5. with ``--shift``, also scores every trained model on the unseen-topology
   test set from ``scripts/generate_topology_shift.py`` (same scenarios,
   topologies never seen in training).

A difference between two models that is smaller than their confidence
intervals is noise, not a result.

Usage:
    python scripts/quick_compare.py --task pf --case 33
    python scripts/quick_compare.py --task opf --case 33 --models PIGCN,MLP --seeds 0,1,2,3,4 --epochs 40
    python scripts/quick_compare.py --task pf --case 33 --overfit-only
    python scripts/quick_compare.py --task pf --case 57 --models PIResnetGCLSTM,MLP --shift
    python scripts/quick_compare.py --task pf --case 57 --models PIGCN,DynamicGCN \
        --set physics_loss.physics_warmup_epochs=10 --tag warmup

Outputs: reports/<task>/quick_compare/<case>/{runs.csv, summary.csv, overfit.csv[, shift_summary.csv]};
with --keep-ckpt the best checkpoints stay in checkpoints/<task>/qc_<case>[_<tag>]/s<seed>/<model>_<case>/.
"""
import argparse
import contextlib
import copy
import gc
import math
import os
import sys
import tempfile
import time
import warnings

warnings.filterwarnings("ignore")
os.environ["LIGHTNING_PYTORCH_DISABLE_TIP"] = "1"

import logging

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint

logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("lightning.fabric").setLevel(logging.ERROR)

from scripts.train import MODEL_REGISTRY, PROCESSED_DIR, PROJECT_ROOT, build_model, uses_sequences  # noqa: E402
from src.models import PowerFlowDataModule  # noqa: E402
from src.models.base import select_targets  # noqa: E402

METRICS = ("mae_vm", "mae_va", "mae_pg", "mae_qg")
# Two-sided 95 % Student-t quantiles for n - 1 degrees of freedom.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


SHIFT_DIR = "topology_shift"


def make_dm(config, case, model_name, shift=False):
    seq = config["data"]["seq_len"] if uses_sequences(model_name, config) else 1
    if shift:   # test-only dataset in data/prep/<task>/<case>/topology_shift
        dm = PowerFlowDataModule(os.path.join(PROCESSED_DIR, config["data"]["task"], case), SHIFT_DIR,
                                 batch_size=config["data"]["batch_size"], seq_len=seq, task=None,
                                 align_seq_len=config["data"]["seq_len"])
        dm.setup("test")
        return dm
    dm = PowerFlowDataModule(PROCESSED_DIR, case, batch_size=config["data"]["batch_size"], seq_len=seq,
                             task=config["data"]["task"], align_seq_len=config["data"]["seq_len"])
    dm.setup(None)
    return dm


def shift_available(config, case):
    return os.path.exists(os.path.join(PROCESSED_DIR, config["data"]["task"], case, SHIFT_DIR, "normalization.json"))


def run_config(config, case, model_name):
    cfg = copy.deepcopy(config)
    cfg["data"]["case_name"] = case
    cfg["model"]["name"] = model_name
    return cfg


# --------------------------------------------------------------- baselines
def baselines(config, case, shift=False):
    """MAE of two trivial predictors on the common test samples (or on the
    unseen-topology set); the per-bus mean always comes from the training data."""
    task = config["data"]["task"]
    out_ch = 4 if task == "opf" else 2
    dm = make_dm(config, case, "StandardGCN")          # spatial, aligned to seq_len
    ytr = torch.cat([select_targets(b["targets"], task, out_ch) for b in dm.train_dataloader()])
    test_dm = make_dm(config, case, "StandardGCN", shift=True) if shift else dm
    yte = torch.cat([select_targets(b["targets"], task, out_ch) for b in test_dm.test_dataloader()])
    mean = ytr.mean(0, keepdim=True)
    flat = torch.zeros_like(yte)                       # |V| = 1 p.u. (stored as 0), angle 0, no dispatch
    rows = {}
    for name, pred in (("baseline_flat", flat), ("baseline_mean", mean.expand_as(yte))):
        err = (pred - yte).abs()
        rows[name] = {m: float(err[..., i].mean()) for i, m in enumerate(METRICS[:out_ch])}
    return rows, len(yte)


# ------------------------------------------------------------ overfit check
def overfit_check(config, case, model_name, steps=500, lr=3e-3):
    cfg = run_config(config, case, model_name)
    L.seed_everything(0, verbose=False)
    dm = make_dm(cfg, case, model_name)
    model = build_model(cfg, num_nodes=int(dm.ybus_base.shape[0]), in_channels=int(dm.meta.get("num_features", 11)))
    batch = next(iter(dm.train_dataloader()))
    model._ensure_graph_buffers(batch)
    x, edges = model._as_sequence(batch)
    y = select_targets(batch["targets"], model.hparams.task, model.hparams.out_channels)
    if model._per_bus():
        model.set_target_stats(y)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    first = None
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x, edges), y)
        loss.backward()
        opt.step()
        first = float(loss) if first is None else first
    final = float(loss)
    ratio = final / max(first, 1e-12)
    return {"model": model_name, "initial_mse": first, "final_mse": final, "ratio": ratio,
            # < 10 % of the starting loss: the model can learn. Much higher means a
            # bug or a model that cannot represent the mapping (e.g. too few
            # message-passing layers, or inputs that do not identify the answer).
            "passed": bool(final < 1e-5 or ratio < 0.10)}


# ------------------------------------------------------------ one training
def train_once(config, case, model_name, seed, epochs, workdir, shift=False):
    cfg = run_config(config, case, model_name)
    L.seed_everything(seed, verbose=False)
    dm = make_dm(cfg, case, model_name)
    model = build_model(cfg, num_nodes=int(dm.ybus_base.shape[0]), in_channels=int(dm.meta.get("num_features", 11)))
    # <workdir>/s<seed>/<model>_<case>/: the layout benchmark_warmstart.py,
    # evaluate.py and analyze_uncertainty.py search (--ckpt-root .../s<seed>).
    ckpt = ModelCheckpoint(dirpath=os.path.join(workdir, f"s{seed}", f"{model_name}_{case}"), monitor="val_data_loss",
                           mode="min", save_top_k=1)
    trainer = L.Trainer(max_epochs=epochs, logger=False, callbacks=[ckpt], enable_progress_bar=False,
                        enable_model_summary=False, num_sanity_val_steps=0, accelerator="auto", devices=1,
                        deterministic=False)
    t0 = time.time()
    trainer.fit(model, datamodule=dm)
    res = trainer.test(model, datamodule=dm, ckpt_path="best", verbose=False)[0]
    row = {"model": model_name, "seed": seed, "epochs_run": trainer.current_epoch,
           "train_s": round(time.time() - t0, 1),
           "n_params": sum(p.numel() for p in model.parameters()),
           "ckpt": ckpt.best_model_path}
    for k, v in res.items():
        row[k.replace("test_", "")] = float(v)
    if shift:
        # The best checkpoint is loaded now. Rebuild the physics terms from the
        # unseen topologies' Ybus (the learned edge weights are kept).
        sdm = make_dm(cfg, case, model_name, shift=True)
        model._physics = None
        res = trainer.test(model, dataloaders=sdm.test_dataloader(), verbose=False)[0]
        for k, v in res.items():
            row[k.replace("test_", "shift_")] = float(v)
        del sdm
    del trainer, model, dm
    gc.collect()
    return row


def ci95(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 2:
        return float(v.mean()), float("nan"), float("nan")
    sd = v.std(ddof=1)
    half = _T95.get(n - 1, 1.96) * sd / math.sqrt(n)
    return float(v.mean()), float(sd), float(half)


def summarise(runs, models, base, prefix, path, title):
    """Mean +/- 95 % CI per model for the metrics with ``prefix``, skill against
    the per-bus-mean baseline, printed and saved to ``path``."""
    metric_cols = [c for c in METRICS if prefix + c in runs] + \
                  [c for c in ("power_balance", "voltage_limit", "branch_capacity", "csr_sample", "csr_constraint") if prefix + c in runs]
    summary = []
    for m in models:
        sub = runs[runs.model == m]
        row = {"model": m, "n_seeds": len(sub), "params": int(sub.n_params.iloc[0]) if len(sub) else 0}
        row["train_s"] = float(sub.train_s.mean()) if len(sub) else float("nan")
        for c in metric_cols:
            mean, sd, half = ci95(sub[prefix + c])
            row[c] = mean
            row[f"{c}_sd"] = sd
            row[f"{c}_ci95"] = half
        for c in METRICS:
            if c in row and c in base["baseline_mean"]:
                row[f"skill_{c}"] = 1.0 - row[c] / base["baseline_mean"][c]
        summary.append(row)
    for name, b in base.items():
        summary.append({"model": name, "n_seeds": 0, "params": 0, **b})
    summary = pd.DataFrame(summary)
    summary.to_csv(path, index=False)

    print("\n" + title)
    show = ["model", "params"]
    for c in metric_cols:
        summary[f"{c} (±CI)"] = summary.apply(
            lambda r: f"{r[c]:.4f} ± {r[c + '_ci95']:.4f}" if pd.notna(r.get(c + "_ci95")) else
            (f"{r[c]:.4f}" if pd.notna(r.get(c)) else "-"), axis=1)
        show.append(f"{c} (±CI)")
    show += [c for c in summary if c.startswith("skill_")]
    print(summary[show].to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["pf", "opf"], default="pf")
    p.add_argument("--case", default="33")
    p.add_argument("--models", default="all", help="Comma list or 'all' (presets)")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--config", default=os.path.join(PROJECT_ROOT, "configs", "training.yaml"))
    p.add_argument("--overfit-only", action="store_true")
    p.add_argument("--skip-overfit", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="Override a config value, e.g. --set physics_loss.physics_warmup_epochs=10 (repeatable)")
    p.add_argument("--tag", default="", help="Suffix for the output folder, to keep variants apart")
    p.add_argument("--keep-ckpt", action="store_true",
                   help="Keep the best checkpoint of every model and seed under checkpoints/<task>/qc_<case>[_<tag>]/s<seed>/")
    p.add_argument("--shift", action="store_true",
                   help="Also test on unseen topologies (run scripts/generate_topology_shift.py first)")
    args = p.parse_args()

    case = args.case if args.case.startswith("case") else f"case{args.case}"
    with open(args.config) as fh:
        config = yaml.safe_load(fh)
    config["data"]["task"] = args.task
    for item in args.set:
        key, val = item.split("=", 1)
        sec, k = key.split(".", 1)
        if config.get(sec) is None:
            config[sec] = {}
        config[sec][k] = yaml.safe_load(val)
    models = ([m for m in MODEL_REGISTRY if m != "GridModel"] if args.models == "all"
              else [m.strip() for m in args.models.split(",")])
    seeds = [int(s) for s in args.seeds.split(",")]
    out_dir = os.path.join(PROJECT_ROOT, "reports", args.task, "quick_compare", case + (f"_{args.tag}" if args.tag else ""))
    os.makedirs(out_dir, exist_ok=True)
    pd.set_option("display.width", 200)

    print(f"Quick compare | task={args.task} case={case} | models={len(models)} seeds={seeds} epochs={args.epochs}"
          + (f" | overrides: {args.set}" if args.set else ""))

    if not args.skip_overfit:
        print("\n[1] Overfit check (one batch, 500 steps): loss should fall below 10 % of its start")
        of = pd.DataFrame([overfit_check(config, case, m) for m in models])
        of.to_csv(os.path.join(out_dir, "overfit.csv"), index=False)
        print(of.to_string(index=False, float_format=lambda v: f"{v:.2e}"))
        bad = of[~of.passed].model.tolist()
        print("  -> all passed" if not bad else f"  -> CHECK: {bad} cannot fit one batch (bug, missing inputs, or too small a receptive field)")
        if args.overfit_only:
            return

    if args.shift and not shift_available(config, case):
        sys.exit(f"No unseen-topology set for {args.task}/{case}: run "
                 f"python scripts/generate_topology_shift.py --task {args.task} --case {case.replace('case', '')}")
    base, n_test = baselines(config, case)
    print(f"\n[2] Baselines on the common test set ({n_test} samples)")
    for name, row in base.items():
        print(f"  {name:14s} " + "  ".join(f"{k}={v:.4f}" for k, v in row.items()))
    if args.shift:
        base_shift, n_shift = baselines(config, case, shift=True)
        print(f"    unseen topologies ({n_shift} samples)")
        for name, row in base_shift.items():
            print(f"  {name:14s} " + "  ".join(f"{k}={v:.4f}" for k, v in row.items()))

    print(f"\n[3] Training {len(models)} models x {len(seeds)} seeds, {args.epochs} epochs each")
    rows = []
    keep_dir = os.path.join(PROJECT_ROOT, "checkpoints", args.task,
                            "qc_" + case + (f"_{args.tag}" if args.tag else "")) if args.keep_ckpt else None
    with (contextlib.nullcontext(keep_dir) if keep_dir else tempfile.TemporaryDirectory()) as work:
        for m in models:
            for s in seeds:
                r = train_once(config, case, m, s, args.epochs, work, shift=args.shift)
                rows.append(r)
                print(f"  {m:15s} seed {s}: mae_vm={r.get('mae_vm', float('nan')):.4f} "
                      f"mae_va={r.get('mae_va', float('nan')):.4f} power_balance={r.get('power_balance', float('nan')):.2e} "
                      + (f"| unseen topologies: mae_vm={r.get('shift_mae_vm', float('nan')):.4f} "
                         f"mae_va={r.get('shift_mae_va', float('nan')):.4f} " if args.shift else "")
                      + f"({r['train_s']}s)")
    runs = pd.DataFrame(rows)
    if not keep_dir:
        runs = runs.drop(columns=["ckpt"])   # the temporary folder is gone
    runs.to_csv(os.path.join(out_dir, "runs.csv"), index=False)

    summarise(runs, models, base, "", os.path.join(out_dir, "summary.csv"),
              "[4] Summary: mean +/- 95% CI over seeds; skill > 0 means better than the per-bus mean")
    if args.shift:
        summarise(runs, models, base_shift, "shift_", os.path.join(out_dir, "shift_summary.csv"),
                  "[5] Unseen topologies: same models, test steps solved on topologies absent from training")
    print(f"\nSaved to {os.path.relpath(out_dir, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
