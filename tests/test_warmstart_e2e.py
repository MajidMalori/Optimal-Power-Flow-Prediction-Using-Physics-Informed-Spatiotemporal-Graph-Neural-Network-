"""End-to-end run of scripts/benchmark_warmstart.py on case33: train a tiny
model for one epoch, then rebuild two test steps and solve them from every
start (PF and OPF, the OPF one also through the predict-then-repair route)."""
import os
import sys
from unittest.mock import patch

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _needs(task):
    prep = os.path.join(ROOT, "data", "prep", task, "case33", "normalization.json")
    raw = os.path.join(ROOT, "data", "raw", task, "case33", "case33_dataset_meta.json")
    if not (os.path.exists(prep) and os.path.exists(raw)):
        pytest.skip(f"case33 {task} data not generated")


def _train_tiny(task, tmp_path):
    import lightning as L
    import yaml
    from lightning.pytorch.callbacks import ModelCheckpoint
    from scripts.train import PROCESSED_DIR, build_model
    from src.models import PowerFlowDataModule

    with open(os.path.join(ROOT, "configs", "training.yaml")) as fh:
        cfg = yaml.safe_load(fh)
    cfg["data"].update(case_name="case33", task=task)
    cfg["model"] = {**cfg["model"], "name": "PIGCN", "hidden": 16, "num_layers": 2}
    L.seed_everything(0, verbose=False)
    dm = PowerFlowDataModule(PROCESSED_DIR, "case33", batch_size=16, seq_len=1, task=task,
                             align_seq_len=cfg["data"]["seq_len"])
    dm.setup("fit")
    model = build_model(cfg, num_nodes=int(dm.ybus_base.shape[0]), in_channels=int(dm.meta.get("num_features", 11)))
    ckpt = ModelCheckpoint(dirpath=str(tmp_path), monitor="val_data_loss", mode="min", save_top_k=1)
    trainer = L.Trainer(max_epochs=1, logger=False, callbacks=[ckpt], enable_progress_bar=False,
                        enable_model_summary=False, num_sanity_val_steps=0, accelerator="cpu", devices=1)
    trainer.fit(model, datamodule=dm)
    return ckpt.best_model_path


@pytest.mark.parametrize("task", ["pf", "opf"])
def test_warmstart_benchmark_end_to_end(task, tmp_path):
    _needs(task)
    from scripts import benchmark_warmstart

    ckpt = _train_tiny(task, tmp_path / "ckpt")
    out = tmp_path / "report"
    argv = ["benchmark_warmstart.py", "--task", task, "--case", "case33", "--models", "PIGCN",
            "--ckpt", ckpt, "--samples", "2", "--trials", "1", "--out", str(out)]
    with patch.object(sys, "argv", argv):
        summary = benchmark_warmstart.main()

    assert (out / "samples.csv").exists() and (out / "summary.csv").exists()
    inits = set(summary.init)
    expected = {"flat", "dc", "learned"} if task == "pf" else {"flat", "pf", "dcopf", "learned", "repair"}
    assert expected <= inits
    # The cold start must solve the rebuilt network.
    assert summary.loc[summary.init == "flat", "converged_pct"].iloc[0] == 100.0
    if task == "pf":
        # Every start that converges reaches the labelled solution.
        assert summary.solution_err_vm_max.max() < 1e-3
