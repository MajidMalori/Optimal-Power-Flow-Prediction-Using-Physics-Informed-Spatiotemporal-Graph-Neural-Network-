#!/usr/bin/env python3
import os
import sys
import shutil
import warnings

# Absolute silence for environment warnings
os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_CONSOLE"] = "off"
os.environ["LIGHTNING_PYTORCH_DISABLE_TIP"] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"

warnings.filterwarnings("ignore") # Global ignore for all warnings
if not sys.warnoptions:
    import warnings
    warnings.simplefilter("ignore")

import gc
import time
import glob
import traceback
import torch
import yaml
import argparse
import numpy as np
import logging
import warnings
from tqdm import tqdm

# Silence font-related warnings before they trigger
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*findfont: Generic family.*")
warnings.filterwarnings("ignore", message=".*findfont: Font family.*")

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.models import PowerFlowDataModule, get_model_registry

MODEL_REGISTRY = get_model_registry()
from src.constants import TargetIndices
from src.visualization.plot_uncertainty import plot_spatial_comparison_grid, plot_temporal_comparison_curves

logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

def get_latest_checkpoint(model_name, case_name, task="pf"):
    for root in (os.path.join(PROJECT_ROOT, "checkpoints", task), os.path.join(PROJECT_ROOT, "checkpoints")):
        files = glob.glob(os.path.join(root, "**", f"{model_name}_{case_name}", "*.ckpt"), recursive=True)
        if files:
            non_abl = [f for f in files if "_abl_" not in f]
            if non_abl:
                files = non_abl
            return max(files, key=os.path.getmtime)
    return None

def run_uncertainty_analysis(model_name, case_name, ckpt_path, device, num_tta=10, task="pf"):
    # 1. Load Data
    config_path = os.path.join(PROJECT_ROOT, "configs", "training.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 2. Load Model (its hyperparameters decide task and window length)
    ModelClass = MODEL_REGISTRY[model_name]
    model = ModelClass.load_from_checkpoint(ckpt_path, map_location=device, strict=False)
    model.to(device)
    model.eval()
    temporal = model.hparams.get("temporal", "none") != "none"
    seq_cfg = int(config['data'].get("seq_len", 1))

    data_dir = os.path.join(PROJECT_ROOT, "data", "prep")
    dm = PowerFlowDataModule(
        data_dir=data_dir,
        case_name=case_name,
        batch_size=config['data'].get("batch_size", 32),
        seq_len=seq_cfg if temporal else 1,
        task=model.hparams.get("task", task),
        align_seq_len=seq_cfg,
    )
    dm.setup(stage="test")
    test_loader = dm.test_dataloader()

    # Store predictions, targets, and renewable fractions for uncertainty analysis
    all_preds = []
    all_targets = []

    # 3. Evaluation Loop
    with torch.no_grad():
        for batch in test_loader:
            # Move batch to device (handle tensor, list-of-tensors, list-of-lists-of-tensors)
            def _to_device(v, dev):
                if isinstance(v, torch.Tensor):
                    return v.to(dev)
                if isinstance(v, list) and v:
                    if isinstance(v[0], torch.Tensor):
                        return [t.to(dev) for t in v]
                    if isinstance(v[0], list):  # e.g. edge_index_seq: [batch][time]
                        return [[t.to(dev) for t in inner] for inner in v]
                return v
            batch = {k: _to_device(v, device) for k, v in batch.items()}
            
            model._ensure_graph_buffers(batch)
            targets = batch["targets"]
            x, edge_index = model._as_sequence(batch)

            # --- TTA Parameters ---
            unc_cfg = config.get("evaluation", {}).get("uncertainty", {})
            noise_scale = unc_cfg.get("tta_noise_scale", 0.05)
            noise_features_names = unc_cfg.get("noise_features", ["P_LOAD", "Q_LOAD", "P_REN", "Q_REN"])
            
            from src.constants import FeatureIndices
            input_indices = [getattr(FeatureIndices, name) for name in noise_features_names]
            
            # --- TTA Loop ---
            tta_preds = []
            
            for _ in range(num_tta):
                # Apply proportional noise to all target features
                noise_std = torch.abs(x) * noise_scale + 0.001
                noise = torch.randn_like(x) * noise_std
                
                # Apply noise to specific inputs
                mask = torch.zeros_like(x)
                mask[..., input_indices] = 1.0
                x_perturbed = x + (noise * mask)
                
                # Forward pass
                p = model(x_perturbed, edge_index)
                tta_preds.append(p[..., :2])  # |V| and theta (OPF models also predict Pg, Qg)
            
            tta_preds = torch.stack(tta_preds) # [M, B, N, 2]
            
            # Predictive Uncertainty (Model Doubt)
            # Standard deviation across TTA samples is computed
            preds_std = tta_preds.std(dim=0) # [B, N, 2]
            # Combined uncertainty: RMS of VM and VA standard deviations
            uncertainty_metric = torch.sqrt(torch.mean(preds_std**2, dim=-1)) # [B, N]

            from src.constants import TargetIndices
            targets_vm_va = targets[..., TargetIndices.VM:TargetIndices.VA+1]

            # Store for uncertainty analysis
            # Save the TTA-based uncertainty metric
            all_preds.append(uncertainty_metric.cpu().numpy())
            all_targets.append(targets_vm_va.cpu().numpy()) # Keep for shape matching if needed

    # Uncertainty Post-processing
    preds_np = np.concatenate(all_preds, axis=0) # (N, nodes)
    targets_np = np.concatenate(all_targets, axis=0) # (N, nodes, 2)
    
    # Renewable fraction of every prediction, from the test split's segment ids
    # (the old code assumed 6 equally sized fractions).
    ds = dm.test_dataset
    rows = (ds.index + (dm.seq_len - 1)).numpy() if dm.seq_len > 1 else ds.index.numpy()
    seg_path = os.path.join(dm.data_dir, "test_segment_ids.pt")
    seg = torch.load(seg_path, weights_only=True).numpy()[rows] if os.path.exists(seg_path) else np.zeros(len(rows), int)
    unique_fractions = dm.meta.get("fractions", [0.0])

    uncertainty_results = {}
    for i, frac in enumerate(unique_fractions):
        sel = seg == i
        if not sel.any():
            continue
        # TTA-based uncertainty is already in all_preds
        uncertainty = preds_np[sel] # (M, nodes)

        # Spatial: Average uncertainty per node
        spatial_unc = np.mean(uncertainty, axis=0)
        
        # Temporal: Average uncertainty per timestep
        temporal_unc = np.mean(uncertainty, axis=1)
        
        # Map temporal values to 24 hours if possible
        # Compute mean across days assuming 96 steps per day
        steps_per_day = 96
        m_samples = len(temporal_unc)
        
        if m_samples >= steps_per_day:
            n_days = m_samples // steps_per_day
            daily_data = temporal_unc[:n_days*steps_per_day].reshape(n_days, steps_per_day)
            t_mean = np.mean(daily_data, axis=0)
            t_std = np.std(daily_data, axis=0)
        else:
            t_mean = temporal_unc
            t_std = np.zeros_like(t_mean)
        
        uncertainty_results[frac] = {
            'spatial': spatial_unc,
            'mean_spatial': np.mean(spatial_unc),
            'temporal_mean': t_mean,
            'temporal_std': t_std
        }

    return {
        "case": case_name,
        "model": model_name,
        "uncertainty": uncertainty_results
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["pf", "opf"], default="pf")
    parser.add_argument("--case", type=str, default="case33")
    parser.add_argument("--model", type=str, default="all")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--tta_samples", type=int, default=None,
                        help="Number of TTA draws (default: evaluation.uncertainty.num_tta_samples in configs/training.yaml)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config_path = os.path.join(PROJECT_ROOT, "configs", "training.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    tta_samples = (args.tta_samples if args.tta_samples is not None
                   else int(config.get("evaluation", {}).get("uncertainty", {}).get("num_tta_samples", 10)))

    if args.case.lower() == "all":
        cases = ["case33", "case57", "case118"]
    else:
        cases = [args.case if args.case.startswith("case") else f"case{args.case}"]

    explicit_models = args.model.lower() != "all"
    model_list = ([m for m in MODEL_REGISTRY if m != "GridModel"] if not explicit_models
                  else [m.strip() for m in args.model.split(",") if m.strip()])

    failures = []
    for case in cases:
        print(f"\nUncertainty Analysis: {case} (num_tta={tta_samples})")
        print("-" * 40)
        
        # Reports go to reports/<task>/uncertainty/<case>
        uncertainty_dir = os.path.join(PROJECT_ROOT, "reports", args.task, "uncertainty", case)
        if os.path.exists(uncertainty_dir):
            shutil.rmtree(uncertainty_dir)
        os.makedirs(uncertainty_dir, exist_ok=True)
        
        csv_dir = os.path.join(uncertainty_dir, "csv")
        os.makedirs(csv_dir, exist_ok=True)
        
        all_results = []
        
        pbar = tqdm(model_list, desc=f"Analyzing {case}", leave=True, dynamic_ncols=True)
        
        for model_name in pbar:
            pbar.set_postfix_str(f"Processing {model_name}... ")
            ckpt = args.checkpoint if args.checkpoint else get_latest_checkpoint(model_name, case, args.task)
            if not ckpt:
                print(f"  [MISSING] {model_name} on {case}: no checkpoint found under checkpoints/{args.task}")
                if explicit_models:
                    failures.append((case, model_name, "checkpoint not found"))
                continue
            try:
                res = run_uncertainty_analysis(model_name, case, ckpt, device, num_tta=tta_samples, task=args.task)
                all_results.append(res)
                
                # Immediate Uncertainty Plotting
                if 'uncertainty' in res and res['uncertainty']:
                    spatial_path = os.path.join(uncertainty_dir, f"uncertainty_spatial_{model_name}.png")
                    plot_spatial_comparison_grid(res['uncertainty'], case, spatial_path, model_name)
                    temporal_path = os.path.join(uncertainty_dir, f"uncertainty_temporal_{model_name}.png")
                    plot_temporal_comparison_curves(res['uncertainty'], case, temporal_path, model_name)
                    
            except Exception as e:
                print(f"  [ERROR] {model_name}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
                failures.append((case, model_name, f"{type(e).__name__}: {e}"))
            finally:
                gc.collect()
                
        # Final Tabular Summary report
        if all_results:
            fractions = sorted(all_results[0]['uncertainty'].keys())
            frac_labels = [f"{int(f*100)}%" for f in fractions]
            
            print("\n" + "="*80)
            print("SPATIAL UNCERTAINTY SUMMARY (Mean Node Standard Deviation in p.u.)")
            print("="*80)
            header = f"{'Model':<20} | " + " | ".join([f"{l:>8}" for l in frac_labels])
            for res in all_results:
                row = f"{res['model']:<20} | "
                row += " | ".join([f"{res['uncertainty'][f]['mean_spatial']:8.6f}" for f in fractions])
                print(row)
                
            print("\n" + "="*80)
            print("TEMPORAL UNCERTAINTY SUMMARY (Mean Temporal StdDev in p.u.)")
            print("="*80)
            header = f"{'Model':<20} | " + " | ".join([f"{l:>8}" for l in frac_labels])
            print(header)
            print("-" * len(header))
            
            for res in all_results:
                row = f"{res['model']:<20} | "
                # temporal_mean holds the actual mean TTA uncertainty per hour
                row += " | ".join([f"{np.mean(res['uncertainty'][f]['temporal_mean']):8.6f}" for f in fractions])
                print(row)
            
            # Save to CSV
            import pandas as pd
            
            spatial_data = []
            temporal_data = []
            
            for res in all_results:
                row_sp = {"Model": res['model']}
                row_tmp = {"Model": res['model']}
                
                for f in fractions:
                    label = f"{int(f*100)}%"
                    row_sp[label] = res['uncertainty'][f]['mean_spatial']
                    row_tmp[label] = np.mean(res['uncertainty'][f]['temporal_mean'])
                
                spatial_data.append(row_sp)
                temporal_data.append(row_tmp)
                
            df_sp = pd.DataFrame(spatial_data)
            df_sp.to_csv(os.path.join(csv_dir, f"{case}_spatial_uncertainty.csv"), index=False)
            
            df_tmp = pd.DataFrame(temporal_data)
            df_tmp.to_csv(os.path.join(csv_dir, f"{case}_temporal_uncertainty.csv"), index=False)
            print("")

    if failures:
        print("\nUNCERTAINTY FAILURES / MISSING MODELS:")
        for c, m, err in failures:
            print(f"  - {c} / {m}: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
