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
import pandapower as pp
from src.processing.topology import load_network
from src.visualization.plot_benchmarks import plot_benchmark_results

logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
logging.getLogger("pandapower").setLevel(logging.ERROR)
logging.getLogger("pypower").setLevel(logging.ERROR)

def get_latest_checkpoint(model_name, case_name, task="pf"):
    """Newest non-ablation checkpoint under checkpoints/<task>/**/<model>_<case>/ (falls
    back to the old checkpoints/**/ layout)."""
    for root in (os.path.join(PROJECT_ROOT, "checkpoints", task), os.path.join(PROJECT_ROOT, "checkpoints")):
        files = glob.glob(os.path.join(root, "**", f"{model_name}_{case_name}", "*.ckpt"), recursive=True)
        if files:
            non_abl = [f for f in files if "_abl_" not in f]
            if non_abl:
                files = non_abl
            return max(files, key=os.path.getmtime)
    return None


def _to_device(v, dev):
    if isinstance(v, torch.Tensor):
        return v.to(dev)
    if isinstance(v, list) and v:
        if isinstance(v[0], torch.Tensor):
            return [t.to(dev) for t in v]
        if isinstance(v[0], list):  # edge_index_seq: [batch][time]
            return [[t.to(dev) for t in inner] for inner in v]
    return v


def run_evaluation(model_name, case_name, ckpt_path, device, task="pf"):
    """Test-split metrics of one checkpoint. Errors are averaged over samples
    (not over batches), on the same test steps for spatial and temporal models."""
    from src.models.base import select_targets

    config_path = os.path.join(PROJECT_ROOT, "configs", "training.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    model = MODEL_REGISTRY[model_name].load_from_checkpoint(ckpt_path, map_location=device, strict=False)
    model.to(device)
    model.eval()
    hp = model.hparams
    task = hp.get("task", task)
    temporal = hp.get("temporal", "none") != "none"
    seq_cfg = int(config['data'].get("seq_len", 1))

    data_dir = os.path.join(PROJECT_ROOT, "data", "prep")
    dm = PowerFlowDataModule(
        data_dir=data_dir,
        case_name=case_name,
        batch_size=config['data'].get("batch_size", 32),
        seq_len=seq_cfg if temporal else 1,
        task=task,
        align_seq_len=seq_cfg,
    )
    dm.setup(stage="test")

    sums = {k: 0.0 for k in ("ae_vm", "ae_va", "se_vm", "se_va", "ae_pg", "ae_qg", "power_balance",
                             "voltage_limit", "branch_capacity")}
    counts = {k: 0 for k in ("p_satisfied", "q_satisfied", "v_satisfied", "s_satisfied", "total_p_q",
                             "total_s", "feasible_samples", "total_samples")}
    n, inference_times = 0, []

    with torch.no_grad():
        for batch in dm.test_dataloader():
            batch = {k: _to_device(v, device) for k, v in batch.items()}
            physics = model._get_physics_loss(batch)
            x, edges = model._as_sequence(batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            preds = model(x, edges)
            if device.type == "cuda":
                torch.cuda.synchronize()
            inference_times.append((time.perf_counter() - start) / x.size(0))

            targets = batch["targets"]
            y = select_targets(targets, hp.task, hp.out_channels)
            err = (preds - y).abs()
            bs = x.size(0)
            n += bs
            sums["ae_vm"] += err[..., 0].mean(-1).sum().item()
            sums["ae_va"] += err[..., 1].mean(-1).sum().item()
            sums["se_vm"] += (err[..., 0] ** 2).mean(-1).sum().item()
            sums["se_va"] += (err[..., 1] ** 2).mean(-1).sum().item()
            if preds.shape[-1] >= 4:
                sums["ae_pg"] += err[..., 2].mean(-1).sum().item()
                sums["ae_qg"] += err[..., 3].mean(-1).sum().item()

            topo = batch["topology_ids"]
            last_topo = topo[:, -1] if topo.dim() == 2 else topo
            gen = (preds[..., 2], preds[..., 3]) if preds.shape[-1] >= 4 else (None, None)
            phys = physics(preds[..., 0], preds[..., 1], targets, last_topo, p_gen_pred=gen[0], q_gen_pred=gen[1])
            for k in ("power_balance", "voltage_limit", "branch_capacity"):
                sums[k] += float(phys[f"{k}_loss"]) * bs
            res = physics.evaluate_constraints(preds[..., 0], preds[..., 1], targets, last_topo,
                                               p_gen_pred=gen[0], q_gen_pred=gen[1])
            for k in counts:
                counts[k] += int(res[k])

    out = {
        "case": case_name,
        "model": model_name,
        "task": task,
        "samples": n,
        "mae_vm": sums["ae_vm"] / n,
        "mae_va": sums["ae_va"] / n,
        "mse_vm": sums["se_vm"] / n,
        "mse_va": sums["se_va"] / n,
        "power_balance": sums["power_balance"] / n,
        "voltage_limit": sums["voltage_limit"] / n,
        "branch_capacity": sums["branch_capacity"] / n,
        "feasibility": counts["feasible_samples"] / max(1, counts["total_samples"]),
        "p_sat": counts["p_satisfied"] / max(1, counts["total_p_q"]),
        "q_sat": counts["q_satisfied"] / max(1, counts["total_p_q"]),
        "v_sat": counts["v_satisfied"] / max(1, counts["total_p_q"]),
        "s_sat": counts["s_satisfied"] / max(1, counts["total_s"]) if counts["total_s"] else 1.0,
        "avg_inf_ms": float(np.mean(inference_times)) * 1000,
    }
    if hp.out_channels >= 4:
        out["mae_pg"] = sums["ae_pg"] / n
        out["mae_qg"] = sums["ae_qg"] / n
    return out

def run_solver_benchmark(case_name, config):
    """Run classical solvers once per case for speed/accuracy reference."""
    net = load_network(case_name)
    eval_cfg = config.get("evaluation", {}).get("benchmark", {})
    configured_solvers = eval_cfg.get("solvers", ["nr", "iwamoto_nr", "gs", "bfsw"])
    solver_trials = eval_cfg.get("solver_trials", 3)
    
    is_radial = case_name == "case33"
    solvers = [s for s in configured_solvers if (s != "bfsw" or is_radial)]
    
    solver_speeds = {}
    solver_vm = {}
    solver_va = {}
    
    devnull = open(os.devnull, 'w')
    for alg in solvers:
        times = []
        vm_result, va_result = None, None
        try:  # untimed first run: numba compilation and pandapower caches
            old_stdout = sys.stdout
            sys.stdout = devnull
            pp.runpp(net, algorithm=alg)
        except Exception:
            pass
        finally:
            sys.stdout = old_stdout
        for _ in range(solver_trials):
            try:
                old_stdout = sys.stdout
                sys.stdout = devnull
                start = time.perf_counter()
                pp.runpp(net, algorithm=alg)
                end = time.perf_counter()
                sys.stdout = old_stdout
                times.append(end - start)
                vm_result = net.res_bus.vm_pu.values.copy()
                va_result = np.deg2rad(net.res_bus.va_degree.values.copy())
            except Exception:
                sys.stdout = old_stdout
        
        if times:
            solver_speeds[alg] = np.mean(times) * 1000  # ms
            solver_vm[alg] = vm_result
            solver_va[alg] = va_result
    devnull.close()
    
    solver_accuracy = {}
    if "nr" in solver_vm:
        nr_vm, nr_va = solver_vm["nr"], solver_va["nr"]
        for alg in solvers:
            if alg == "nr" or alg not in solver_vm: continue
            mae_vm = np.mean(np.abs(solver_vm[alg] - nr_vm))
            mae_va = np.mean(np.abs(solver_va[alg] - nr_va))
            solver_accuracy[alg] = {"mae_vm": mae_vm, "mae_va": mae_va}
            
    return solver_speeds, solver_accuracy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["pf", "opf"], default="pf")
    parser.add_argument("--case", type=str, default="case33")
    parser.add_argument("--model", type=str, default="all")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config_path = os.path.join(PROJECT_ROOT, "configs", "training.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if args.case.lower() == "all":
        cases = ["case33", "case57", "case118"]
    else:
        cases = [args.case if args.case.startswith("case") else f"case{args.case}"]

    explicit_models = args.model.lower() != "all"
    model_list = ([m for m in MODEL_REGISTRY if m != "GridModel"] if not explicit_models
                  else [m.strip() for m in args.model.split(",") if m.strip()])

    results = []
    failures = []
    
    for case in cases:
        print(f"\nEvaluation: {case}")
        print("-" * 40)
        
        # Reports go to reports/<task>/evaluation/<case>
        benchmark_dir = os.path.join(PROJECT_ROOT, "reports", args.task, "evaluation", case)
        if os.path.exists(benchmark_dir):
            shutil.rmtree(benchmark_dir)
        os.makedirs(benchmark_dir, exist_ok=True)
        
        csv_dir = os.path.join(benchmark_dir, "csv")
        os.makedirs(csv_dir, exist_ok=True)
        
        print(f"Running benchmarks for {case}...")
        solver_speeds, solver_accuracy = run_solver_benchmark(case, config)
        
        pbar = tqdm(model_list, desc=f"Evaluating {case}", leave=True, dynamic_ncols=True)
        
        for model_name in pbar:
            pbar.set_postfix_str(f"Processing {model_name}... ")
            ckpt = args.checkpoint if args.checkpoint else get_latest_checkpoint(model_name, case, args.task)
            if not ckpt:
                print(f"  [MISSING] {model_name} on {case}: no checkpoint found under checkpoints/{args.task}")
                if explicit_models:
                    failures.append((case, model_name, "checkpoint not found"))
                continue
            try:
                res = run_evaluation(model_name, case, ckpt, device, args.task)
                res["solver_speeds"] = solver_speeds
                res["solver_accuracy"] = solver_accuracy
                # Calculate speedup vs NR
                nr_ms = solver_speeds.get("nr", 1.0)
                res["speedup"] = nr_ms / res["avg_inf_ms"]
                
                results.append(res)
            except Exception as e:
                print(f"  [ERROR] {model_name}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
                failures.append((case, model_name, f"{type(e).__name__}: {e}"))
            finally:
                gc.collect()
                
        # Final Tabular Summary Report for the current case
        case_res = [r for r in results if r['case'] == case]
        if case_res:
            # Solver speed reference table
            first = case_res[0]
            solver_names = {"nr": "Newton-Raphson", "iwamoto_nr": "NR+Iwamoto", "gs": "Gauss-Seidel", "bfsw": "Backward/Fwd"}
            
            print("\n" + "="*80)
            print("SOLVER SPEED REFERENCE")
            print("="*80)
            for alg, ms in first['solver_speeds'].items():
                print(f"  {solver_names.get(alg, alg):<20}: {ms:8.3f} ms/sample")
            print("")
            
            # GNN Benchmark Table
            # Model Performance Comparison
            print("\nModel Performance Comparison")
            print("-" * 30)
            
            # Build header with per-solver speedups
            solver_keys = list(first['solver_speeds'].keys())
            solver_hdrs = [f"vs {solver_names.get(s, s)[:6]}" for s in solver_keys]
            
            header = f"{'Model':<18} | {'MAE vm/va':<15} | {'MSE vm/va':<15} | {'PQ/V/S Sat %':<15}"
            for sh in solver_hdrs:
                header += f" | {sh:<8}"
            print(header)
            print("-" * len(header))
            
            for res in case_res:
                row = f"{res['model']:<18} | "
                # Compact metrics to fit more
                row += f"{res['mae_vm']:.3f}/{res['mae_va']:.3f} | "
                row += f"{res['mse_vm']:.2e}/{res['mse_va']:.2e} | "
                
                avg_pq = (res['p_sat'] + res['q_sat']) / 2.0
                row += f"{avg_pq*100:4.1f}/{res['v_sat']*100:4.1f}/{res['s_sat']*100:4.1f} | "
                
                for alg in solver_keys:
                    spd_ms = res['solver_speeds'].get(alg, 1.0)
                    sp = spd_ms / res['avg_inf_ms']
                    row += f" {sp:7.1f}x |"
                print(row)
            
            # Solver accuracy vs NR (if available)
            if first.get('solver_accuracy'):
                print("\n" + "="*80)
                print("SOLVER ACCURACY vs NR GROUND TRUTH")
                print("="*80)
                header2 = f"{'Solver':<20} | {'MAE VM (p.u.)':<14} | {'MAE VA (rad)':<14}"
                print(header2)
                print("-" * len(header2))
                for alg, acc in first['solver_accuracy'].items():
                    print(f"{solver_names.get(alg, alg):<20} | {acc['mae_vm']:14.10f} | {acc['mae_va']:14.10f}")
                # Add GNN models for comparison
                for res in case_res:
                    print(f"{res['model']:<20} | {res['mae_vm']:14.10f} | {res['mae_va']:14.10f}")
            
            # Save to CSV
            import pandas as pd
            
            # 1. GNN Benchmark Summary CSV
            gnn_summary_data = []
            for res in case_res:
                row_data = {
                    "Model": res['model'],
                    "MAE_VM": res['mae_vm'],
                    "MAE_VA": res['mae_va'],
                    "MSE_VM": res['mse_vm'],
                    "MSE_VA": res['mse_va'],
                    "P_Sat_pct": res['p_sat'] * 100,
                    "Q_Sat_pct": res['q_sat'] * 100,
                    "V_Sat_pct": res['v_sat'] * 100,
                    "S_Sat_pct": res['s_sat'] * 100,
                    "Feasible_pct": res['feasibility'] * 100,
                    "Power_balance": res['power_balance'],
                    "MAE_PG": res.get('mae_pg', np.nan),
                    "MAE_QG": res.get('mae_qg', np.nan),
                    "Samples": res['samples'],
                    "Avg_Inf_ms": res['avg_inf_ms']
                }
                for alg in solver_keys:
                    spd_ms = res['solver_speeds'].get(alg, 1.0)
                    sp = spd_ms / res['avg_inf_ms']
                    row_data[f"Speedup_vs_{alg}"] = sp
                gnn_summary_data.append(row_data)
            
            df_gnn = pd.DataFrame(gnn_summary_data)
            df_gnn.to_csv(os.path.join(csv_dir, f"{case}_gnn_benchmark.csv"), index=False)
            
            # 2. Solver Accuracy CSV
            if first.get('solver_accuracy'):
                acc_data = []
                for alg, acc in first['solver_accuracy'].items():
                    acc_data.append({
                        "Solver_or_Model": solver_names.get(alg, alg),
                        "Type": "Classical Solver",
                        "MAE_VM": acc['mae_vm'],
                        "MAE_VA": acc['mae_va']
                    })
                for res in case_res:
                    acc_data.append({
                        "Solver_or_Model": res['model'],
                        "Type": "GNN",
                        "MAE_VM": res['mae_vm'],
                        "MAE_VA": res['mae_va']
                    })
                df_acc = pd.DataFrame(acc_data)
                df_acc.to_csv(os.path.join(csv_dir, f"{case}_solver_accuracy.csv"), index=False)
            
            # Plotting
            plot_benchmark_results(case_res, case, benchmark_dir)

    if failures:
        print("\nEVALUATION FAILURES / MISSING MODELS:")
        for c, m, err in failures:
            print(f"  - {c} / {m}: {err}")
        sys.exit(1)

if __name__ == "__main__":
    main()
