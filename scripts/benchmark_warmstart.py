"""
Warm-start and predict-then-repair benchmark on the regular test split.

For one task and case, every trained model predicts the test set. A sample of
test steps is then rebuilt as a pandapower network from the cached scenarios
with the dataset's own labeller, so the network is exactly the one that was
labelled (the rebuilt solution is checked against the stored label and
samples that do not reproduce it are dropped and counted).

PF  (Newton-Raphson power flow)
    NR is started from ``flat`` (|V| = 1, theta = 0), ``dc`` (DC power-flow
    angles) and ``learned`` (the model's |V| and theta). Reported: convergence,
    iterations, wall time, and the distance of the converged solution from the
    label (all starts must reach the same solution).

OPF (pandapower AC OPF, interior point)
    The OPF is started from ``flat`` (pandapower default, middle of the
    bounds), ``pf`` (power flow of the set-points), ``dcopf`` (DC-OPF
    solution) and ``learned`` (predicted |V|, theta, Pg, Qg). Reported:
    convergence, iterations, time and cost against the labelled optimum.

    ``repair`` is the predict-then-repair route without any OPF: the predicted
    dispatch and voltages become set-points of one Newton-Raphson power flow.
    Reported: convergence, feasibility (bus voltage, branch loading, generator
    P/Q limits), the optimality gap against the labelled cost, and time.

Cost gaps are relative to the labelled optimum of the step, with the
denominator floored at 5 % of the mean test cost (at high renewable shares
the optimum can be close to zero). Speed-ups are ratios of median times against the cold start of the same
sample (``flat``); iteration counts do not depend on the machine.

Usage:
    python scripts/benchmark_warmstart.py --task pf --case 57
    python scripts/benchmark_warmstart.py --task opf --case 118 --models PIResnetGCLSTM,MLP --samples 100
    python scripts/benchmark_warmstart.py --task pf --case 33 --models PIGCN --ckpt path/to/best.ckpt

Checkpoints are taken from ``checkpoints/<task>/**/<model>_<case>/*.ckpt``
(newest file) unless ``--ckpt`` is given.
Outputs: reports/<task>/warmstart/<case>/{samples.csv, summary.csv}
"""
from __future__ import annotations

import argparse
import copy
import gc
import glob
import json
import logging
import os
import sys
import time
import warnings
from dataclasses import replace

warnings.filterwarnings("ignore")
os.environ.setdefault("LIGHTNING_PYTORCH_DISABLE_TIP", "1")

import numpy as np
import pandas as pd
import pandapower as pp
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.generate_data import get_scenarios, load_config as load_data_config  # noqa: E402
from scripts.preprocess_data import time_based_split  # noqa: E402
from src.benchmarks.opf_warmstart import solve_opf  # noqa: E402
from src.constants import TargetIndices  # noqa: E402
from src.models import PowerFlowDataModule, get_model_registry  # noqa: E402
from src.processing.cases import load_network  # noqa: E402
from src.processing.labelers import get_labeler, new_stats  # noqa: E402

logging.getLogger("pandapower").setLevel(logging.ERROR)
PROCESSED_DIR = os.path.join(ROOT, "data", "prep")
PF_INITS = ("flat", "dc", "learned")
OPF_INITS = ("flat", "pf", "dcopf", "learned")
# A rebuilt step must reproduce its stored label to this accuracy.
MATCH_TOL_VM, MATCH_TOL_VA = 1e-3, 1e-3


# ------------------------------------------------------------- models
def find_checkpoint(root: str, model: str, case: str) -> str | None:
    files = glob.glob(os.path.join(root, "**", f"{model}_{case}", "*.ckpt"), recursive=True)
    # When searching the top-level checkpoints/<task> root, ignore temporary ablation
    # checkpoints (qc_*_abl_*) so main benchmarks always use full trained models.
    if files and "_abl_" not in root:
        non_abl = [f for f in files if "_abl_" not in f]
        if non_abl:
            files = non_abl
    return max(files, key=os.path.getmtime) if files else None


def load_model(name: str, ckpt: str):
    model = get_model_registry()[name].load_from_checkpoint(ckpt, map_location="cpu", strict=False)
    return model.eval()


@torch.no_grad()
def predict_test(model, task: str, case: str, seq_len_cfg: int, s_base: float) -> tuple[np.ndarray, dict]:
    """Predictions for the test split in physical units, keyed by the index of
    the predicted step in the test arrays. Also returns the inference time per sample."""
    temporal = model.hparams.get("temporal", "none") != "none"
    seq = seq_len_cfg if temporal else 1
    dm = PowerFlowDataModule(PROCESSED_DIR, case, batch_size=64, seq_len=seq, task=task, align_seq_len=seq_len_cfg)
    dm.setup("test")
    ds = dm.test_dataset
    target_idx = (ds.index + (seq - 1)).numpy() if temporal else ds.index.numpy()
    preds, t_inf = [], 0.0
    for batch in dm.test_dataloader():
        model._ensure_graph_buffers(batch)
        x, edges = model._as_sequence(batch)
        t0 = time.perf_counter()
        preds.append(model(x, edges).cpu().numpy())
        t_inf += time.perf_counter() - t0
    p = np.concatenate(preds)
    out = {"vm": p[..., 0] + 1.0, "va_rad": p[..., 1].astype(float)}
    if p.shape[-1] >= 4:
        out["pg_mw"] = p[..., 2] * s_base
        out["qg_mvar"] = p[..., 3] * s_base
    out["infer_ms"] = 1e3 * t_inf / max(1, len(p))
    return target_idx, out


# ------------------------------------------------------- rebuild steps
def test_positions(prep_dir: str, T: int) -> tuple[np.ndarray, np.ndarray]:
    """(fraction index, time step) of every row of the test arrays."""
    seg = torch.load(os.path.join(prep_dir, "test_segment_ids.pt"), weights_only=True).numpy().astype(int)
    _, start = time_based_split(T)
    t = np.zeros(len(seg), int)
    for s in np.unique(seg):
        rows = np.where(seg == s)[0]
        t[rows] = start + np.arange(len(rows))
    return seg, t


def pin_to_label(net, target: np.ndarray, s_base: float) -> None:
    """Set the renewable P/Q and conventional P of every bus to the stored PF
    label and re-solve. The labeller draws the renewable Q with a random
    factor that depends on the whole history of the series, so replaying a
    single step only reproduces the label after this."""
    for et, cp, cq in (("sgen", TargetIndices.P_REN, TargetIndices.Q_REN), ("gen", TargetIndices.P_CONV, None)):
        tbl = net[et]
        for b in set(tbl.bus[tbl.in_service]):
            ids = tbl.index[(tbl.bus == b) & tbl.in_service]
            w = tbl.loc[ids, "p_mw"].clip(lower=0).values
            w = w / w.sum() if w.sum() > 0 else np.full(len(ids), 1.0 / len(ids))
            tbl.loc[ids, "p_mw"] = w * float(target[b, cp]) * s_base
            if cq is not None:
                tbl.loc[ids, "q_mvar"] = w * float(target[b, cq]) * s_base
    pp.runpp(net, algorithm="nr", init="results", calculate_voltage_angles=True,
             max_iteration=30, tolerance_mva=1e-8, numba=True)


def rebuild_steps(task: str, case: str, frac: float, T: int, steps: list[int], cfg: dict):
    """Yield ``(t, net, result)`` for every requested step that the labeller
    solves, with ``net`` a copy of the labelled network (solved state for PF,
    the OPF-ready network with its solution for OPF). The step before each
    requested one is replayed first so the labeller is never at t = 0."""
    base_net = load_network(case)
    scen, net, _ = get_scenarios(case, frac, T, cfg, base_net)
    order = sorted({max(0, s - 1) for s in steps} | set(steps))
    idx = np.array(order)
    sub = replace(scen, load_p_mw=scen.load_p_mw[idx], load_q_mvar=scen.load_q_mvar[idx],
                  ren_avail_mw=scen.ren_avail_mw[idx], hour=scen.hour[idx], day=scen.day[idx],
                  switch_closed=scen.switch_closed[idx], switch_opened=scen.switch_opened[idx])
    wanted = set(steps)
    for k, res in get_labeler(task, case, cfg).iterate(net, sub, new_stats(len(order))):
        t = order[k]
        if t in wanted and res.success:
            yield t, copy.deepcopy(net), res


# ----------------------------------------------------------- PF solves
def run_pf(net, init: str, point: dict | None, max_iter: int, trials: int) -> dict:
    kw = dict(algorithm="nr", calculate_voltage_angles=True, max_iteration=max_iter, tolerance_mva=1e-8,
              numba=True)
    if init == "learned":
        kw.update(init="auto", init_vm_pu=point["vm"], init_va_degree=np.rad2deg(point["va_rad"]))
    else:
        kw.update(init=init)
    times, m = [], None
    for _ in range(max(1, trials)):
        m = copy.deepcopy(net)
        t0 = time.perf_counter()
        try:
            pp.runpp(m, **kw)
            ok = bool(m.converged)
        except Exception:
            ok = False
        times.append((time.perf_counter() - t0) * 1e3)
    row = {"converged": ok, "time_ms": float(np.median(times)),
           "iterations": int(m._ppc.get("iterations", -1)) if ok and getattr(m, "_ppc", None) else -1}
    if ok:
        row["vm"], row["va_rad"] = m.res_bus.vm_pu.values.copy(), np.deg2rad(m.res_bus.va_degree.values)
    return row


# ---------------------------------------------------------- OPF repair
def poly_cost(net, p_by: dict) -> float:
    """Cost of a dispatch with the network's polynomial costs (P terms only)."""
    total = 0.0
    for _, c in net.poly_cost.iterrows():
        p = p_by.get((c.et, int(c.element)))
        if p is not None:
            total += c.cp0_eur + c.cp1_eur_per_mw * p + c.cp2_eur_per_mw2 * p * p
    return float(total)


def dispatch_of(net, res: bool = True) -> dict:
    out = {}
    for et, tbl in (("gen", "res_gen"), ("ext_grid", "res_ext_grid"), ("sgen", "res_sgen")):
        if len(net[et]):
            vals = net[tbl].p_mw if res else net[et].p_mw
            out.update({(et, int(i)): float(v) for i, v in vals.items()})
    return out


def repair(net, point: dict, max_iter: int, start: dict | None = None) -> dict:
    """Use the predicted dispatch and voltages as set-points of one NR power
    flow and check the result against the OPF constraints. The predicted
    injection of a bus goes to its conventional units first (within their P
    limits) and the rest to its renewables (within availability); the slack
    absorbs the mismatch. ``start`` (``vm``, ``va_rad``) initialises the
    power flow; without it pandapower's default start is used."""
    m = copy.deepcopy(net)
    t0 = time.perf_counter()
    pg = point["pg_mw"]
    for b in set(m.gen.bus) | set(m.sgen.bus):
        rest = float(pg[b])
        for i in m.gen.index[m.gen.bus == b]:
            lo, hi = float(m.gen.at[i, "min_p_mw"]), float(m.gen.at[i, "max_p_mw"])
            m.gen.at[i, "p_mw"] = p = float(np.clip(rest, lo, hi))
            rest -= p
        for i in m.sgen.index[m.sgen.bus == b]:
            hi = float(m.sgen.at[i, "max_p_mw"]) if "max_p_mw" in m.sgen else float(m.sgen.at[i, "p_mw"])
            m.sgen.at[i, "p_mw"] = p = float(np.clip(rest, 0.0, max(hi, 0.0)))
            rest -= p
            m.sgen.at[i, "q_mvar"] = 0.0
    if len(m.gen):
        m.gen["vm_pu"] = point["vm"][m.gen.bus.values]
    m.ext_grid["vm_pu"] = point["vm"][m.ext_grid.bus.values]
    try:
        init = {} if start is None else dict(init="auto", init_vm_pu=start["vm"],
                                                init_va_degree=np.rad2deg(start["va_rad"]))
        pp.runpp(m, algorithm="nr", calculate_voltage_angles=True, max_iteration=max_iter, numba=True, **init)
        ok = bool(m.converged)
    except Exception:
        ok = False
    dt = (time.perf_counter() - t0) * 1e3
    row = {"converged": ok, "time_ms": dt,
           "iterations": int(m._ppc.get("iterations", -1)) if ok and getattr(m, "_ppc", None) else -1}
    if not ok:
        return row
    vm = m.res_bus.vm_pu.values
    v_viol = np.maximum(m.bus.min_vm_pu.values - vm, 0) + np.maximum(vm - m.bus.max_vm_pu.values, 0)
    load = [m.res_line.loading_percent.values[m.line.in_service.values]]
    if len(m.trafo):
        load.append(m.res_trafo.loading_percent.values)
    loading = float(np.nanmax(np.concatenate(load))) if load else 0.0
    q_viol = p_viol = 0.0
    for et, tbl in (("gen", "res_gen"), ("ext_grid", "res_ext_grid")):
        if not len(m[et]):
            continue
        q, p = m[tbl].q_mvar.values, m[tbl].p_mw.values
        if "min_q_mvar" in m[et]:
            q_viol = max(q_viol, float(np.nanmax(np.maximum(m[et].min_q_mvar.values - q, 0)
                                                 + np.maximum(q - m[et].max_q_mvar.values, 0))))
        if "min_p_mw" in m[et]:
            p_viol = max(p_viol, float(np.nanmax(np.maximum(m[et].min_p_mw.values - p, 0)
                                                 + np.maximum(p - m[et].max_p_mw.values, 0))))
    row.update({"max_v_violation_pu": float(v_viol.max()), "max_loading_pct": loading,
                "max_q_violation_mvar": q_viol, "max_p_violation_mw": p_viol,
                "cost": poly_cost(m, dispatch_of(m))})
    row["feasible"] = bool(row["max_v_violation_pu"] <= 1e-4 and loading <= 100.0 + 1e-3
                           and q_viol <= 1e-3 and p_viol <= 1e-3)
    return row


# ------------------------------------------------------------- summary
def _ci95_half(values) -> float:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan")
    return float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


def _pre_solve_voltage_check(net, point: dict) -> dict:
    """Check predicted voltage magnitudes against bus limits BEFORE calling any solver (F12)."""
    vm = np.asarray(point["vm"], dtype=float)
    v_viol = np.maximum(net.bus.min_vm_pu.values - vm, 0.0) + np.maximum(vm - net.bus.max_vm_pu.values, 0.0)
    max_viol = float(np.nanmax(v_viol)) if len(v_viol) else 0.0
    return {"pre_v_violation_pu": max_viol, "pre_v_feasible": bool(max_viol <= 1e-4)}


def _post_solve_voltage_check(net, vm_solved: np.ndarray | None) -> dict:
    """Check converged voltage magnitudes against bus limits AFTER solver finishes (F12)."""
    if vm_solved is None:
        return {"post_v_violation_pu": np.nan, "post_v_feasible": False}
    vm = np.asarray(vm_solved, dtype=float)
    v_viol = np.maximum(net.bus.min_vm_pu.values - vm, 0.0) + np.maximum(vm - net.bus.max_vm_pu.values, 0.0)
    max_viol = float(np.nanmax(v_viol)) if len(v_viol) else 0.0
    return {"post_v_violation_pu": max_viol, "post_v_feasible": bool(max_viol <= 1e-4)}


def summarise(df: pd.DataFrame, task: str) -> pd.DataFrame:
    rows = []
    flat_df = df[(df.init == "flat") & (df.model == "-")].set_index("sample")
    for (model, init), g in df.groupby(["model", "init"], sort=False):
        ok = g[g.converged]
        r = {
            "model": model, "init": init, "samples": len(g),
            "converged_pct": 100.0 * g.converged.mean(),
            "converged_ci95": 100.0 * _ci95_half(g.converged.astype(float)),
            "iterations_mean": ok.iterations.mean() if "iterations" in ok and len(ok) else np.nan,
            "iterations_ci95": _ci95_half(ok.iterations) if "iterations" in ok and len(ok) else np.nan,
            "time_ms_median": g.time_ms.median(),
            "time_ms_ci95": _ci95_half(g.time_ms),
        }
        flat_t = flat_df.time_ms.reindex(g["sample"]).values
        r["speedup_vs_flat"] = float(np.median(flat_t / g.time_ms.values)) if len(g) else np.nan
        if "iterations" in ok and len(ok) >= 5 and init != "flat" and "iterations" in flat_df:
            paired_flat = flat_df.iterations.reindex(ok["sample"]).values
            diff = ok.iterations.values.astype(float) - paired_flat.astype(float)
            diff = diff[np.isfinite(diff)]
            if len(diff) >= 5 and np.any(diff != 0):
                try:
                    from scipy.stats import wilcoxon
                    r["p_iter_vs_flat"] = float(wilcoxon(diff).pvalue)
                except Exception:
                    r["p_iter_vs_flat"] = np.nan
            else:
                r["p_iter_vs_flat"] = np.nan
        if "pre_v_feasible" in g and g.pre_v_feasible.notna().any():
            r["pre_v_csr_pct"] = 100.0 * g.pre_v_feasible.dropna().astype(bool).mean()
        if "post_v_feasible" in g and g.post_v_feasible.notna().any():
            r["post_v_csr_pct"] = 100.0 * g.post_v_feasible.dropna().astype(bool).mean()
        if "gap_pct" in g:
            # The repair route's cost only means something when it is feasible.
            r["gap_pct_mean"] = (g[g.feasible == True] if init == "repair" else ok).gap_pct.mean()  # noqa: E712
        if "solution_err_vm" in g:
            r["solution_err_vm_max"] = ok.solution_err_vm.max()
        if init == "repair":
            r["feasible_pct"] = 100.0 * (g.feasible == True).mean()  # noqa: E712
            for c in ("max_v_violation_pu", "max_loading_pct", "max_q_violation_mvar", "max_p_violation_mw"):
                r[c + "_mean"] = ok[c].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def summarise_by_frac(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Per-renewable-fraction breakdown of convergence, iterations, speed-up, and CSR (R1.6)."""
    parts = []
    for frac, gf in df.groupby("frac", sort=True):
        s = summarise(gf, task)
        s.insert(0, "frac", float(frac))
        parts.append(s)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["pf", "opf"], default="pf")
    p.add_argument("--case", required=True)
    p.add_argument("--models", default=None, help="Comma list (default: models in configs/warmstart.yaml)")
    p.add_argument("--ckpt", default=None, help="Checkpoint file (only with a single model)")
    p.add_argument("--ckpt-root", default=None, help="Default: checkpoints/<task>")
    p.add_argument("--samples", type=int, default=None, help="Test steps rebuilt (default: config max_samples)")
    p.add_argument("--trials", type=int, default=None, help="Timing repetitions per PF solve (median kept)")
    p.add_argument("--max-iter", type=int, default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    case = args.case if args.case.startswith("case") else f"case{args.case}"
    with open(os.path.join(ROOT, "configs", "warmstart.yaml")) as fh:
        wcfg = yaml.safe_load(fh) or {}
    bench = (wcfg.get("evaluation", {}) or {}).get("benchmark", {}) or {}
    with open(os.path.join(ROOT, "configs", "training.yaml")) as fh:
        tcfg = yaml.safe_load(fh)
    n_samples = args.samples or int(bench.get("max_samples", 50))
    trials = args.trials or int(bench.get("solver_trials", 3))
    max_iter = args.max_iter or int(bench.get("max_iterations", 100))
    models = args.models.split(",") if args.models else list(wcfg.get("models", []))
    if args.ckpt and len(models) != 1:
        sys.exit("--ckpt needs exactly one model in --models")
    ckpt_root = args.ckpt_root or os.path.join(ROOT, "checkpoints", args.task)

    prep_dir = os.path.join(PROCESSED_DIR, args.task, case)
    raw_dir = os.path.join(ROOT, "data", "raw", args.task, case)
    with open(os.path.join(prep_dir, "normalization.json")) as fh:
        norm = json.load(fh)
    with open(os.path.join(raw_dir, f"{case}_dataset_meta.json")) as fh:
        meta = json.load(fh)
    cfg = load_data_config()
    task_cfg = (cfg.get("tasks", {}) or {}).get(args.task, {}) or {}
    cfg["strict_limits"] = bool(task_cfg.get("strict_limits", cfg.get("strict_limits", True)))
    T, fractions = int(meta["time_steps"]), [float(f) for f in meta["fractions"]]
    s_base = float(norm["s_base"])

    # 1. Predictions of every model on the test split.
    preds = {}
    missing = []
    for name in models:
        name = name.strip()
        if not name:
            continue
        ckpt = args.ckpt or find_checkpoint(ckpt_root, name, case)
        if not ckpt:
            print(f"  [MISSING] {name}: no checkpoint under {os.path.relpath(ckpt_root, ROOT)}")
            missing.append(name)
            continue
        idx, out = predict_test(load_model(name, ckpt), args.task, case, int(tcfg["data"]["seq_len"]), s_base)
        preds[name] = (dict(zip(idx.tolist(), range(len(idx)))), out)
        print(f"  {name}: {len(idx)} test predictions, {out['infer_ms']:.2f} ms/sample ({os.path.relpath(ckpt, ROOT)})")
        gc.collect()
    if missing and args.models:
        sys.exit(f"Missing checkpoints for explicitly requested model(s) on {case}: {', '.join(missing)}")
    if not preds:
        sys.exit("No trained model found.")

    # 2. The same test steps for every model, spread evenly over the split.
    common = sorted(set.intersection(*[set(m) for m, _ in preds.values()]))
    pick = [common[i] for i in np.unique(np.linspace(0, len(common) - 1, min(n_samples, len(common))).astype(int))]
    seg, tpos = test_positions(prep_dir, T)
    targets = torch.load(os.path.join(prep_dir, "test_targets.pt"), weights_only=True).numpy()
    # Gap denominator: the step's own optimum, floored at 5 % of the mean test
    # cost, so steps whose optimum is close to zero (all demand met by free
    # renewables) do not blow the relative gap up.
    obj = torch.load(os.path.join(prep_dir, "test_objective.pt"), weights_only=True).numpy().astype(float)
    cost_floor = 0.05 * float(np.nanmean(np.abs(obj))) if np.isfinite(obj).any() else 1.0

    def gap_pct(cost, ref):
        return 100.0 * (cost - ref) / max(abs(ref), cost_floor) if cost is not None and np.isfinite(cost) else np.nan
    print(f"Warm-start | task={args.task} case={case} | {len(pick)} test steps | models={list(preds)}")

    rows, dropped = [], 0
    for fi, frac in enumerate(fractions):
        rows_here = [r for r in pick if seg[r] == fi]
        if not rows_here:
            continue
        by_t = {int(tpos[r]): r for r in rows_here}
        for t, net, res in rebuild_steps(args.task, case, frac, T, sorted(by_t), cfg):
            r = by_t[t]
            ref_vm = targets[r, :, TargetIndices.VM] + 1.0
            ref_va = targets[r, :, TargetIndices.VA]
            vm, va = net.res_bus.vm_pu.values, np.deg2rad(net.res_bus.va_degree.values)
            if args.task == "pf" and (np.abs(vm - ref_vm).max() > MATCH_TOL_VM or np.abs(va - ref_va).max() > MATCH_TOL_VA):
                try:
                    pin_to_label(net, targets[r], s_base)
                    vm, va = net.res_bus.vm_pu.values, np.deg2rad(net.res_bus.va_degree.values)
                except Exception:
                    dropped += 1
                    continue
            if np.abs(vm - ref_vm).max() > MATCH_TOL_VM or np.abs(va - ref_va).max() > MATCH_TOL_VA:
                dropped += 1
                continue
            key = {"sample": r, "frac": frac, "t": t}
            if args.task == "pf":
                runs = {("-", i): (run_pf(net, i, None, max_iter, trials), {}) for i in ("flat", "dc")}
                for name, (pos, out) in preds.items():
                    point = {"vm": out["vm"][pos[r]], "va_rad": out["va_rad"][pos[r]]}
                    pre = _pre_solve_voltage_check(net, point)
                    runs[(name, "learned")] = (run_pf(net, "learned", point, max_iter, trials), pre)
                for (name, init), (run, pre) in runs.items():
                    post = _post_solve_voltage_check(net, run.get("vm") if run["converged"] else None)
                    row = {**key, "model": name, "init": init, "converged": run["converged"],
                           "iterations": run["iterations"], "time_ms": run["time_ms"], **pre, **post}
                    if run["converged"]:
                        row["solution_err_vm"] = float(np.abs(run["vm"] - ref_vm).max())
                        row["solution_err_va"] = float(np.abs(run["va_rad"] - ref_va).max())
                    rows.append(row)
            else:
                # The labeller left the OPF-ready network with its solution.
                ref_cost = float(res.objective)
                runs = {("-", i): (solve_opf(net, i), {}) for i in ("flat", "pf", "dcopf")}
                for name, (pos, out) in preds.items():
                    point = {k: out[k][pos[r]] for k in ("vm", "va_rad", "pg_mw", "qg_mvar")}
                    pre = _pre_solve_voltage_check(net, point)
                    runs[(name, "learned")] = (solve_opf(net, "learned", point), pre)
                    rep = repair(net, point, max_iter)
                    rows.append({**key, "model": name, "init": "repair",
                                 "gap_pct": gap_pct(rep.get("cost"), ref_cost), **pre, **rep})
                for (name, init), (run, pre) in runs.items():
                    post = _post_solve_voltage_check(net, run.vm if run.converged else None)
                    rows.append({**key, "model": name, "init": init, "converged": run.converged,
                                 "iterations": run.iterations, "time_ms": run.time_ms,
                                 "gap_pct": gap_pct(run.cost, ref_cost), **pre, **post})
        print(f"  frac={frac:.1f}: {len({x['sample'] for x in rows if x['frac'] == frac})}/{len(rows_here)} steps rebuilt")

    if not rows:
        sys.exit("No test step could be rebuilt.")
    df = pd.DataFrame(rows)
    summary = summarise(df, args.task)
    summary["infer_ms"] = summary.model.map({n: o["infer_ms"] for n, (_, o) in preds.items()})
    by_frac = summarise_by_frac(df, args.task)
    out_dir = args.out or os.path.join(ROOT, "reports", args.task, "warmstart", case)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "samples.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    by_frac.to_csv(os.path.join(out_dir, "summary_by_frac.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if dropped:
        print(f"  {dropped} steps did not reproduce their label and were left out")
    print(f"Saved -> {os.path.relpath(out_dir, ROOT)}")
    return summary


if __name__ == "__main__":
    main()
