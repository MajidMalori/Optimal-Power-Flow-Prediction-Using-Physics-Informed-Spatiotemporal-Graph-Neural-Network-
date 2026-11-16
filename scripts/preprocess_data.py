"""
Data Preprocessing Pipeline
Reads raw .npy from data/raw, applies per-unit normalization,
time-based train/val/test splits, and saves .pt tensors to data/prep.
"""

import os
import sys
import json
import glob
import yaml
import numpy as np
import torch
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
# root_dir is root, script_dir is root/scripts
root_dir = os.path.dirname(script_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from src.constants import (
    FeatureIndices, TargetIndices, TRAIN_RATIO, VAL_RATIO
)
NUM_FEATURES = FeatureIndices.NUM_FEATURES
NUM_TARGETS = FeatureIndices.NUM_TARGETS

RAW_DIR = os.path.join(root_dir, 'data', 'raw')
PROCESSED_DIR = os.path.join(root_dir, 'data', 'prep')
TASKS = ('pf', 'opf')


def task_dirs(task: str):
    """Raw and processed directories for a task (data/raw/<task>, data/prep/<task>)."""
    return os.path.join(RAW_DIR, task), os.path.join(PROCESSED_DIR, task)

def load_config():
    yaml_path = os.path.join(root_dir, 'configs', 'data_generation.yaml')
    if os.path.exists(yaml_path):
        with open(yaml_path, 'r') as f:
            return yaml.safe_load(f)
    return {}

# Feature indices that represent power quantities (MW/MVar) needing per-unit scaling
POWER_FEATURE_INDICES = [
    FeatureIndices.P_LOAD, FeatureIndices.Q_LOAD,
    FeatureIndices.P_EXT_GRID, FeatureIndices.Q_EXT_GRID,
    FeatureIndices.P_CONV, FeatureIndices.Q_CONV,
    FeatureIndices.P_REN, FeatureIndices.Q_REN,
    FeatureIndices.PG_MAX, FeatureIndices.PG_MIN, FeatureIndices.QG_MAX, FeatureIndices.QG_MIN,
]
COST_FEATURE_INDICES = [FeatureIndices.COST_C1, FeatureIndices.COST_C2]

# Target indices 0-7 are the same power quantities
POWER_TARGET_INDICES = list(range(8))


def get_case_files(raw_dir: str, case_name: str):
    """Discover all fraction files for a case, sorted by fraction value."""
    case_raw_dir = os.path.join(raw_dir, case_name)
    feat_files = sorted(glob.glob(os.path.join(case_raw_dir, f"{case_name}_features_frac*.npy")))
    targ_files = [f.replace('_features_', '_targets_') for f in feat_files]
    topo_files = [f.replace('_features_', '_topology_ids_') for f in feat_files]
    return feat_files, targ_files, topo_files


def per_unit_normalize(features: np.ndarray, targets: np.ndarray, s_base: float, max_degree: float,
                       cost_scale=None):
    """
    Apply per-unit normalization in-place.
    Power columns (MW/MVar) are divided by S_base.
    Degree is divided by max_degree.
    V_m is mean-centered by subtracting 1.0 (nominal voltage).
    V_a (radians) is left untouched (already small-scale).
    """
    features = features.copy()
    targets = targets.copy()

    for idx in POWER_FEATURE_INDICES:
        features[:, :, idx] /= s_base

    features[:, :, FeatureIndices.DEGREE] /= max_degree
    if features.shape[2] > FeatureIndices.COST_C2:
        for idx, scale in zip(COST_FEATURE_INDICES, cost_scale if cost_scale is not None else (1.0, 1.0)):
            features[:, :, idx] /= scale

    # Mean-center voltage magnitude around nominal (1.0 p.u.)
    features[:, :, FeatureIndices.VM] -= 1.0

    for idx in POWER_TARGET_INDICES:
        targets[:, :, idx] /= s_base

    # Also center target V_m
    targets[:, :, TargetIndices.VM] -= 1.0

    return features, targets


def denormalize_predictions(preds: np.ndarray, meta: dict) -> np.ndarray:
    """
    Reverse the normalization applied during preprocessing.
    Call this on model outputs before comparing to real-world values.

    Args:
        preds: Model predictions array [..., num_targets]
        meta: The normalization.json metadata dict

    Returns:
        Denormalized predictions in original physical units.
    """
    preds = preds.copy()
    s_base = meta['s_base']

    for idx in meta['power_target_indices']:
        preds[..., idx] *= s_base

    # Restore V_m from deviation back to absolute per-unit
    preds[..., TargetIndices.VM] += meta.get('vm_nominal', 1.0)

    return preds


def time_based_split(n_samples: int, train_ratio=None, val_ratio=None):
    """Returns (train_end, val_end) indices for chronological split."""
    if train_ratio is None: train_ratio = TRAIN_RATIO
    if val_ratio is None: val_ratio = VAL_RATIO
    train_end = int(n_samples * train_ratio)
    val_end = int(n_samples * (train_ratio + val_ratio))
    return train_end, val_end


def _load_optional(path, default_fn):
    return np.load(path) if os.path.exists(path) else default_fn()


def edge_index_from_ybus(ybus: np.ndarray) -> np.ndarray:
    """[2, E] edge index from the off-diagonal non-zeros of Ybus (lines and
    transformers alike), so the base graph and every switched graph are built
    the same way."""
    off = np.abs(ybus).copy()
    np.fill_diagonal(off, 0.0)
    return np.stack(np.nonzero(off > 1e-6)).astype(np.int64)


def preprocess_case(case_name: str, raw_dir: str, processed_dir: str, config: dict = None):
    """Full preprocessing pipeline for one bus case of one task.

    Each renewable fraction is split chronologically (70/15/15) and the
    fractions are concatenated per split. Alongside the tensors we store, per
    sample, the fraction index (``segment_ids``) and the ``valid`` flag so
    the data module never builds a time window across two fractions or over a
    failed step.
    """
    from src.constants import SYSTEM_PHYSICS
    physics = SYSTEM_PHYSICS.get(case_name, SYSTEM_PHYSICS['default'])
    s_base = physics['base_mva']
    train_r = (config or {}).get('train_ratio', TRAIN_RATIO)
    val_r = (config or {}).get('val_ratio', VAL_RATIO)

    feat_files, targ_files, topo_files = get_case_files(raw_dir, case_name)
    if not feat_files:
        print(f"  No raw data for {case_name} in {raw_dir}")
        return False
    case_raw = os.path.join(raw_dir, case_name)
    case_dir = os.path.join(processed_dir, case_name)
    os.makedirs(case_dir, exist_ok=True)

    max_degree = 1.0
    cost_scale = [1e-12, 1e-12]
    for ff in feat_files:
        arr = np.load(ff, mmap_mode='r')
        max_degree = max(max_degree, float(arr[:, :, FeatureIndices.DEGREE].max()))
        if arr.shape[2] == NUM_FEATURES:
            for j, idx in enumerate(COST_FEATURE_INDICES):
                cost_scale[j] = max(cost_scale[j], float(np.abs(arr[:, :, idx]).max()))
    cost_scale = [c if c > 1e-9 else 1.0 for c in cost_scale]

    print(f"\n{case_name} | {len(feat_files)} fractions | s_base={s_base} MVA | max_degree={max_degree:.0f}")
    parts = {k: {n: [] for n in ('features', 'targets', 'topology_ids', 'valid', 'segment_ids', 'objective')}
             for k in ('train', 'val', 'test')}
    fractions = []
    for seg, (ff, tf, topf) in enumerate(zip(feat_files, targ_files, topo_files)):
        frac = float(ff.rsplit('frac', 1)[1].replace('.npy', ''))
        fractions.append(frac)
        features, targets = np.load(ff), np.load(tf)
        topo = np.load(topf)
        n = features.shape[0]
        valid = _load_optional(ff.replace('_features_', '_valid_'), lambda: np.ones(n, bool)).astype(bool)
        objective = _load_optional(ff.replace('_features_', '_objective_'), lambda: np.full(n, np.nan))
        if features.shape[2] != NUM_FEATURES:
            print(f"  Warning: {ff} has {features.shape[2]} features, expected {NUM_FEATURES}. Skipping.")
            continue
        features, targets = per_unit_normalize(features, targets, s_base, max_degree, cost_scale)
        tr, va = time_based_split(n, train_r, val_r)
        for split, sl in (('train', slice(0, tr)), ('val', slice(tr, va)), ('test', slice(va, n))):
            parts[split]['features'].append(features[sl])
            parts[split]['targets'].append(targets[sl])
            parts[split]['topology_ids'].append(topo[sl])
            parts[split]['valid'].append(valid[sl])
            parts[split]['segment_ids'].append(np.full(len(topo[sl]), seg, np.int16))
            parts[split]['objective'].append(objective[sl])

    sizes = {}
    for split, d in parts.items():
        cat = {k: np.concatenate(v) for k, v in d.items()}
        sizes[split] = {'samples': int(len(cat['valid'])), 'valid': int(cat['valid'].sum())}
        for name, arr in cat.items():
            torch.save(torch.from_numpy(np.ascontiguousarray(arr)), os.path.join(case_dir, f'{split}_{name}.pt'))

    # Topologies: index 0 is the base network; ids are shared by all fractions.
    ybus = np.load(os.path.join(case_raw, f'{case_name}_ybus_topologies.npy'))
    torch.save(torch.from_numpy(ybus), os.path.join(case_dir, 'ybus_topologies.pt'))
    torch.save(torch.from_numpy(ybus[0]), os.path.join(case_dir, 'ybus_base.pt'))
    torch.save(torch.from_numpy(ybus[1:]), os.path.join(case_dir, 'ybus_contingencies.pt'))
    torch.save(torch.from_numpy(edge_index_from_ybus(ybus[0])), os.path.join(case_dir, 'adjacency.pt'))

    by_path = os.path.join(case_raw, f'{case_name}_branch_y_topologies.npy')
    if os.path.exists(by_path):
        torch.save(torch.from_numpy(np.load(by_path)), os.path.join(case_dir, 'branch_y_topologies.pt'))

    for name, dtype in (('branch_from', np.int64), ('branch_to', np.int64),
                        ('branch_max_s_pu', np.float32), ('branch_kind', np.int8)):
        arr = np.load(os.path.join(case_raw, f'{case_name}_{name}.npy')).astype(dtype)
        torch.save(torch.from_numpy(arr), os.path.join(case_dir, f'{name}.pt'))

    meta_path = os.path.join(case_raw, f'{case_name}_dataset_meta.json')
    raw_meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta = {
        'task': raw_meta.get('task'),
        's_base': s_base,
        'max_degree': max_degree,
        'cost_scale': cost_scale,
        'feature_names': list(FeatureIndices.FEATURE_NAMES),
        'vm_nominal': 1.0,
        'num_features': NUM_FEATURES,
        'num_targets': NUM_TARGETS,
        'power_feature_indices': [int(i) for i in POWER_FEATURE_INDICES],
        'power_target_indices': POWER_TARGET_INDICES,
        'splits': {k: v['samples'] for k, v in sizes.items()},
        'valid_samples': {k: v['valid'] for k, v in sizes.items()},
        'fractions': fractions,
        'num_fractions': len(fractions),
        'num_topologies': int(len(ybus)),
    }
    with open(os.path.join(case_dir, 'normalization.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"  splits: " + ", ".join(f"{k} {v['valid']}/{v['samples']} valid" for k, v in sizes.items()))
    return True


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocess Spatio-Temporal Data")
    parser.add_argument('--task', choices=TASKS, default=None, help="pf or opf (default: config 'task')")
    parser.add_argument('--case', '--cases', '--buses', type=str, dest='case', default=None,
                        help="Comma separated list of cases (e.g., '33,57' or 'all')")
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()

    config = load_config()
    task = args.task or config.get('task', 'pf')
    raw_dir, prep_dir = task_dirs(task)
    os.makedirs(prep_dir, exist_ok=True)

    if args.case and args.case.lower() != 'all':
        cases = [c.strip() if c.strip().startswith('case') else f"case{c.strip()}" for c in args.case.split(',')]
    else:
        cases = config.get('test_cases', ["case33", "case57", "case118"])

    processed = [c for c in cases if preprocess_case(c, raw_dir, prep_dir, config)]

    if processed and not args.no_plots:
        try:
            from src.visualization.plot_preprocessing import generate_all_preprocessing_plots
            for case in processed:
                generate_all_preprocessing_plots(os.path.join(prep_dir, case), case,
                                                 os.path.join(root_dir, 'reports', task, 'data', 'prep', case))
        except Exception as e:
            print(f"Plot generation error: {e}")

    print(f"\nPipeline complete ({task}). Processed {len(processed)}/{len(cases)} cases.")
