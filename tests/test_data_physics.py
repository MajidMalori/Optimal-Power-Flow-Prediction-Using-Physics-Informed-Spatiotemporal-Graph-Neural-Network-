import os
import sys
import glob

import numpy as np
import pytest

from constants import FeatureIndices, V_GARBAGE_LOW, V_GARBAGE_HIGH


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "raw")

def get_feature_files():
    pattern = os.path.join(DATA_DIR, "**", "*_features_frac*.npy")
    return sorted(glob.glob(pattern, recursive=True))

@pytest.mark.parametrize("filepath", get_feature_files())
def test_data_shapes_and_nans(filepath):
    features = np.load(filepath)
    assert features.ndim == 3, f"Expected 3D array [samples, buses, features], got {features.shape}"
    assert features.shape[2] == FeatureIndices.NUM_FEATURES, f"Expected {FeatureIndices.NUM_FEATURES} features, got {features.shape[2]}"
    
    # Check for NaNs and Infs
    assert not np.isnan(features).any(), f"NaNs found in {filepath}"
    assert not np.isinf(features).any(), f"Infinities found in {filepath}"

@pytest.mark.parametrize("filepath", get_feature_files())
def test_sign_conventions(filepath):
    features = np.load(filepath)
    
    p_load = features[:, :, FeatureIndices.P_LOAD]
    p_ren = features[:, :, FeatureIndices.P_REN]
    
    # Loads should be non-negative (consuming power)
    assert np.all(p_load >= -1e-6), f"Negative loads found in {filepath}"
    
    # Renewable generation should be non-negative (injecting power)
    assert np.all(p_ren >= -1e-6), f"Negative renewable generation found in {filepath}"

@pytest.mark.parametrize("filepath", get_feature_files())
def test_physical_bounds(filepath):
    
    features = np.load(filepath)
    vm = features[:, :, FeatureIndices.VM]
    
    # Ignore missing data points (0.0) which are handled correctly in modeling
    valid_vm = vm[vm > 0.1]
    
    if len(valid_vm) > 0:
        assert np.all(valid_vm >= V_GARBAGE_LOW), f"Voltage below garbage limit {V_GARBAGE_LOW} in {filepath}"
        assert np.all(valid_vm <= V_GARBAGE_HIGH), f"Voltage above garbage limit {V_GARBAGE_HIGH} in {filepath}"

def _targets_and_valid(feature_path):
    targets = np.load(feature_path.replace("_features_", "_targets_"))
    valid_path = feature_path.replace("_features_", "_valid_")
    valid = np.load(valid_path).astype(bool) if os.path.exists(valid_path) else np.ones(len(targets), bool)
    return targets[valid]


def _case_of(path):
    return os.path.basename(path).split("_")[0]


@pytest.mark.parametrize("filepath", get_feature_files())
def test_power_balance(filepath):
    """Checked on the solved targets (the features may omit dispatch for OPF
    and carry measurement noise)."""
    t = _targets_and_valid(filepath)
    if len(t) == 0:
        pytest.skip("no valid samples")
    total_load = t[:, :, 0].sum(axis=1)
    total_gen = (t[:, :, 2] + t[:, :, 4] + t[:, :, 6]).sum(axis=1)
    assert np.all(total_gen >= total_load - 5e-3), f"Negative losses in {filepath}"
    losses = total_gen - total_load
    assert np.all(losses <= total_load * 1.5), f"Line losses are unphysically high in {filepath}"


@pytest.mark.parametrize("filepath", get_feature_files())
def test_labels_within_voltage_limits(filepath):
    """Every stored label respects the case's voltage limits (Reviewer 1, comment 3)."""
    from constants import SYSTEM_PHYSICS
    t = _targets_and_valid(filepath)
    if len(t) == 0:
        pytest.skip("no valid samples")
    lim = SYSTEM_PHYSICS.get(_case_of(filepath), SYSTEM_PHYSICS["default"])
    vm = t[:, :, 9 - 1]  # TargetIndices.VM == 8
    assert vm.min() >= lim["v_min"] - 1e-4, f"|V| below {lim['v_min']} in {filepath}"
    assert vm.max() <= lim["v_max"] + 1e-4, f"|V| above {lim['v_max']} in {filepath}"
