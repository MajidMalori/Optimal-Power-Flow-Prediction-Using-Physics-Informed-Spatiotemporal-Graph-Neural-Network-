"""
The physics loss must be (numerically) zero on the solver's own solutions.

For every preprocessed dataset in data/prep/<task>/<case> the true solved states
are fed through PhysicsLoss as if they were predictions:

* power balance residual ~ solver tolerance (both PF and OPF; for OPF the true
  dispatch is passed as the "predicted" dispatch, exactly as the model does)
* no voltage-limit or branch-limit violation (labels are validated by the
  generator), and every sample counts as feasible in ``evaluate_constraints``

A second test checks the exact pi-model branch flows against pandapower.
"""
import glob
import os

import numpy as np
import pytest
import torch

from src.models.base import select_targets
from src.models.data_module import PowerFlowDataModule
from src.models.physics_loss import PhysicsLoss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREP = os.path.join(ROOT, "data", "prep")


def _datasets():
    out = []
    for task in ("pf", "opf"):
        for d in sorted(glob.glob(os.path.join(PREP, task, "case*"))):
            if os.path.exists(os.path.join(d, "branch_y_topologies.pt")):
                out.append((task, os.path.basename(d)))
    return out


def _physics_for(dm, v_min=0.0, v_max=10.0):
    return PhysicsLoss(
        ybus=dm.ybus_base, branch_from=dm.branch_from, branch_to=dm.branch_to,
        branch_max_s_pu=dm.branch_max_s_pu, contingencies=dm.contingencies,
        branch_y=dm.branch_y, v_min=v_min, v_max=v_max,
    )


@pytest.mark.parametrize("task,case", _datasets())
def test_physics_loss_is_zero_on_true_labels(task, case):
    from src.constants import SYSTEM_PHYSICS

    dm = PowerFlowDataModule(os.path.join(ROOT, "data", "prep"), case, batch_size=64, seq_len=1, task=task)
    dm.setup("test")
    lim = SYSTEM_PHYSICS[case]
    phys = _physics_for(dm, lim["v_min"], lim["v_max"])
    batch = next(iter(dm.test_dataloader()))
    t = batch["targets"]
    y = select_targets(t, task, 4 if task == "opf" else 2)
    gen = (y[..., 2], y[..., 3]) if task == "opf" else (None, None)

    out = phys(y[..., 0], y[..., 1], t, batch["topology_ids"], p_gen_pred=gen[0], q_gen_pred=gen[1])
    assert out["power_balance_loss"] < 1e-7, f"{task}/{case}: power balance {out['power_balance_loss']:.2e}"
    assert out["voltage_limit_loss"] == 0
    assert out["branch_capacity_loss"] < 1e-10

    res = phys.evaluate_constraints(y[..., 0], y[..., 1], t, batch["topology_ids"],
                                    p_gen_pred=gen[0], q_gen_pred=gen[1])
    assert res["feasible_samples"] == res["total_samples"], res


@pytest.mark.parametrize("case", ["case33", "case57", "case118"])
def test_exact_branch_flows_match_pandapower(case):
    pp = pytest.importorskip("pandapower")
    from src.constants import SYSTEM_PHYSICS
    from src.processing.cases import branch_table, load_network
    from src.processing.features import compute_admittances

    net = load_network(case)
    # A switched topology: close a normally-open tie line if there is one,
    # otherwise open a line of the meshed network (without islanding a bus).
    off = net.line.index[~net.line.in_service]
    if len(off):
        net.line.loc[off[0], "in_service"] = True
    else:
        net.line.loc[net.line.index[3], "in_service"] = False
    ybus, branch_y = compute_admittances(net)
    pp.runpp(net, calculate_voltage_angles=True)
    sb = SYSTEM_PHYSICS[case]["base_mva"]
    tb = branch_table(net, sb)
    vm = torch.tensor(net.res_bus.vm_pu.values - 1.0).unsqueeze(0)
    va = torch.tensor(np.deg2rad(net.res_bus.va_degree.values)).unsqueeze(0)

    phys = PhysicsLoss(ybus=torch.from_numpy(ybus), branch_from=torch.from_numpy(tb["branch_from"]),
                       branch_to=torch.from_numpy(tb["branch_to"]),
                       branch_max_s_pu=torch.from_numpy(tb["branch_max_s_pu"]),
                       branch_y=torch.from_numpy(branch_y).unsqueeze(0))
    s = phys.branch_flows(phys._reconstruct_complex_voltage(vm, va), torch.zeros(1, dtype=torch.long))[0].numpy()

    def mag(p, q):
        return np.hypot(np.nan_to_num(p), np.nan_to_num(q)) / sb
    ref = np.maximum(mag(net.res_line.p_from_mw, net.res_line.q_from_mvar),
                     mag(net.res_line.p_to_mw, net.res_line.q_to_mvar))
    if len(net.trafo):
        ref = np.r_[ref, np.maximum(mag(net.res_trafo.p_hv_mw, net.res_trafo.q_hv_mvar),
                                    mag(net.res_trafo.p_lv_mw, net.res_trafo.q_lv_mvar))]
    np.testing.assert_allclose(s, ref, atol=1e-6)


def _raw_feature_files():
    return sorted(glob.glob(os.path.join(ROOT, "data", "raw", "*", "case*", "*_features_frac*.npy")))


@pytest.mark.parametrize("path", _raw_feature_files())
def test_generator_inputs_present(path):
    """Every sample says where the slack and generator buses are and what they
    can produce (F28): without this a bus-level model cannot fit OPF targets."""
    from src.constants import FeatureIndices as FI

    x = np.load(path)
    if x.shape[2] < FI.NUM_FEATURES:
        pytest.skip("dataset generated before generator inputs were added")
    # Steps where the solver failed are stored as all-zero rows and are dropped
    # by preprocessing (valid mask), so only the valid steps are checked.
    valid_path = path.replace("_features_", "_valid_")
    if os.path.exists(valid_path):
        x = x[np.load(valid_path).astype(bool)]
    assert np.all(x[:, :, FI.IS_SLACK].sum(1) == 1), "exactly one slack bus per sample"
    gen = (x[:, :, FI.IS_SLACK] + x[:, :, FI.IS_PV]) > 0
    assert np.all(x[:, :, FI.PG_MAX][gen] > 0), "every generator bus has a positive P limit"
    assert np.all(x[:, :, FI.PG_MAX][~gen] == 0), "load buses have no dispatchable capacity"
    if "/opf/" in path.replace("\\", "/"):
        assert np.all(x[:, :, FI.VM_SET] == 0), "OPF: voltage set-points are decisions, not inputs"
        assert np.all(x[:, :, FI.COST_C1][gen] > 0), "OPF: generator buses carry their cost"


def test_physics_weight_ramp():
    from src.models.base import GridModel

    m = GridModel(physics=True, physics_warmup_epochs=4)
    assert m.physics_weight() == 1.0          # no trainer attached: full weight
