import os
import sys
import warnings

import pytest
import torch
import lightning as L

# Suppress the PyTorch Geometric Python 3.13 typing DeprecationWarning
warnings.filterwarnings('ignore', category=DeprecationWarning, module='torch_geometric.inspector')



from models import get_model_registry, GridModel
from models.base import PRESETS, select_targets

@pytest.fixture
def dummy_data():
    """
    Provides standard dummy batches, sequences, graphs, and physical grids 
    required for testing the forward passes of all Spatio-Temporal architectures.
    """
    batch_size = 4
    seq_len = 10
    num_nodes = 33
    in_channels = 11       # 8 power + V_m + V_a + degree
    hidden_channels = 16
    out_channels = 2       # V_m, V_theta
    num_targets = 10       # Full target tensor width
    num_branches = 5       # Dummy branch count
    
    # Feature Inputs - now matching (B, N, F) for spatial only too
    x_static = torch.rand(batch_size, num_nodes, in_channels)
    x_seq = torch.rand(batch_size, seq_len, num_nodes, in_channels)
    # Full 10-column targets matching data_module collate format
    targets = torch.rand(batch_size, num_nodes, num_targets)
    targets_seq = torch.rand(batch_size, num_nodes, num_targets)
    
    # Graph Topologies
    edge_index = torch.tensor([
        [0, 1, 1, 2],
        [1, 0, 2, 1]
    ], dtype=torch.long)
    
    # Lists of tensors for edge_index to match collate_fn
    batch_edge_index = [edge_index for _ in range(batch_size)]
    batch_edge_index_seq = [[edge_index for _ in range(seq_len)] for _ in range(batch_size)]
    
    # Topology IDs
    topology_ids = torch.zeros(batch_size, dtype=torch.long)
    topology_ids_seq = torch.zeros(batch_size, seq_len, dtype=torch.long)
    
    # Physics tensors (dummy Ybus and branch data)
    ybus = torch.randn(num_nodes, num_nodes, dtype=torch.complex128)
    branch_from = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64)
    branch_to = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64)
    branch_max_s_pu = torch.full((num_branches,), 10.0, dtype=torch.float32)
    
    # Dummy batches for Lightning steps
    static_batch = {
        "features": x_static,
        "edge_index": batch_edge_index,
        "topology_ids": topology_ids,
        "targets": targets,
        "ybus": ybus,
        "branch_from": branch_from,
        "branch_to": branch_to,
        "branch_max_s_pu": branch_max_s_pu,
    }
    
    seq_batch = {
        "features": x_seq,
        "edge_index_seq": batch_edge_index_seq,
        "topology_ids": topology_ids_seq,
        "targets": targets_seq,
        "ybus": ybus,
        "branch_from": branch_from,
        "branch_to": branch_to,
        "branch_max_s_pu": branch_max_s_pu,
    }

    return {
        "batch_size": batch_size,
        "num_nodes": num_nodes,
        "in_channels": in_channels,
        "hidden_channels": hidden_channels,
        "out_channels": out_channels,
        "x_static": x_static,
        "x_seq": x_seq,
        "edge_index": batch_edge_index,
        "dynamic_edge_idx_seq": batch_edge_index_seq,
        "static_batch": static_batch,
        "seq_batch": seq_batch
    }

def _fit_once(model, batch):
    trainer = L.Trainer(fast_dev_run=True, logger=False, enable_checkpointing=False,
                        enable_progress_bar=False, enable_model_summary=False)
    dl = torch.utils.data.DataLoader([batch], batch_size=None)
    trainer.fit(model, train_dataloaders=dl, val_dataloaders=dl)


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_presets_forward_and_train(name, dummy_data):
    """Every named model runs a forward pass of the right shape and one
    training step (temporal presets on sequences, the others on snapshots)."""
    cls = get_model_registry()[name]
    m = cls(in_channels=dummy_data["in_channels"], hidden=dummy_data["hidden_channels"],
            out_channels=dummy_data["out_channels"], num_nodes=dummy_data["num_nodes"])
    temporal = PRESETS[name]["temporal"] != "none"
    x = dummy_data["x_seq"] if temporal else dummy_data["x_static"]
    edges = dummy_data["dynamic_edge_idx_seq"] if temporal else dummy_data["edge_index"]
    out = m(x, edges)
    assert out.shape == (dummy_data["batch_size"], dummy_data["num_nodes"], dummy_data["out_channels"])
    _fit_once(m, dummy_data["seq_batch"] if temporal else dummy_data["static_batch"])


def test_preset_hparams_survive_checkpoint_kwargs(dummy_data):
    """Loading a preset with the saved hparams keeps the preset switches."""
    cls = get_model_registry()["PIResnetGCLSTM"]
    m = cls(in_channels=11, hidden=8, out_channels=2)
    m2 = cls(**dict(m.hparams))
    assert m2.hparams.encoder == "resgcn" and m2.hparams.temporal == "lstm" and m2.hparams.physics


def test_legacy_argument_names_are_accepted():
    m = get_model_registry()["PIGCLSTM"](in_channels=11, gcn_hidden=12, lstm_hidden=10, out_channels=2,
                                         num_gcn_layers=2)
    assert m.hparams.hidden == 12 and m.hparams.temporal_hidden == 10 and m.hparams.num_layers == 2


@pytest.mark.parametrize("ablation", [
    dict(encoder="gcn", temporal="lstm", physics=False),
    dict(encoder="resgcn", temporal="none", physics=True),
    dict(encoder="gcn", graph="static", temporal="gru", physics=True),
    dict(encoder="mlp", temporal="lstm", physics=True),
])
def test_gridmodel_ablation_switches(ablation, dummy_data):
    m = GridModel(in_channels=11, hidden=8, out_channels=2, **ablation)
    _fit_once(m, dummy_data["seq_batch"])


def test_opf_task_predicts_dispatch(dummy_data):
    m = GridModel(in_channels=11, hidden=8, task="opf", temporal="gru", physics=True)
    assert m.hparams.out_channels == 4
    out = m(dummy_data["x_seq"], dummy_data["dynamic_edge_idx_seq"])
    assert out.shape[-1] == 4
    y = select_targets(dummy_data["seq_batch"]["targets"], "opf", 4)
    t = dummy_data["seq_batch"]["targets"]
    assert torch.allclose(y[..., 2], t[..., 2] + t[..., 4] + t[..., 6])
    _fit_once(m, dummy_data["seq_batch"])


def test_input_mask_hides_features(dummy_data):
    m = GridModel(in_channels=11, hidden=8, input_mask=[0, 1, 10])
    x = dummy_data["x_static"]
    x2 = x.clone()
    x2[..., 8:10] += 5.0  # change PMU columns only
    torch.manual_seed(0)
    a = m(x, dummy_data["edge_index"])
    b = m(x2, dummy_data["edge_index"])
    assert torch.allclose(a, b)


def test_global_context_reaches_every_bus():
    """With one GCN layer a bus only sees its neighbours; with the whole-grid
    context it must react to a change at the far end of a path graph."""
    import torch
    from src.models.base import GridModel

    N, F = 12, 5
    src = torch.arange(N - 1)
    ei = torch.cat([torch.stack([src, src + 1]), torch.stack([src + 1, src])], dim=1)
    torch.manual_seed(0)
    x = torch.randn(1, N, F)
    x2 = x.clone()
    x2[0, -1] += 5.0                                    # change only the last bus
    for ctx, expect_change in ((False, False), (True, True)):
        torch.manual_seed(0)
        m = GridModel(in_channels=F, hidden=16, num_layers=1, encoder="gcn", global_context=ctx).eval()
        with torch.no_grad():
            d = (m(x, [ei]) - m(x2, [ei]))[0, 0].abs().sum()
        assert bool(d > 1e-6) == expect_change, (ctx, float(d))


def test_admittance_edge_weights():
    """Edge weights are |y_ij| scaled to mean 1 and change the model output."""
    import torch
    from src.models.base import GridModel

    y = torch.zeros(2, 3, 3, dtype=torch.complex128)
    y[0, 0, 1] = y[0, 1, 0] = -10j            # strong line 0-1
    y[1, 1, 2] = y[1, 2, 1] = -2j             # weak line 1-2, only in topology 1
    w = GridModel.admittance_weights(y)
    assert torch.allclose(w[0, 1], torch.tensor(10 / 6.0)) and torch.allclose(w[1, 2], torch.tensor(2 / 6.0))
    assert w[0, 2] == 0 and w.diagonal().abs().sum() == 0

    ei = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    x = torch.randn(1, 3, 4)
    outs = []
    for mode in ("none", "admittance"):
        torch.manual_seed(0)
        m = GridModel(in_channels=4, hidden=8, num_layers=2, edge_weights=mode, num_nodes=3).eval()
        if mode == "admittance":
            m.edge_w.copy_(w)
        with torch.no_grad():
            outs.append(m(x, [ei]))
    assert not torch.allclose(outs[0], outs[1])


def test_per_bus_target_norm():
    """Untrained, the per-bus model predicts the training mean of each bus; its
    data loss weighs |V| and angle errors by each bus's spread."""
    import torch
    from src.models.base import GridModel

    N = 4
    ei = torch.tensor([[0, 1, 2], [1, 2, 3]])
    m = GridModel(in_channels=3, hidden=8, num_layers=1, target_norm="per_bus", num_nodes=N)
    torch.nn.init.zeros_(m.head.weight)
    torch.nn.init.zeros_(m.head.bias)
    y = torch.randn(50, N, 2) * torch.tensor([0.005, 0.2]) + torch.tensor([0.02, -0.1])
    y[:, 0, 1] = 0.0                                   # slack angle never changes
    m.set_target_stats(y)
    out = m(torch.randn(1, N, 3), [ei])
    assert torch.allclose(out[0], y.mean(0), atol=1e-6)
    assert bool(m.target_stats_ready) and float(m.target_std[0, 1]) > 0


def test_branch_features_and_new_switches():
    """(g, b) edge features come from -Y_ij of the first topology that has the
    branch; bus embedding and jumping knowledge change the output, not its shape."""
    import torch
    from src.models.base import GridModel

    y = torch.zeros(2, 3, 3, dtype=torch.complex128)
    y[0, 0, 1] = y[0, 1, 0] = -(1 - 4j)
    y[1, 1, 2] = y[1, 2, 1] = -(2 - 8j)              # only in topology 1
    f = GridModel.branch_features(y)
    scale = (abs(1 - 4j) + abs(2 - 8j)) / 2
    assert torch.allclose(f[0, 1], torch.tensor([1.0, -4.0]) / scale, atol=1e-6)
    assert torch.allclose(f[1, 2], torch.tensor([2.0, -8.0]) / scale, atol=1e-6)
    assert f[0, 2].abs().sum() == 0

    ei = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    x = torch.randn(2, 3, 4)
    torch.manual_seed(0)
    m = GridModel(in_channels=4, hidden=8, num_layers=2, encoder="transformer", num_nodes=3,
                  node_embedding=3, jk=True, global_context=True, heads=2)
    m.edge_gb.copy_(f)
    out = m(x, [ei, ei])
    assert out.shape == (2, 3, 2)
    with torch.no_grad():
        m.bus_embedding.weight.add_(1.0)
    assert not torch.allclose(out, m(x, [ei, ei]))
