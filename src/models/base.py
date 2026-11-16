"""
One configurable spatio-temporal grid model.

Every architecture in the paper is a point in the same design space, so the
reviewers' ablation (R1.4, R2.4) is a matter of flipping switches on one class
instead of comparing seven separately written models:

=================  ========================================================
switch             options
=================  ========================================================
``encoder``        ``gcn`` (stacked GCNConv), ``resgcn`` (residual GCN
                   blocks), ``mlp`` (node-wise MLP, no message passing),
                   ``mlp_global`` (whole-system MLP, Baker-2019-style)
``graph``          ``dynamic`` (graph of the current topology) or ``static``
                   (base topology for every sample)
``temporal``       ``none``, ``lstm``, ``gru``
``global_context`` after every GCN layer, add a learned summary of the whole
                   grid to each bus (a "virtual node"). A bus k hops from the
                   slack otherwise needs k layers to see the voltage
                   reference; with it, every bus sees the whole grid at once.
``edge_weights``   ``none`` (every line counts the same) or ``admittance``
                   (each line weighted by its series admittance |y_ij|,
                   scaled to mean 1, so electrically strong lines carry more
                   of the message, as they carry more of the power)
``encoder``        also ``transformer``: attention message passing with each
                   branch's series conductance and susceptance as edge
                   features (``GraphTransformerBlock``)
``node_embedding`` size of a learned vector per bus appended to its inputs
                   (0 = off). Gives the graph model what a whole-grid MLP has
                   implicitly: knowing *which* bus it is predicting for.
``jk``             "jumping knowledge": the output head sees the inputs and
                   every layer's output, not only the last layer
``target_norm``    ``none`` or ``per_bus``: the head predicts each output as a
                   deviation from that bus's training mean, in units of that
                   bus's training std. The data loss is computed in these
                   units, so |V| (std ~0.005 p.u.) is not drowned by the angle
                   (~0.15 rad) and the dispatch (~0.5 p.u.) in the MSE. The
                   model still returns physical values, so the physics loss
                   and all metrics are unchanged.
``physics``        add the physics-informed penalties to the training loss
``task``           ``pf`` (predict |V|, theta) or ``opf`` (|V|, theta, Pg, Qg)
=================  ========================================================

The seven named models in ``src/models/__init__.py`` are presets of this
class. All of them log the same physics diagnostics, whether or not the
penalties are part of their loss, so they can be compared on equal terms.

Spatial message passing is batched: all B x T graphs of a batch are merged
into one disjoint graph, instead of looping over samples and time steps.
"""
from __future__ import annotations

import lightning as L
import torch
from torch import nn
from torch_geometric.nn import GCNConv

from src.models.layers import GraphTransformerBlock, ResidualGCNBlock
from src.models.physics_loss import PhysicsLoss

# Target columns (see src.constants.TargetIndices)
_T_PLOAD, _T_QLOAD, _T_PEXT, _T_QEXT, _T_PCONV, _T_QCONV, _T_PREN, _T_QREN, _T_VM, _T_VA = range(10)


def edge_index_from_ybus(ybus: torch.Tensor) -> torch.Tensor:
    off = torch.abs(ybus).clone()
    off.fill_diagonal_(0)
    return (off > 1e-6).nonzero().t().contiguous()


def select_targets(targets: torch.Tensor, task: str, out_channels: int) -> torch.Tensor:
    """Model targets from the 10-column target tensor.

    pf : [|V| - 1, theta]
    opf: [|V| - 1, theta, Pg, Qg] with Pg/Qg the total dispatched injection of
         slack, conventional units and renewables at each bus (p.u.).
    """
    vm_va = targets[..., [_T_VM, _T_VA]]
    if task == "pf" or out_channels == 2:
        return vm_va
    pg = targets[..., _T_PEXT] + targets[..., _T_PCONV] + targets[..., _T_PREN]
    qg = targets[..., _T_QEXT] + targets[..., _T_QCONV] + targets[..., _T_QREN]
    return torch.cat([vm_va, pg.unsqueeze(-1), qg.unsqueeze(-1)], dim=-1)


class GridModel(L.LightningModule):
    def __init__(
        self,
        in_channels: int = 11,
        out_channels: int = 2,
        hidden: int = 64,
        num_layers: int = 3,
        encoder: str = "gcn",
        graph: str = "dynamic",
        temporal: str = "none",
        temporal_hidden: int | None = None,
        global_context: bool = False,
        edge_weights: str = "none",
        target_norm: str = "none",
        node_embedding: int = 0,
        jk: bool = False,
        heads: int = 4,
        physics: bool = False,
        lambda_power_balance: float = 0.1,
        lambda_voltage_limit: float = 0.01,
        lambda_branch_capacity: float = 0.01,
        physics_warmup_epochs: int = 0,
        physics_relative: bool = False,
        data_loss: str = "mse",
        task: str = "pf",
        num_nodes: int | None = None,
        input_mask: list[int] | None = None,
        learning_rate: float = 1e-3,
        lr_patience: int = 10,
        lr_factor: float = 0.5,
        weight_decay: float = 0.0,
        v_min: float = 0.90,
        v_max: float = 1.10,
        **_ignored,
    ):
        super().__init__()
        # Accept the parameter names of the original model classes / config.
        for alias in ("hidden_channels", "gcn_hidden"):
            if alias in _ignored:
                hidden = _ignored.pop(alias)
        for alias in ("lstm_hidden", "gru_hidden"):
            if alias in _ignored and temporal_hidden is None:
                temporal_hidden = _ignored.pop(alias)
        for alias in ("num_gcn_layers", "num_res_blocks"):
            if alias in _ignored:
                num_layers = _ignored.pop(alias)
        if task == "opf" and out_channels == 2:
            out_channels = 4
        self.save_hyperparameters()
        hp = self.hparams
        assert encoder in {"gcn", "resgcn", "transformer", "mlp", "mlp_global"}, encoder
        assert graph in {"dynamic", "static"}, graph
        assert temporal in {"none", "lstm", "gru"}, temporal
        assert data_loss in {"mse", "l1"}, data_loss
        assert edge_weights in {"none", "admittance"}, edge_weights
        assert target_norm in {"none", "per_bus"}, target_norm
        if target_norm == "per_bus":
            if num_nodes is None:
                raise ValueError("target_norm='per_bus' needs num_nodes")
            # Filled from the training data at the start of fit, saved with the checkpoint.
            self.register_buffer("target_mean", torch.zeros(num_nodes, out_channels))
            self.register_buffer("target_std", torch.ones(num_nodes, out_channels))
            self.register_buffer("target_stats_ready", torch.zeros((), dtype=torch.bool))
        if edge_weights == "admittance":
            if num_nodes is None:
                raise ValueError("edge_weights='admittance' needs num_nodes")
            # |y_ij| per bus pair, filled from the data's Ybus stack on the first
            # batch and saved with the checkpoint.
            self.register_buffer("edge_w", torch.zeros(num_nodes, num_nodes))
        if encoder == "transformer":
            if num_nodes is None:
                raise ValueError("encoder='transformer' needs num_nodes")
            # (g_ij, b_ij) of the branch between buses i and j, filled like edge_w.
            self.register_buffer("edge_gb", torch.zeros(num_nodes, num_nodes, 2))
        if node_embedding:
            if num_nodes is None:
                raise ValueError("node_embedding needs num_nodes")
            self.bus_embedding = nn.Embedding(num_nodes, node_embedding)
        in_raw = in_channels
        in_channels = in_channels + int(node_embedding)

        mask = torch.ones(in_raw)
        if input_mask is not None:
            mask = torch.zeros(in_raw)
            mask[list(input_mask)] = 1.0
        self.register_buffer("input_mask", mask)

        if encoder == "gcn":
            self.convs = nn.ModuleList([GCNConv(in_channels if i == 0 else hidden, hidden) for i in range(num_layers)])
        elif encoder == "resgcn":
            self.convs = nn.ModuleList([ResidualGCNBlock(in_channels if i == 0 else hidden, hidden)
                                        for i in range(num_layers)])
        elif encoder == "transformer":
            self.convs = nn.ModuleList([GraphTransformerBlock(in_channels if i == 0 else hidden, hidden, heads=heads)
                                        for i in range(num_layers)])
        elif encoder == "mlp":
            layers, d = [], in_channels
            for _ in range(num_layers):
                layers += [nn.Linear(d, hidden), nn.ReLU()]
                d = hidden
            self.node_mlp = nn.Sequential(*layers)
        else:  # mlp_global
            if num_nodes is None:
                raise ValueError("encoder='mlp_global' needs num_nodes")
            width = hidden * 4
            layers, d = [], in_channels * num_nodes
            for _ in range(num_layers):
                layers += [nn.Linear(d, width), nn.ReLU()]
                d = width
            layers += [nn.Linear(d, num_nodes * hidden), nn.ReLU()]
            self.global_mlp = nn.Sequential(*layers)

        if jk and encoder in ("gcn", "resgcn", "transformer"):
            self.jk_proj = nn.Sequential(nn.Linear(in_channels + hidden * num_layers, hidden), nn.ReLU())
        if global_context and encoder in ("gcn", "resgcn", "transformer"):
            self.global_mlps = nn.ModuleList([nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                                            nn.Linear(hidden, hidden))
                                              for _ in range(num_layers)])

        th = temporal_hidden or hidden
        if temporal == "lstm":
            self.rnn = nn.LSTM(hidden, th, batch_first=True)
        elif temporal == "gru":
            self.rnn = nn.GRU(hidden, th, batch_first=True)
        self.head = nn.Linear(th if temporal != "none" else hidden, out_channels)

        self._physics: PhysicsLoss | None = None
        self._static_edges: torch.Tensor | None = None

    # ------------------------------------------------------------------ data
    @staticmethod
    def _as_sequence(batch):
        """Return features [B, T, N, F] and edges as list[B][T] for both the
        spatial (T = 1) and the temporal batch formats."""
        x = batch["features"]
        if x.dim() == 3:
            return x.unsqueeze(1), [[e] for e in batch["edge_index"]]
        return x, batch["edge_index_seq"]

    def _merged_edges(self, edges, B, T, N, device):
        if self.hparams.graph == "static":
            # Before the first batch has set the base graph, fall back to the
            # first sample's graph (only happens in direct forward calls).
            base = (self._static_edges if self._static_edges is not None else edges[0][0]).to(device)
            blocks = [base + (g * N) for g in range(B * T)]
        else:
            blocks = [edges[b][t].to(device) + ((b * T + t) * N) for b in range(B) for t in range(T)]
        return torch.cat(blocks, dim=1)

    # --------------------------------------------------------------- forward
    def encode(self, x, edges):
        B, T, N, F = x.shape
        hp = self.hparams
        x = x * self.input_mask
        if hasattr(self, "bus_embedding"):
            emb = self.bus_embedding.weight.to(x.dtype)               # [N, D]
            x = torch.cat([x, emb.expand(B, T, N, -1)], dim=-1)
            F = x.shape[-1]
        if hp.encoder in ("gcn", "resgcn", "transformer"):
            h = x.reshape(B * T * N, F)
            ei = self._merged_edges(edges, B, T, N, x.device)
            ew = self._edge_attr(ei, N) if hp.encoder == "transformer" else self._edge_weight(ei, N)
            use_global = bool(hp.get("global_context", False)) and hasattr(self, "global_mlps")
            outs = [h]
            for i, conv in enumerate(self.convs):
                h = torch.relu(conv(h, ei, ew)) if hp.encoder == "gcn" else conv(h, ei, ew)
                if use_global:
                    g = h.reshape(B * T, N, -1)
                    g = g + self.global_mlps[i](g.mean(dim=1, keepdim=True))
                    h = g.reshape(B * T * N, -1)
                outs.append(h)
            if hasattr(self, "jk_proj"):
                h = self.jk_proj(torch.cat(outs, dim=-1))
            return h.reshape(B, T, N, -1)
        if hp.encoder == "mlp":
            return self.node_mlp(x)
        return self.global_mlp(x.reshape(B * T, N * F)).reshape(B, T, N, -1)

    def _edge_attr(self, ei, N):
        if not bool(self.edge_gb.any()):
            # Before the first training batch (direct forward calls only): no
            # line data yet, so every edge gets the same neutral feature.
            return torch.tensor([0.0, 1.0], device=ei.device).expand(ei.shape[1], 2)
        return self.edge_gb[ei[0] % N, ei[1] % N]

    @staticmethod
    def branch_features(ybus_stack: torch.Tensor) -> torch.Tensor:
        """(g_ij, b_ij) of the series admittance -Y_ij between buses i and j,
        from the first topology in which the pair is connected, divided by the
        mean |y| over connected pairs. [N, N, 2]"""
        y = ybus_stack if ybus_stack.dim() == 3 else ybus_stack.unsqueeze(0)
        on = torch.abs(y) > 1e-6
        first = on.float().argmax(0)                                     # [N, N]
        ys = -torch.gather(y, 0, first.unsqueeze(0)).squeeze(0)
        ys = torch.where(on.any(0), ys, torch.zeros_like(ys))
        ys.fill_diagonal_(0)
        mag = torch.abs(ys)
        scale = mag[mag > 1e-6].mean() if bool((mag > 1e-6).any()) else torch.tensor(1.0)
        return torch.stack([ys.real, ys.imag], dim=-1).float() / scale.float()

    def _edge_weight(self, ei, N):
        if self.hparams.get("edge_weights", "none") != "admittance":
            return None
        if not bool(self.edge_w.any()):
            raise RuntimeError("edge weights not initialised: call _ensure_graph_buffers(batch) first")
        return self.edge_w[ei[0] % N, ei[1] % N]

    @staticmethod
    def admittance_weights(ybus_stack: torch.Tensor) -> torch.Tensor:
        """|y_ij| of the connection between buses i and j, taken over all
        topologies (switching only removes or adds a line, it does not change
        its impedance), scaled so the mean over connected pairs is 1."""
        y = torch.abs(ybus_stack if ybus_stack.dim() == 3 else ybus_stack.unsqueeze(0)).amax(0).float()
        y.fill_diagonal_(0)
        on = y > 1e-6
        if on.any():
            y = y / y[on].mean()
        return y

    def forward(self, x, edges=None):
        if x.dim() == 3:
            x = x.unsqueeze(1)
            edges = [[e] for e in edges] if edges is not None else None
        h = self.encode(x, edges)                        # [B, T, N, H]
        B, T, N, H = h.shape
        if self.hparams.temporal == "none":
            z = h[:, -1]
        else:
            seq = h.permute(0, 2, 1, 3).reshape(B * N, T, H)
            out, _ = self.rnn(seq)
            z = out[:, -1].reshape(B, N, -1)
        out = self.head(z)                               # [B, N, out]
        if self._per_bus():
            out = self.target_mean + self.target_std * out
        return out

    # ------------------------------------------------------ target scaling
    def _per_bus(self) -> bool:
        return self.hparams.get("target_norm", "none") == "per_bus"

    @torch.no_grad()
    def set_target_stats(self, y: torch.Tensor):
        """Per-bus mean and std of the training targets ``y`` [S, N, out].
        Buses whose output never changes (slack angle, PV |V| in PF) get a
        floor of 1 % of the channel's typical std, so they are learned as
        almost constant instead of being blown up."""
        mean, std = y.mean(0), y.std(0)
        floor = torch.clamp(0.01 * std.mean(0, keepdim=True), min=1e-6)
        self.target_mean.copy_(mean)
        self.target_std.copy_(torch.maximum(std, floor))
        self.target_stats_ready.fill_(True)

    def on_fit_start(self):
        if not self._per_bus() or bool(self.target_stats_ready):
            return
        dm = getattr(self.trainer, "datamodule", None)
        if dm is None:
            raise RuntimeError("target_norm='per_bus' needs a datamodule to compute the target statistics")
        hp = self.hparams
        y = torch.cat([select_targets(b["targets"], hp.task, hp.out_channels) for b in dm.train_dataloader()])
        self.set_target_stats(y.to(self.target_mean.device))

    # ---------------------------------------------------------------- losses
    def _ensure_graph_buffers(self, batch):
        if self._physics is None:
            self._physics = PhysicsLoss(
                ybus=batch["ybus"].to(self.device),
                branch_from=batch["branch_from"].to(self.device),
                branch_to=batch["branch_to"].to(self.device),
                branch_max_s_pu=batch["branch_max_s_pu"].to(self.device),
                contingencies=batch.get("contingencies", torch.tensor([])).to(self.device),
                branch_y=batch["branch_y"].to(self.device) if batch.get("branch_y") is not None else None,
                v_min=self.hparams.v_min,
                v_max=self.hparams.v_max,
                lambda_power=self.hparams.lambda_power_balance,
                lambda_voltage=self.hparams.lambda_voltage_limit,
                lambda_branch=self.hparams.lambda_branch_capacity,
                relative_power=self.hparams.physics_relative,
            )
        if self._static_edges is None:
            self._static_edges = edge_index_from_ybus(batch["ybus"])
        if hasattr(self, "edge_gb") and not bool(self.edge_gb.any()):
            self.edge_gb.copy_(self.branch_features(self._physics.ybus_stack).to(self.edge_gb.device))
        if hasattr(self, "edge_w") and not bool(self.edge_w.any()):
            self.edge_w.copy_(self.admittance_weights(self._physics.ybus_stack).to(self.edge_w.device))

    def _shared_step(self, batch, stage):
        self._ensure_graph_buffers(batch)
        x, edges = self._as_sequence(batch)
        preds = self(x, edges)
        full_targets = batch["targets"]
        y = select_targets(full_targets, self.hparams.task, self.hparams.out_channels)
        p_, y_ = (preds / self.target_std, y / self.target_std) if self._per_bus() else (preds, y)
        if self.hparams.data_loss == "l1":
            data_loss = torch.nn.functional.l1_loss(p_, y_)
        else:
            data_loss = torch.nn.functional.mse_loss(p_, y_)

        topo = batch["topology_ids"]
        last_topo = topo[:, -1] if topo.dim() == 2 else topo
        gen = (preds[..., 2], preds[..., 3]) if preds.shape[-1] >= 4 else (None, None)
        phys = self._physics(preds[..., 0], preds[..., 1], full_targets, last_topo,
                             p_gen_pred=gen[0], q_gen_pred=gen[1])
        loss = data_loss + self.physics_weight() * phys["physics_loss"] if self.hparams.physics else data_loss

        bs = x.size(0)
        self.log(f"{stage}_loss", loss, prog_bar=True, batch_size=bs)
        self.log(f"{stage}_data_loss", data_loss, batch_size=bs)
        self.log(f"{stage}_power_balance", phys["power_balance_loss"], batch_size=bs)
        self.log(f"{stage}_voltage_limit", phys["voltage_limit_loss"], batch_size=bs)
        self.log(f"{stage}_branch_capacity", phys["branch_capacity_loss"], batch_size=bs)
        with torch.no_grad():
            err = (preds - y).abs()
            self.log(f"{stage}_mae_vm", err[..., 0].mean(), batch_size=bs)
            self.log(f"{stage}_mae_va", err[..., 1].mean(), batch_size=bs)
            if preds.shape[-1] >= 4:
                self.log(f"{stage}_mae_pg", err[..., 2].mean(), batch_size=bs)
                self.log(f"{stage}_mae_qg", err[..., 3].mean(), batch_size=bs)
        return loss

    def physics_weight(self) -> float:
        """Ramp the physics penalty linearly from 0 to 1 over the first
        ``physics_warmup_epochs`` epochs, so the model first learns a sensible
        state from the data before the constraint residuals dominate."""
        n = int(self.hparams.physics_warmup_epochs or 0)
        if n <= 0 or self._trainer is None:
            return 1.0
        return min(1.0, (self.current_epoch + 1) / n)

    def training_step(self, batch, _):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, _):
        return self._shared_step(batch, "val")

    def test_step(self, batch, _):
        return self._shared_step(batch, "test")

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate,
                               weight_decay=self.hparams.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=self.hparams.lr_patience,
                                                           factor=self.hparams.lr_factor)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "monitor": "val_data_loss"}}

    # Back-compat helper used by evaluation scripts
    def _get_physics_loss(self, batch):
        self._ensure_graph_buffers(batch)
        return self._physics


# --------------------------------------------------------------------- presets
PRESETS: dict[str, dict] = {
    "StandardGCN":    dict(encoder="gcn",    graph="static",  temporal="none", physics=False),
    "DynamicGCN":     dict(encoder="gcn",    graph="dynamic", temporal="none", physics=False),
    "PIGCN":          dict(encoder="gcn",    graph="dynamic", temporal="none", physics=True),
    "PIGCLSTM":       dict(encoder="gcn",    graph="dynamic", temporal="lstm", physics=True),
    "PIGCGRU":        dict(encoder="gcn",    graph="dynamic", temporal="gru",  physics=True),
    "PIResnetGCLSTM": dict(encoder="resgcn", graph="dynamic", temporal="lstm", physics=True),
    "PIResnetGCGRU":  dict(encoder="resgcn", graph="dynamic", temporal="gru",  physics=True),
    # Baselines requested by the reviewers (R1.8)
    "MLP":            dict(encoder="mlp_global", graph="static", temporal="none", physics=False),
    "NodeMLP":        dict(encoder="mlp",        graph="static", temporal="none", physics=False),
    # Attention encoder with line parameters as edge features (revision)
    "GT":             dict(encoder="transformer", graph="dynamic", temporal="none", physics=False),
    "PIGT":           dict(encoder="transformer", graph="dynamic", temporal="none", physics=True),
    "PIGTLSTM":       dict(encoder="transformer", graph="dynamic", temporal="lstm", physics=True),
    # Whole-grid MLP trained with the same physics loss, to separate the effect
    # of the physics term from that of the graph encoder.
    "PIMLP":          dict(encoder="mlp_global", graph="static", temporal="none", physics=True),
}


def make_preset_class(name: str, preset: dict):
    def __init__(self, **kwargs):
        merged = {**kwargs, **preset}
        GridModel.__init__(self, **merged)
    return type(name, (GridModel,), {"__init__": __init__, "PRESET": preset, "__module__": __name__,
                                      "__doc__": f"{name} preset: {preset}"})


# Module-level classes so checkpoints and pickling can find them by name.
for _name, _preset in PRESETS.items():
    globals()[_name] = make_preset_class(_name, _preset)


def is_temporal(model_name: str, overrides: dict | None = None) -> bool:
    cfg = dict(PRESETS.get(model_name, {}))
    cfg.update(overrides or {})
    return cfg.get("temporal", "none") != "none"
