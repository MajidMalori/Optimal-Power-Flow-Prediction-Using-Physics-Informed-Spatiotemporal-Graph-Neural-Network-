import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
import lightning as L


def edge_index_from_ybus(ybus: torch.Tensor) -> torch.Tensor:
    """Edges = off-diagonal non-zeros of Ybus (lines and transformers)."""
    off = torch.abs(ybus).clone()
    off.fill_diagonal_(0)
    return (off > 1e-6).nonzero().t().contiguous()


class _TopologyEdges:
    """Edge index per topology id (0 = base), built once from the Ybus stack so
    the base graph and switched graphs are constructed the same way."""
    def __init__(self, ybus_base, contingencies, adj):
        self._cache = {0: adj if ybus_base is None else edge_index_from_ybus(ybus_base)}
        self._cont = contingencies

    def __call__(self, topo_id: int) -> torch.Tensor:
        if topo_id not in self._cache:
            self._cache[topo_id] = edge_index_from_ybus(self._cont[topo_id - 1])
        return self._cache[topo_id]


def valid_window_starts(valid, segment_ids, seq_len: int) -> torch.Tensor:
    """Start indices of windows of ``seq_len`` steps that are all valid and
    lie inside one renewable-fraction segment."""
    n = len(valid)
    if n < seq_len:
        return torch.zeros(0, dtype=torch.long)
    ok = valid.bool()
    if seq_len == 1:
        return ok.nonzero().flatten()
    win_ok = ok.unfold(0, seq_len, 1).all(dim=1)
    seg = segment_ids.unfold(0, seq_len, 1)
    same_seg = (seg == seg[:, :1]).all(dim=1)
    return (win_ok & same_seg).nonzero().flatten()


class PowerFlowDataset(Dataset):
    """
    Dataset for spatial-only models (StandardGCN, DynamicGCN, PIGCN).
    Returns individual timesteps.
    """
    def __init__(self, features, targets, topology_ids, ybus_base, contingencies, cont_timesteps, adj,
                 valid=None, segment_ids=None, context=1):
        self.features = features
        self.targets = targets
        self.topology_ids = topology_ids
        self.ybus_base = ybus_base
        self.contingencies = contingencies
        self.cont_timesteps = cont_timesteps
        self.adj = adj
        n = len(features)
        valid = torch.ones(n, dtype=torch.bool) if valid is None else valid
        segment_ids = torch.zeros(n, dtype=torch.long) if segment_ids is None else segment_ids
        # With context > 1 only steps that end a valid window of that length are
        # used, so spatial and temporal models are scored on the same samples.
        self.index = valid_window_starts(valid, segment_ids, context) + (context - 1)
        self._edges = _TopologyEdges(ybus_base, contingencies, adj)

    def __len__(self):
        return len(self.index)

    def _get_edge_index(self, idx):
        return self._edges(int(self.topology_ids[idx].item()))

    def __getitem__(self, i):
        idx = int(self.index[i])
        return {
            "features": self.features[idx],
            "targets": self.targets[idx],
            "topology_id": self.topology_ids[idx],
            "edge_index": self._get_edge_index(idx)
        }


class SpatioTemporalDataset(Dataset):
    """
    Dataset for spatio-temporal models (LSTM/GRU).
    Returns sequences of length `seq_len`.
    """
    def __init__(self, features, targets, topology_ids, ybus_base, contingencies, cont_timesteps, adj, seq_len,
                 valid=None, segment_ids=None):
        self.features = features
        self.targets = targets
        self.topology_ids = topology_ids
        self.ybus_base = ybus_base
        self.contingencies = contingencies
        self.cont_timesteps = cont_timesteps
        self.adj = adj
        self.seq_len = seq_len
        n = len(features)
        valid = torch.ones(n, dtype=torch.bool) if valid is None else valid
        segment_ids = torch.zeros(n, dtype=torch.long) if segment_ids is None else segment_ids
        self.index = valid_window_starts(valid, segment_ids, seq_len)
        self._edges = _TopologyEdges(ybus_base, contingencies, adj)

    def __len__(self):
        return len(self.index)

    def _get_edge_index(self, idx):
        return self._edges(int(self.topology_ids[idx].item()))

    def __getitem__(self, i):
        idx = int(self.index[i])
        feat_seq = self.features[idx : idx + self.seq_len]
        # Target is the prediction for the end of the sequence
        # targets shape: (T, num_nodes, num_features)
        target = self.targets[idx + self.seq_len - 1]
        
        topo_ids_seq = self.topology_ids[idx : idx + self.seq_len]
        edge_index_seq = [self._get_edge_index(i) for i in range(idx, idx + self.seq_len)]
        
        return {
            "features": feat_seq,
            "targets": target,
            "topology_ids": topo_ids_seq,
            "edge_index_seq": edge_index_seq
        }


class PowerFlowDataModule(L.LightningDataModule):
    def __init__(self, data_dir: str, case_name: str, batch_size: int = 32, seq_len: int = 1, task: str = None,
                 align_seq_len: int = 1, num_workers: int = 0):
        super().__init__()
        # New layout: data/prep/<task>/<case>; old layout data/prep/<case> still works.
        task_dir = os.path.join(data_dir, task, case_name) if task else None
        self.task = task
        self.data_dir = task_dir if task_dir and os.path.isdir(task_dir) else os.path.join(data_dir, case_name)
        self.batch_size = batch_size
        self.seq_len = seq_len
        # Spatial models (seq_len 1) can be restricted to the same target steps
        # as temporal models with window length ``align_seq_len``.
        self.align_seq_len = max(1, int(align_seq_len))
        # On Linux, fork-based workers speed up 60k-sample training; keep 0 on Windows spawn.
        self.num_workers = int(num_workers) if os.name != "nt" else 0
        self.meta = {}

    def setup(self, stage=None):
        with open(os.path.join(self.data_dir, 'normalization.json')) as f:
            self.meta = json.load(f)

        self.ybus_base = torch.load(os.path.join(self.data_dir, 'ybus_base.pt'), weights_only=True)
        self.adj = torch.load(os.path.join(self.data_dir, 'adjacency.pt'), weights_only=True)
        
        cont_path = os.path.join(self.data_dir, 'ybus_contingencies.pt')
        self.contingencies = torch.load(cont_path, weights_only=True) if os.path.exists(cont_path) else torch.tensor([])
        
        ts_path = os.path.join(self.data_dir, 'ybus_contingency_timesteps.pt')
        self.cont_timesteps = torch.load(ts_path, weights_only=True) if os.path.exists(ts_path) else torch.tensor([])

        # Load branch constraint data for physics-informed loss
        bf_path = os.path.join(self.data_dir, 'branch_from.pt')
        bt_path = os.path.join(self.data_dir, 'branch_to.pt')
        bm_path = os.path.join(self.data_dir, 'branch_max_s_pu.pt')
        self.branch_from = torch.load(bf_path, weights_only=True) if os.path.exists(bf_path) else torch.tensor([], dtype=torch.int64)
        self.branch_to = torch.load(bt_path, weights_only=True) if os.path.exists(bt_path) else torch.tensor([], dtype=torch.int64)
        self.branch_max_s_pu = torch.load(bm_path, weights_only=True) if os.path.exists(bm_path) else torch.tensor([], dtype=torch.float32)
        # Exact pi-model branch admittances per topology [K, L, 4]; older datasets lack them.
        by_path = os.path.join(self.data_dir, 'branch_y_topologies.pt')
        self.branch_y = torch.load(by_path, weights_only=True) if os.path.exists(by_path) else None

        def load_split(split):
            d = self.data_dir
            f = torch.load(os.path.join(d, f'{split}_features.pt'), weights_only=True)
            t = torch.load(os.path.join(d, f'{split}_targets.pt'), weights_only=True)
            topo = torch.load(os.path.join(d, f'{split}_topology_ids.pt'), weights_only=True)
            vp, sp = os.path.join(d, f'{split}_valid.pt'), os.path.join(d, f'{split}_segment_ids.pt')
            valid = torch.load(vp, weights_only=True) if os.path.exists(vp) else None
            seg = torch.load(sp, weights_only=True).long() if os.path.exists(sp) else None
            return f, t, topo, valid, seg

        def make(split):
            f, t, topo, valid, seg = load_split(split)
            args = (f, t, topo, self.ybus_base, self.contingencies, self.cont_timesteps, self.adj)
            if self.seq_len > 1:
                return SpatioTemporalDataset(*args, self.seq_len, valid=valid, segment_ids=seg)
            return PowerFlowDataset(*args, valid=valid, segment_ids=seg, context=self.align_seq_len)

        if stage == 'fit' or stage is None:
            self.train_dataset = make('train')
            self.val_dataset = make('val')
        if stage == 'test' or stage is None:
            self.test_dataset = make('test')

    def collate_fn(self, batch):
        """Custom collate function to handle variable-sized edge indices."""
        features = torch.stack([item["features"] for item in batch])
        full_targets = torch.stack([item["targets"] for item in batch])
        
        result = {
            "features": features,
            "targets": full_targets,
            "ybus": self.ybus_base,
            "contingencies": self.contingencies,
            "branch_from": self.branch_from,
            "branch_to": self.branch_to,
            "branch_max_s_pu": self.branch_max_s_pu,
        }
        if self.branch_y is not None:
            result["branch_y"] = self.branch_y
        
        if self.seq_len > 1:
            result["topology_ids"] = torch.stack([item["topology_ids"] for item in batch])
            result["edge_index_seq"] = [item["edge_index_seq"] for item in batch]
        else:
            result["topology_ids"] = torch.stack([item["topology_id"] for item in batch])
            result["edge_index"] = [item["edge_index"] for item in batch]
        
        return result

    def _loader_kwargs(self):
        return dict(
            batch_size=self.batch_size,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    def train_dataloader(self):
        return DataLoader(self.train_dataset, shuffle=True, **self._loader_kwargs())

    def val_dataloader(self):
        return DataLoader(self.val_dataset, shuffle=False, **self._loader_kwargs())

    def test_dataloader(self):
        return DataLoader(self.test_dataset, shuffle=False, **self._loader_kwargs())
