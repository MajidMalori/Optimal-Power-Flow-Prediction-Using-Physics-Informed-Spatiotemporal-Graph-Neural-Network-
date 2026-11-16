"""Models and data module exports."""

from .data_module import PowerFlowDataModule


SPATIAL_MODELS = {"StandardGCN", "DynamicGCN", "PIGCN", "MLP", "NodeMLP", "PIMLP", "GT", "PIGT"}
RECURRENT_MODELS = {"PIGCLSTM", "PIGCGRU", "PIResnetGCLSTM", "PIResnetGCGRU", "PIGTLSTM"}


def get_model_registry():
    """Named presets of the single configurable ``GridModel`` (see base.py),
    plus ``GridModel`` itself for ablation runs."""
    from . import base

    registry = {name: getattr(base, name) for name in base.PRESETS}
    registry["GridModel"] = base.GridModel
    return registry


_EXPORTS = {
    "StandardGCN": (".base", "StandardGCN"),
    "DynamicGCN": (".base", "DynamicGCN"),
    "PIGCN": (".base", "PIGCN"),
    "PIGCLSTM": (".base", "PIGCLSTM"),
    "PIGCGRU": (".base", "PIGCGRU"),
    "PIResnetGCLSTM": (".base", "PIResnetGCLSTM"),
    "PIResnetGCGRU": (".base", "PIResnetGCGRU"),
    "PhysicsLoss": (".physics_loss", "PhysicsLoss"),
    "GridModel": (".base", "GridModel"),
    "MLP": (".base", "MLP"),
    "PIMLP": (".base", "PIMLP"),
    "GT": (".base", "GT"),
    "PIGT": (".base", "PIGT"),
    "PIGTLSTM": (".base", "PIGTLSTM"),
    "NodeMLP": (".base", "NodeMLP"),
}


def __getattr__(name: str):
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        from importlib import import_module

        mod = import_module(mod_name, package=__name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PowerFlowDataModule",
    "SPATIAL_MODELS",
    "RECURRENT_MODELS",
    "get_model_registry",
    "StandardGCN",
    "DynamicGCN",
    "PIGCN",
    "PIGCLSTM",
    "PIGCGRU",
    "PIResnetGCLSTM",
    "PIResnetGCGRU",
    "PhysicsLoss",
    "GridModel",
    "MLP",
    "NodeMLP",
]
