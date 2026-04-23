from .async_icdar import AsyncPseudoLabelIcdarDataset
from .adapters import (
    DATASET_ADAPTERS,
    Icdar2015Adapter,
    SynthTextAdapter,
    load_icdar2015_eval_samples,
)

__all__ = [
    "DATASET_ADAPTERS",
    "AsyncPseudoLabelIcdarDataset",
    "Icdar2015Adapter",
    "SynthTextAdapter",
    "load_icdar2015_eval_samples",
]
