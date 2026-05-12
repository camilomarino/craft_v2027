from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn


@dataclass(frozen=True)
class SourceDatasetLossGroup:
    name: str
    datasets: tuple[str, ...]
    weight: float


class SourceDatasetWeightedLoss(nn.Module):
    """Run the base dense loss per source group and combine configured weights."""

    def __init__(
        self,
        base_loss: nn.Module,
        *,
        groups: Sequence[SourceDatasetLossGroup],
        strict: bool = True,
    ) -> None:
        super().__init__()
        if not groups:
            raise ValueError("source_dataset loss weighting requires at least one group.")
        self.base_loss = base_loss
        self.groups = tuple(groups)
        self.strict = bool(strict)
        self.last_source_losses: dict[str, torch.Tensor] = {}
        self._validate_groups()

    @classmethod
    def from_config(cls, base_loss: nn.Module, config: Any) -> "SourceDatasetWeightedLoss":
        groups = []
        for group_cfg in config.get("groups", []):
            groups.append(
                SourceDatasetLossGroup(
                    name=str(group_cfg["name"]),
                    datasets=tuple(
                        str(dataset) for dataset in group_cfg.get("datasets", [])
                    ),
                    weight=float(group_cfg.get("weight", 0.0)),
                )
            )
        return cls(base_loss, groups=groups, strict=bool(config.get("strict", True)))

    def _validate_groups(self) -> None:
        names = [group.name for group in self.groups]
        if len(set(names)) != len(names):
            raise ValueError("source_dataset loss group names must be unique.")

        explicit_datasets: set[str] = set()
        for group in self.groups:
            if not group.datasets:
                raise ValueError(
                    f"source_dataset loss group '{group.name}' has no datasets."
                )
            if not torch.isfinite(torch.tensor(group.weight)):
                raise ValueError(
                    f"source_dataset loss group '{group.name}' has non-finite weight."
                )
            if group.weight < 0:
                raise ValueError(
                    f"source_dataset loss group '{group.name}' has negative weight."
                )
            for dataset in group.datasets:
                if dataset == "__other__":
                    continue
                if dataset in explicit_datasets:
                    raise ValueError(
                        f"source_dataset '{dataset}' appears in multiple loss groups."
                    )
                explicit_datasets.add(dataset)

    def forward(
        self,
        region_scores_label: torch.Tensor,
        affinity_scores_label: torch.Tensor,
        region_scores_pre: torch.Tensor,
        affinity_scores_pre: torch.Tensor,
        mask: torch.Tensor,
        neg_rto: float,
        n_min_neg: int,
        *,
        source_dataset: Sequence[str] | None = None,
    ) -> torch.Tensor:
        if source_dataset is None:
            if self.strict:
                raise ValueError(
                    "source_dataset loss weighting is enabled but batch metadata "
                    "does not include source_dataset."
                )
            return self.base_loss(
                region_scores_label,
                affinity_scores_label,
                region_scores_pre,
                affinity_scores_pre,
                mask,
                neg_rto,
                n_min_neg,
            )

        batch_size = int(region_scores_label.shape[0])
        if len(source_dataset) != batch_size:
            raise ValueError(
                "source_dataset length must match dense target batch size: "
                f"{len(source_dataset)} != {batch_size}."
            )

        group_indices = self._group_indices(tuple(str(name) for name in source_dataset))
        present_groups = [
            (group, group_indices[group.name])
            for group in self.groups
            if group.weight > 0 and group_indices[group.name]
        ]
        if not present_groups:
            raise ValueError("source_dataset loss weighting found no present groups.")

        weight_sum = sum(group.weight for group, _ in present_groups)
        if weight_sum <= 0:
            raise ValueError("source_dataset loss weighting has no positive weights.")

        loss = region_scores_pre.new_zeros(())
        self.last_source_losses = {}
        for group, indices in present_groups:
            index = torch.as_tensor(indices, device=region_scores_label.device)
            group_loss = self.base_loss(
                region_scores_label.index_select(0, index),
                affinity_scores_label.index_select(0, index),
                region_scores_pre.index_select(0, index),
                affinity_scores_pre.index_select(0, index),
                mask.index_select(0, index),
                neg_rto,
                n_min_neg,
            )
            normalized_weight = group.weight / weight_sum
            loss = loss + group_loss * normalized_weight
            self.last_source_losses[group.name] = group_loss.detach()
            self.last_source_losses[f"{group.name}_weight"] = (
                group_loss.detach().new_tensor(normalized_weight)
            )

        return loss

    def _group_indices(self, source_dataset: tuple[str, ...]) -> dict[str, list[int]]:
        assigned = [False for _ in source_dataset]
        indices_by_group: dict[str, list[int]] = {
            group.name: [] for group in self.groups
        }
        other_groups = [group for group in self.groups if "__other__" in group.datasets]

        for group in self.groups:
            explicit = {dataset for dataset in group.datasets if dataset != "__other__"}
            for index, dataset in enumerate(source_dataset):
                if dataset in explicit:
                    indices_by_group[group.name].append(index)
                    assigned[index] = True

        unassigned = [
            (index, dataset)
            for index, dataset in enumerate(source_dataset)
            if not assigned[index]
        ]
        if unassigned and other_groups:
            other_name = other_groups[0].name
            indices_by_group[other_name].extend(index for index, _ in unassigned)
            for index, _ in unassigned:
                assigned[index] = True

        if self.strict:
            missing = sorted(
                {
                    dataset
                    for is_assigned, dataset in zip(assigned, source_dataset)
                    if not is_assigned
                }
            )
            if missing:
                raise ValueError(
                    "source_dataset loss weighting has no group for datasets: "
                    + ", ".join(missing)
                )

        return indices_by_group
