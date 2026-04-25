# Training Docs

This directory holds roadmap and strategy documents that apply to the whole training stack, not just the frozen CRAFT baseline.

- [roadmap/ROADMAP.md](roadmap/ROADMAP.md): long-term modernization roadmap for the training platform.
- [roadmap/APPLY_TO_CURRENT_PHASES.md](roadmap/APPLY_TO_CURRENT_PHASES.md): concrete ideas from the roadmap that apply to the current phase folders.
- [roadmap/PHASE4_CHARACTER_AUXILIARY_TRAINING.md](roadmap/PHASE4_CHARACTER_AUXILIARY_TRAINING.md): phase 4 design for canonical word-crop training and auxiliary character classification.
- [models/ADDING_MODEL.md](models/ADDING_MODEL.md): how to add or evolve a detector family while preserving the shared eval contract.
- [datasets/DATASET_FORMAT.md](datasets/DATASET_FORMAT.md): dataset layout, GT examples, and adapter/dataloader contract.
- [status/TRAINING_STATUS.md](status/TRAINING_STATUS.md): current checkpoint inventory and resume notes.
- [notebooks/craft_base_heatmaps.ipynb](notebooks/craft_base_heatmaps.ipynb): exploratory heatmap inspection notebook.

Baseline-specific documentation stays under `training/craft/docs/`.
