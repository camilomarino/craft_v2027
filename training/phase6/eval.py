from __future__ import annotations

import argparse
import json
from typing import Any

import torch
import yaml

from training.common import (
    evaluator_for_dataset,
    evaluate_samples,
    load_eval_samples,
    load_model_for_eval,
)
from training.phase6.config.load_config import ConfigNode, load_config
from training.phase6.tiled_evaluation import (
    evaluate_samples_tiled,
    tiled_eval_config_from_mapping,
)


def parse_override_assignment(assignment: str) -> tuple[list[str], Any]:
    if "=" not in assignment:
        raise ValueError(
            f"Invalid override '{assignment}'. Expected KEY=VALUE syntax."
        )

    key, raw_value = assignment.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(
            f"Invalid override '{assignment}'. Override key must not be empty."
        )
    return key.split("."), yaml.safe_load(raw_value)


def apply_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    for assignment in overrides:
        path, value = parse_override_assignment(assignment)
        node = config
        for key in path[:-1]:
            current = node.get(key)
            if current is None:
                node[key] = {}
                current = node[key]
            elif not isinstance(current, dict):
                raise ValueError(
                    "Cannot set override on non-mapping path "
                    f"'{'.'.join(path[:-1])}'."
                )
            node = current
        node[path[-1]] = value
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase-6 CRAFT evaluation")
    parser.add_argument("--yaml", required=True, help="Config path relative to config/")
    parser.add_argument(
        "--checkpoint", required=True, help="Checkpoint to load before evaluation."
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override config values using dotted KEY=VALUE assignments.",
    )
    args = parser.parse_args()

    try:
        config_data = apply_overrides(load_config(args.yaml), args.set)
    except ValueError as exc:
        parser.error(str(exc))

    config = ConfigNode(config_data)
    device = torch.device(config.train.device)
    model = load_model_for_eval(
        "craft_phase6",
        config=config,
        checkpoint_path=args.checkpoint,
        map_location=device,
        strict=bool(config.train.get("strict_checkpoint_load", True)),
        device=device,
    )
    samples = load_eval_samples(
        str(config.eval.dataset_name),
        root=config.eval.root,
        split=str(getattr(config.eval, "split", "test")),
        max_samples=int(getattr(config.eval, "max_samples", 0) or 0),
    )
    evaluator = evaluator_for_dataset(str(config.eval.dataset_name))
    tiling_config = tiled_eval_config_from_mapping(getattr(config.eval, "tiling", None))
    if tiling_config is not None:
        metrics = evaluate_samples_tiled(
            model,
            samples,
            device=device,
            tiling=tiling_config,
            evaluator=evaluator,
        )
    else:
        metrics = evaluate_samples(
            model,
            samples,
            device=device,
            canvas_size=int(config.eval.canvas_size),
            mag_ratio=float(config.eval.mag_ratio),
            evaluator=evaluator,
        )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
