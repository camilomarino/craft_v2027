from __future__ import annotations

import argparse
import json

import torch

from training.common import (
    PolygonIoUEvaluator,
    evaluate_samples,
    load_eval_samples,
    load_model_for_eval,
)
from training.craft_modern.config.load_config import ConfigNode, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase-2 modern CRAFT evaluation")
    parser.add_argument("--yaml", required=True, help="Config path relative to config/")
    parser.add_argument(
        "--checkpoint", required=True, help="Checkpoint to load before evaluation."
    )
    args = parser.parse_args()

    config = ConfigNode(load_config(args.yaml))
    device = torch.device(config.train.device)
    model = load_model_for_eval(
        "craft_phase2",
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
    )
    metrics = evaluate_samples(
        model,
        samples,
        device=device,
        canvas_size=int(config.eval.canvas_size),
        mag_ratio=float(config.eval.mag_ratio),
        evaluator=PolygonIoUEvaluator(),
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
