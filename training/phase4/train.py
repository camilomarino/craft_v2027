from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import torch
import yaml
from training.phase4.config.load_config import ConfigNode, load_config
from training.phase4.models import (
    ConvNextPhase4Model,
    ConvNextPhase4PostprocessConfig,
)
from training.phase4.runner import Phase4CraftRunner


def _as_int_list(value: Any, *, default: list[int]) -> list[int]:
    if value is None:
        return list(default)
    return [int(item) for item in value]


def build_model(config: ConfigNode) -> ConvNextPhase4Model:
    postprocess = ConvNextPhase4PostprocessConfig(**dict(config.model.postprocess))
    return ConvNextPhase4Model(
        pretrained_name=config.model.get("pretrained_name"),
        use_hf_backbone=bool(config.model.get("use_hf_backbone", False)),
        encoder_depths=_as_int_list(
            config.model.get("encoder_depths"),
            default=[3, 3, 9, 3],
        ),
        encoder_dims=_as_int_list(
            config.model.get("encoder_dims"),
            default=[96, 192, 384, 768],
        ),
        decoder_channels=_as_int_list(
            config.model.get("decoder_channels"),
            default=[256, 192, 128, 64, 32],
        ),
        pyramid_channels=(
            int(config.model.pyramid_channels)
            if config.model.get("pyramid_channels") is not None
            else None
        ),
        detail_channels=(
            int(config.model.detail_channels)
            if config.model.get("detail_channels") is not None
            else None
        ),
        head_channels=(
            int(config.model.head_channels)
            if config.model.get("head_channels") is not None
            else None
        ),
        shallow_channels=int(config.model.get("shallow_channels", 32)),
        decoder_norm=str(config.model.get("decoder_norm", "groupnorm")),
        amp=bool(config.model.amp),
        postprocess=postprocess,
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


def configure_runtime() -> None:
    try:
        torch.multiprocessing.set_sharing_strategy("file_system")
    except RuntimeError:
        # The sharing strategy can only be set once per interpreter process.
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase4 ConvNeXt CRAFT training")
    parser.add_argument("--yaml", required=True, help="Config path relative to config/")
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

    configure_runtime()
    config = ConfigNode(config_data)
    config.setdefault("runtime", {})
    config["runtime"]["config_name"] = args.yaml
    config["runtime"]["entrypoint"] = "training.phase4.train"
    config["runtime"]["argv"] = list(sys.argv)
    model = build_model(config)
    runner = Phase4CraftRunner()
    result = runner.fit(model, config)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
