from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import torch
import yaml
from training.phase6.config.load_config import ConfigNode, load_config
from training.phase6.models import CraftPhase6Model, CraftPhase6PostprocessConfig
from training.phase6.runner import Phase6CraftRunner


def build_model(config: ConfigNode) -> CraftPhase6Model:
    postprocess = CraftPhase6PostprocessConfig(**dict(config.model.postprocess))
    return CraftPhase6Model(
        pretrained=bool(config.model.get("pretrained", False)),
        freeze=bool(config.model.get("freeze", False)),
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
    parser = argparse.ArgumentParser(description="Phase-6 CRAFT training")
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
    config["runtime"]["entrypoint"] = "training.phase6.train"
    config["runtime"]["argv"] = list(sys.argv)
    model = build_model(config)
    runner = Phase6CraftRunner()
    result = runner.fit(model, config)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
