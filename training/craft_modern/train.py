from __future__ import annotations

import argparse
import json
import sys

from training.craft_modern.config.load_config import ConfigNode, load_config
from training.craft_modern.models import CraftPhase2Model, CraftPhase2PostprocessConfig
from training.craft_modern.runners import Phase2CraftRunner


def build_model(config: ConfigNode) -> CraftPhase2Model:
    postprocess = CraftPhase2PostprocessConfig(**dict(config.model.postprocess))
    return CraftPhase2Model(
        pretrained=bool(config.model.get("pretrained", False)),
        freeze=bool(config.model.get("freeze", False)),
        amp=bool(config.model.amp),
        postprocess=postprocess,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase-2 modern CRAFT training")
    parser.add_argument("--yaml", required=True, help="Config path relative to config/")
    args = parser.parse_args()

    config = ConfigNode(load_config(args.yaml))
    config.setdefault("runtime", {})
    config["runtime"]["config_name"] = args.yaml
    config["runtime"]["entrypoint"] = "training.craft_modern.train"
    config["runtime"]["argv"] = list(sys.argv)
    model = build_model(config)
    runner = Phase2CraftRunner()
    result = runner.fit(model, config)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
