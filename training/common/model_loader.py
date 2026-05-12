from __future__ import annotations

from typing import Any, Callable

from training.common.checkpoints import load_checkpoint
from training.common.interfaces import DetectorModel

ModelBuilder = Callable[[Any], DetectorModel]


def _build_craft_base(config: Any) -> DetectorModel:
    from training.craft.src.craftlab.models.craft_base import (
        CraftBaseModel,
        CraftPostprocessConfig,
    )

    if hasattr(config, "model") and getattr(config.model, "get", None):
        postprocess_cfg = getattr(config.model, "postprocess", {})
        if postprocess_cfg:
            postprocess = CraftPostprocessConfig(**dict(postprocess_cfg))
        else:
            postprocess = CraftPostprocessConfig()
        amp = bool(getattr(config.model, "amp", False))
    else:
        postprocess = CraftPostprocessConfig(
            text_threshold=float(getattr(config, "text_threshold", 0.7)),
            link_threshold=float(getattr(config, "link_threshold", 0.4)),
            low_text=float(getattr(config, "low_text", 0.4)),
            poly=bool(getattr(config, "poly", False)),
        )
        amp = False

    return CraftBaseModel(pretrained=False, amp=amp, postprocess=postprocess)


def _build_craft_phase2(config: Any) -> DetectorModel:
    from training.phase2.train import build_model

    return build_model(config)


def _build_craft_phase5(config: Any) -> DetectorModel:
    from training.phase5.train import build_model

    return build_model(config)


def _build_craft_phase6(config: Any) -> DetectorModel:
    from training.phase6.train import build_model

    return build_model(config)


def _build_craft_phase3_convnext(config: Any) -> DetectorModel:
    from training.phase3.train import build_model

    return build_model(config)


def _build_craft_phase4_convnext(config: Any) -> DetectorModel:
    from training.phase4.train import build_model

    return build_model(config)


MODEL_BUILDERS: dict[str, ModelBuilder] = {
    "craft_base": _build_craft_base,
    "craft_phase2": _build_craft_phase2,
    "craft_phase5": _build_craft_phase5,
    "craft_phase6": _build_craft_phase6,
    "craft_phase3_convnext": _build_craft_phase3_convnext,
    "craft_phase4_convnext": _build_craft_phase4_convnext,
}


def build_model_from_family(model_family: str, config: Any) -> DetectorModel:
    try:
        builder = MODEL_BUILDERS[model_family]
    except KeyError as exc:
        known = ", ".join(sorted(MODEL_BUILDERS))
        raise ValueError(
            f"Unknown model family '{model_family}'. Known model families: {known}"
        ) from exc
    return builder(config)


def load_model_for_eval(
    model_family: str,
    *,
    config: Any,
    checkpoint_path: str,
    map_location: Any = None,
    strict: bool = True,
    device: Any = None,
) -> DetectorModel:
    model = build_model_from_family(model_family, config)
    model.load_from_checkpoint(
        checkpoint_path,
        map_location=map_location,
        strict=strict,
    )
    checkpoint = load_checkpoint(checkpoint_path, map_location=map_location)
    ema_state = checkpoint.get("ema_state")
    if isinstance(ema_state, dict):
        shadow = ema_state.get("shadow")
        if isinstance(shadow, dict):
            model.load_state_dict(shadow, strict=False)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model
