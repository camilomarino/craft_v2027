from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch


def strip_module_prefix(state_dict: dict[str, Any]) -> OrderedDict[str, Any]:
    """Normalize DataParallel / DDP keys into a plain state dict."""

    if not state_dict:
        return OrderedDict()

    first_key = next(iter(state_dict))
    start_idx = 1 if first_key.startswith("module.") else 0
    normalized = OrderedDict()
    for key, value in state_dict.items():
        name = ".".join(key.split(".")[start_idx:])
        normalized[name] = value
    return normalized


def build_checkpoint_payload(
    *,
    model_state: dict[str, Any],
    step: int | None = None,
    optimizer_state: dict[str, Any] | None = None,
    scaler_state: dict[str, Any] | None = None,
    model_family: str | None = None,
    family_state_key: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "format_version": 1,
        "model": model_state,
    }
    if step is not None:
        payload["step"] = step
        payload["iter"] = step  # backward compatibility with the current trainer
    if model_family is not None:
        payload["model_family"] = model_family
    if family_state_key is not None:
        payload[family_state_key] = model_state
    if optimizer_state is not None:
        payload["optimizer"] = optimizer_state
    if scaler_state is not None:
        payload["scaler"] = scaler_state
    if extra:
        payload.update(extra)
    return payload


def save_checkpoint(
    path: str | Path,
    *,
    model_state: dict[str, Any],
    step: int | None = None,
    optimizer_state: dict[str, Any] | None = None,
    scaler_state: dict[str, Any] | None = None,
    model_family: str | None = None,
    family_state_key: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    payload = build_checkpoint_payload(
        model_state=model_state,
        step=step,
        optimizer_state=optimizer_state,
        scaler_state=scaler_state,
        model_family=model_family,
        family_state_key=family_state_key,
        extra=extra,
    )
    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: Any = None) -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location)
    if isinstance(payload, dict):
        return payload
    return {"model": payload}


def get_model_state(
    checkpoint: dict[str, Any],
    preferred_keys: tuple[str, ...] = ("model", "craft"),
) -> OrderedDict[str, Any]:
    for key in preferred_keys:
        state = checkpoint.get(key)
        if isinstance(state, dict):
            return strip_module_prefix(state)

    if all(isinstance(key, str) for key in checkpoint.keys()):
        return strip_module_prefix(checkpoint)

    known = ", ".join(preferred_keys)
    raise KeyError(f"Checkpoint does not contain a model state under any of: {known}")


def checkpoint_step(checkpoint: dict[str, Any]) -> int | None:
    return checkpoint.get("step", checkpoint.get("iter"))

