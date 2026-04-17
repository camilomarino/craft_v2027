from __future__ import annotations

import os
from functools import reduce
from typing import Any

import yaml

from craftlab.paths import resolve_config_tree

CONFIG_PATH = os.path.dirname(__file__)


def load_config(config_name: str) -> dict[str, Any]:
    with open(
        os.path.join(CONFIG_PATH, config_name) + ".yaml", encoding="utf-8"
    ) as file:
        config = yaml.safe_load(file)
    return resolve_config_tree(config)


def load_yaml(config_name: str) -> dict[str, Any]:
    """Backward-compatible alias for the legacy config loader name."""

    return load_config(config_name)


class ConfigNode(dict):
    """Dictionary wrapper with dotted-path access for legacy training configs."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError:
            return super().__getattribute__(key)
        if isinstance(value, dict):
            return ConfigNode(value)
        return value

    def __getitem__(self, key: str | list[str] | tuple[str, ...]) -> Any:
        if isinstance(key, str) and "." in key:
            key = key.split(".")
        if isinstance(key, (list, tuple)):
            return reduce(lambda data, nested_key: data[nested_key], key, self)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if isinstance(key, str) and "." in key:
            try:
                return self[key]
            except KeyError:
                return default
        return super().get(key, default=default)


class DotDict(ConfigNode):
    """Backward-compatible alias for the legacy config node name."""
