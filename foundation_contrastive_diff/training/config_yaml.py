"""YAML configs with single inheritance: `base: other.yaml` (relative to the file) is loaded first and the
file's own keys override it. Lightweight (no torch) so shell launchers can read values quickly."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml


def read_config(path, _seen=()):
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"Config inheritance cycle at {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = data.pop("base", None)
    if not base:
        return data
    merged = read_config(path.parent / base, (*_seen, path))
    merged.update(data)
    return merged


if __name__ == "__main__":  # python -m training.config_yaml CONFIG KEY
    print(read_config(sys.argv[1])[sys.argv[2]])
