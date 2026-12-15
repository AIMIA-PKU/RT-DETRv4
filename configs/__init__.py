"""Paths to the YAML presets distributed with RT-DETRv4."""

from pathlib import Path


def config_path(name: str) -> Path:
    """Locate a preset such as rtv4/rtv4_hgnetv2_s_coco.yml."""
    root = Path(__file__).resolve().parent
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.suffix != ".yml" or not path.is_file():
        raise FileNotFoundError(f"Unknown RT-DETRv4 configuration: {name}")
    return path
