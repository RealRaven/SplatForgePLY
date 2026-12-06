"""Load and validate JSON quality presets."""

from __future__ import annotations

import json
from pathlib import Path
from splatforgeply.exceptions import PresetError


def load_preset(name: str) -> dict:
    """Load a preset by name (e.g., 'fast', 'balanced', 'high_quality').

    Args:
        name: The name of the preset (without the .json extension).

    Returns:
        A dictionary of conversion options.

    Raises:
        PresetError: If the preset does not exist or is invalid JSON.
    """
    preset_dir = Path(__file__).parent
    path = preset_dir / f"{name}.json"

    if not path.exists():
        raise PresetError(f"Preset '{name}' not found at {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise PresetError(f"Invalid JSON in preset '{name}': {e}") from e