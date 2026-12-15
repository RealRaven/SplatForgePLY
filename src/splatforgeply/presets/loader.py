"""Load and validate JSON quality presets."""

from __future__ import annotations

import json
from pathlib import Path

from splatforgeply.exceptions import PresetError


def load_preset(name: str, preset_dir: Path | str | None = None) -> dict:
    """Load a preset by name (e.g., 'fast', 'balanced', 'high_quality').

    Args:
        name: The name of the preset (without the .json extension).
        preset_dir: Optional custom directory to load from. If omitted,
            loads from the built-in presets folder.

    Returns:
        A dictionary of conversion options.

    Raises:
        PresetError: If the preset does not exist or is invalid JSON.
    """
    if preset_dir is None:
        preset_dir = Path(__file__).parent
    else:
        preset_dir = Path(preset_dir)

    path = preset_dir / f"{name}.json"

    if not path.exists():
        raise PresetError(f"Preset '{name}' not found at {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise PresetError(f"Invalid JSON in preset '{name}': {e}") from e