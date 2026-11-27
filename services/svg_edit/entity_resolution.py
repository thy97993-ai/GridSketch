"""Stable UI-neutral SVG entity lookup interface."""
from svg_editor.entity_resolution import (
    EntityResolver, contextual_reference, command_references, map_command_references,
)

__all__ = ["EntityResolver", "contextual_reference", "command_references", "map_command_references"]
