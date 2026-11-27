"""Read-only SVG/CSS text measurement shared by local layout planners.

The helpers in this module inspect the source tree only.  Callers retain their
own policies for text width, wrapping, sampling, and fallback geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from statistics import median

from . import station_style


Point = tuple[float, float]
Matrix = tuple[float, float, float, float, float, float]
_IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
_NUMBER = re.compile(
    r"^\s*([-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?)\s*([A-Za-z%]*)\s*$"
)
_COORDINATE = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


@dataclass(frozen=True)
class TextPresentation:
    """Resolved read-only presentation state for one SVG text node."""

    matrix: Matrix
    font_size: float
    values: dict[str, str]


def ancestor_chain(node, parents) -> tuple[object, ...]:
    """Return the root-to-node element chain from an existing parent map."""
    chain = []
    current = node
    while current is not None:
        chain.append(current)
        current = parents.get(current)
    chain.reverse()
    return tuple(chain)


def font_value(value: str, inherited: float) -> float | None:
    """Resolve common SVG/CSS font-size units in local user coordinates."""
    text = value.strip().lower()
    if text == "inherit":
        return inherited
    match = _NUMBER.match(text)
    if not match:
        return None
    number = float(match.group(1))
    unit = match.group(2)
    if unit in {"", "px"}:
        factor = 1.0
    elif unit == "%":
        factor = inherited / 100.0
    elif unit == "em":
        factor = inherited
    elif unit == "pt":
        factor = 96.0 / 72.0
    elif unit == "pc":
        factor = 16.0
    elif unit == "mm":
        factor = 96.0 / 25.4
    elif unit == "cm":
        factor = 96.0 / 2.54
    elif unit == "in":
        factor = 96.0
    else:
        return None
    result = number * factor
    return result if math.isfinite(result) and result > 0.0 else None


def local_declaration(node, rules, property_name: str) -> str | None:
    """Resolve one declaration on one element using the supported CSS subset."""
    selected: tuple[int, int, int, str] | None = None
    attribute = node.get(property_name)
    if attribute:
        selected = (0, 0, 0, attribute)
    for order, (selector, declarations) in enumerate(rules, 1):
        if property_name not in declarations or not station_style._matches(selector, node):
            continue
        raw = declarations[property_name]
        candidate = (
            int("!important" in raw),
            selector.count("#") * 100
            + selector.count(".") * 10
            + int(bool(re.match(r"^\w", selector))),
            order,
            raw.replace("!important", "").strip(),
        )
        if selected is None or candidate[:3] >= selected[:3]:
            selected = candidate
    inline = station_style._declarations(node.get("style", "")).get(property_name)
    if inline:
        candidate = (
            int("!important" in inline),
            1000,
            0,
            inline.replace("!important", "").strip(),
        )
        if selected is None or candidate[:3] >= selected[:3]:
            selected = candidate
    return selected[3] if selected else None


def zero(value: str | None) -> bool:
    if value is None:
        return False
    try:
        return float(value.replace("!important", "").strip().rstrip("%")) <= 0.0
    except ValueError:
        return False


def text_is_painted(values) -> bool:
    """Return whether resolved fill/stroke values leave visible text ink."""
    return not (
        zero(values.get("opacity"))
        or (
            (zero(values.get("fill-opacity")) or values.get("fill") in {"none", "transparent"})
            and (
                values.get("stroke", "none") in {"none", "transparent"}
                or zero(values.get("stroke-opacity"))
            )
        )
    )


def visible_text(chain, rules) -> bool:
    """Resolve inherited visibility and paint state along an ancestor chain."""
    values = {
        "visibility": "visible",
        "fill": "black",
        "stroke": "none",
        "fill-opacity": "1",
        "stroke-opacity": "1",
    }
    for ancestor in chain:
        if (local_declaration(ancestor, rules, "display") or "").strip().lower() == "none":
            return False
        if zero(local_declaration(ancestor, rules, "opacity")):
            return False
        for property_name in values:
            declaration = local_declaration(ancestor, rules, property_name)
            if declaration and declaration.strip().lower() != "inherit":
                values[property_name] = declaration.strip().lower()
    return values["visibility"] not in {"hidden", "collapse"} and text_is_painted(values)


def text_presentation(
    doc,
    node,
    parents,
    rules,
    initial_font_size: float,
) -> TextPresentation | None:
    """Resolve visibility, font size, selected properties, and world transform."""
    chain = ancestor_chain(node, parents)
    if not visible_text(chain, rules):
        return None

    font_size = initial_font_size
    matrix = _IDENTITY
    values: dict[str, str] = {}
    properties = (
        "text-anchor",
        "visibility",
        "display",
        "opacity",
        "fill",
        "stroke",
        "fill-opacity",
        "stroke-opacity",
    )
    for ancestor in chain:
        declaration = local_declaration(ancestor, rules, "font-size")
        if declaration is not None:
            resolved = font_value(declaration, font_size)
            if resolved is not None:
                font_size = resolved
        for property_name in properties:
            declaration = local_declaration(ancestor, rules, property_name)
            if declaration and declaration.strip().lower() != "inherit":
                values[property_name] = declaration.strip().lower()
        matrix = doc._matrix_multiply(matrix, doc._parse_transform(ancestor.get("transform", "")))
    return TextPresentation(matrix, font_size, values)


def text_measurement(
    doc,
    node,
    parents,
    rules,
    initial_font_size: float,
) -> tuple[Point, float] | None:
    """Measure a text baseline origin and font height in world coordinates."""
    presentation = text_presentation(doc, node, parents, rules, initial_font_size)
    if presentation is None:
        return None
    x_match = _COORDINATE.search(node.get("x", "0"))
    y_match = _COORDINATE.search(node.get("y", "0"))
    if not x_match or not y_match:
        return None
    point = doc._transform_point(
        presentation.matrix,
        (float(x_match.group()), float(y_match.group())),
    )
    world_size = presentation.font_size * math.hypot(
        presentation.matrix[2], presentation.matrix[3]
    )
    if not all(math.isfinite(value) for value in (*point, world_size)) or world_size <= 0.0:
        return None
    return point, world_size


def label_measurement(
    doc,
    record,
    parents,
    rules,
    initial_font_size: float,
) -> tuple[Point, float] | None:
    """Return median visible text origin and font height for one label record."""
    measurements = [
        measurement
        for node in record.element.iter()
        if node.tag.rsplit("}", 1)[-1] == "text"
        if (measurement := text_measurement(doc, node, parents, rules, initial_font_size))
        is not None
    ]
    if not measurements:
        return None
    return (
        (median(item[0][0] for item in measurements), median(item[0][1] for item in measurements)),
        median(item[1] for item in measurements),
    )


__all__ = [
    "TextPresentation",
    "ancestor_chain",
    "font_value",
    "label_measurement",
    "local_declaration",
    "text_is_painted",
    "text_measurement",
    "text_presentation",
    "visible_text",
    "zero",
]
