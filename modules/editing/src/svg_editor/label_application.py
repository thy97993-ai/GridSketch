"""Apply label mutations produced by read-only local insertion planning."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from . import station_style


def apply_label_formats(doc, formats) -> None:
    """Apply planned line-label reflow operations to the SVG document."""
    parents = {child: parent for parent in doc.tree.getroot().iter() for child in parent}
    for uid, lines, size, x, y, styles in formats:
        group = doc.records[uid].element
        matrix, node = (1, 0, 0, 1, 0, 0), group
        while node is not None:
            matrix = doc._matrix_multiply(doc._parse_transform(node.get("transform", "")), matrix)
            node = parents.get(node)
        a, b, c, d, e, f = matrix
        determinant = a * d - b * c
        if abs(determinant) < 1e-12:
            raise ValueError("线路标签变换不可逆")
        for child in list(group):
            if child.tag.rsplit("}", 1)[-1] != "metadata":
                group.remove(child)
        wrapper = ET.SubElement(
            group,
            doc._svg_tag("g"),
            {
                "transform": (
                    f"matrix({d / determinant} {-b / determinant} {-c / determinant} "
                    f"{a / determinant} {(c * f - d * e) / determinant} "
                    f"{(b * e - a * f) / determinant})"
                )
            },
        )
        title = ET.SubElement(wrapper, doc._svg_tag("title"))
        title.text = "".join(lines)
        for index, line in enumerate(lines):
            text = ET.SubElement(
                wrapper,
                doc._svg_tag("text"),
                {"x": str(x), "y": str(y + index * size * 1.3)},
            )
            station_style.apply(
                text,
                {**styles, "font-size": str(size), "text-anchor": "middle"},
            )
            text.text = line


__all__ = ["apply_label_formats"]
