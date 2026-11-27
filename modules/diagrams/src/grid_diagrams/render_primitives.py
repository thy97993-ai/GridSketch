"""Public drawing primitives shared by diagram-specific layouts.

Keep renderer implementation details behind this adapter; callers supply
their own display graph and routes, without invoking feeder generation.
"""
from __future__ import annotations

from typing import Mapping
from .diagrams import DiagramEdge, DiagramNode
from .layout import Point
from .render_svg import (
    _edge_svg, _edge_hover_title, _glyph_visual_ports_for_node,
    _glyph_port_axis_for_node, _port_axis_from_visual_ports,
)


def edge_svg(edge: DiagramEdge, route: tuple[Point, ...], *,
             hover_title: str | None = None, crossing_gap_enabled: bool = True) -> str:
    return _edge_svg(edge, route, hover_title=hover_title,
                                crossing_gap_enabled=crossing_gap_enabled)


def edge_hover_title(edge: DiagramEdge, node_labels: Mapping[str, str]) -> str:
    return _edge_hover_title(edge, node_labels)


def glyph_visual_ports(node: DiagramNode, device_profile: object | None = None, *,
                       glyph_rotation: float | None = None) -> Mapping[str, tuple[float, float]]:
    return _glyph_visual_ports_for_node(
        node, device_profile, glyph_rotation=glyph_rotation)


def glyph_port_axis(node: DiagramNode, device_profile: object | None = None) -> str:
    return _glyph_port_axis_for_node(node, device_profile)


def port_axis_from_visual_ports(visual_ports: Mapping[str, object], fallback: str) -> str:
    return _port_axis_from_visual_ports(visual_ports, fallback)


__all__ = ["edge_svg", "edge_hover_title", "glyph_visual_ports",
           "glyph_port_axis", "port_axis_from_visual_ports"]
