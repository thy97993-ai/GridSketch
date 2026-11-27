"""Shared rectangle and drawing-port types for station-total routing.

Ports are drawing anchors, never new equipment or physical model terminals.
"""
from __future__ import annotations

from dataclasses import dataclass

from .layout import Point


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    width: float
    height: float

    @property
    def right(self):
        return self.x + self.width

    @property
    def bottom(self):
        return self.y + self.height

    def expanded(self, gap):
        return Rect(self.x-gap, self.y-gap, self.width+2*gap, self.height+2*gap)

    def intersects(self, other):
        return (self.x < other.right and other.x < self.right
                and self.y < other.bottom and other.y < self.bottom)


@dataclass(frozen=True)
class PortAnchor:
    node_id: str
    edge_id: str
    side: str
    point: Point
    escape: Point

