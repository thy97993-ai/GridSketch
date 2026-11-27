"""Independent geometric electrical glyphs and their selection API.

All glyph markup is constructed from basic geometric primitives.
It does not load or embed shapes extracted from external example drawings.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping

from .diagrams import DiagramNode
from .models import Diagnostic, DiagnosticSeverity


STANDARD_SYMBOL_LIBRARY_VERSION = "gridsketch-geometric-v1"


# Render-box sizes are part of the shared symbol contract.  They are deliberately
# independent of per-instance transforms in the symbol size classes: those
# transforms vary with each drawing, while these roles remain stable across
# every generated diagram.
_SMALL_AUXILIARY_SIZE = (16.0, 16.0)
_INLINE_SWITCH_SIZE = (32.0, 32.0)


@dataclass(frozen=True)
class SymbolDefinition:
    symbol_id: str
    family: str
    category: str
    markup: str
    equipment_keys: tuple[str, ...] = ()
    psr_types: tuple[str, ...] = ()
    variant: str = "default"
    state: str = "static"
    terminal_axis: str = "horizontal"
    width: float = 24.0
    height: float = 24.0
    terminals: tuple[tuple[float, float], ...] = ()
    footprint_class: str = "standard"
    size_level: str = "standard"
    source_file: str = ""
    source_symbol_id: str = ""
    normative: bool = True
    view_box_width: float = 32.0
    view_box_height: float = 32.0

    @property
    def visual_ports(self) -> Mapping[str, tuple[float, float]]:
        if self.terminal_axis == "omni":
            if (
                len(self.terminals) == 1
                and abs(self.terminals[0][0]) <= 1e-9
                and abs(self.terminals[0][1]) <= 1e-9
            ):
                # A single omni terminal is one electrical junction at the
                # symbol centre.  The marker envelope is visual clearance,
                # not four different electrical attachment points.
                return MappingProxyType(
                    {
                        "up": (0.0, 0.0),
                        "down": (0.0, 0.0),
                        "left": (0.0, 0.0),
                        "right": (0.0, 0.0),
                    }
                )
            return MappingProxyType(
                {"up": (0.0, -2.0), "down": (0.0, 2.0), "left": (-2.0, 0.0), "right": (2.0, 0.0)}
            )
        if not self.terminals:
            return MappingProxyType({})
        points = sorted(self.terminals)
        if len(points) == 1:
            point = points[0]
            direction = "up" if point[1] < 0 else "down" if point[1] > 0 else "right"
            return MappingProxyType({direction: point})
        if self.terminal_axis == "vertical":
            extent = max(abs(point[0]) for point in points)
            return MappingProxyType({"up": (0.0, -extent), "down": (0.0, extent)})
        extent = max(abs(point[0]) for point in points)
        return MappingProxyType({"left": (-extent, 0.0), "right": (extent, 0.0)})

    def to_metadata(self) -> dict[str, object]:
        return {
            "symbol_id": self.symbol_id, "family": self.family,
            "category": self.category, "equipment_keys": list(self.equipment_keys),
            "psr_types": list(self.psr_types), "variant": self.variant,
            "state": self.state, "terminal_axis": self.terminal_axis,
            "width": self.width, "height": self.height,
            "terminals": [list(point) for point in self.terminals],
            "footprint_class": self.footprint_class, "size_level": self.size_level,
            "source_file": self.source_file, "source_symbol_id": self.source_symbol_id,
            "normative": self.normative,
            "view_box_width": self.view_box_width,
            "view_box_height": self.view_box_height,
        }


@dataclass(frozen=True)
class SymbolResolution:
    definition: SymbolDefinition
    requested_key: str
    requested_psr_type: str = ""
    requested_variant: str = ""
    requested_state: str = ""
    fallback_reason: str | None = None

    @property
    def symbol_id(self) -> str:
        return self.definition.symbol_id


@dataclass(frozen=True)
class ParameterizedSymbolRule:
    rule_id: str
    role: str
    primitive: str
    geometry_inputs: tuple[str, ...]
    style_role: str
    source_basis: str

    def to_metadata(self) -> dict[str, object]:
        return {
            "rule_id": self.rule_id, "role": self.role, "primitive": self.primitive,
            "geometry_inputs": list(self.geometry_inputs), "style_role": self.style_role,
            "source_basis": self.source_basis,
        }


def _markup(symbol_id: str, body: str, view_box: str = "-16 -16 32 32") -> str:
    return f'<symbol id="{symbol_id}" viewBox="{view_box}">{body}</symbol>'


def _d(
    symbol_id: str, family: str, category: str, body: str, *,
    keys: tuple[str, ...] = (), psr: tuple[str, ...] = (), variant: str = "default",
    state: str = "static", axis: str = "horizontal", terminals: tuple[tuple[float, float], ...] = (),
    size: tuple[float, float] = (24.0, 24.0), footprint: str = "standard",
    level: str = "standard", source: tuple[str, str] = ("", ""), normative: bool = True,
    view_box: str = "-16 -16 32 32",
) -> SymbolDefinition:
    view_box_parts = tuple(float(item) for item in view_box.split())
    if len(view_box_parts) != 4 or view_box_parts[2] <= 0.0 or view_box_parts[3] <= 0.0:
        raise ValueError(f"invalid symbol viewBox: {view_box!r}")
    return SymbolDefinition(
        symbol_id, family, category, _markup(symbol_id, body, view_box), keys, psr, variant,
        state, axis, size[0], size[1], terminals, footprint, level,
        source[0], source[1], normative, view_box_parts[2], view_box_parts[3],
    )


_COMPOSITE_SUBTYPES = frozenset({"0305", "0306", "0307"})
_DEFINITIONS = (
    _d('std-terminal', 'terminal', 'fixed', '<circle class="terminal-marker" r="2"/>', keys=('terminal',), psr=(), variant='default', state='static', axis='omni', terminals=((0.0, 0.0),), size=(8, 8), footprint='junction', level='small', source=('builtin-geometric-symbols', 'std-terminal'), normative=False, view_box='-16 -16 32 32'),
    _d('std-junction', 'Junction', 'fixed', '<circle class="terminal-marker" r="2"/>', keys=('connectivity_node',), psr=(), variant='default', state='static', axis='omni', terminals=((0.0, 0.0),), size=(8, 8), footprint='junction', level='small', source=('builtin-geometric-symbols', 'std-junction'), normative=False, view_box='-16 -16 32 32'),
    _d('std-junction-line-end', 'Junction', 'subtype_state', '<circle class="terminal-marker" r="2"/>', keys=('line_end',), psr=(), variant='line_end', state='static', axis='horizontal', terminals=((0.0, 0.0),), size=(16.0, 16.0), footprint='standard', level='small', source=('builtin-geometric-symbols', 'std-junction-line-end'), normative=False, view_box='-16 -16 32 32'),
    _d('std-junction-cable-terminal', 'Junction', 'subtype_state', '<circle class="terminal-marker" r="2"/>', keys=(), psr=('0202',), variant='0202', state='static', axis='horizontal', terminals=((0.0, 0.0),), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-junction-cable-terminal'), normative=False, view_box='-16 -16 32 32'),
    _d('std-junction-cable-joint', 'Junction', 'subtype_state', '<circle class="terminal-marker" r="2"/>', keys=(), psr=('0203',), variant='0203', state='static', axis='horizontal', terminals=((0.0, 0.0),), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-junction-cable-joint'), normative=False, view_box='-16 -16 32 32'),
    _d('std-substation-source', 'Substation', 'fixed', '<rect x="-11" y="-11" width="22" height="22"/><path d="M-6 0H6 M0-6V6"/>', keys=('station', '1301'), psr=(), variant='default', state='static', axis='omni', terminals=((0.0, 0.0),), size=(24, 24), footprint='station', level='standard', source=('builtin-geometric-symbols', 'std-substation-source'), normative=False, view_box='-16 -16 32 32'),
    _d('std-trace-station-box', 'TraceStation', 'structural', '<rect x="-22" y="-14" width="44" height="28" rx="2"/>', keys=('trace_station',), psr=(), variant='default', state='static', axis='horizontal', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(44, 28), footprint='station', level='standard', source=('builtin-geometric-symbols', 'std-trace-station-box'), normative=False, view_box='-22 -14 44 28'),
    _d('std-energy-consumer', 'EnergyConsumer', 'fixed', '<path d="M0 0V4"/><polygon points="-6,4 6,4 0,12"/>', keys=('1719',), psr=('370000',), variant='default', state='static', axis='omni', terminals=((0.0, 0.0),), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-energy-consumer'), normative=False, view_box='-16 -16 32 32'),
    _d('std-breaker-open', 'Breaker', 'state_variant', '<path d="M-15 0H-7 M7 0H15"/><rect x="-7" y="-6" width="14" height="12"/><path d="M-7 0L7-5"/>', keys=('1705', '1321'), psr=('0111', '0305'), variant='default', state='open', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(32.0, 32.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-breaker-open'), normative=False, view_box='-16 -16 32 32'),
    _d('std-breaker-closed', 'Breaker', 'state_variant', '<path d="M-15 0H-7 M7 0H15"/><rect x="-7" y="-6" width="14" height="12"/><path d="M-7 0H7"/>', keys=('1705', '1321'), psr=('0111', '0305'), variant='default', state='closed', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(32.0, 32.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-breaker-closed'), normative=False, view_box='-16 -16 32 32'),
    _d('std-load-break-switch-open', 'LoadBreakSwitch', 'state_variant', '<path d="M-15 0H-7 M7 0H15"/><path d="M-7 0L7-6"/><circle cx="7" r="1"/>', keys=('1706',), psr=(), variant='default', state='open', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(32.0, 32.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-load-break-switch-open'), normative=False, view_box='-16 -16 32 32'),
    _d('std-load-break-switch-closed', 'LoadBreakSwitch', 'state_variant', '<path d="M-15 0H-7 M7 0H15"/><path d="M-7 0H7"/><circle cx="7" r="1"/>', keys=('1706',), psr=(), variant='default', state='closed', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(32.0, 32.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-load-break-switch-closed'), normative=False, view_box='-16 -16 32 32'),
    _d('std-disconnector-open', 'Disconnector', 'subtype_state', '<path d="M-15 0H-7 M7 0H15"/><path d="M-7 0L7-6"/><circle cx="7" r="1"/>', keys=('1708', '1322'), psr=('0306',), variant='default', state='open', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(32.0, 32.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-disconnector-open'), normative=False, view_box='-16 -16 32 32'),
    _d('std-disconnector-closed', 'Disconnector', 'subtype_state', '<path d="M-15 0H-7 M7 0H15"/><path d="M-7 0H7"/><circle cx="7" r="1"/>', keys=('1708', '1322'), psr=('0306',), variant='default', state='closed', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(32.0, 32.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-disconnector-closed'), normative=False, view_box='-16 -16 32 32'),
    _d('std-ground-disconnector-open', 'GroundDisconnector', 'state_variant', '<path d="M-15 0H-7 M7 0H15"/><path d="M-7 0L7-6"/><circle cx="7" r="1"/>', keys=('1709', '1323'), psr=(), variant='default', state='open', axis='vertical', terminals=((0.0, 0.0),), size=(32.0, 32.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-ground-disconnector-open'), normative=False, view_box='-16 -16 32 32'),
    _d('std-ground-disconnector-closed', 'GroundDisconnector', 'state_variant', '<path d="M-15 0H-7 M7 0H15"/><path d="M-7 0H7"/><circle cx="7" r="1"/>', keys=('1709', '1323'), psr=(), variant='default', state='closed', axis='vertical', terminals=((0.0, 0.0),), size=(32.0, 32.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-ground-disconnector-closed'), normative=False, view_box='-16 -16 32 32'),
    _d('std-fuse-0115', 'Fuse', 'subtype_state', '<path d="M-15 0H-7 M7 0H15"/><rect x="-7" y="-3" width="14" height="6"/>', keys=('1707',), psr=('0115',), variant='0115', state='static', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(32.0, 32.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-fuse-0115'), normative=False, view_box='-16 -16 32 32'),
    _d('std-fuse-0309', 'Fuse', 'subtype_state', '<path d="M-15 0H-7 M7 0H15"/><rect x="-7" y="-3" width="14" height="6"/>', keys=('1707',), psr=('0309',), variant='0309', state='static', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(32.0, 32.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-fuse-0309'), normative=False, view_box='-16 -16 32 32'),
    _d('std-transformer-0110', 'PowerTransformer', 'subtype_state', '<path d="M-15 0H-10 M10 0H15"/><circle cx="-4" r="6"/><circle cx="4" r="6"/>', keys=('1703',), psr=('0110',), variant='0110', state='static', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(28, 24), footprint='transformer', level='large', source=('builtin-geometric-symbols', 'std-transformer-0110'), normative=False, view_box='-16 -16 32 32'),
    _d('std-transformer-two-winding', 'PowerTransformer', 'subtype_state', '<path d="M-15 0H-10 M10 0H15"/><circle cx="-4" r="6"/><circle cx="4" r="6"/>', keys=('1703',), psr=('0302',), variant='0302', state='static', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(28, 28), footprint='transformer', level='large', source=('builtin-geometric-symbols', 'std-transformer-two-winding'), normative=False, view_box='-16 -16 32 32'),
    _d('std-transformer-y-d', 'PowerTransformer', 'subtype_state', '<path d="M-15 0H-10 M10 0H15"/><circle cx="-4" r="6"/><circle cx="4" r="6"/>', keys=(), psr=(), variant='y_delta', state='static', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(28, 28), footprint='transformer', level='large', source=('builtin-geometric-symbols', 'std-transformer-y-d'), normative=False, view_box='-16 -16 32 32'),
    _d('std-potential-transformer-two-circle', 'PotentialTransformer', 'subtype_state', '<path d="M-15 0H-10 M10 0H15"/><circle cx="-4" r="6"/><circle cx="4" r="6"/>', keys=('1713',), psr=('0314',), variant='two_circle', state='static', axis='vertical', terminals=((0.0, 0.0),), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-potential-transformer-two-circle'), normative=False, view_box='-16 -16 32 32'),
    _d('std-potential-transformer-three-circle', 'PotentialTransformer', 'subtype_state', '<path d="M-15 0H-10 M10 0H15"/><circle cx="-4" r="6"/><circle cx="4" r="6"/>', keys=(), psr=(), variant='three_circle', state='static', axis='vertical', terminals=((0.0, 0.0),), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-potential-transformer-three-circle'), normative=False, view_box='-16 -16 32 32'),
    _d('std-potential-transformer-four-circle', 'PotentialTransformer', 'subtype_state', '<path d="M-15 0H-10 M10 0H15"/><circle cx="-4" r="6"/><circle cx="4" r="6"/>', keys=(), psr=(), variant='four_circle', state='static', axis='vertical', terminals=((0.0, 0.0),), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-potential-transformer-four-circle'), normative=False, view_box='-16 -16 32 32'),
    _d('std-current-transformer-single-ring', 'CurrentTransformer', 'fixed', '<path d="M-15 0H15"/><circle r="6"/>', keys=('1313', 'current_transformer'), psr=('0313',), variant='single_ring', state='static', axis='omni', terminals=((0.0, 0.0),), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-current-transformer-single-ring'), normative=False, view_box='-16 -16 32 32'),
    _d('std-fault-indicator', 'RemoteUnit', 'fixed', '<circle r="7"/><path d="M-4 0H4 M0-4V4"/>', keys=('fault_indicator', '0811003'), psr=('0811003',), variant='default', state='static', axis='omni', terminals=((0.0, 0.0),), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-fault-indicator'), normative=False, view_box='-16 -16 32 32'),
    _d('std-surge-arrester', 'SurgeArrester', 'fixed', '<path d="M-15 0H-8L-4-6 0 6 4-6 8 0H15"/>', keys=('1328', 'surge_arrester'), psr=('0318',), variant='default', state='static', axis='horizontal', terminals=((0.0, 0.0),), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-surge-arrester'), normative=False, view_box='-16 -16 32 32'),
    _d('std-feeder-port', 'FeederPort', 'structural', '<circle r="7"/><path d="M-4 0H4 M0-4V4"/>', keys=('feeder',), psr=(), variant='default', state='static', axis='horizontal', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-feeder-port'), normative=False, view_box='-16 -16 32 32'),
    _d('std-tie-switch', 'TieSwitch', 'structural', '<path d="M-15 0H-7 M7 0H15"/><path d="M-7 0H7"/><circle cx="7" r="1"/>', keys=('tie_switch',), psr=(), variant='default', state='static', axis='horizontal', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(32.0, 32.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-tie-switch'), normative=False, view_box='-16 -16 32 32'),
    _d('std-busbar-proxy', 'BusbarSection', 'parameterized', '<path d="M-15 0H15"/>', keys=('1710',), psr=(), variant='default', state='static', axis='horizontal', terminals=((-15.0, 0.0), (15.0, 0.0)), size=(24, 8), footprint='standard', level='medium', source=('builtin-geometric-symbols', 'std-busbar-proxy'), normative=False, view_box='-16 -16 32 32'),
    _d('std-state-unknown-overlay', 'StateOverlay', 'structural', '<polygon points="0,-9 9,0 0,9 -9,0"/><path d="M-4 0H4"/>', keys=(), psr=(), variant='default', state='unknown', axis='horizontal', terminals=((0.0, 0.0),), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-state-unknown-overlay'), normative=False, view_box='-16 -16 32 32'),
    _d('std-state-assumed-overlay', 'StateOverlay', 'structural', '<polygon points="0,-9 9,0 0,9 -9,0"/><path d="M-4 0H4"/>', keys=(), psr=(), variant='default', state='assumed', axis='horizontal', terminals=((0.0, 0.0),), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-state-assumed-overlay'), normative=False, view_box='-16 -16 32 32'),
    _d('std-unresolved', 'Unresolved', 'diagnostic', '<polygon points="0,-9 9,0 0,9 -9,0"/><path d="M-4 0H4"/>', keys=(), psr=(), variant='default', state='static', axis='horizontal', terminals=((0.0, 0.0),), size=(24.0, 24.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-unresolved'), normative=False, view_box='-16 -16 32 32'),
    _d('std-composite-0305-closed', 'CompositeSwitch', 'subtype_state', '<path d="M-15 0H-7 M7 0H15"/><rect x="-7" y="-6" width="14" height="12"/><path d="M-7 0H7"/>', keys=('1720',), psr=('0305',), variant='0305', state='closed', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0), (0.0, -15.0)), size=(32.0, 48.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-composite-0305-closed'), normative=False, view_box='-16 -24 32 48'),
    _d('std-composite-0306-closed', 'CompositeSwitch', 'subtype_state', '<path d="M-15 0H-7 M7 0H15"/><rect x="-7" y="-6" width="14" height="12"/><path d="M-7 0H7"/>', keys=('1720',), psr=('0306',), variant='0306', state='closed', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0), (0.0, -15.0)), size=(32.0, 48.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-composite-0306-closed'), normative=False, view_box='-16 -24 32 48'),
    _d('std-composite-0307-open', 'CompositeSwitch', 'subtype_state', '<path d="M-15 0H-7 M7 0H15"/><rect x="-7" y="-6" width="14" height="12"/><path d="M-7 0L7-5"/>', keys=('1720',), psr=('0307',), variant='0307', state='open', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0), (0.0, -15.0)), size=(32.0, 48.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-composite-0307-open'), normative=False, view_box='-16 -24 32 48'),
    _d('std-composite-0307-closed', 'CompositeSwitch', 'subtype_state', '<path d="M-15 0H-7 M7 0H15"/><rect x="-7" y="-6" width="14" height="12"/><path d="M-7 0H7"/>', keys=('1720',), psr=('0307',), variant='0307', state='closed', axis='vertical', terminals=((-15.0, 0.0), (15.0, 0.0), (0.0, -15.0)), size=(32.0, 48.0), footprint='standard', level='standard', source=('builtin-geometric-symbols', 'std-composite-0307-closed'), normative=False, view_box='-16 -24 32 48'),
)

SYMBOL_DEFINITIONS: Mapping[str, SymbolDefinition] = MappingProxyType(
    {item.symbol_id: item for item in _DEFINITIONS}
)
SVG_FAMILY_BY_KEY: Mapping[str, str] = MappingProxyType({
    "terminal": "terminal", "connectivity_node": "Junction", "line_end": "Junction",
    "station": "Substation", "feeder": "FeederPort", "tie_switch": "TieSwitch",
    "1301": "Substation", "trace_station": "TraceStation",
    "1702": "ACLineSegment", "1703": "PowerTransformer", "1705": "Breaker",
    "1706": "LoadBreakSwitch", "1707": "Fuse", "1708": "Disconnector",
    "1709": "GroundDisconnector", "1710": "BusbarSection", "1313": "CurrentTransformer",
    "1713": "PotentialTransformer",
    "1719": "EnergyConsumer", "1720": "CompositeSwitch", "1321": "Breaker",
    "1322": "Disconnector", "1323": "GroundDisconnector", "1328": "SurgeArrester",
    "surge_arrester": "SurgeArrester", "fault_indicator": "RemoteUnit",
    "current_transformer": "CurrentTransformer",
    "0811003": "RemoteUnit",
})
STATEFUL_SYMBOL_KEYS = frozenset({"1705", "1706", "1708", "1709", "1720", "1321", "1322", "1323"})
_DEFAULT_BY_KEY = MappingProxyType({
    "terminal": "std-terminal", "connectivity_node": "std-junction",
    "line_end": "std-junction-line-end", "station": "std-substation-source",
    "1301": "std-substation-source", "trace_station": "std-trace-station-box",
    "feeder": "std-feeder-port", "tie_switch": "std-tie-switch",
    "1703": "std-transformer-0110",
    "1705": "std-breaker-open", "1321": "std-breaker-open",
    "1706": "std-load-break-switch-open", "1707": "std-fuse-0115",
    "1708": "std-disconnector-open", "1322": "std-disconnector-open",
    "1709": "std-ground-disconnector-open", "1323": "std-ground-disconnector-open",
    "1710": "std-busbar-proxy", "1313": "std-current-transformer-single-ring",
    "1713": "std-potential-transformer-two-circle",
    "1719": "std-energy-consumer", "1720": "std-composite-0305-closed",
    "1328": "std-surge-arrester", "surge_arrester": "std-surge-arrester",
    "fault_indicator": "std-fault-indicator", "0811003": "std-fault-indicator",
    "current_transformer": "std-current-transformer-single-ring",
})

PARAMETERIZED_SYMBOL_RULES: Mapping[str, ParameterizedSymbolRule] = MappingProxyType({
    "ac_line_segment": ParameterizedSymbolRule("std-rule-ac-line-segment", "ACLineSegment", "polyline", ("ordered_route_points", "voltage_style", "line_role"), "conductive_line", "ACLineSegment layers in the 163-file normative corpus"),
    "busbar": ParameterizedSymbolRule("std-rule-busbar", "BusbarSection", "line", ("start_point", "end_point", "voltage_style"), "busbar", "BusbarSection layers in the 163-file normative corpus"),
    "connection_line": ParameterizedSymbolRule("std-rule-connection-line", "ConnLine", "polyline", ("ordered_route_points", "physical_semantics", "voltage_style"), "connection", "ConnLine layers in the 163-file normative corpus"),
    "station_boundary": ParameterizedSymbolRule("std-rule-station-boundary", "SubstationBoundary", "polygon", ("ordered_boundary_points", "station_role"), "station_boundary", "station boundary polygons in the 163-file normative corpus"),
    "room_boundary": ParameterizedSymbolRule("std-rule-room-boundary", "RoomBoundary", "rectangle", ("room_bounding_box", "room_role"), "room_boundary", "project room-containment rule, distinct from corpus SubstationBoundary"),
})


def _attr(node: DiagramNode, *names: str) -> str:
    for name in names:
        value = str(node.attributes.get(name) or "").strip().casefold()
        if value:
            return value
    return ""


def _select(key: str, psr_type: str, variant: str, state: str) -> tuple[SymbolDefinition, str | None]:
    family = SVG_FAMILY_BY_KEY.get(key)
    if family is None:
        return SYMBOL_DEFINITIONS["std-unresolved"], f"unregistered symbol_key {key!r}"
    candidates = [
        item for item in _DEFINITIONS
        if item.family == family and (key in item.equipment_keys or not item.equipment_keys)
    ]
    if family == "CompositeSwitch":
        subtype = psr_type if psr_type in _COMPOSITE_SUBTYPES else variant
        subtype = subtype if subtype in _COMPOSITE_SUBTYPES else "0305"
        candidates = [item for item in candidates if item.variant == subtype]
    elif family == "Fuse":
        subtype = psr_type if psr_type in {"0115", "0309"} else variant
        subtype = subtype if subtype in {"0115", "0309"} else "0115"
        candidates = [item for item in candidates if item.variant == subtype]
    elif family == "PowerTransformer":
        subtype = psr_type if psr_type in {"0110", "0302"} else variant
        aliases = {"two_winding": "0302", "basic": "0110"}
        subtype = aliases.get(subtype, subtype)
        if subtype:
            candidates = [item for item in candidates if item.variant == subtype]
    elif family == "PotentialTransformer" and variant:
        candidates = [item for item in candidates if item.variant == variant]
    elif psr_type:
        exact_psr = [item for item in candidates if psr_type in item.psr_types]
        if exact_psr:
            candidates = exact_psr
    if key in STATEFUL_SYMBOL_KEYS:
        if state in {"open", "closed"}:
            candidates = [item for item in candidates if item.state == state]
    if candidates:
        reason = None
        if key in STATEFUL_SYMBOL_KEYS and state not in {"open", "closed"}:
            reason = "operating state is absent or unknown; a source-supported representative is used"
        return candidates[0], reason
    if family == "CompositeSwitch" and (
        psr_type in _COMPOSITE_SUBTYPES or variant in _COMPOSITE_SUBTYPES
    ):
        requested_subtype = psr_type if psr_type in _COMPOSITE_SUBTYPES else variant
        requested_state = state if state in {"open", "closed"} else "open"
        return (
            SYMBOL_DEFINITIONS["std-unresolved"],
            f"standard corpus has no CompositeSwitch {requested_subtype}/{requested_state} pair",
        )
    default_id = _DEFAULT_BY_KEY.get(key)
    if default_id:
        return SYMBOL_DEFINITIONS[default_id], "requested subtype/state is not yet standardised"
    return SYMBOL_DEFINITIONS["std-unresolved"], f"no standard definition for {key!r}"


def resolve_symbol(node: DiagramNode) -> SymbolResolution:
    psr_type = _attr(node, "psr_type", "svg_psr_type")
    variant = _attr(node, "symbol_variant", "equipment_subtype")
    state = _attr(node, "operating_state")
    definition, reason = _select(node.symbol_key, psr_type, variant, state)
    return SymbolResolution(definition, node.symbol_key, psr_type, variant, state, reason)


def resolve_symbol_key(symbol_key: str, *, psr_type: str = "", variant: str = "", state: str = "") -> SymbolResolution:
    key = str(symbol_key)
    definition, reason = _select(key, psr_type.casefold(), variant.casefold(), state.casefold())
    return SymbolResolution(definition, key, psr_type, variant, state, reason)


def state_overlay_for(node: DiagramNode) -> tuple[str, str] | None:
    if _attr(node, "operating_state") == "unknown":
        return "std-state-unknown-overlay", "state-overlay state-overlay-unknown"
    if node.attributes.get("state_assumed"):
        return "std-state-assumed-overlay", "state-overlay state-overlay-assumed"
    return None


def parameterized_symbol_rule(role: str) -> ParameterizedSymbolRule:
    try:
        return PARAMETERIZED_SYMBOL_RULES[str(role)]
    except KeyError as exc:
        raise KeyError(f"unknown parameterized SVG role: {role!r}") from exc


def symbol_library_defs() -> str:
    return "\n    ".join(SYMBOL_DEFINITIONS[key].markup for key in sorted(SYMBOL_DEFINITIONS))


def symbol_library_metadata() -> Mapping[str, object]:
    categories: dict[str, int] = {}
    for definition in _DEFINITIONS:
        categories[definition.category] = categories.get(definition.category, 0) + 1
    return MappingProxyType({
        "renderer": "offline_standard_svg_symbol_library",
        "library_version": STANDARD_SYMBOL_LIBRARY_VERSION,
        "normative_source": "builtin geometric symbols (MIT)",
        "runtime_dataset_scan": False,
        "definition_count": len(_DEFINITIONS),
        "category_counts": MappingProxyType(dict(sorted(categories.items()))),
        "parameterized_rules": tuple(PARAMETERIZED_SYMBOL_RULES[key].to_metadata() for key in sorted(PARAMETERIZED_SYMBOL_RULES)),
    })


def unsupported_symbol_diagnostics(nodes: Iterable[DiagramNode]) -> tuple[Diagnostic, ...]:
    missing: dict[str, list[str]] = {}
    for node in nodes:
        if resolve_symbol(node).symbol_id == "std-unresolved":
            missing.setdefault(node.symbol_key, []).append(node.raw_id)
    return tuple(
        Diagnostic(
            code="standard_symbol_unavailable", severity=DiagnosticSeverity.WARNING,
            subject=key,
            message=f"No standard-SVG definition is registered for key {key!r}; the library diagnostic marker is used for {len(raw_ids)} node(s).",
            raw_target_id=raw_ids[0],
        )
        for key, raw_ids in sorted(missing.items())
    )


__all__ = [
    "PARAMETERIZED_SYMBOL_RULES", "STANDARD_SYMBOL_LIBRARY_VERSION",
    "STATEFUL_SYMBOL_KEYS", "SVG_FAMILY_BY_KEY", "SYMBOL_DEFINITIONS",
    "ParameterizedSymbolRule", "SymbolDefinition", "SymbolResolution",
    "parameterized_symbol_rule", "resolve_symbol", "resolve_symbol_key",
    "state_overlay_for", "symbol_library_defs", "symbol_library_metadata",
    "unsupported_symbol_diagnostics",
]
