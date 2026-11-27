"""Immutable semantic entity catalog built from verified canonical tables."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Iterable, Iterator, Mapping

from .canonical import CanonicalScalar, CanonicalizationResult
from .errors import AmbiguousEntityError, CatalogBuildError, EntityNotFoundError
from .models import IssueCount, JsonModel, Severity


class GridScope(str, Enum):
    DISTRIBUTION = "distribution"
    TRANSMISSION = "transmission"
    SHARED = "shared"
    REFERENCE = "reference"


class EntityKind(str, Enum):
    EQUIPMENT = "equipment"
    TERMINAL = "terminal"
    CONNECTIVITY_NODE = "connectivity_node"
    FEEDER = "feeder"
    ROOM = "room"
    SUBSTATION = "substation"
    LINE_END = "line_end"
    VOLTAGE_TYPE = "voltage_type"
    EQUIPMENT_TYPE = "equipment_type"
    MEASUREMENT_TYPE = "measurement_type"


class CatalogEntityStatus(str, Enum):
    VALID = "valid"
    DUPLICATE_SOURCE = "duplicate_source"
    AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class EntityKey(JsonModel):
    scope: GridScope
    kind: EntityKind
    raw_id: str


@dataclass(frozen=True)
class CatalogEntity:
    """One distinct immutable variant of a logical entity key."""

    key: EntityKey
    ordinal: int
    attributes: tuple[tuple[str, object], ...]
    source_row_ids: tuple[str, ...]
    status: CatalogEntityStatus

    def get(self, attribute_name: str, default: object = None) -> object:
        wanted = attribute_name.upper()
        return next(
            (value for name, value in self.attributes if name == wanted),
            default,
        )

    def as_mapping(self) -> Mapping[str, object]:
        return MappingProxyType(dict(self.attributes))

    @property
    def raw_id(self) -> str:
        return self.key.raw_id

    @property
    def name(self) -> str | None:
        for column_name in (
            "EQUIP_NAME",
            "LINE_NAME",
            "ROOM_NAME",
            "ST_NAME",
            "LINEEND_NAME",
            "VOLTAGE_NAME",
            "NAME_CHN",
            "OBJ_CNNAME",
        ):
            value = self.get(column_name)
            if isinstance(value, str):
                return value
        return None


@dataclass(frozen=True)
class EntityDirectory:
    """A kind-specific directory with stable O(1) key lookup."""

    kind: EntityKind
    entities: tuple[CatalogEntity, ...]
    _ordinals_by_key: Mapping[EntityKey, tuple[int, ...]]
    _keys_by_raw_id: Mapping[str, tuple[EntityKey, ...]] | None = None

    def __post_init__(self) -> None:
        if self._keys_by_raw_id is not None:
            return
        keys_by_raw_id: dict[str, list[EntityKey]] = {}
        for key in self._ordinals_by_key:
            keys_by_raw_id.setdefault(key.raw_id, []).append(key)
        object.__setattr__(
            self,
            "_keys_by_raw_id",
            MappingProxyType(
                {
                    raw_id: tuple(keys)
                    for raw_id, keys in keys_by_raw_id.items()
                }
            ),
        )

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        """Serialize the immutable index as a plain dict and restore read-only."""
        return (
            _restore_entity_directory,
            (
                self.kind,
                self.entities,
                dict(self._ordinals_by_key),
                dict(self._keys_by_raw_id or {}),
            ),
        )

    @property
    def key_count(self) -> int:
        return len(self._ordinals_by_key)

    @property
    def variant_count(self) -> int:
        return len(self.entities)

    def keys(self, *, scope: GridScope | None = None) -> tuple[EntityKey, ...]:
        return tuple(
            key
            for key in self._ordinals_by_key
            if scope is None or key.scope is scope
        )

    def _matching_keys(
        self,
        raw_id_or_key: str | EntityKey,
        scope: GridScope | None,
    ) -> tuple[EntityKey, ...]:
        if isinstance(raw_id_or_key, EntityKey):
            if raw_id_or_key.kind is not self.kind:
                return ()
            if scope is not None and raw_id_or_key.scope is not scope:
                return ()
            return (raw_id_or_key,) if raw_id_or_key in self._ordinals_by_key else ()
        raw_id = str(raw_id_or_key)
        keys_by_raw_id = self._keys_by_raw_id
        if keys_by_raw_id is None:
            return ()
        return tuple(
            key
            for key in keys_by_raw_id.get(raw_id, ())
            if scope is None or key.scope is scope
        )

    def all_matches(
        self,
        raw_id_or_key: str | EntityKey,
        *,
        scope: GridScope | None = None,
    ) -> tuple[CatalogEntity, ...]:
        keys = self._matching_keys(raw_id_or_key, scope)
        return tuple(
            self.entities[ordinal]
            for key in keys
            for ordinal in self._ordinals_by_key[key]
        )

    def exists(
        self,
        raw_id_or_key: str | EntityKey,
        *,
        scope: GridScope | None = None,
    ) -> bool:
        return bool(self._matching_keys(raw_id_or_key, scope))

    def get(
        self,
        raw_id_or_key: str | EntityKey,
        *,
        scope: GridScope | None = None,
    ) -> CatalogEntity:
        keys = self._matching_keys(raw_id_or_key, scope)
        if not keys:
            raise EntityNotFoundError(self.kind.value, str(raw_id_or_key), scope)
        matches = tuple(
            self.entities[ordinal]
            for key in keys
            for ordinal in self._ordinals_by_key[key]
        )
        if len(keys) != 1 or len(matches) != 1:
            raise AmbiguousEntityError(self.kind.value, str(raw_id_or_key), len(matches))
        return matches[0]

    def find(
        self,
        raw_id_or_key: str | EntityKey,
        *,
        scope: GridScope | None = None,
    ) -> CatalogEntity | None:
        if not self.exists(raw_id_or_key, scope=scope):
            return None
        return self.get(raw_id_or_key, scope=scope)

    def list(self, *, scope: GridScope | None = None) -> tuple[CatalogEntity, ...]:
        return tuple(
            entity
            for entity in self.entities
            if scope is None or entity.key.scope is scope
        )

    def select(
        self,
        raw_ids: Iterable[str],
        *,
        scope: GridScope | None = None,
    ) -> tuple[CatalogEntity, ...]:
        selected: list[CatalogEntity] = []
        for raw_id in raw_ids:
            selected.extend(self.all_matches(raw_id, scope=scope))
        return tuple(selected)


def _restore_entity_directory(
    kind: EntityKind,
    entities: tuple[CatalogEntity, ...],
    ordinals_by_key: dict[EntityKey, tuple[int, ...]],
    keys_by_raw_id: dict[str, tuple[EntityKey, ...]] | None = None,
) -> EntityDirectory:
    return EntityDirectory(
        kind=kind,
        entities=entities,
        _ordinals_by_key=MappingProxyType(ordinals_by_key),
        _keys_by_raw_id=(
            None
            if keys_by_raw_id is None
            else MappingProxyType(keys_by_raw_id)
        ),
    )


@dataclass(frozen=True)
class GridCatalog:
    contract_version: str
    dataset_fingerprint: str | None
    directories: tuple[EntityDirectory, ...]

    def directory(self, kind: EntityKind | str) -> EntityDirectory:
        wanted = EntityKind(kind)
        directory = next(
            (item for item in self.directories if item.kind is wanted),
            None,
        )
        if directory is None:
            raise KeyError(f"catalog has no directory for {wanted.value}")
        return directory

    def all_matches(
        self,
        raw_id_or_key: str | EntityKey,
        *,
        scopes: Iterable[GridScope | str] | None = None,
        kinds: Iterable[EntityKind | str] | None = None,
    ) -> tuple[CatalogEntity, ...]:
        """Return every exact identity candidate without guessing its kind.

        SVG ``PSR_Ref.ObjectID`` values contain only a raw identifier.  This
        cross-directory lookup therefore preserves all exact scope/kind
        candidates instead of selecting one by name, filename, or iteration
        order.  Passing an ``EntityKey`` keeps the lookup fully scoped.
        """

        allowed_scopes = (
            None
            if scopes is None
            else {GridScope(scope) for scope in scopes}
        )
        allowed_kinds = (
            None
            if kinds is None
            else {EntityKind(kind) for kind in kinds}
        )
        if isinstance(raw_id_or_key, EntityKey):
            if (
                allowed_scopes is not None
                and raw_id_or_key.scope not in allowed_scopes
            ) or (
                allowed_kinds is not None
                and raw_id_or_key.kind not in allowed_kinds
            ):
                return ()
            return self.directory(raw_id_or_key.kind).all_matches(raw_id_or_key)

        raw_id = str(raw_id_or_key)
        matches: list[CatalogEntity] = []
        for directory in self.directories:
            if allowed_kinds is not None and directory.kind not in allowed_kinds:
                continue
            for entity in directory.all_matches(raw_id):
                if allowed_scopes is None or entity.key.scope in allowed_scopes:
                    matches.append(entity)
        return tuple(matches)

    @property
    def total_entity_count(self) -> int:
        return sum(directory.key_count for directory in self.directories)

    @property
    def total_variant_count(self) -> int:
        return sum(directory.variant_count for directory in self.directories)

    @property
    def equipment(self) -> EntityDirectory:
        return self.directory(EntityKind.EQUIPMENT)

    @property
    def terminals(self) -> EntityDirectory:
        return self.directory(EntityKind.TERMINAL)

    @property
    def connectivity_nodes(self) -> EntityDirectory:
        return self.directory(EntityKind.CONNECTIVITY_NODE)

    @property
    def feeders(self) -> EntityDirectory:
        return self.directory(EntityKind.FEEDER)

    @property
    def rooms(self) -> EntityDirectory:
        return self.directory(EntityKind.ROOM)

    @property
    def substations(self) -> EntityDirectory:
        return self.directory(EntityKind.SUBSTATION)

    @property
    def line_ends(self) -> EntityDirectory:
        return self.directory(EntityKind.LINE_END)

    @property
    def voltage_types(self) -> EntityDirectory:
        return self.directory(EntityKind.VOLTAGE_TYPE)

    @property
    def equipment_types(self) -> EntityDirectory:
        return self.directory(EntityKind.EQUIPMENT_TYPE)

    @property
    def object_types(self) -> EntityDirectory:
        """All JBS_ZD_OBJECT entries, including equipment and room types."""
        return self.equipment_types

    @property
    def measurement_types(self) -> EntityDirectory:
        return self.directory(EntityKind.MEASUREMENT_TYPE)


@dataclass(frozen=True)
class CatalogBuildIssue(JsonModel):
    issue_code: str
    severity: Severity
    message: str
    table_name: str | None = None
    row_id: str | None = None
    entity_key: EntityKey | None = None


@dataclass(frozen=True)
class CatalogEntityStat(JsonModel):
    kind: EntityKind
    scope: GridScope
    source_table: str
    source_row_count: int
    logical_entity_count: int
    variant_count: int
    duplicate_source_row_count: int
    conflicting_id_count: int
    missing_id_count: int


@dataclass(frozen=True)
class CatalogBuildReport(JsonModel):
    can_proceed: bool
    dataset_fingerprint: str | None
    source_entity_row_count: int
    connectivity_node_occurrence_count: int
    logical_entity_count: int
    variant_count: int
    duplicate_source_row_count: int
    conflicting_id_count: int
    missing_id_count: int
    critical_count: int
    high_count: int
    medium_count: int
    issue_counts: tuple[IssueCount, ...]
    sampled_issues: tuple[CatalogBuildIssue, ...]
    suppressed_issue_count: int
    entity_stats: tuple[CatalogEntityStat, ...]


@dataclass(frozen=True)
class CatalogBuildResult:
    catalog: GridCatalog
    report: CatalogBuildReport
    canonical_result: CanonicalizationResult


@dataclass(frozen=True)
class _CatalogSpec:
    table_name: str
    scope: GridScope
    kind: EntityKind
    id_column: str


_CATALOG_SPECS = (
    _CatalogSpec("JBS_PWEQUIPINFO", GridScope.DISTRIBUTION, EntityKind.EQUIPMENT, "EQUIP_ID"),
    _CatalogSpec("JBS_PWTERMINAL", GridScope.DISTRIBUTION, EntityKind.TERMINAL, "ID"),
    _CatalogSpec("JBS_PWFEEDERLINE", GridScope.DISTRIBUTION, EntityKind.FEEDER, "LINE_ID"),
    _CatalogSpec("JBS_PWROOM", GridScope.DISTRIBUTION, EntityKind.ROOM, "ROOM_ID"),
    _CatalogSpec("JBS_ZWEQUIPINFO", GridScope.TRANSMISSION, EntityKind.EQUIPMENT, "EQUIP_ID"),
    _CatalogSpec("JBS_ZWTERMINAL", GridScope.TRANSMISSION, EntityKind.TERMINAL, "ID"),
    _CatalogSpec("JBS_ZWLINEEND", GridScope.TRANSMISSION, EntityKind.LINE_END, "LINEEND_ID"),
    _CatalogSpec("JBS_ZWSUBSTATION", GridScope.TRANSMISSION, EntityKind.SUBSTATION, "ST_ID"),
    _CatalogSpec("JBS_VOLTAGETYPE", GridScope.REFERENCE, EntityKind.VOLTAGE_TYPE, "VOLTAGE_ID"),
    _CatalogSpec("JBS_ZD_OBJECT", GridScope.REFERENCE, EntityKind.EQUIPMENT_TYPE, "OBJ_CODE"),
    _CatalogSpec("JBS_ZD_MEASTYPE", GridScope.REFERENCE, EntityKind.MEASUREMENT_TYPE, "CODE"),
)


class _IssueCollector:
    def __init__(self, max_samples: int) -> None:
        self.max_samples = max_samples
        self.samples: list[CatalogBuildIssue] = []
        self.by_code: Counter[str] = Counter()
        self.by_severity: Counter[Severity] = Counter()

    def add(self, issue: CatalogBuildIssue, *, occurrences: int = 1) -> None:
        count = max(int(occurrences), 1)
        self.by_code[issue.issue_code] += count
        self.by_severity[issue.severity] += count
        if len(self.samples) < self.max_samples:
            self.samples.append(issue)

    @property
    def total_count(self) -> int:
        return sum(self.by_code.values())


def _make_directory(kind: EntityKind, entities: list[CatalogEntity]) -> EntityDirectory:
    ordinals: dict[EntityKey, list[int]] = {}
    for entity in entities:
        ordinals.setdefault(entity.key, []).append(entity.ordinal)
    return EntityDirectory(
        kind=kind,
        entities=tuple(entities),
        _ordinals_by_key=MappingProxyType(
            {key: tuple(values) for key, values in ordinals.items()}
        ),
    )


def _build_spec_entities(
    canonical: CanonicalizationResult,
    spec: _CatalogSpec,
    collector: _IssueCollector,
) -> tuple[list[CatalogEntity], CatalogEntityStat]:
    table = canonical.tables.find(spec.table_name)
    if table is None:
        collector.add(
            CatalogBuildIssue(
                issue_code="CATALOG_SOURCE_TABLE_MISSING",
                severity=Severity.CRITICAL,
                message=f"required catalog source table {spec.table_name} is missing",
                table_name=spec.table_name,
            )
        )
        return [], CatalogEntityStat(
            kind=spec.kind,
            scope=spec.scope,
            source_table=spec.table_name,
            source_row_count=0,
            logical_entity_count=0,
            variant_count=0,
            duplicate_source_row_count=0,
            conflicting_id_count=0,
            missing_id_count=0,
        )

    try:
        id_values = table.column(spec.id_column)
    except KeyError:
        collector.add(
            CatalogBuildIssue(
                issue_code="CATALOG_ID_COLUMN_MISSING",
                severity=Severity.CRITICAL,
                message=f"required ID column {spec.id_column} is missing",
                table_name=spec.table_name,
            )
        )
        return [], CatalogEntityStat(
            kind=spec.kind,
            scope=spec.scope,
            source_table=spec.table_name,
            source_row_count=table.row_count,
            logical_entity_count=0,
            variant_count=0,
            duplicate_source_row_count=0,
            conflicting_id_count=0,
            missing_id_count=table.row_count,
        )

    grouped: dict[str, dict[tuple[tuple[str, object], ...], list[str]]] = {}
    id_order: list[str] = []
    missing_id_count = 0
    for row_index, raw_id in enumerate(id_values):
        row_id = table.row_meta[row_index].row_id
        if not isinstance(raw_id, str) or raw_id == "":
            missing_id_count += 1
            collector.add(
                CatalogBuildIssue(
                    issue_code="CATALOG_ENTITY_ID_MISSING",
                    severity=Severity.HIGH,
                    message="catalog source row has no usable entity ID",
                    table_name=spec.table_name,
                    row_id=row_id,
                )
            )
            continue
        attributes = tuple(
            (column.name, table.column_values[index][row_index])
            for index, column in enumerate(table.columns)
        )
        if raw_id not in grouped:
            grouped[raw_id] = {}
            id_order.append(raw_id)
        grouped[raw_id].setdefault(attributes, []).append(row_id)

    entities: list[CatalogEntity] = []
    duplicate_source_row_count = 0
    conflicting_id_count = 0
    for raw_id in id_order:
        variants = grouped[raw_id]
        is_ambiguous = len(variants) > 1
        if is_ambiguous:
            conflicting_id_count += 1
            collector.add(
                CatalogBuildIssue(
                    issue_code="CATALOG_ENTITY_CONFLICT",
                    severity=Severity.HIGH,
                    message=f"entity ID has {len(variants)} conflicting record variants",
                    table_name=spec.table_name,
                    entity_key=EntityKey(spec.scope, spec.kind, raw_id),
                ),
                occurrences=len(variants),
            )
        for attributes, source_row_ids in variants.items():
            duplicate_count = max(len(source_row_ids) - 1, 0)
            duplicate_source_row_count += duplicate_count
            if duplicate_count:
                collector.add(
                    CatalogBuildIssue(
                        issue_code="CATALOG_DUPLICATE_SOURCE_ROW",
                        severity=Severity.MEDIUM,
                        message=f"entity variant is repeated in {len(source_row_ids)} source rows",
                        table_name=spec.table_name,
                        row_id=source_row_ids[0],
                        entity_key=EntityKey(spec.scope, spec.kind, raw_id),
                    ),
                    occurrences=duplicate_count,
                )
            status = (
                CatalogEntityStatus.AMBIGUOUS
                if is_ambiguous
                else CatalogEntityStatus.DUPLICATE_SOURCE
                if duplicate_count
                else CatalogEntityStatus.VALID
            )
            entities.append(
                CatalogEntity(
                    key=EntityKey(spec.scope, spec.kind, raw_id),
                    ordinal=-1,
                    attributes=attributes,
                    source_row_ids=tuple(source_row_ids),
                    status=status,
                )
            )

    stat = CatalogEntityStat(
        kind=spec.kind,
        scope=spec.scope,
        source_table=spec.table_name,
        source_row_count=table.row_count,
        logical_entity_count=len(grouped),
        variant_count=len(entities),
        duplicate_source_row_count=duplicate_source_row_count,
        conflicting_id_count=conflicting_id_count,
        missing_id_count=missing_id_count,
    )
    return entities, stat


def _build_connectivity_nodes(
    canonical: CanonicalizationResult,
    collector: _IssueCollector,
) -> tuple[list[CatalogEntity], CatalogEntityStat, int]:
    occurrences: dict[str, list[str]] = {}
    scopes: dict[str, set[GridScope]] = {}
    occurrence_count = 0
    source_row_count = 0
    for table_name, scope in (
        ("JBS_PWTERMINAL", GridScope.DISTRIBUTION),
        ("JBS_ZWTERMINAL", GridScope.TRANSMISSION),
    ):
        table = canonical.tables.find(table_name)
        if table is None:
            continue
        source_row_count += table.row_count
        try:
            node_values = table.column("CONNECTIVITYNODE_ID")
        except KeyError:
            collector.add(
                CatalogBuildIssue(
                    issue_code="CONNECTIVITY_NODE_COLUMN_MISSING",
                    severity=Severity.CRITICAL,
                    message="terminal table lacks CONNECTIVITYNODE_ID",
                    table_name=table_name,
                )
            )
            continue
        for row_index, raw_id in enumerate(node_values):
            if not isinstance(raw_id, str) or raw_id == "":
                continue
            occurrence_count += 1
            occurrences.setdefault(raw_id, []).append(table.row_meta[row_index].row_id)
            scopes.setdefault(raw_id, set()).add(scope)

    entities: list[CatalogEntity] = []
    for raw_id, source_row_ids in occurrences.items():
        source_scopes = scopes[raw_id]
        entities.append(
            CatalogEntity(
                key=EntityKey(GridScope.SHARED, EntityKind.CONNECTIVITY_NODE, raw_id),
                ordinal=-1,
                attributes=(
                    ("CONNECTIVITYNODE_ID", raw_id),
                    ("OCCURRENCE_COUNT", len(source_row_ids)),
                    ("HAS_DISTRIBUTION_TERMINAL", GridScope.DISTRIBUTION in source_scopes),
                    ("HAS_TRANSMISSION_TERMINAL", GridScope.TRANSMISSION in source_scopes),
                ),
                source_row_ids=tuple(source_row_ids),
                status=CatalogEntityStatus.VALID,
            )
        )
    stat = CatalogEntityStat(
        kind=EntityKind.CONNECTIVITY_NODE,
        scope=GridScope.SHARED,
        source_table="JBS_PWTERMINAL+JBS_ZWTERMINAL",
        source_row_count=source_row_count,
        logical_entity_count=len(entities),
        variant_count=len(entities),
        duplicate_source_row_count=0,
        conflicting_id_count=0,
        missing_id_count=source_row_count - occurrence_count,
    )
    return entities, stat, occurrence_count


def build_grid_catalog(
    canonical_result: CanonicalizationResult,
    *,
    strict: bool = True,
    max_issue_samples: int = 1000,
) -> CatalogBuildResult:
    """Build a read-only entity catalog without reinterpreting business topology."""
    collector = _IssueCollector(max_issue_samples)
    if not canonical_result.report.can_proceed:
        collector.add(
            CatalogBuildIssue(
                issue_code="CANONICAL_INPUT_NOT_TRUSTED",
                severity=Severity.CRITICAL,
                message="GridCatalog requires a trusted CanonicalizationResult",
            )
        )

    by_kind: dict[EntityKind, list[CatalogEntity]] = {
        kind: [] for kind in EntityKind
    }
    stats: list[CatalogEntityStat] = []
    source_entity_row_count = 0
    for spec in _CATALOG_SPECS:
        entities, stat = _build_spec_entities(canonical_result, spec, collector)
        by_kind[spec.kind].extend(entities)
        stats.append(stat)
        source_entity_row_count += stat.source_row_count

    node_entities, node_stat, node_occurrences = _build_connectivity_nodes(
        canonical_result, collector
    )
    by_kind[EntityKind.CONNECTIVITY_NODE].extend(node_entities)
    stats.append(node_stat)

    directories: list[EntityDirectory] = []
    for kind in EntityKind:
        entities = [
            CatalogEntity(
                key=entity.key,
                ordinal=index,
                attributes=entity.attributes,
                source_row_ids=entity.source_row_ids,
                status=entity.status,
            )
            for index, entity in enumerate(by_kind[kind])
        ]
        directories.append(_make_directory(kind, entities))

    raw_result = canonical_result.raw_load_result
    fingerprint = (
        raw_result.manifest.dataset_fingerprint if raw_result is not None else None
    )
    catalog = GridCatalog(
        contract_version=canonical_result.tables.schema_registry.contract_version,
        dataset_fingerprint=fingerprint,
        directories=tuple(directories),
    )
    critical_count = collector.by_severity[Severity.CRITICAL]
    high_count = collector.by_severity[Severity.HIGH]
    report = CatalogBuildReport(
        can_proceed=critical_count == 0 and high_count == 0,
        dataset_fingerprint=fingerprint,
        source_entity_row_count=source_entity_row_count,
        connectivity_node_occurrence_count=node_occurrences,
        logical_entity_count=catalog.total_entity_count,
        variant_count=catalog.total_variant_count,
        duplicate_source_row_count=sum(
            stat.duplicate_source_row_count for stat in stats
        ),
        conflicting_id_count=sum(stat.conflicting_id_count for stat in stats),
        missing_id_count=sum(stat.missing_id_count for stat in stats),
        critical_count=critical_count,
        high_count=high_count,
        medium_count=collector.by_severity[Severity.MEDIUM],
        issue_counts=tuple(
            IssueCount(name=name, count=count)
            for name, count in sorted(collector.by_code.items())
        ),
        sampled_issues=tuple(collector.samples),
        suppressed_issue_count=max(collector.total_count - len(collector.samples), 0),
        entity_stats=tuple(stats),
    )
    result = CatalogBuildResult(
        catalog=catalog,
        report=report,
        canonical_result=canonical_result,
    )
    if strict and not report.can_proceed:
        raise CatalogBuildError(result)
    return result
