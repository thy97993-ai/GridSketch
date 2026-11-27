"""Read-only adapter from ``grid_model.ProjectContext`` to diagram generation.

The adapter is deliberately small: it validates the public contract once,
provides canonical rows without mutating them, and resolves user-facing feeder
and station selectors deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from grid_model import (
    CatalogEntity,
    EntityKind,
    GridScope,
    ProjectContext,
    RelationType,
)

from .models import (
    ContextContractError,
    ResolvedFeeder,
    ResolvedStation,
    SelectorAmbiguousError,
    SelectorMatch,
    SelectorNotFoundError,
)


SUPPORTED_PUBLIC_MAJOR_MINOR = (0, 7)
SUPPORTED_CONTEXT_VERSION = "2"
SUPPORTED_SCHEMA_CONTRACT = "1.2.0"
SUPPORTED_PREPROCESSING_VERSION = "1.0.0"


def _text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value if value != "" else None
    return str(value)


def _major_minor(version: str) -> tuple[int, int] | None:
    core = version.split("+", 1)[0].split("-", 1)[0]
    parts = core.split(".")
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _candidate_ids(entities: Iterable[CatalogEntity]) -> tuple[str, ...]:
    return tuple(sorted({entity.raw_id for entity in entities}))


def _resolve_catalog_entity(
    selector: str,
    *,
    entity_kind: str,
    entities: tuple[CatalogEntity, ...],
) -> tuple[CatalogEntity, SelectorMatch, str]:
    query = str(selector).strip()
    if not query:
        raise SelectorNotFoundError(entity_kind, query)

    exact_id = tuple(entity for entity in entities if entity.raw_id == query)
    if exact_id:
        if len(exact_id) != 1:
            raise SelectorAmbiguousError(
                entity_kind, query, _candidate_ids(exact_id)
            )
        return exact_id[0], SelectorMatch.RAW_ID, query

    folded = query.casefold()
    exact_name = tuple(
        entity
        for entity in entities
        if entity.name is not None and entity.name.casefold() == folded
    )
    if exact_name:
        if len(exact_name) != 1:
            raise SelectorAmbiguousError(
                entity_kind, query, _candidate_ids(exact_name)
            )
        return exact_name[0], SelectorMatch.EXACT_NAME, query

    name_prefix = tuple(
        entity
        for entity in entities
        if entity.name is not None and entity.name.casefold().startswith(folded)
    )
    if not name_prefix:
        raise SelectorNotFoundError(entity_kind, query)
    if len(name_prefix) != 1:
        raise SelectorAmbiguousError(
            entity_kind, query, _candidate_ids(name_prefix)
        )
    return name_prefix[0], SelectorMatch.UNIQUE_NAME_PREFIX, query


@dataclass(frozen=True)
class ContextAdapter:
    """Validated, read-only input facade for business-diagram algorithms."""

    context: ProjectContext

    @classmethod
    def from_context(cls, context: ProjectContext) -> "ContextAdapter":
        context.assert_ready()
        public_version = str(context.public_api_version)
        if _major_minor(public_version) != SUPPORTED_PUBLIC_MAJOR_MINOR:
            raise ContextContractError(
                "diagram generation requires grid_model >=0.7,<0.8; "
                f"received {public_version}"
            )
        context_version = str(context.metadata.context_version)
        if context_version != SUPPORTED_CONTEXT_VERSION:
            raise ContextContractError(
                f"unsupported ProjectContext version {context_version}; "
                f"expected {SUPPORTED_CONTEXT_VERSION}"
            )
        contract_version = str(context.contract_version)
        if contract_version != SUPPORTED_SCHEMA_CONTRACT:
            raise ContextContractError(
                f"unsupported schema contract {contract_version}; "
                f"expected {SUPPORTED_SCHEMA_CONTRACT}"
            )
        preprocessing_version = str(context.metadata.preprocessing_version)
        if preprocessing_version != SUPPORTED_PREPROCESSING_VERSION:
            raise ContextContractError(
                f"unsupported preprocessing version {preprocessing_version}; "
                f"expected {SUPPORTED_PREPROCESSING_VERSION}"
            )
        return cls(context=context)

    @property
    def dataset_fingerprint(self) -> str:
        return str(self.context.dataset_fingerprint)

    @property
    def public_api_version(self) -> str:
        return str(self.context.public_api_version)

    @property
    def context_version(self) -> str:
        return str(self.context.metadata.context_version)

    @property
    def schema_contract_version(self) -> str:
        return str(self.context.contract_version)

    @property
    def preprocessing_version(self) -> str:
        return str(self.context.metadata.preprocessing_version)

    def rows(self, table_name: str) -> tuple[object, ...]:
        """Return canonical rows from the verified context, never raw SQL rows."""

        table = self.context.tables.find(table_name)
        return tuple(table.iter_rows()) if table is not None else ()

    def resolve_feeder(self, selector: str) -> ResolvedFeeder:
        entity, matched_by, query = _resolve_catalog_entity(
            selector,
            entity_kind="feeder",
            entities=self.context.catalog.feeders.list(
                scope=GridScope.DISTRIBUTION
            ),
        )
        return ResolvedFeeder(
            selector=query,
            raw_id=entity.raw_id,
            name=entity.name,
            matched_by=matched_by,
            source_row_ids=entity.source_row_ids,
            start_station_id=_text(entity.get("START_ST_ID")),
            voltage_type_code=_text(entity.get("VOLTAGE_TYPE")),
        )

    def resolve_station(self, selector: str) -> ResolvedStation:
        entity, matched_by, query = _resolve_catalog_entity(
            selector,
            entity_kind="station",
            entities=self.context.catalog.substations.list(
                scope=GridScope.TRANSMISSION
            ),
        )
        feeder_keys = self.context.relations.sources(
            entity.key,
            RelationType.FEEDER_START_STATION,
        )
        feeder_ids = tuple(
            sorted(
                key.raw_id
                for key in feeder_keys
                if key.kind is EntityKind.FEEDER
                and key.scope is GridScope.DISTRIBUTION
            )
        )
        return ResolvedStation(
            selector=query,
            raw_id=entity.raw_id,
            name=entity.name,
            matched_by=matched_by,
            source_row_ids=entity.source_row_ids,
            feeder_ids=feeder_ids,
            voltage_type_code=_text(entity.get("TOP_AC_VOLTAGE_TYPE")),
        )
