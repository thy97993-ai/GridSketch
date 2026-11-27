"""Exact SVG object-occurrence index with no filename business semantics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping
from xml.etree import ElementTree as ET

from .catalog import CatalogEntity, EntityKey, GridCatalog
from .models import JsonModel


class SvgAppearanceStatus(str, Enum):
    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, order=True)
class SvgDocumentKey(JsonModel):
    """Opaque document locator relative to one declared SVG root."""

    relative_path: str


@dataclass(frozen=True)
class SvgAppearance(JsonModel):
    document: SvgDocumentKey
    occurrence_index: int
    object_id: str
    element_id: str | None
    object_name: str | None
    psr_type: str | None
    candidate_entities: tuple[EntityKey, ...]
    status: SvgAppearanceStatus


@dataclass(frozen=True)
class SvgAppearanceIndex:
    """Immutable indexes over exact ``PSR_Ref.ObjectID`` occurrences."""

    appearances: tuple[SvgAppearance, ...]
    _ordinals_by_document: Mapping[SvgDocumentKey, tuple[int, ...]]
    _ordinals_by_raw_id: Mapping[str, tuple[int, ...]]
    _ordinals_by_entity: Mapping[EntityKey, tuple[int, ...]]

    def __reduce__(self) -> tuple[object, tuple[object, ...]]:
        return (
            _restore_svg_appearance_index,
            (
                self.appearances,
                dict(self._ordinals_by_document),
                dict(self._ordinals_by_raw_id),
                dict(self._ordinals_by_entity),
            ),
        )

    @property
    def document_count(self) -> int:
        return len(self._ordinals_by_document)

    def appearances_for(
        self,
        entity_or_raw_id: EntityKey | str,
    ) -> tuple[SvgAppearance, ...]:
        ordinals = (
            self._ordinals_by_entity.get(entity_or_raw_id, ())
            if isinstance(entity_or_raw_id, EntityKey)
            else self._ordinals_by_raw_id.get(str(entity_or_raw_id), ())
        )
        return tuple(self.appearances[ordinal] for ordinal in ordinals)

    def documents_for(
        self,
        entity_or_raw_id: EntityKey | str,
    ) -> tuple[SvgDocumentKey, ...]:
        """Return opaque document keys containing the exact object identifier."""

        ordered: dict[SvgDocumentKey, None] = {}
        for appearance in self.appearances_for(entity_or_raw_id):
            ordered.setdefault(appearance.document, None)
        return tuple(ordered)

    def appearances_in(
        self,
        document: SvgDocumentKey | str,
    ) -> tuple[SvgAppearance, ...]:
        key = (
            document
            if isinstance(document, SvgDocumentKey)
            else SvgDocumentKey(str(document).replace("\\", "/"))
        )
        return tuple(
            self.appearances[ordinal]
            for ordinal in self._ordinals_by_document.get(key, ())
        )

    def entities_in(
        self,
        document: SvgDocumentKey | str,
        *,
        resolved_only: bool = True,
    ) -> tuple[EntityKey, ...]:
        ordered: dict[EntityKey, None] = {}
        for appearance in self.appearances_in(document):
            if resolved_only and appearance.status is not SvgAppearanceStatus.RESOLVED:
                continue
            for entity in appearance.candidate_entities:
                ordered.setdefault(entity, None)
        return tuple(ordered)


def _restore_svg_appearance_index(
    appearances: tuple[SvgAppearance, ...],
    ordinals_by_document: dict[SvgDocumentKey, tuple[int, ...]],
    ordinals_by_raw_id: dict[str, tuple[int, ...]],
    ordinals_by_entity: dict[EntityKey, tuple[int, ...]],
) -> SvgAppearanceIndex:
    return SvgAppearanceIndex(
        appearances=appearances,
        _ordinals_by_document=MappingProxyType(ordinals_by_document),
        _ordinals_by_raw_id=MappingProxyType(ordinals_by_raw_id),
        _ordinals_by_entity=MappingProxyType(ordinals_by_entity),
    )


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _clean(value: object) -> str | None:
    text = str(value or "").strip()
    return text or None


def _parse_document(
    path: Path,
    root: Path,
    entities_by_raw_id: Mapping[str, tuple[CatalogEntity, ...]],
) -> tuple[SvgAppearance, ...]:
    document = SvgDocumentKey(path.relative_to(root).as_posix())
    group_ids: list[str | None] = []
    appearances: list[SvgAppearance] = []
    occurrence_index = 0
    try:
        for event, element in ET.iterparse(path, events=("start", "end")):
            name = _local_name(element.tag)
            if event == "start":
                if name == "g":
                    group_ids.append(_clean(element.attrib.get("id")))
                elif name == "PSR_Ref":
                    object_id = _clean(element.attrib.get("ObjectID"))
                    if object_id is None:
                        continue
                    occurrence_index += 1
                    matches = entities_by_raw_id.get(object_id, ())
                    candidate_entities = tuple(
                        dict.fromkeys(match.key for match in matches)
                    )
                    status = (
                        SvgAppearanceStatus.UNRESOLVED
                        if not matches
                        else SvgAppearanceStatus.RESOLVED
                        if len(matches) == 1
                        else SvgAppearanceStatus.AMBIGUOUS
                    )
                    element_id = next(
                        (group_id for group_id in reversed(group_ids) if group_id),
                        None,
                    )
                    appearances.append(
                        SvgAppearance(
                            document=document,
                            occurrence_index=occurrence_index,
                            object_id=object_id,
                            element_id=element_id,
                            object_name=_clean(element.attrib.get("ObjectName")),
                            psr_type=_clean(element.attrib.get("PSRType")),
                            candidate_entities=candidate_entities,
                            status=status,
                        )
                    )
            else:
                if name == "g":
                    group_ids.pop()
                element.clear()
    except (ET.ParseError, OSError) as error:
        raise ValueError(f"SVG XML解析失败：{document.relative_path}: {error}") from error
    return tuple(appearances)


def load_svg_appearance_index(
    svg_dir: str | Path,
    catalog: GridCatalog,
    *,
    svg_paths: Iterable[str | Path] | None = None,
) -> SvgAppearanceIndex:
    """Build an occurrence index without interpreting document names."""

    root = Path(svg_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"SVG目录不存在：{root}")
    raw_candidates: dict[str, list[CatalogEntity]] = {}
    for directory in catalog.directories:
        for entity in directory.entities:
            raw_candidates.setdefault(entity.raw_id, []).append(entity)
    entities_by_raw_id = {
        raw_id: tuple(candidates)
        for raw_id, candidates in raw_candidates.items()
    }
    if svg_paths is None:
        paths = tuple(
            sorted(
                root.rglob("*.svg"),
                key=lambda path: path.relative_to(root).as_posix(),
            )
        )
    else:
        selected: dict[Path, None] = {}
        for value in svg_paths:
            path = Path(value)
            if not path.is_absolute():
                path = root / path
            path = path.resolve()
            try:
                path.relative_to(root)
            except ValueError as error:
                raise ValueError(f"SVG文件不在声明目录内：{path}") from error
            if path.suffix.lower() != ".svg" or not path.is_file():
                raise ValueError(f"显式SVG文件无效：{path}")
            selected.setdefault(path, None)
        paths = tuple(
            sorted(
                selected,
                key=lambda path: path.relative_to(root).as_posix(),
            )
        )
    appearances = tuple(
        appearance
        for path in paths
        for appearance in _parse_document(path, root, entities_by_raw_id)
    )
    by_document: dict[SvgDocumentKey, list[int]] = {}
    by_raw_id: dict[str, list[int]] = {}
    by_entity: dict[EntityKey, list[int]] = {}
    for ordinal, appearance in enumerate(appearances):
        by_document.setdefault(appearance.document, []).append(ordinal)
        by_raw_id.setdefault(appearance.object_id, []).append(ordinal)
        for entity in appearance.candidate_entities:
            by_entity.setdefault(entity, []).append(ordinal)
    return _restore_svg_appearance_index(
        appearances,
        {key: tuple(values) for key, values in by_document.items()},
        {key: tuple(values) for key, values in by_raw_id.items()},
        {key: tuple(values) for key, values in by_entity.items()},
    )
