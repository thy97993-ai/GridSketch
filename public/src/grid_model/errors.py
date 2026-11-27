"""Shared exception types."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .canonical import CanonicalizationResult
    from .catalog import CatalogBuildResult, GridScope
    from .context import ProjectContext
    from .models import InspectionResult
    from .raw import RawLoadResult
    from .relations import RelationBuildResult


class SqlParseError(ValueError):
    """Raised when one SQL statement cannot be parsed safely."""


class DatasetValidationError(RuntimeError):
    """Raised in strict mode after a complete inspection finds critical issues."""

    def __init__(self, result: "InspectionResult") -> None:
        self.result = result
        super().__init__(
            f"dataset inspection found {result.report.critical_count} critical issue(s)"
        )


class RawDataIntegrityError(RuntimeError):
    """Raised after raw loading when row-level reconciliation fails."""

    def __init__(self, result: "RawLoadResult") -> None:
        self.result = result
        super().__init__(
            f"raw table loading found {result.report.critical_count} critical issue(s)"
        )


class CanonicalizationError(RuntimeError):
    """Raised after canonicalization when requested strict guarantees fail."""

    def __init__(self, result: "CanonicalizationResult") -> None:
        self.result = result
        super().__init__(
            "canonicalization found "
            f"{result.report.failed_conversion_count} failed conversion(s) and "
            f"{result.report.critical_count} critical issue(s)"
        )


class CatalogBuildError(RuntimeError):
    """Raised when the canonical input cannot produce a trusted GridCatalog."""

    def __init__(self, result: "CatalogBuildResult") -> None:
        self.result = result
        super().__init__(
            "catalog construction found "
            f"{result.report.critical_count} critical and "
            f"{result.report.high_count} high issue(s)"
        )


class RelationBuildError(RuntimeError):
    """Raised when direct relations cannot be indexed safely."""

    def __init__(self, result: "RelationBuildResult") -> None:
        self.result = result
        super().__init__(
            "relation indexing found "
            f"{result.report.critical_count} critical and "
            f"{result.report.high_count} high issue(s)"
        )


class ProjectContextNotReadyError(RuntimeError):
    """Raised when a module attempts to use a context with a blocked stage."""

    def __init__(self, context: "ProjectContext") -> None:
        self.context = context
        stages = ", ".join(context.blocking_stages) or "unknown"
        super().__init__(f"project context is not ready; blocking stages: {stages}")


class ContextArtifactError(RuntimeError):
    """Raised when a persisted ProjectContext artifact is invalid or unreadable."""


class ContextArtifactStaleError(ContextArtifactError):
    """Raised when an artifact no longer matches code, contract, or source data."""


class EntityNotFoundError(KeyError):
    def __init__(self, kind: str, raw_id: str, scope: "GridScope | None") -> None:
        scope_text = scope.value if scope is not None else "any"
        super().__init__(f"{kind} {raw_id!r} was not found in scope {scope_text}")


class AmbiguousEntityError(KeyError):
    def __init__(self, kind: str, raw_id: str, match_count: int) -> None:
        super().__init__(
            f"{kind} {raw_id!r} resolves to {match_count} catalog variants"
        )
