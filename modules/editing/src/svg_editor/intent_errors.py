from __future__ import annotations


class IntentParseError(ValueError):
    """Base class for local and model intent interpretation failures."""


class UnrecognizedIntentError(IntentParseError):
    """The input did not match a supported edit command."""


class ExplicitlyRejectedIntentError(IntentParseError):
    """The user explicitly vetoed or contradicted the requested edit."""


class InvalidIntentContractError(IntentParseError):
    """A recognized candidate violates the structured intent contract."""


class MissingConstraintsError(IntentParseError):
    """The intent is understandable but lacks topology-critical constraints."""

    def __init__(self, missing_constraints: list[str]):
        normalized = [str(item).strip() for item in missing_constraints if str(item).strip()]
        if not normalized:
            normalized = ["设备链中的设备类型及先后顺序"]
        self.missing_constraints = normalized
        super().__init__(
            "编辑意图缺少必要约束："
            + "；".join(normalized)
            + "。请补充这些信息后重试。"
        )


__all__ = [
    "ExplicitlyRejectedIntentError",
    "IntentParseError",
    "InvalidIntentContractError",
    "MissingConstraintsError",
    "UnrecognizedIntentError",
]
