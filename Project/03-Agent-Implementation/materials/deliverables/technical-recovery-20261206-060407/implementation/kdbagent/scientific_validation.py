"""AI-assisted general-purpose validation utilities.

These utilities do not establish scientific semantic correctness.
"""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re


class ScientificValidationError(ValueError):
    """Raised when scientific evidence fails validation."""


@dataclass(frozen=True)
class ValidationResult:
    accepted: bool
    reason: str


class ScientificValidator:

    @staticmethod
    def validate_text(value: str, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ScientificValidationError(
                f"{field} must contain non-empty text."
            )

        return value.strip()

    @staticmethod
    def validate_number(value) -> Decimal:
        if isinstance(value, bool):
            raise ScientificValidationError(
                "Boolean values are not scientific measurements."
            )

        try:
            number = Decimal(str(value))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise ScientificValidationError(
                "Invalid numerical measurement."
            ) from exc

        if not number.is_finite():
            raise ScientificValidationError(
                "Numerical measurement must be finite."
            )

        return number

    @staticmethod
    def contains_entity(entity: str, evidence: str) -> bool:
        if not isinstance(entity, str):
            return False

        if not isinstance(evidence, str):
            return False

        entity = entity.strip()

        if not entity or not evidence.strip():
            return False

        pattern = (
            r"(?<![\w-])"
            + re.escape(entity)
            + r"(?![\w-])"
        )

        return re.search(
            pattern,
            evidence,
            flags=re.IGNORECASE,
        ) is not None
