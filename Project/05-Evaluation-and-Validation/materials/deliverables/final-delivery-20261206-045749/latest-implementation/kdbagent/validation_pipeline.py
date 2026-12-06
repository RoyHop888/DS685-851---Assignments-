"""AI-assisted mechanical validation integration.

Domain-specific scientific validation is supplied by
the student-authored validator callback.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Generic, Iterable, TypeVar

from .scientific_validation import (
    ScientificValidationError,
    ValidationResult,
)


T = TypeVar("T")


@dataclass
class ValidationBatch(Generic[T]):
    """Accepted candidates and structured rejection counts."""

    accepted: list[T]
    rejection_counts: dict[str, int]

    @property
    def accepted_count(self) -> int:
        return len(self.accepted)

    @property
    def rejected_count(self) -> int:
        return sum(self.rejection_counts.values())

    @property
    def total_count(self) -> int:
        return self.accepted_count + self.rejected_count


class ScientificValidationPipeline(Generic[T]):
    """Generic validation pipeline with fail-closed behavior."""

    def __init__(
        self,
        validator: Callable[[T], ValidationResult],
    ):
        if not callable(validator):
            raise TypeError("Validator must be callable.")

        self.validator = validator

    def validate(
        self,
        candidates: Iterable[T],
    ) -> ValidationBatch[T]:

        accepted: list[T] = []
        rejected: Counter[str] = Counter()

        for candidate in candidates:

            result = self.validator(candidate)

            if not isinstance(result, ValidationResult):
                raise TypeError(
                    "Validator must return ValidationResult."
                )

            if type(result.accepted) is not bool:
                raise TypeError(
                    "Acceptance decision must be Boolean."
                )

            if not isinstance(result.reason, str):
                raise TypeError(
                    "Validation reason must be text."
                )

            if result.accepted:
                accepted.append(candidate)
            else:
                reason = (
                    result.reason.strip()
                    or "unspecified_rejection"
                )

                rejected[reason] += 1

        return ValidationBatch(
            accepted=accepted,
            rejection_counts=dict(
                sorted(rejected.items())
            ),
        )

    def require_accepted(
        self,
        candidates: Iterable[T],
    ) -> ValidationBatch[T]:

        result = self.validate(candidates)

        if result.accepted_count == 0:
            raise ScientificValidationError(
                "No scientifically validated facts remain."
            )

        return result
