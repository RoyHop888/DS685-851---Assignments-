"""AI-assisted measurement transport infrastructure.

This module does not establish scientific entailment.
The student scientific callback owns acceptance.
"""

from dataclasses import dataclass

from .domain_validation import (
    NormalizedMeasurement,
    normalize_explicit_unit,
)
from .scientific_validation import (
    ScientificValidationError,
    ScientificValidator,
    ValidationResult,
)


@dataclass(frozen=True)
class ValidatedMeasurement:
    decision: ValidationResult
    measurement: NormalizedMeasurement | None = None

    def __post_init__(self):
        if not isinstance(
            self.decision,
            ValidationResult,
        ):
            raise TypeError(
                "Expected ValidationResult."
            )

        if type(self.decision.accepted) is not bool:
            raise TypeError(
                "Acceptance must be Boolean."
            )

        if not isinstance(self.decision.reason, str):
            raise TypeError(
                "Decision reason must be text."
            )

        if self.measurement is None:
            return

        if not self.decision.accepted:
            raise ScientificValidationError(
                "Rejected facts cannot carry "
                "accepted measurements."
            )

        if not isinstance(
            self.measurement,
            NormalizedMeasurement,
        ):
            raise TypeError(
                "Expected NormalizedMeasurement."
            )

        ScientificValidator.validate_number(
            self.measurement.value
        )

        canonical = normalize_explicit_unit(
            self.measurement.unit
        )

        if canonical != self.measurement.unit:
            raise ScientificValidationError(
                "Measurement unit must be canonical."
            )
