"""AI-assisted scientific callback infrastructure.

Scientific entailment decisions remain the responsibility
of the student-authored scientific rule.

Reference context must be constructed by the trusted
local application, not by an extraction-model payload.
"""

from typing import Any, Callable

from .domain_validation import (
    FactInput,
    validate_fact_structure,
)
from .scientific_rules import (
    ScientificReferenceContext,
)
from .scientific_validation import (
    ScientificValidationError,
    ValidationResult,
)
from .validated_measurement import (
    ValidatedMeasurement,
)


ContextualRule = Callable[
    [FactInput, Any, ScientificReferenceContext],
    ValidatedMeasurement,
]


class ContextualScientificAdapter:

    def __init__(
        self,
        rule: ContextualRule,
        context: ScientificReferenceContext,
    ):
        if not callable(rule):
            raise TypeError(
                "Scientific rule must be callable."
            )

        if not isinstance(
            context,
            ScientificReferenceContext,
        ):
            raise TypeError(
                "Trusted reference context required."
            )

        self._rule = rule
        self._context = context

    def validate(
        self,
        fact: Any,
    ) -> ValidatedMeasurement:

        try:
            data = validate_fact_structure(fact)

            result = self._rule(
                data,
                fact,
                self._context,
            )

        except ScientificValidationError as exc:

            return ValidatedMeasurement(
                ValidationResult(
                    False,
                    f"scientific_validation_failed: {exc}",
                )
            )

        if not isinstance(
            result,
            ValidatedMeasurement,
        ):
            raise TypeError(
                "Scientific rule must return "
                "ValidatedMeasurement."
            )

        if (
            result.decision.accepted
            and data.kind == "result"
            and result.measurement is None
        ):
            return ValidatedMeasurement(
                ValidationResult(
                    False,
                    "accepted_result_missing_measurement",
                )
            )

        return result
