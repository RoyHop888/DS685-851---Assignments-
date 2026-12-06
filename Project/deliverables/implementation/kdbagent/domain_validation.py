"""Structural interface for student-authored domain validation.

AI-assisted structural utilities only.

Scientific association rules must be implemented and
verified separately before ingestion activation.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Callable, Mapping

from .scientific_validation import (
    ScientificValidationError,
    ScientificValidator,
    ValidationResult,
)


def _extract_field(
    fact: Any,
    field_name: str,
) -> Any:
    """Read a required field from a mapping or object."""

    if fact is None:
        raise ScientificValidationError(
            "Fact payload cannot be None."
        )

    if isinstance(fact, Mapping):

        if field_name not in fact:
            raise ScientificValidationError(
                f"Missing required scientific field: "
                f"'{field_name}'."
            )

        return fact[field_name]

    try:
        return getattr(fact, field_name)

    except AttributeError as exc:
        raise ScientificValidationError(
            f"Missing required scientific field: "
            f"'{field_name}'."
        ) from exc


@dataclass(frozen=True)
class FactInput:
    """Normalized structural representation of a kDB fact."""

    entity: str
    kind: str
    sentence: str
    quote: str
    page: int
    value: Decimal | None
    metric: str | None


def normalize_fact(fact: Any) -> FactInput:
    """Normalize existing Fact fields without scientific inference."""

    entity = ScientificValidator.validate_text(
        _extract_field(fact, "entity"),
        "entity",
    )

    kind = ScientificValidator.validate_text(
        _extract_field(fact, "kind"),
        "kind",
    )

    sentence = ScientificValidator.validate_text(
        _extract_field(fact, "sentence"),
        "sentence",
    )

    quote = ScientificValidator.validate_text(
        _extract_field(fact, "quote"),
        "quote",
    )

    page = _extract_field(fact, "page")

    if type(page) is not int or page < 1:
        raise ScientificValidationError(
            "Evidence page must be a positive integer."
        )

    raw_value = _extract_field(fact, "value")

    value = (
        None
        if raw_value is None
        else ScientificValidator.validate_number(
            raw_value
        )
    )

    raw_metric = _extract_field(fact, "metric")

    metric = (
        None
        if raw_metric is None
        else ScientificValidator.validate_text(
            raw_metric,
            "metric",
        )
    )

    return FactInput(
        entity=entity,
        kind=kind,
        sentence=sentence,
        quote=quote,
        page=page,
        value=value,
        metric=metric,
    )


DomainRule = Callable[
    [FactInput, Any],
    ValidationResult,
]


class DomainValidationAdapter:
    """Connect normalized facts to student-authored rules."""

    def __init__(self, rule: DomainRule):

        if not callable(rule):
            raise TypeError(
                "Domain rule must be callable."
            )

        self.rule = rule

    def validate_fact(
        self,
        fact: Any,
    ) -> ValidationResult:

        try:
            normalized = normalize_fact(fact)

        except ScientificValidationError as exc:
            return ValidationResult(
                accepted=False,
                reason=str(exc),
            )

        # The original fact remains available for ontology
        # fields and scientific relationships.
        result = self.rule(normalized, fact)

        if not isinstance(result, ValidationResult):
            raise TypeError(
                "Domain rule must return ValidationResult."
            )

        if type(result.accepted) is not bool:
            raise TypeError(
                "Acceptance decision must be Boolean."
            )

        if not isinstance(result.reason, str):
            raise TypeError(
                "Validation reason must be text."
            )

        return result


def validate_fact(fact: Any) -> ValidationResult:
    """Fail closed until scientific rules are implemented."""

    try:
        normalize_fact(fact)

    except ScientificValidationError as exc:
        return ValidationResult(
            accepted=False,
            reason=str(exc),
        )

    return ValidationResult(
        accepted=False,
        reason="scientific_domain_rules_not_implemented",
    )



# BEGIN DOMAIN CORRECTION UTILITIES
#
# AI-assisted structural and numerical utilities.
# These functions do not establish scientific entailment.

CATEGORY_REQUIRED_FIELDS = {
    "model": (
        "entity",
        "sentence",
    ),
    "dataset": (
        "entity",
        "sentence",
        "collection_method",
    ),
    "benchmark": (
        "entity",
        "sentence",
    ),
    "trained_on": (
        "model_name",
        "dataset_name",
        "dataset_role",
    ),
    "result": (
        "model_name",
        "benchmark_name",
        "metric",
        "value",
        "task_name",
        "suite_name",
        "embodiment_name",
    ),
}


UNIT_ALIASES = {
    "%": "percent",
    "pct": "percent",
    "percentage": "percent",
    "percent": "percent",
    "ratio": "ratio",
    "ms": "milliseconds",
    "msec": "milliseconds",
    "millisecond": "milliseconds",
    "milliseconds": "milliseconds",
    "s": "seconds",
    "sec": "seconds",
    "second": "seconds",
    "seconds": "seconds",
    "unitless": "dimensionless",
    "dimensionless": "dimensionless",
}


@dataclass(frozen=True)
class NormalizedMeasurement:
    """Explicitly normalized measurement and unit."""

    value: Decimal
    unit: str


def resolve_evidence_text(data: FactInput) -> str:
    """Use documentary evidence, never the generated claim."""

    return ScientificValidator.validate_text(
        data.quote,
        "quote",
    )


def validate_category_fields(
    fact: Any,
    data: FactInput,
) -> None:
    """Check category-specific structural requirements."""

    if data.kind not in CATEGORY_REQUIRED_FIELDS:
        raise ScientificValidationError(
            f"Unsupported fact category: {data.kind}"
        )

    for field in CATEGORY_REQUIRED_FIELDS[data.kind]:

        value = _extract_field(fact, field)

        if value is None:
            raise ScientificValidationError(
                f"Missing required field: {field}"
            )

        if field == "value":
            ScientificValidator.validate_number(value)
        else:
            ScientificValidator.validate_text(
                value,
                field,
            )


def normalize_explicit_unit(unit: Any) -> str:
    """Normalize an explicitly established unit."""

    text = ScientificValidator.validate_text(
        unit,
        "unit",
    ).lower()

    if text not in UNIT_ALIASES:
        raise ScientificValidationError(
            f"Unsupported measurement unit: {text}"
        )

    return UNIT_ALIASES[text]


def normalize_percentage_measurement(
    value: Any,
    unit: str,
) -> NormalizedMeasurement:
    """Convert an explicit ratio or percentage."""

    number = ScientificValidator.validate_number(value)

    canonical = normalize_explicit_unit(unit)

    if canonical == "ratio":

        if not Decimal("0") <= number <= Decimal("1"):
            raise ScientificValidationError(
                "Ratio must be between zero and one."
            )

        number *= Decimal("100")

    elif canonical != "percent":
        raise ScientificValidationError(
            "Percentage scale is not explicitly established."
        )

    if not Decimal("0") <= number <= Decimal("100"):
        raise ScientificValidationError(
            "Percentage must be between zero and 100."
        )

    return NormalizedMeasurement(
        value=number,
        unit="percent",
    )


def normalize_latency_measurement(
    value: Any,
    unit: str,
) -> NormalizedMeasurement:
    """Convert explicit latency units to milliseconds."""

    number = ScientificValidator.validate_number(value)

    canonical = normalize_explicit_unit(unit)

    if canonical == "seconds":
        number *= Decimal("1000")

    elif canonical != "milliseconds":
        raise ScientificValidationError(
            "Latency unit must be seconds or milliseconds."
        )

    if not number.is_finite():
        raise ScientificValidationError(
            "Normalized latency must be finite."
        )

    if number < 0:
        raise ScientificValidationError(
            "Latency cannot be negative."
        )

    return NormalizedMeasurement(
        value=number,
        unit="milliseconds",
    )


def validate_lower_bound(
    value: Any,
    minimum: Any,
) -> Decimal:
    """Apply an explicitly supplied lower bound.

    No arbitrary upper bound is introduced.
    """

    number = ScientificValidator.validate_number(value)

    lower = ScientificValidator.validate_number(minimum)

    if number < lower:
        raise ScientificValidationError(
            f"Measurement is below lower bound {lower}."
        )

    return number


def normalize_optional_reference(
    value: Any,
    field: str,
) -> str | None:
    """Safely normalize an optional reference."""

    if value is None:
        return None

    return ScientificValidator.validate_text(
        value,
        field,
    ).casefold()


# END DOMAIN CORRECTION UTILITIES



# BEGIN STRUCTURAL DOMAIN INTEGRATION
#
# AI-assisted integration of verified structural utilities.
# Scientific entailment remains the responsibility of the
# student-authored scientific rule callback.


def validate_fact_structure(fact: Any) -> FactInput:
    """Validate mandatory structure and documentary evidence."""

    data = normalize_fact(fact)

    validate_category_fields(fact, data)

    resolve_evidence_text(data)

    return data


class IntegratedDomainValidationAdapter:
    """Apply mandatory checks before scientific rule evaluation."""

    def __init__(self, scientific_rule):

        if not callable(scientific_rule):
            raise TypeError(
                "Scientific rule must be callable."
            )

        self._adapter = DomainValidationAdapter(
            scientific_rule
        )

    def validate_fact(self, fact: Any) -> ValidationResult:

        try:
            validate_fact_structure(fact)

        except ScientificValidationError as exc:

            return ValidationResult(
                accepted=False,
                reason=f"structural_validation_failed: {exc}",
            )

        return self._adapter.validate_fact(fact)


def integrated_validate_fact(
    fact: Any,
    scientific_rule=None,
) -> ValidationResult:
    """Reject unless structure and scientific rules both pass."""

    try:
        validate_fact_structure(fact)

    except ScientificValidationError as exc:

        return ValidationResult(
            accepted=False,
            reason=f"structural_validation_failed: {exc}",
        )

    if scientific_rule is None:

        return ValidationResult(
            accepted=False,
            reason="scientific_domain_rules_not_implemented",
        )

    adapter = IntegratedDomainValidationAdapter(
        scientific_rule
    )

    return adapter.validate_fact(fact)


# END STRUCTURAL DOMAIN INTEGRATION
