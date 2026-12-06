"""Student scientific rule implementation.

The existing domain validation module owns structural
normalization and mandatory documentary evidence checks.

Complete the scientific rules here without replacing
the verified master validation utilities.
"""

from typing import Any

from .domain_validation import (
    FactInput,
    _extract_field,
    resolve_evidence_text,
    normalize_percentage_measurement,
    normalize_latency_measurement,
    normalize_optional_reference,
    validate_lower_bound,
)

from .scientific_validation import (
    ScientificValidationError,
    ScientificValidator,
    ValidationResult,
)


def scientific_rule(
    data: FactInput,
    original: Any,
) -> ValidationResult:

    category = data.kind
    entity = data.entity
    claim = data.sentence
    evidence = resolve_evidence_text(data)
    metric = data.metric
    value = data.value

    # Complete category-specific scientific association,
    # contradiction handling and ontology checks here.
    #
    # Do not accept based solely on entity presence,
    # proximity, or numerical bounds.

    return ValidationResult(
        accepted=False,
        reason="scientific_rules_incomplete",
    )



# AI-assisted general-purpose text utilities.
# These helpers do not establish scientific entailment.

import re
from decimal import Decimal, InvalidOperation


def _find_equivalent_decimal_spans(
    target: Decimal,
    evidence: str,
) -> list[tuple[int, int, str]]:
    """Locate equivalent finite decimal tokens."""

    target = ScientificValidator.validate_number(target)

    pattern = (
        r"(?<![\w.])"
        r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
        r"(?:[eE][+-]?\d+)?"
        r"(?![\w]|\.\d)"
    )

    matches = []

    for match in re.finditer(pattern, evidence):
        try:
            number = Decimal(match.group())
        except InvalidOperation:
            continue

        if number.is_finite() and number == target:
            matches.append(
                (
                    match.start(),
                    match.end(),
                    match.group(),
                )
            )

    return matches


def _find_entity_spans(
    term: str,
    evidence: str,
) -> list[tuple[int, int]]:
    """Locate complete boundary-matched entity names."""

    term = ScientificValidator.validate_text(
        term, "entity"
    )

    pattern = (
        r"(?<![\w-])"
        + re.escape(term)
        + r"(?![\w-])"
    )

    return [
        (match.start(), match.end())
        for match in re.finditer(
            pattern,
            evidence,
            flags=re.IGNORECASE,
        )
    ]


def _check_proximity(
    first: str,
    second: str,
    evidence: str,
    window: int = 80,
) -> bool:
    """Check textual distance, not semantic support."""

    if type(window) is not int or window < 0:
        raise ValueError(
            "window must be a nonnegative integer"
        )

    first_spans = _find_entity_spans(first, evidence)
    second_spans = _find_entity_spans(second, evidence)

    for a_start, a_end in first_spans:
        for b_start, b_end in second_spans:
            gap = max(
                0,
                b_start - a_end,
                a_start - b_end,
            )

            if gap <= window:
                return True

    return False


def _clause_spans(
    evidence: str,
) -> list[tuple[int, int]]:
    """Locate simple clauses without splitting decimals."""

    boundaries = re.finditer(
        r";|[!?](?=\s|$)|\.(?=\s|$)",
        evidence,
    )

    spans = []
    start = 0

    for boundary in boundaries:
        end = boundary.end()

        if evidence[start:end].strip():
            spans.append((start, end))

        start = end

    if evidence[start:].strip():
        spans.append((start, len(evidence)))

    return spans



# ==========================================
# AI-assisted general validation utilities.
# These utilities do not establish scientific
# entailment or authorize database writing.
# ==========================================

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Iterable


@dataclass(frozen=True)
class ScientificReferenceContext:
    """Separate immutable context for typed references."""

    entities: Mapping[str, frozenset[str]]

    @classmethod
    def build(
        cls,
        entities: Mapping[str, Iterable[str]],
    ) -> "ScientificReferenceContext":

        normalized = {}

        for category, names in entities.items():

            category = ScientificValidator.validate_text(
                category,
                "reference category",
            ).casefold()

            if isinstance(names, (str, bytes)):
                raise ScientificValidationError(
                    "Reference names must be a collection."
                )

            if category in normalized:
                raise ScientificValidationError(
                    "Duplicate normalized reference category."
                )

            normalized[category] = frozenset(
                ScientificValidator.validate_text(
                    name,
                    "reference name",
                ).casefold()
                for name in names
            )

        return cls(MappingProxyType(normalized))

    def contains(
        self,
        category: str,
        name: str,
    ) -> bool:

        category = ScientificValidator.validate_text(
            category,
            "reference category",
        ).casefold()

        name = ScientificValidator.validate_text(
            name,
            "reference name",
        ).casefold()

        return name in self.entities.get(
            category,
            frozenset(),
        )


def _extract_local_clause(
    evidence: str,
    anchor_pos: int,
) -> str:
    """Return the existing decimal-safe clause."""

    evidence = ScientificValidator.validate_text(
        evidence,
        "evidence",
    ) if evidence == evidence.strip() else evidence

    if type(anchor_pos) is not int:
        raise ScientificValidationError(
            "Clause anchor must be an integer."
        )

    if not 0 <= anchor_pos < len(evidence):
        raise ScientificValidationError(
            "Clause anchor outside evidence."
        )

    for start, end in _clause_spans(evidence):
        if start <= anchor_pos < end:
            return evidence[start:end]

    raise ScientificValidationError(
        "No clause contains the requested anchor."
    )


def _validate_typed_reference(
    context: ScientificReferenceContext,
    category: str,
    name: str,
) -> ValidationResult:
    """Check reference existence within an explicit type."""

    if not isinstance(
        context,
        ScientificReferenceContext,
    ):
        raise ScientificValidationError(
            "Typed reference context is required."
        )

    try:
        exists = context.contains(category, name)

    except ScientificValidationError as exc:
        return ValidationResult(
            accepted=False,
            reason=f"invalid_reference: {exc}",
        )

    if not exists:
        return ValidationResult(
            accepted=False,
            reason="unresolved_typed_reference",
        )

    return ValidationResult(
        accepted=True,
        reason="typed_reference_exists",
    )



# ==========================================
# AI-assisted general-purpose span screening.
#
# These helpers screen candidate associations.
# They do not establish scientific entailment
# or authorize scientific database writes.
# ==========================================


def _span_distance(
    first: tuple[int, int],
    second: tuple[int, int],
) -> int:
    """Calculate the gap between half-open intervals."""

    for span in (first, second):

        if not isinstance(span, tuple) or len(span) != 2:
            raise ScientificValidationError(
                "Expected a two-element interval."
            )

        start, end = span

        if type(start) is not int or type(end) is not int:
            raise ScientificValidationError(
                "Interval coordinates must be integers."
            )

        if start < 0 or end <= start:
            raise ScientificValidationError(
                "Invalid interval boundaries."
            )

    a_start, a_end = first
    b_start, b_end = second

    return max(
        0,
        b_start - a_end,
        a_start - b_end,
    )


def _spans_overlap(
    first: tuple[int, int],
    second: tuple[int, int],
) -> bool:
    """Determine whether two half-open intervals overlap."""

    _span_distance(first, second)

    return (
        first[0] < second[1]
        and second[0] < first[1]
    )


def _containing_clause_span(
    evidence: str,
    span: tuple[int, int],
) -> tuple[int, int] | None:
    """Find a decimal-safe clause containing a full span."""

    _span_distance(span, span)

    start, end = span

    if end > len(evidence):
        raise ScientificValidationError(
            "Span exceeds evidence boundaries."
        )

    for clause_start, clause_end in _clause_spans(evidence):

        if clause_start <= start and end <= clause_end:
            return clause_start, clause_end

    return None


def _screen_entity_measurement_candidates(
    target_model: str,
    value: Decimal,
    evidence: str,
    context: ScientificReferenceContext,
    window: int = 100,
) -> tuple[int, int, str] | None:
    """
    Screen entity and measurement candidates.

    A returned span is only a candidate association.
    It is not proof that a scientific claim is true.
    """

    target_model = ScientificValidator.validate_text(
        target_model,
        "target model",
    )

    if not isinstance(evidence, str) or not evidence.strip():
        raise ScientificValidationError(
            "Documentary evidence is required."
        )

    value = ScientificValidator.validate_number(value)

    if type(window) is not int or window < 0:
        raise ScientificValidationError(
            "Association window must be nonnegative."
        )

    if not isinstance(context, ScientificReferenceContext):
        raise ScientificValidationError(
            "Typed reference context is required."
        )

    if not context.contains("model", target_model):
        return None

    target_spans = _find_entity_spans(
        target_model,
        evidence,
    )

    if not target_spans:
        return None

    value_spans = _find_equivalent_decimal_spans(
        value,
        evidence,
    )

    if not value_spans:
        return None

    competing_models = {
        name
        for name in context.entities.get(
            "model",
            frozenset(),
        )
        if name != target_model.casefold()
    }

    competing_spans = []

    for model in competing_models:

        competing_spans.extend(
            _find_entity_spans(model, evidence)
        )

    candidates = set()

    for v_start, v_end, v_text in value_spans:

        value_span = (v_start, v_end)

        clause = _containing_clause_span(
            evidence,
            value_span,
        )

        if clause is None:
            continue

        clause_start, clause_end = clause

        local_targets = [
            span
            for span in target_spans
            if clause_start <= span[0]
            and span[1] <= clause_end
            and not _spans_overlap(span, value_span)
        ]

        if not local_targets:
            continue

        target_distance = min(
            _span_distance(span, value_span)
            for span in local_targets
        )

        if target_distance > window:
            continue

        local_competitors = [
            span
            for span in competing_spans
            if clause_start <= span[0]
            and span[1] <= clause_end
        ]

        # Equal-distance and closer competitors
        # both make the association ambiguous.

        if any(
            _span_distance(span, value_span)
            <= target_distance
            for span in local_competitors
        ):
            continue

        candidates.add(
            (v_start, v_end, v_text)
        )

    # Do not silently select one of several
    # unresolved candidate measurements.

    if len(candidates) != 1:
        return None

    return next(iter(candidates))
