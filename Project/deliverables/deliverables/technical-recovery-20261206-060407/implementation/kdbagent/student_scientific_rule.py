"""Conservative scientific validation.

AI-assisted programming, explicitly disclosed.
Document processing and inference occur locally.

Unsupported or ambiguous scientific propositions
are rejected rather than inferred.
"""

from decimal import Decimal
import re
from typing import Any

from .domain_validation import (
    FactInput,
    NormalizedMeasurement,
    resolve_evidence_text,
    normalize_percentage_measurement,
    normalize_latency_measurement,
)

from .scientific_rules import (
    ScientificReferenceContext,
    _find_entity_spans,
    _clause_spans,
)

from .scientific_validation import (
    ScientificValidationError,
    ScientificValidator,
    ValidationResult,
)

from .validated_measurement import (
    ValidatedMeasurement,
)


def reject(reason):
    return ValidatedMeasurement(
        ValidationResult(False, reason)
    )


def accept(reason, measurement=None):
    return ValidatedMeasurement(
        ValidationResult(True, reason),
        measurement,
    )


def field(original, name):
    if isinstance(original, dict):
        return original.get(name)
    return getattr(original, name, None)


def normalized(text):
    return " ".join(
        str(text).casefold().split()
    )


def contains(text, term):
    return (
        isinstance(term, str)
        and bool(term.strip())
        and bool(_find_entity_spans(term, text))
    )


def canonical_claim_text(text):
    """Normalize notation without changing numerical scale."""
    text = normalized(text)

    pattern = (
        r"(?<![\w.])"
        r"(?P<number>[+-]?(?:\d+(?:\.\d+)?|\.\d+))"
        r"\s*(?:%|percent(?:age)?\b)"
    )

    def replace_percentage(match):
        value = Decimal(match.group("number"))

        canonical = format(value.normalize(), "f")

        return canonical + " percent"

    text = re.sub(
        pattern,
        replace_percentage,
        text,
        flags=re.IGNORECASE,
    )

    return " ".join(text.split()).rstrip(".")


def literal_claim(claim, evidence):
    """Accept literal or narrowly equivalent documentary text."""

    claim = canonical_claim_text(claim)
    evidence = canonical_claim_text(evidence)

    if not claim or not evidence:
        return False

    # Reject unsupported exact claims where the
    # documentary evidence introduces uncertainty.
    if unsafe_exact_claim(evidence):
        if claim != evidence:
            return False

    if claim == evidence:
        return True

    # Narrowly recognize the common reporting convention:
    # "reaches N percent success on BENCHMARK"
    # versus "reaches N percent on BENCHMARK".
    #
    # Preserve the number, entity and benchmark.
    # Do not remove arbitrary scientific metric names.

    pattern = (
        r"(?P<measurement>"
        r"(?<![\w.])"
        r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
        r"\s+percent)"
        r"\s+success\s+on\b"
    )

    equivalent_evidence = re.sub(
        pattern,
        r"\g<measurement> on",
        evidence,
        flags=re.IGNORECASE,
    )

    return claim == equivalent_evidence


def clauses(evidence):
    return [
        evidence[start:end]
        for start, end in _clause_spans(evidence)
    ]


def unsafe_exact_claim(text):
    return bool(re.search(
        r"\b(?:not|never|approximately|around|"
        r"roughly|possibly|estimated|at least|"
        r"at most|up to|failed to)\b"
        r"|[~±<>]"
        r"|\bor higher\b|\bor lower\b",
        text,
        re.IGNORECASE,
    ))


METRICS = {
    "accuracy": r"accuracy",
    "success_rate": r"success[-_ ]rate",
    "f1": r"f1(?:[- ]score)?",
    "latency": r"latency",
    "perplexity": r"perplexity",
    "loss": r"loss",
}

NUMBER = (
    r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?"
)

UNIT = (
    r"percent(?:age)?|%|ratio|"
    r"milliseconds?|msec|ms|"
    r"seconds?|sec|s|"
    r"dimensionless|unitless"
)


def metric_key(metric):
    return normalized(metric).replace(
        "-", "_"
    ).replace(" ", "_")


def normalize_measurement(metric, value, unit):
    value = ScientificValidator.validate_number(
        value
    )

    unit = normalized(unit)

    if metric in {
        "accuracy", "success_rate", "f1"
    }:
        return normalize_percentage_measurement(
            value, unit
        )

    if metric == "latency":
        return normalize_latency_measurement(
            value, unit
        )

    if metric == "perplexity":
        if unit not in {
            "dimensionless", "unitless"
        }:
            raise ScientificValidationError(
                "invalid_perplexity_unit"
            )

        if value < Decimal("1"):
            raise ScientificValidationError(
                "invalid_perplexity_bound"
            )

        return NormalizedMeasurement(
            value, "dimensionless"
        )

    if metric == "loss":
        if unit not in {
            "dimensionless", "unitless"
        }:
            raise ScientificValidationError(
                "invalid_loss_unit"
            )

        return NormalizedMeasurement(
            value, "dimensionless"
        )

    raise ScientificValidationError(
        "unsupported_metric"
    )


def result_measurements(
    data,
    original,
    context,
    evidence,
):
    model = field(original, "model_name")
    metric = metric_key(data.metric)

    if metric not in METRICS:
        return []

    metric_pattern = METRICS[metric]

    patterns = [
        rf"(?<![\w.])(?P<value>{NUMBER})"
        rf"\s*(?P<unit>{UNIT})(?!\w)"
        rf"\s+(?:in\s+)?{metric_pattern}\b",

        rf"\b{metric_pattern}\b"
        rf"\s*(?:of|was|is|=|:)?\s*"
        rf"(?P<value>{NUMBER})"
        rf"\s*(?P<unit>{UNIT})(?!\w)",
    ]

    competitors = context.entities.get(
        "model", frozenset()
    )

    accepted = []

    for clause in clauses(evidence):

        if not contains(clause, model):
            continue

        if unsafe_exact_claim(clause):
            continue

        if any(
            normalized(other) != normalized(model)
            and contains(clause, other)
            for other in competitors
        ):
            continue

        found = {}

        for pattern in patterns:
            for match in re.finditer(
                pattern,
                clause,
                re.IGNORECASE,
            ):
                try:
                    value = (
                        ScientificValidator
                        .validate_number(
                            match.group("value")
                        )
                    )

                    if value != data.value:
                        continue

                    measurement = normalize_measurement(
                        metric,
                        value,
                        match.group("unit"),
                    )

                except ScientificValidationError:
                    continue

                key = match.span("value")
                found[key] = measurement

        accepted.extend(found.values())

    return accepted


ROLE_PATTERNS = {
    "pretraining": r"pre[- ]?train(?:ed|ing)?",
    "pre-training": r"pre[- ]?train(?:ed|ing)?",
    "fine-tuning": r"fine[- ]?tun(?:ed|ing)",
    "finetuning": r"fine[- ]?tun(?:ed|ing)",
    "co-training": r"co[- ]?train(?:ed|ing)",
    "cross-embodiment pretraining":
        r"cross[- ]embodiment pre[- ]?training",
    "lora fine-tuning":
        r"lora fine[- ]?tun(?:ed|ing)",
    "web-data co-fine-tuning":
        r"web[- ]data co[- ]fine[- ]tuning",
}


COLLECTION_PATTERNS = {
    "human-collected":
        r"human[- ]collected|collected by humans",
    "pooled":
        r"\bpooled\b",
    "programmatically-generated":
        r"programmatically[- ]generated",
    "simulated":
        r"\bsimulated\b",
    "cross-embodiment-pooling":
        r"cross[- ]embodiment pooling",
    "scripted-policy":
        r"scripted[- ]polic(?:y|ies)",
    "simulated-teleoperation":
        r"simulated[- ]teleoperation",
    "teleoperation":
        r"\bteleoperation\b",
}


def scientific_rule(
    data: FactInput,
    original: Any,
    context: ScientificReferenceContext,
) -> ValidatedMeasurement:

    evidence = resolve_evidence_text(data)

    if not isinstance(
        context,
        ScientificReferenceContext,
    ):
        return reject("invalid_reference_context")

    category = data.kind

    if category in {
        "model", "dataset", "benchmark"
    }:
        if not contains(evidence, data.entity):
            return reject("entity_not_in_evidence")

        if not literal_claim(
            data.sentence, evidence
        ):
            return reject(
                "description_not_literal_evidence"
            )

        if category == "dataset":
            method = normalized(
                field(original, "collection_method")
            )

            pattern = COLLECTION_PATTERNS.get(
                method
            )

            if not pattern:
                return reject(
                    "unsupported_collection_method"
                )

            supported = any(
                contains(clause, data.entity)
                and re.search(
                    pattern,
                    clause,
                    re.IGNORECASE,
                )
                and not unsafe_exact_claim(clause)
                for clause in clauses(evidence)
            )

            if not supported:
                return reject(
                    "collection_method_not_supported"
                )

        return accept(
            "literal_documentary_description"
        )

    if category == "trained_on":

        model = field(original, "model_name")
        dataset = field(original, "dataset_name")
        role = normalized(
            field(original, "dataset_role")
        )

        if not context.contains("model", model):
            return reject("unresolved_model")

        if not context.contains("dataset", dataset):
            return reject("unresolved_dataset")

        pattern = ROLE_PATTERNS.get(role)

        if not pattern:
            return reject("unsupported_training_role")

        if not literal_claim(
            data.sentence, evidence
        ):
            return reject(
                "training_claim_not_literal"
            )

        supported = [
            clause
            for clause in clauses(evidence)
            if contains(clause, model)
            and contains(clause, dataset)
            and re.search(
                pattern, clause, re.IGNORECASE
            )
            and not unsafe_exact_claim(clause)
        ]

        if len(supported) != 1:
            return reject(
                "training_relationship_unresolved"
            )

        return accept(
            "explicit_training_relationship"
        )

    if category == "result":

        required = {
            "model_name": "model",
            "benchmark_name": "benchmark",
            "task_name": "task",
            "suite_name": "suite",
            "embodiment_name": "embodiment",
        }

        for name, reference_type in required.items():
            value = field(original, name)

            if not isinstance(value, str):
                return reject(
                    "missing_reference_" + name
                )

            if not context.contains(
                reference_type, value
            ):
                return reject(
                    "unresolved_reference_" + name
                )

            if not contains(evidence, value):
                return reject(
                    "reference_not_in_evidence_" + name
                )

        if not literal_claim(
            data.sentence, evidence
        ):
            return reject(
                "result_claim_not_literal"
            )

        measurements = result_measurements(
            data,
            original,
            context,
            evidence,
        )

        if len(measurements) != 1:
            return reject(
                "measurement_missing_or_ambiguous"
            )

        return accept(
            "explicit_measurement",
            measurements[0],
        )

    return reject("unsupported_category")
