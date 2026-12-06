"""Conservative incremental scientific comparison.

A numerical difference alone does not prove a contradiction.
Classification does not authorize database persistence.
"""

from decimal import Decimal, InvalidOperation
from enum import Enum

from .record_merge import evidence_list, merge_evidence


class Comparison(str, Enum):

    IDENTICAL = "IDENTICAL"
    ADDITIONAL_EVIDENCE = "ADDITIONAL_EVIDENCE"
    DIFFERENT_CONDITIONS = "DIFFERENT_CONDITIONS"
    INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"
    EQUIVALENT_MEASUREMENT = "EQUIVALENT_MEASUREMENT"
    POTENTIAL_CONFLICT = "POTENTIAL_CONFLICT"
    INVALID_MEASUREMENT = "INVALID_MEASUREMENT"


REQUIRED_CONDITIONS = (
    "model",
    "benchmark",
    "task",
    "suite",
    "embodiment",
    "metric",
)

OPTIONAL_CONDITIONS = (
    "perturbation",
    "trials",
    "trials_reported",
)


def measurement(value):

    if value is None or isinstance(value, bool):
        raise ValueError("Missing or invalid measurement")

    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("Invalid measurement") from None

    if not result.is_finite():
        raise ValueError("Nonfinite measurement")

    return result


def compare_results(existing, incoming):

    for key in REQUIRED_CONDITIONS:

        left = existing.get(key)
        right = incoming.get(key)

        if left is None or right is None:
            return Comparison.INSUFFICIENT_CONTEXT

        if isinstance(left, str) and not left.strip():
            return Comparison.INSUFFICIENT_CONTEXT

        if isinstance(right, str) and not right.strip():
            return Comparison.INSUFFICIENT_CONTEXT

        if left != right:
            return Comparison.DIFFERENT_CONDITIONS

    for key in OPTIONAL_CONDITIONS:

        if existing.get(key) != incoming.get(key):
            return Comparison.DIFFERENT_CONDITIONS

    try:
        left = measurement(existing.get("value"))
        right = measurement(incoming.get("value"))
    except ValueError:
        return Comparison.INVALID_MEASUREMENT

    old_evidence = evidence_list(existing.get("evidence"))
    new_evidence = evidence_list(incoming.get("evidence"))

    if not old_evidence or not new_evidence:
        return Comparison.INSUFFICIENT_CONTEXT

    if left != right:
        return Comparison.POTENTIAL_CONFLICT

    if existing.get("iri") != incoming.get("iri"):
        return Comparison.EQUIVALENT_MEASUREMENT

    if merge_evidence(old_evidence, new_evidence) != old_evidence:
        return Comparison.ADDITIONAL_EVIDENCE

    return Comparison.IDENTICAL


def conflict_candidate(existing, incoming):

    if compare_results(existing, incoming) != (
        Comparison.POTENTIAL_CONFLICT
    ):
        return None

    return {
        "existing_iri": existing.get("iri"),
        "incoming_iri": incoming.get("iri"),
        "existing_value": str(
            measurement(existing["value"])
        ),
        "incoming_value": str(
            measurement(incoming["value"])
        ),
        "existing_evidence": evidence_list(
            existing.get("evidence")
        ),
        "incoming_evidence": evidence_list(
            incoming.get("evidence")
        ),
        "classification": "POTENTIAL_CONFLICT",
        "scientific_contradiction_verified": False,
        "persistence_authorized": False,
    }
