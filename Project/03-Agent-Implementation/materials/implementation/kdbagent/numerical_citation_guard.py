"""Conservative percentage-result citation enforcement.

This guard checks numerical consistency, not full semantic
entailment. It never changes a scientific value.
"""

import re
from decimal import Decimal, InvalidOperation

from .ask import Answer


PERCENTAGE = re.compile(
    r"(?<![\w.])"
    r"([-+]?\d[\d,]*(?:\.\d+)?)"
    r"\s*(%|percent(?:age)?\s+points|percent\b)",
    re.IGNORECASE,
)


class CitationGuardError(ValueError):
    pass


def decimal_value(value):

    if value is None or isinstance(value, bool):
        return None

    try:
        text = str(value).strip()
        text = text.replace(",", "").removesuffix("%")
        number = Decimal(text.strip())

        return number if number.is_finite() else None

    except (InvalidOperation, ValueError, TypeError):
        return None


def percentage_values(text):

    return [
        (
            decimal_value(match.group(1)),
            match.group(2).lower()
        )
        for match in PERCENTAGE.finditer(text)
    ]


def evidence_location(entry):

    sha = entry.get("sha256")
    page = entry.get("page")

    if not sha or page is None:
        return None

    return str(sha), str(page)


def validate_claim(claim, row):

    if not row:
        raise CitationGuardError("Unknown source row")

    entries = row.get("evidence") or []
    indexes = sorted(set(claim.evidence))

    if not indexes:
        raise CitationGuardError("Missing citations")

    if any(i < 0 or i >= len(entries) for i in indexes):
        raise CitationGuardError("Invalid evidence index")

    measurements = percentage_values(claim.text)

    if not measurements:
        return claim, "NO_PERCENTAGE_CHECK"

    if len(measurements) != 1:
        raise CitationGuardError(
            "Multiple percentage measurements are ambiguous"
        )

    value, unit = measurements[0]

    if value is None:
        raise CitationGuardError("Invalid numerical value")

    registered = decimal_value(row.get("value"))

    if registered is None or registered != value:
        raise CitationGuardError(
            "Claim value differs from registered result"
        )

    matching = [
        i for i, entry in enumerate(entries)
        if decimal_value(entry.get("value")) == value
        and evidence_location(entry) is not None
    ]

    if not matching:
        raise CitationGuardError(
            "No explicit matching numerical evidence"
        )

    cited_matches = [
        i for i in matching if i in indexes
    ]

    if cited_matches:
        return claim, "ALREADY_COMPLETE"

    if len(matching) != 1:
        raise CitationGuardError(
            "Ambiguous matching numerical evidence"
        )

    target = matching[0]
    location = evidence_location(entries[target])

    cited_locations = {
        evidence_location(entries[i])
        for i in indexes
    }

    if location not in cited_locations:
        raise CitationGuardError(
            "Numerical evidence is outside cited source page"
        )

    corrected = claim.model_copy(
        update={
            "evidence": sorted(set(indexes + [target]))
        }
    )

    return corrected, "CITATION_COMPLETED"


def enforce_answer(answer, get_object, emit=None):

    if not answer.answerable:

        if answer.claims:
            return Answer(
                answerable=False,
                claims=[],
                note="Inconsistent refusal rejected"
            )

        return answer

    if not answer.claims:
        return Answer(
            answerable=False,
            claims=[],
            note="No supported claims"
        )

    accepted = []

    for claim in answer.claims:

        try:
            corrected, status = validate_claim(
                claim,
                get_object(claim.object)
            )

        except CitationGuardError as exc:

            if emit:
                emit("REJECTED: " + str(exc))

            return Answer(
                answerable=False,
                claims=[],
                note=(
                    "Numerical citation verification failed: "
                    + str(exc)
                )
            )

        if emit:
            emit(status)

        accepted.append(corrected)

    return answer.model_copy(
        update={"claims": accepted}
    )
