import pytest

from kdbagent.ask import Answer, Claim

from kdbagent.numerical_citation_guard import (
    CitationGuardError,
    validate_claim,
    enforce_answer,
    decimal_value,
)


def row():
    return {
        "value": 53.7,
        "evidence": [
            {
                "value": "53.7",
                "sha256": "a" * 64,
                "page": 2,
            },
            {
                "quote": "Synthetic experimental condition",
                "sha256": "a" * 64,
                "page": 2,
            },
            {
                "quote": "Unrelated condition",
                "sha256": "b" * 64,
                "page": 3,
            },
        ],
    }


def claim(text="Success rate: 53.7%", indexes=None):
    return Claim(
        text=text,
        object="synthetic:test",
        evidence=indexes if indexes is not None else [1],
    )


def test_missing_numeric_citation_completed():
    result, status = validate_claim(claim(), row())
    assert result.evidence == [0, 1]
    assert status == "CITATION_COMPLETED"


def test_existing_numeric_citation_preserved():
    result, status = validate_claim(
        claim(indexes=[0, 1]), row()
    )
    assert result.evidence == [0, 1]
    assert status == "ALREADY_COMPLETE"


def test_wrong_value_rejected():
    with pytest.raises(CitationGuardError):
        validate_claim(claim("Success rate: 59%"), row())


def test_wrong_page_rejected():
    with pytest.raises(CitationGuardError):
        validate_claim(claim(indexes=[2]), row())


def test_unknown_index_rejected():
    with pytest.raises(CitationGuardError):
        validate_claim(claim(indexes=[99]), row())


def test_unknown_row_rejected():
    with pytest.raises(CitationGuardError):
        validate_claim(claim(), None)


def test_non_percentage_claim_preserved():
    original = claim("Synthetic experimental condition")
    result, status = validate_claim(original, row())
    assert result == original
    assert status == "NO_PERCENTAGE_CHECK"


def test_multiple_values_rejected():
    with pytest.raises(CitationGuardError):
        validate_claim(claim("53.7% versus 41%"), row())


def test_ambiguous_evidence_rejected():
    data = row()
    data["evidence"].append(dict(data["evidence"][0]))

    with pytest.raises(CitationGuardError):
        validate_claim(claim(), data)


def test_missing_explicit_value_rejected():
    data = row()
    data["evidence"][0].pop("value")

    with pytest.raises(CitationGuardError):
        validate_claim(claim(), data)


def test_percentage_point_numeric_match():
    result, _ = validate_claim(
        claim("Change: 53.7 percentage points"), row()
    )
    assert result.evidence == [0, 1]


def test_refusal_preserved():
    original = Answer(answerable=False, note="Unavailable")
    result = enforce_answer(original, lambda _: None)
    assert result == original


def test_invalid_claim_refuses_entire_answer():
    original = Answer(
        answerable=True,
        claims=[
            claim(),
            claim("Success rate: 99%"),
        ],
    )

    result = enforce_answer(original, lambda _: row())

    assert not result.answerable
    assert result.claims == []


def test_guard_does_not_mutate_original():
    original = claim()
    result, _ = validate_claim(original, row())

    assert original.evidence == [1]
    assert result.evidence == [0, 1]


def test_nonfinite_values_rejected():
    assert decimal_value("NaN") is None
    assert decimal_value("Infinity") is None
    assert decimal_value(True) is None


def test_zero_value_supported():
    data = row()
    data["value"] = 0
    data["evidence"][0]["value"] = "0"

    result, _ = validate_claim(
        claim("Success rate: 0%"), data
    )

    assert result.evidence == [0, 1]


def test_idempotence():
    first, _ = validate_claim(claim(), row())
    second, status = validate_claim(first, row())

    assert first == second
    assert status == "ALREADY_COMPLETE"
