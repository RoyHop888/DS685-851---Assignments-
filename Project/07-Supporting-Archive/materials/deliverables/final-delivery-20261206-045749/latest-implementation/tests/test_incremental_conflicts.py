from copy import deepcopy

import pytest

from kdbagent.incremental_conflicts import (
    Comparison,
    compare_results,
    conflict_candidate,
)

from kdbagent.record_merge import (
    merge_record,
    merge_evidence,
    merge_description,
)


def evidence(source="a"):

    return {
        "sha256": source * 64,
        "page": 1,
        "bbox": [10, 10, 50, 20],
        "quote": "Synthetic test evidence",
    }


def result():

    return {
        "iri": "synthetic/results/1",
        "model": "synthetic/model",
        "benchmark": "synthetic/benchmark",
        "task": "synthetic/task",
        "suite": "synthetic/suite",
        "embodiment": "synthetic/robot",
        "metric": "success rate (percent)",
        "value": 75,
        "trials": 100,
        "trials_reported": True,
        "perturbation": None,
        "evidence": [evidence()],
    }


def test_incremental_identical_result():

    old = result()

    assert compare_results(old, deepcopy(old)) == (
        Comparison.IDENTICAL
    )


def test_incremental_additional_evidence():

    old = result()
    new = deepcopy(old)

    new["evidence"] = [evidence("b")]

    assert compare_results(old, new) == (
        Comparison.ADDITIONAL_EVIDENCE
    )


def test_incremental_distinct_result_identity():

    old = result()
    new = deepcopy(old)

    new["iri"] = "synthetic/results/2"

    assert compare_results(old, new) == (
        Comparison.EQUIVALENT_MEASUREMENT
    )


@pytest.mark.parametrize(
    "field",
    [
        "model",
        "benchmark",
        "task",
        "suite",
        "embodiment",
        "metric",
        "perturbation",
        "trials",
        "trials_reported",
    ],
)
def test_incremental_different_conditions(field):

    old = result()
    new = deepcopy(old)

    new[field] = "different-condition"

    assert compare_results(old, new) == (
        Comparison.DIFFERENT_CONDITIONS
    )


@pytest.mark.parametrize(
    "field",
    [
        "model",
        "benchmark",
        "task",
        "suite",
        "embodiment",
        "metric",
    ],
)
def test_incremental_missing_context(field):

    old = result()
    new = deepcopy(old)

    new[field] = None

    assert compare_results(old, new) == (
        Comparison.INSUFFICIENT_CONTEXT
    )


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        "not-a-number",
        float("nan"),
        float("inf"),
    ],
)
def test_incremental_invalid_measurement(value):

    old = result()
    new = deepcopy(old)

    new["value"] = value

    assert compare_results(old, new) == (
        Comparison.INVALID_MEASUREMENT
    )


def test_incremental_conflict_candidate():

    old = result()
    new = deepcopy(old)

    new["value"] = 65
    new["iri"] = "synthetic/results/2"
    new["evidence"] = [evidence("b")]

    candidate = conflict_candidate(old, new)

    assert candidate is not None

    assert candidate["existing_value"] == "75"
    assert candidate["incoming_value"] == "65"

    assert candidate["existing_evidence"] == (
        old["evidence"]
    )

    assert candidate["incoming_evidence"] == (
        new["evidence"]
    )

    assert not candidate[
        "scientific_contradiction_verified"
    ]

    assert not candidate["persistence_authorized"]


def test_incremental_missing_evidence():

    old = result()
    new = deepcopy(old)

    new["evidence"] = []

    assert compare_results(old, new) == (
        Comparison.INSUFFICIENT_CONTEXT
    )


def test_incremental_no_conflict_for_identical_result():

    old = result()

    assert conflict_candidate(
        old, deepcopy(old)
    ) is None


def test_incremental_comparison_does_not_mutate_rows():

    old = result()
    new = deepcopy(old)
    new["value"] = 65

    before_old = deepcopy(old)
    before_new = deepcopy(new)

    conflict_candidate(old, new)

    assert old == before_old
    assert new == before_new


def test_incremental_evidence_deduplication():

    item = evidence()

    assert merge_evidence(
        [item], [deepcopy(item)]
    ) == [item]


def test_incremental_preserve_both_sources():

    old = result()
    new = deepcopy(old)

    new["evidence"] = [evidence("b")]

    merged = merge_record(old, new)

    assert len(merged["evidence"]) == 2

    assert len(old["evidence"]) == 1


def test_incremental_identity_conflict():

    old = result()
    new = deepcopy(old)

    new["iri"] = "different"

    with pytest.raises(
        ValueError, match="Identity conflict"
    ):
        merge_record(old, new)


def test_incremental_metadata_conflict():

    old = result()
    new = deepcopy(old)

    new["value"] = 65

    with pytest.raises(
        ValueError, match="Metadata conflict"
    ):
        merge_record(old, new)


def test_incremental_description_idempotence():

    assert merge_description(
        "Synthetic description",
        "Synthetic description",
    ) == "Synthetic description"


def test_incremental_repeated_merge():

    old = result()
    new = deepcopy(old)

    new["evidence"] = [evidence("b")]

    first = merge_record(old, new)
    second = merge_record(first, new)

    assert first == second
