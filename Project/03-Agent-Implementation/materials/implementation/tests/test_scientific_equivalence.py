"""Synthetic tests for conservative evidence equivalence."""

import pytest

from kdbagent.student_scientific_rule import (
    canonical_claim_text,
    literal_claim,
)


@pytest.mark.parametrize(
    "claim,evidence",
    [
        (
            "Example-A reaches 53.7% on Example-B.",
            "Example-A reaches 53.7 percent success on Example-B.",
        ),
        (
            "Example-A achieves 85% accuracy.",
            "Example-A achieves 85 percent accuracy.",
        ),
        (
            "Example-A achieves 85.00% accuracy.",
            "Example-A achieves 85 percent accuracy.",
        ),
        (
            "Example-A achieves 85 percent accuracy.",
            "Example-A achieves 85.0% accuracy.",
        ),
        (
            "Example-A reaches 53.70% on Example-B.",
            "Example-A reaches 53.7 percent success on Example-B.",
        ),
    ],
)
def test_supported_equivalence(claim, evidence):
    assert literal_claim(claim, evidence)


@pytest.mark.parametrize(
    "claim,evidence",
    [
        (
            "Example-A achieves 85% accuracy.",
            "Example-A achieves 65 percent accuracy.",
        ),
        (
            "Example-A achieves 85% accuracy.",
            "Example-B achieves 85 percent accuracy.",
        ),
        (
            "Example-A achieves 85% accuracy.",
            "Example-A achieves 85 percent success rate.",
        ),
        (
            "Example-A achieves 85% accuracy.",
            "Example-A does not achieve 85 percent accuracy.",
        ),
        (
            "Example-A achieves 85% accuracy.",
            "Example-A achieves approximately 85 percent accuracy.",
        ),
        (
            "Example-A achieves 85% accuracy.",
            "Example-A achieves at least 85 percent accuracy.",
        ),
        (
            "Example-A reaches 53.7% on Example-B.",
            "Example-A reaches 53.7 percent success on Example-C.",
        ),
        (
            "Example-A reaches 53.7% on Example-B.",
            "Example-A reaches 153.7 percent success on Example-B.",
        ),
        (
            "Example-A achieves 85% accuracy.",
            "Example-A achieves 0.85 percent accuracy.",
        ),
        (
            "Example-A achieves 85% accuracy.",
            "Example-A achieves 85 milliseconds latency.",
        ),
        (
            "Example-A reaches 53.7% on Example-B.",
            "Example-A reaches approximately 53.7 percent success on Example-B.",
        ),
    ],
)
def test_unsupported_equivalence(claim, evidence):
    assert not literal_claim(claim, evidence)


def test_percentage_scale_preserved():
    assert canonical_claim_text("0.85%") == "0.85 percent"
    assert canonical_claim_text("85%") == "85 percent"


def test_empty_claim_rejected():
    assert not literal_claim("", "Example-A exists.")


def test_empty_evidence_rejected():
    assert not literal_claim("Example-A exists.", "")
