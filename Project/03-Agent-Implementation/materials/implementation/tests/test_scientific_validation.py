from decimal import Decimal

import pytest

from kdbagent.scientific_validation import (
    ScientificValidationError,
    ScientificValidator,
)


@pytest.mark.parametrize(
    "entity,evidence,expected",
    [
        ("Sample-A", "Sample-A measures 25 mm.", True),
        ("Sample-B", "Sample-A measures 25 mm.", False),
        ("Sample-A", "Sample-AB measures 25 mm.", False),
        ("Sample-A", "", False),
        ("", "Sample-A measures 25 mm.", False),
        ("sample-a", "Sample-A measures 25 mm.", True),
    ],
)
def test_entity_presence(entity, evidence, expected):
    assert ScientificValidator.contains_entity(
        entity, evidence
    ) is expected


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        "invalid",
        None,
        True,
    ],
)
def test_invalid_numbers(value):
    with pytest.raises(ScientificValidationError):
        ScientificValidator.validate_number(value)


def test_valid_decimal():
    assert ScientificValidator.validate_number(
        "25.7"
    ) == Decimal("25.7")


def test_empty_text():
    with pytest.raises(ScientificValidationError):
        ScientificValidator.validate_text(
            " ", "evidence"
        )
