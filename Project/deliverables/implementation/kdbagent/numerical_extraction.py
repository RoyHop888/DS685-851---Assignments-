"""Focused local numerical extraction orchestration.

Candidates remain untrusted until the scientific ingestion
gate accepts them.
"""

from dataclasses import dataclass
import logging

from .numerical_discovery import (
    inspect_page,
    numerical_prompt,
    result_candidates,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NumericalExtractionSummary:
    eligible_pages: int
    attempted_pages: int
    completed_pages: int
    retained_candidates: int


def prioritized_pages(page_texts):
    """Prioritize explicit measurements over weaker matches."""

    eligible = []

    for number, text in page_texts:

        inventory = inspect_page(number, text)

        if inventory.eligible:
            eligible.append((inventory, text))

    eligible.sort(
        key=lambda item: (
            -item[0].explicit_measurements,
            -item[0].metric_mentions,
            -item[0].table_like_lines,
            item[0].page,
        )
    )

    return eligible


def fact_identity(fact):
    """Exact candidate identity, not semantic equivalence."""

    return fact.model_dump_json()


def merge_candidates(existing, additional):

    merged = []
    seen = set()

    for fact in [*existing, *additional]:

        identity = fact_identity(fact)

        if identity not in seen:
            merged.append(fact)
            seen.add(identity)

    return merged


def extract_numerical_candidates(
    pdf,
    page_texts,
    extract_page,
    check_prompt,
    max_pages=None,
):
    """Extract focused result candidates through a supplied agent.

    extract_page receives (pdf, pages, prompt).
    check_prompt enforces the caller's context budget.

    Failures propagate instead of being reported as completed.
    """

    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be positive")

    eligible = prioritized_pages(page_texts)

    selected = (
        eligible
        if max_pages is None
        else eligible[:max_pages]
    )

    retained = []
    completed = 0

    for inventory, text in selected:

        number = inventory.page

        prompt = numerical_prompt(number, text)

        check_prompt(prompt)

        output = extract_page(
            pdf,
            [number],
            prompt,
        )

        candidates = result_candidates(output).facts

        for fact in candidates:

            if fact.page != number:
                raise ValueError(
                    "Numerical candidate cites wrong page"
                )

        retained = merge_candidates(
            retained,
            candidates,
        )

        completed += 1

        logger.info(
            "Numerical extraction page=%d candidates=%d",
            number,
            len(candidates),
        )

    return retained, NumericalExtractionSummary(
        eligible_pages=len(eligible),
        attempted_pages=len(selected),
        completed_pages=completed,
        retained_candidates=len(retained),
    )
