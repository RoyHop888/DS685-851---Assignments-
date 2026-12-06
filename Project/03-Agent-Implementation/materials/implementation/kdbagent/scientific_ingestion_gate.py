"""Shared pre-registration scientific acceptance gate.

AI-assisted implementation.
"""

from collections import Counter
import re

import pdfplumber

from .contextual_validation import (
    ContextualScientificAdapter,
)

from .scientific_rules import (
    ScientificReferenceContext,
)

from .student_scientific_rule import (
    scientific_rule,
)

from .scientific_validation import (
    ScientificValidationError,
)

from .canonical_persistence import (
    canonicalize_result,
)


def slug(value):
    return re.sub(
        r"[^a-z0-9]+",
        "-",
        value.lower(),
    ).strip("-")


def trusted_references(ctx):

    from .ingest import RESULT_TERMS

    references = {}
    identities = {}

    for table, category in (
        ("models", "model"),
        ("datasets", "dataset"),
    ):

        rows = ctx.lake.con.execute(
            "SELECT iri, title FROM main." + table
        ).fetchall()

        references[category] = set()
        identities[category] = {}

        for iri, title in rows:

            if not isinstance(title, str):
                continue

            if not title.strip():
                continue

            expected = (
                ctx.iri_base
                + table
                + "/"
                + slug(title)
            )

            # The current writer resolves references
            # using namespace and title-derived slugs.
            if iri != expected:
                continue

            key = slug(title)

            previous = identities[category].get(key)

            if (
                previous is not None
                and previous.casefold() != title.casefold()
            ):
                raise ScientificValidationError(
                    "ambiguous_existing_entity_slug"
                )

            identities[category][key] = title
            references[category].add(title)

    for category, terms in RESULT_TERMS.items():
        references[category] = set(terms)

    return references, identities


def trusted_context(ctx):
    references, _ = trusted_references(ctx)

    return ScientificReferenceContext.build(
        references
    )


def validate_before_registration(ctx, pdf, facts):

    from .ingest import (
        find_quote,
        COLLECTION_METHODS,
    )

    references, identities = trusted_references(ctx)

    accepted = []
    deferred = []
    rejected = Counter()

    def adapter():
        return ContextualScientificAdapter(
            scientific_rule,
            ScientificReferenceContext.build(
                references
            ),
        )

    with pdfplumber.open(pdf) as document:

        # Phase 1: verify documentary evidence and
        # independently validate entity definitions.

        for fact in facts:

            if fact.kind == "benchmark":
                rejected[
                    "benchmark_writer_not_supported"
                ] += 1
                continue

            if not 1 <= fact.page <= len(
                document.pages
            ):
                rejected["invalid_page"] += 1
                continue

            if not find_quote(
                document.pages[fact.page - 1],
                fact.quote,
            ):
                rejected[
                    "documentary_quote_not_found"
                ] += 1
                continue

            if fact.kind not in {"model", "dataset"}:
                deferred.append(fact)
                continue

            result = adapter().validate(fact)

            if not result.decision.accepted:
                rejected[result.decision.reason] += 1
                continue

            if fact.kind == "dataset":

                method = (
                    fact.collection_method or ""
                ).strip().lower()

                if method not in COLLECTION_METHODS:
                    rejected[
                        "unsupported_writer_collection"
                    ] += 1
                    continue

            key = slug(fact.entity)

            if not key:
                rejected["invalid_entity_slug"] += 1
                continue

            previous = identities[fact.kind].get(key)

            if (
                previous is not None
                and previous.casefold()
                    != fact.entity.casefold()
            ):
                rejected[
                    "entity_slug_collision"
                ] += 1
                continue

            identities[fact.kind][key] = fact.entity
            references[fact.kind].add(fact.entity)

            accepted.append(fact)

        # Phase 2: validate dependent relationships
        # using existing and independently accepted
        # same-batch entity definitions.

        validator = adapter()

        for fact in deferred:

            result = validator.validate(fact)

            if not result.decision.accepted:
                rejected[result.decision.reason] += 1
                continue

            if result.measurement is not None:

                try:
                    fact = canonicalize_result(
                        fact,
                        result,
                    )
                except ScientificValidationError as exc:
                    rejected[str(exc)] += 1
                    continue

            accepted.append(fact)

    print(
        "SCIENTIFIC ACCEPTED:",
        len(accepted),
        flush=True,
    )

    print(
        "SCIENTIFIC REJECTIONS:",
        dict(sorted(rejected.items())),
        flush=True,
    )

    if not accepted:
        raise ScientificValidationError(
            "No scientifically validated facts remain."
        )

    return accepted
