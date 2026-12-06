"""Build conservatively grounded facts from selected PDF evidence."""

import re
from pathlib import Path

from kdb_tools.agent import Chunk, Quote, problems_with
from kdbagent.evidence_selector import verified_kind
from kdbagent.ingest import Fact



def _entity_matches(entity: str, text: str) -> bool:
    """Match names despite PDF spacing and punctuation artifacts."""
    clean_entity = re.sub(r"[^a-z0-9]", "", entity.casefold())
    clean_text = re.sub(r"[^a-z0-9]", "", text.casefold())
    return bool(clean_entity) and clean_entity in clean_text

def build_fact(pdf: Path, page: int, selection, snippets: dict, classification_evidence=None):
    """Construct a fact only when its evidence is sufficiently complete."""
    pdf = Path(pdf)

    if selection.evidence_id not in snippets:
        raise ValueError("Evidence ID does not exist")

    quote = snippets[selection.evidence_id]
    entity = selection.entity.strip()

    if not _entity_matches(entity, quote):
        raise ValueError("Entity is not supported by the quotation")

    # Verify the classification independently when needed.
    # A benchmark description may omit the word "benchmark",
    # but its classification must be established elsewhere.
    try:
        kind = verified_kind(selection, quote)
    except ValueError:
        if (
            selection.kind == "benchmark"
            and classification_evidence is not None
        ):
            supporting_quote = classification_evidence

            if not isinstance(supporting_quote, str):
                raise ValueError("Classification evidence must be text")

            if (
                not _entity_matches(entity, supporting_quote)
                or "benchmark" not in supporting_quote.casefold()
            ):
                raise ValueError(
                    "Supporting evidence does not establish benchmark identity"
                )

            support_problems = problems_with(
                Chunk(pdf, [page]),
                [Quote(page=page, quote=supporting_quote)],
            )

            if support_problems:
                raise ValueError(
                    f"Classification evidence invalid: {support_problems}"
                )

            kind = "benchmark"
        else:
            raise

    candidates = grounded_sentences(pdf, page, quote)

    # Only accept a complete sentence explicitly naming the entity.
    matching = [
        sentence for sentence in candidates
        if _entity_matches(entity, sentence)
    ]

    if len(matching) != 1:
        raise ValueError(
            f"Expected one entity-grounded sentence; found {len(matching)}"
        )

    sentence = matching[0]

    if not _entity_matches(entity, sentence):
        raise ValueError("The factual sentence does not name the entity")

    fact = Fact(
        page=page,
        quote=quote,
        entity=entity,
        kind=kind,
        sentence=sentence,
    )

    problems = problems_with(Chunk(pdf, [page]), [fact])

    if problems:
        raise ValueError(f"PDF evidence validation failed: {problems}")

    return fact


def grounded_sentences(pdf: Path, page: int, quote: str):
    """Find complete sentences within an exact PDF quotation."""
    import pdfplumber

    pdf = Path(pdf)

    with pdfplumber.open(pdf) as doc:
        if not 1 <= page <= len(doc.pages):
            raise ValueError(f"Invalid page: {page}")

        page_text = doc.pages[page - 1].extract_text(
            use_text_flow=True
        ) or ""

    if quote not in page_text:
        raise ValueError("Quotation is not in extracted page text")

    offset = page_text.find(quote)
    candidates = []

    # Find potential sentence beginnings in the quotation.
    # Include text after terminal punctuation, even if it
    # appears in the middle of a line.
    starts = [0]

    for match in re.finditer(r"[.!?]\s+", quote):
        starts.append(match.end())

    for start in starts:
        remaining = quote[start:]

        match = re.match(
            r"(.+?[.!?])(?=\s|$)",
            remaining,
            flags=re.DOTALL,
        )

        if not match:
            continue

        sentence = match.group(1).strip()

        if len(sentence) < 45:
            continue

        if "http" in sentence.lower() or "www." in sentence.lower():
            continue

        if re.search(r"\S{45,}", sentence):
            continue

        # Check the actual sentence start in the full page text.
        absolute_start = offset + start
        prefix = page_text[:absolute_start].rstrip()

        if prefix and prefix[-1] not in ".!?":
            # Permit an explicitly marked abstract opening.
            if not sentence.startswith("Abstract—"):
                continue

        if sentence not in quote:
            continue

        if sentence not in candidates:
            candidates.append(sentence)

    return candidates
