"""Ontology-compatible contested-record construction.

Potential numerical conflicts are not verified contradictions.
Persistence requires an explicit, independently validated
contradiction decision.
"""

import hashlib
import json

from dataclasses import dataclass

from .record_merge import evidence_list, merge_evidence


CONTESTED_CLASS = (
    "https://kdb.aegean.ai/vla/classes/contested"
)


@dataclass(frozen=True)
class ContradictionDecision:

    verified: bool
    reason: str
    claim_index: int
    dispute_index: int


def evidence_reference(row, index):

    iri = row.get("iri")

    if not isinstance(iri, str) or not iri.strip():
        raise ValueError("Missing row identity")

    if "#evidence/" in iri:
        raise ValueError("Invalid row identity")

    if type(index) is not int or index < 0:
        raise ValueError("Invalid evidence index")

    entries = evidence_list(row.get("evidence"))

    if index >= len(entries):
        raise ValueError("Evidence index out of range")

    item = entries[index]

    if not isinstance(item, dict):
        raise ValueError("Invalid evidence entry")

    if not item.get("sha256") or not item.get("quote"):
        raise ValueError("Incomplete evidence entry")

    return f"{iri}#evidence/{index}", item


def build_contested_record(
    iri_base,
    existing,
    incoming,
    decision,
):

    if not isinstance(decision, ContradictionDecision):
        raise ValueError("Invalid contradiction decision")

    if decision.verified is not True:
        raise ValueError("Contradiction is not verified")

    if not decision.reason.strip():
        raise ValueError("Missing scientific justification")

    claim, claim_evidence = evidence_reference(
        existing, decision.claim_index
    )

    dispute, dispute_evidence = evidence_reference(
        incoming, decision.dispute_index
    )

    if claim == dispute:
        raise ValueError("A claim cannot dispute itself")

    if claim_evidence == dispute_evidence:
        raise ValueError("Disputing evidence is identical")

    if not isinstance(iri_base, str) or not iri_base:
        raise ValueError("Missing team IRI base")

    identity = hashlib.sha256(
        json.dumps(
            [claim, dispute],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    return {
        "iri": (
            iri_base.rstrip("/")
            + "/contested/"
            + identity
        ),
        "claim": claim,
        "disputed_by": [dispute],
        "evidence": merge_evidence(
            [claim_evidence],
            [dispute_evidence],
        ),
    }


def persist_verified_contest(
    ctx,
    existing,
    incoming,
    decision,
):

    from .ingest import UpsertObjects

    row = build_contested_record(
        ctx.iri_base,
        existing,
        incoming,
        decision,
    )

    # Confirm that both supplied evidence references
    # correspond to rows already stored in this lake.

    tables = (
        "models",
        "datasets",
        "trained_on",
        "results",
        "analyses",
        "computations",
        "contested",
    )

    for supplied, index in (
        (existing, decision.claim_index),
        (incoming, decision.dispute_index),
    ):

        matches = []

        for table in tables:

            matches.extend(
                ctx.lake.con.execute(
                    "SELECT evidence FROM main."
                    + table
                    + " WHERE iri = ?",
                    [supplied["iri"]],
                ).fetchall()
            )

        if len(matches) != 1:
            raise ValueError(
                "Referenced row missing or ambiguous"
            )

        stored = evidence_list(matches[0][0])
        proposed = evidence_list(
            supplied.get("evidence")
        )

        if index >= len(stored):
            raise ValueError(
                "Stored evidence index out of range"
            )

        if stored[index] != proposed[index]:
            raise ValueError(
                "Stored evidence differs from supplied evidence"
            )

    action = UpsertObjects()

    params = {
        "class_iri": CONTESTED_CLASS,
        "rows": [row],
    }

    plan = action.dry_run(ctx, params)
    action.submit(ctx, params, plan)

    return row["iri"]
