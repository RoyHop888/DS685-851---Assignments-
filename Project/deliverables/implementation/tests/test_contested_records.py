from copy import deepcopy
from types import SimpleNamespace

import pytest

from kdbagent.contested_records import (
    ContradictionDecision,
    build_contested_record,
    evidence_reference,
    persist_verified_contest,
)

from kdbagent.incremental_screening import (
    screen_incoming_results,
)


BASE = "https://example.test/team-roy/"


def evidence(source):

    return {
        "sha256": source * 64,
        "page": 1,
        "bbox": [10, 10, 50, 20],
        "quote": "Synthetic evidence " + source,
    }


def row(source):

    return {
        "iri": BASE + "results/" + source,
        "model": "synthetic-model",
        "benchmark": "synthetic-benchmark",
        "task": "synthetic-task",
        "suite": "synthetic-suite",
        "embodiment": "synthetic-robot",
        "metric": "success rate (percent)",
        "value": 75 if source == "a" else 65,
        "trials": 100,
        "trials_reported": True,
        "perturbation": None,
        "evidence": [evidence(source)],
    }


def decision(verified=True):

    return ContradictionDecision(
        verified=verified,
        reason="Synthetic test decision only",
        claim_index=0,
        dispute_index=0,
    )


def test_contested_reference_format():

    reference, item = evidence_reference(row("a"), 0)

    assert reference == (
        BASE + "results/a#evidence/0"
    )

    assert item == evidence("a")


@pytest.mark.parametrize("index", [-1, 1, True, "0"])
def test_contested_invalid_index(index):

    with pytest.raises(ValueError):
        evidence_reference(row("a"), index)


def test_contested_ontology_columns():

    result = build_contested_record(
        BASE, row("a"), row("b"), decision()
    )

    assert set(result) == {
        "iri", "claim", "disputed_by", "evidence"
    }

    assert result["claim"] == (
        BASE + "results/a#evidence/0"
    )

    assert result["disputed_by"] == [
        BASE + "results/b#evidence/0"
    ]

    assert len(result["evidence"]) == 2


def test_contested_deterministic_identity():

    first = build_contested_record(
        BASE, row("a"), row("b"), decision()
    )

    second = build_contested_record(
        BASE, row("a"), row("b"), decision()
    )

    assert first == second


def test_contested_unverified_rejected():

    with pytest.raises(
        ValueError, match="not verified"
    ):

        build_contested_record(
            BASE,
            row("a"),
            row("b"),
            decision(False),
        )


def test_contested_self_reference_rejected():

    with pytest.raises(
        ValueError, match="cannot dispute itself"
    ):

        build_contested_record(
            BASE, row("a"), row("a"), decision()
        )


def test_contested_identical_evidence_rejected():

    incoming = row("b")
    incoming["evidence"] = row("a")["evidence"]

    with pytest.raises(
        ValueError, match="identical"
    ):

        build_contested_record(
            BASE, row("a"), incoming, decision()
        )


def test_contested_missing_reason():

    invalid = ContradictionDecision(
        True, "", 0, 0
    )

    with pytest.raises(
        ValueError, match="justification"
    ):

        build_contested_record(
            BASE, row("a"), row("b"), invalid
        )


def test_contested_no_source_mutation():

    old = row("a")
    new = row("b")

    before = deepcopy([old, new])

    build_contested_record(
        BASE, old, new, decision()
    )

    assert [old, new] == before


class ScreeningConnection:

    def __init__(self, rows):

        self.rows = rows

        self.description = [
            (key,) for key in rows[0]
        ]

        self.calls = []

    def execute(self, query, params):

        self.calls.append((query, params))
        return self

    def fetchall(self):

        return [
            tuple(item.values())
            for item in self.rows
        ]


def test_production_screening_conflict():

    con = ScreeningConnection([row("a")])

    ctx = SimpleNamespace(
        lake=SimpleNamespace(con=con)
    )

    candidates = screen_incoming_results(
        ctx, [row("b")]
    )

    assert len(candidates) == 1

    assert not candidates[0][
        "persistence_authorized"
    ]

    assert not candidates[0][
        "scientific_contradiction_verified"
    ]

    assert all(
        "SELECT" in query
        for query, _ in con.calls
    )


def test_production_screening_equivalent():

    con = ScreeningConnection([row("a")])

    ctx = SimpleNamespace(
        lake=SimpleNamespace(con=con)
    )

    incoming = row("b")
    incoming["value"] = 75

    assert screen_incoming_results(
        ctx, [incoming]
    ) == []


def test_production_screening_no_incoming():

    con = ScreeningConnection([row("a")])

    ctx = SimpleNamespace(
        lake=SimpleNamespace(con=con)
    )

    assert screen_incoming_results(
        ctx, []
    ) == []

    assert con.calls == []


class StoredConnection:

    def __init__(self, rows):

        self.rows = rows
        self.result = []

    def execute(self, query, params):

        self.result = []

        if "main.results " in query:

            item = self.rows.get(params[0])

            if item is not None:
                self.result = [(item["evidence"],)]

        return self

    def fetchall(self):

        return self.result


def test_contested_action_integration(monkeypatch):

    import importlib

    ingest = importlib.import_module(
        "kdbagent.ingest"
    )

    calls = []

    class MockAction:

        def dry_run(self, ctx, params):

            calls.append(("dry_run", params))
            return "synthetic-plan"

        def submit(self, ctx, params, plan):

            assert plan == "synthetic-plan"

            calls.append(("submit", params))

    monkeypatch.setattr(
        ingest, "UpsertObjects", MockAction
    )

    old = row("a")
    new = row("b")

    con = StoredConnection({
        old["iri"]: old,
        new["iri"]: new,
    })

    ctx = SimpleNamespace(
        iri_base=BASE,
        lake=SimpleNamespace(con=con),
    )

    iri = persist_verified_contest(
        ctx, old, new, decision()
    )

    assert len(calls) == 2

    assert calls[0][0] == "dry_run"
    assert calls[1][0] == "submit"

    params = calls[1][1]

    assert params["class_iri"].endswith(
        "/classes/contested"
    )

    assert params["rows"][0]["iri"] == iri


def test_contested_missing_stored_reference():

    old = row("a")
    new = row("b")

    ctx = SimpleNamespace(
        iri_base=BASE,
        lake=SimpleNamespace(
            con=StoredConnection({})
        ),
    )

    with pytest.raises(
        ValueError, match="missing or ambiguous"
    ):

        persist_verified_contest(
            ctx, old, new, decision()
        )


def test_contested_changed_stored_evidence():

    old = row("a")
    new = row("b")

    stored_old = deepcopy(old)

    stored_old["evidence"][0]["quote"] = (
        "Different synthetic evidence"
    )

    con = StoredConnection({
        old["iri"]: stored_old,
        new["iri"]: new,
    })

    ctx = SimpleNamespace(
        iri_base=BASE,
        lake=SimpleNamespace(con=con),
    )

    with pytest.raises(
        ValueError, match="differs"
    ):

        persist_verified_contest(
            ctx, old, new, decision()
        )
