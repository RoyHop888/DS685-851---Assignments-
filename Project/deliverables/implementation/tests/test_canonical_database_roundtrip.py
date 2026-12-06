from decimal import Decimal

import pytest

from kdbagent import ingest

from kdbagent.canonical_persistence import (
    canonicalize_result,
)

from kdbagent.domain_validation import (
    NormalizedMeasurement,
)

from kdbagent.scientific_validation import (
    ValidationResult,
)

from kdbagent.validated_measurement import (
    ValidatedMeasurement,
)

from kdb_tools import validate as V
from kdb_tools import ground as G

from test_starter import (
    ctx,
    paper,
    initialized,
    project,
    QUOTE,
    RESULT_QUOTE,
    seed_robotics_terms,
)


def test_canonical_result_database_roundtrip(
    ctx, paper
):

    seed_robotics_terms(ctx)

    model = ingest.Fact(
        entity="OpenVLA",
        kind="model",
        sentence=QUOTE,
        quote=QUOTE,
        page=1,
    )

    fact = ingest.Fact(
        entity="LIBERO-Long",
        kind="result",
        sentence=RESULT_QUOTE,
        quote=RESULT_QUOTE,
        page=1,
        model_name="OpenVLA",
        benchmark_name="LIBERO",
        suite_name="LIBERO-Long",
        task_name="pick-and-place",
        embodiment_name="Franka-Panda",
        metric="success rate",
        value=53.7,
    )

    validated = ValidatedMeasurement(
        ValidationResult(
            True,
            "synthetic_transport_fixture",
        ),
        NormalizedMeasurement(
            Decimal("53.7"),
            "percent",
        ),
    )

    canonical = canonicalize_result(
        fact,
        validated,
    )

    registered = ingest.register(
        ctx,
        paper,
    )

    rows = ingest.write_rows(
        ctx,
        registered,
        [model, canonical],
    )

    assert any(
        row.startswith("results/")
        for row in rows
    )

    result = ctx.lake.con.execute(
        """
        SELECT
            value,
            metric,
            model,
            evidence
        FROM main.results
        """
    ).fetchone()

    assert result is not None

    assert result[0] == pytest.approx(53.7)

    assert result[1] == "success rate (percent)"

    assert result[2] == (
        ctx.iri_base + "models/openvla"
    )

    assert registered.sha256 in str(result[3])

    assert canonical.quote == fact.quote

    validation = V.validate(
        ctx.root,
        lake=ctx.lake,
    )

    assert validation.findings == []

    grounding = G.ground(
        ctx.root,
        lake=ctx.lake,
        store=ctx.store,
    )

    assert grounding.findings == []
