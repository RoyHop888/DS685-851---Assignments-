import json

from pydantic_ai.models.function import FunctionModel

from pydantic_ai.messages import (
    ModelResponse,
    TextPart,
)

from kdb_tools.agent import Chunk

from kdbagent.ingest import (
    Fact,
    ChunkFacts,
    make_agent,
)

from test_starter import paper, QUOTE


def test_recoverable_agent_mixed_output(
    paper, monkeypatch
):

    monkeypatch.setenv(
        "KDB_RECOVERABLE_EXTRACTION",
        "1",
    )

    valid = Fact(
        entity="OpenVLA",
        kind="model",
        sentence=QUOTE,
        quote=QUOTE,
        page=1,
    )

    invalid = valid.model_copy(
        update={
            "quote": "Unsupported synthetic evidence.",
            "sentence": "Unsupported synthetic evidence.",
        }
    )

    calls = []

    def respond(messages, info):

        calls.append(1)

        output = ChunkFacts(
            facts=[valid, invalid]
        )

        return ModelResponse(
            parts=[
                TextPart(
                    json.dumps(
                        output.model_dump(mode="json")
                    )
                )
            ]
        )

    agent = make_agent(
        FunctionModel(respond)
    )

    assert agent.model_settings["temperature"] == 0.0

    result = agent.run_sync(
        "Synthetic documentary verification",
        deps=Chunk(paper, [1]),
    )

    assert result.output.facts == [valid]

    assert len(calls) == 1
