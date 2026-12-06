import json

from pydantic_ai.models.function import FunctionModel
from pydantic_ai.messages import ModelResponse, TextPart

from kdbagent.structured_numerical import (
    NumericalCandidate,
    NumericalOutput,
)

from kdbagent.structured_numerical_agent import (
    filter_documentary_results,
    make_numerical_agent,
)


def candidate():

    return NumericalCandidate(
        page=1,
        quote="SyntheticModel achieved 75 percent accuracy.",
        model_name="SyntheticModel",
        benchmark_name="SyntheticBenchmark",
        task_name="SyntheticTask",
        suite_name="SyntheticSuite",
        embodiment_name="SyntheticRobot",
        metric="accuracy",
        value=75,
        unit="percent",
    )


def test_documentary_filter_accepts_quote():

    item = candidate()

    output = filter_documentary_results(
        NumericalOutput(results=[item]),
        1,
        lambda quote: quote == item.quote,
    )

    assert output.results == [item]


def test_documentary_filter_rejects_wrong_page():

    output = filter_documentary_results(
        NumericalOutput(results=[candidate()]),
        2,
        lambda quote: True,
    )

    assert output.results == []


def test_documentary_filter_rejects_unknown_quote():

    output = filter_documentary_results(
        NumericalOutput(results=[candidate()]),
        1,
        lambda quote: False,
    )

    assert output.results == []


def test_actual_agent_callback():

    item = candidate()

    invalid = item.model_copy(
        update={"quote": "Invented quotation."}
    )

    calls = []

    def respond(messages, info):

        calls.append(1)

        output = NumericalOutput(
            results=[item, invalid]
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

    agent = make_numerical_agent(
        FunctionModel(respond)
    )

    result = agent.run_sync(
        "Synthetic numerical extraction.",
        deps=(
            1,
            lambda quote: quote == item.quote,
        ),
    )

    assert result.output.results == [item]
    assert len(calls) == 1
