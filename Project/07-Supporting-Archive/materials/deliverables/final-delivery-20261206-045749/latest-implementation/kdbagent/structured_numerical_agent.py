"""Dedicated local numerical extraction agent."""

from pydantic_ai import Agent, NativeOutput, RunContext

from .structured_numerical import NumericalOutput


def filter_documentary_results(
    output,
    expected_page,
    quote_exists,
):
    accepted = []

    for result in output.results:

        if result.page != expected_page:
            continue

        if not quote_exists(result.quote):
            continue

        accepted.append(result)

    return NumericalOutput(results=accepted)


def make_numerical_agent(model):

    agent = Agent(
        model,
        output_type=NativeOutput(NumericalOutput),
        deps_type=tuple,
        instructions=(
            "Extract complete experimental numerical "
            "results using exact documentary evidence. "
            "Never invent missing conditions. "
            "Return an empty results list when evidence "
            "is insufficient."
        ),
        retries=2,
        model_settings={
            "temperature": 0.0,
            "timeout": 480.0,
        },
    )

    @agent.output_validator
    def validate_documentary_output(
        ctx: RunContext[tuple],
        output: NumericalOutput,
    ) -> NumericalOutput:

        page, quote_exists = ctx.deps

        return filter_documentary_results(
            output,
            page,
            quote_exists,
        )

    return agent
