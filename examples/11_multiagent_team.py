"""Governed multi-agent teams: supervisor, handoff, pipeline, parallel.

Zero-key deterministic by default (ScriptedModel).  Set ``LOOM_REAL_MODEL=1``
with the usual provider environment to drive the same teams with a real model.
Every team shares one hard-budget ledger and one append-only journal.
"""
from __future__ import annotations

import asyncio

from loom import Budget, tool
from loom.core.model import ModelEvent
from loom.extensions.multiagent import (
    AgentSpec,
    handoff_team,
    parallel_team,
    pipeline_team,
    supervisor_team,
)

try:
    from examples.model_config import make_model, print_model_mode
except ModuleNotFoundError:
    from model_config import make_model, print_model_mode


@tool(side_effect="read")
def lookup(topic: str) -> str:
    """Look up a fact in the local knowledge fixture."""
    return f"{topic}: LOOM enforces hard budgets, approval gates, and replayable journals."


async def main() -> None:
    print_model_mode(make_model(["mode probe"]))

    researcher = AgentSpec(
        name="researcher",
        instructions="Call the lookup tool exactly once, then answer in one sentence based on its result. Do not call lookup more than once.",
        model=make_model([
            ModelEvent(kind="tool_call", tool_name="lookup", tool_args={"topic": "budgets"}),
            "Budgets are hard gates; journals are replayable.",
        ]), tools=(lookup,),
    )
    lead = AgentSpec(
        name="lead",
        instructions="Delegate to researcher exactly once via delegate_researcher, then write one final answer yourself. Do not delegate more than once.",
        model=make_model([
            ModelEvent(kind="tool_call", tool_name="delegate_researcher", tool_args={"task": "How does LOOM govern runs?"}),
            "LOOM governs runs with hard budgets and replayable journals.",
        ]),
    )
    supervisor = supervisor_team(supervisor=lead, workers=[researcher], budget=Budget(steps=24))
    result = await supervisor.run("Explain LOOM governance.")
    print("supervisor:", result.output)
    print("supervisor journal:", [event["kind"] for event in supervisor.journal.events])

    triage = AgentSpec(
        name="triage", instructions="Route governance questions to the specialist via transfer_to_specialist.",
        model=make_model([ModelEvent(kind="tool_call", tool_name="transfer_to_specialist",
                                     tool_args={"message": "governance question"})]),
    )
    specialist = AgentSpec(
        name="specialist", instructions="Answer governance questions directly.",
        model=make_model(["Approval gates pause writes; replay never repeats side effects."]),
    )
    handoff = handoff_team(workers=[triage, specialist], budget=Budget(steps=8))
    result = await handoff.run("How are writes governed?")
    print("handoff:", result.output)
    print("handoff trail:", [(event["from"], event["to"]) for event in handoff.journal.events
                              if event["kind"] == "handoff"])

    drafter = AgentSpec(name="drafter", instructions="Draft a short note.",
                        model=make_model(["Draft: LOOM teams share one budget."]))
    editor = AgentSpec(name="editor", instructions="Polish the draft into one sentence.",
                       model=make_model(["LOOM multi-agent teams share a single hard budget."]))
    pipeline = pipeline_team(workers=[drafter, editor], budget=Budget(steps=6))
    result = await pipeline.run("Write a note about team budgets.")
    print("pipeline:", result.output)

    optimist = AgentSpec(name="optimist", instructions="Give the upside view.",
                         model=make_model(["Parallel workers speed up research."]))
    skeptic = AgentSpec(name="skeptic", instructions="Give the risk view.",
                        model=make_model(["Shared budgets keep parallel cost bounded."]))
    parallel = parallel_team(workers=[optimist, skeptic],
                             aggregator=lambda task, outputs: " / ".join(outputs),
                             budget=Budget(steps=6))
    result = await parallel.run("Assess parallel multi-agent research.")
    print("parallel:", result.output)
    print("team usage:", parallel.ledger.usage.model_dump())


if __name__ == "__main__":
    asyncio.run(main())
