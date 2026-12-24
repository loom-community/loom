"""Harness presets must forward prepare= to the governed loop."""
import asyncio

import pytest

from loom import tool
from loom.harness import (
    coding_agent,
    debate_agent,
    deep_agent,
    plan_execute_agent,
    react_agent,
    reflexion_agent,
    research_agent,
    simple_agent,
)
from loom.harness.paradigms import PlanExecuteAgent
from loom.models import ScriptedModel


def _prepare_recorder():
    calls = []

    def prepare(messages, schemas, *, terminal):
        calls.append(terminal)
        if terminal:
            return None
        return [{"role": "system", "content": "prepared"}, *messages], schemas

    return prepare, calls


@pytest.mark.parametrize("factory", [simple_agent, deep_agent, research_agent, coding_agent])
def test_harness_presets_forward_prepare(factory):
    async def run():
        prepare, calls = _prepare_recorder()
        model = ScriptedModel([{"text": "done"}])
        agent = factory(model=model, prepare=prepare)
        assert agent.loop.prepare is prepare
        result = await agent.run("go")
        assert result.output == "done"
        assert calls == [False, True]
        assert {"role": "system", "content": "prepared"} in model.calls[0].messages

    asyncio.run(run())


@pytest.mark.parametrize("factory", [react_agent, reflexion_agent, plan_execute_agent, debate_agent])
def test_paradigm_presets_forward_prepare(factory):
    async def run():
        prepare, calls = _prepare_recorder()
        model = ScriptedModel([{"text": "done"}] * 4)
        agent = factory(model=model, prepare=prepare)
        if isinstance(agent, PlanExecuteAgent):
            agent.stop_on_blocked = False
        assert agent.loop.prepare is prepare
        result = await agent.run("go")
        assert result.output == "done"
        assert calls[0] is False and calls[-1] is True

    asyncio.run(run())


def test_prepare_defaults_to_none_on_presets():
    agent = simple_agent(model=ScriptedModel([{"text": "done"}]))
    assert agent.loop.prepare is None


def test_prepare_can_close_tools_to_force_final_answer():
    async def run():
        @tool(side_effect="read")
        async def echo(value: str) -> str:
            """Echo a value."""
            return value

        state = {"turns": 0}

        def prepare(messages, schemas, *, terminal):
            if terminal:
                return None
            state["turns"] += 1
            if state["turns"] >= 2:
                return messages, []
            return messages, schemas

        model = ScriptedModel([
            {"tool_call": {"name": "echo", "arguments": {"value": "x"}}},
            {"text": "final"},
        ])
        agent = simple_agent(model=model, tools=[echo], prepare=prepare)
        result = await agent.run("go")
        assert result.output == "final"
        assert model.calls[1].tools == []

    asyncio.run(run())
