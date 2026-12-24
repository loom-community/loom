"""Contract tests for the 0.0.11 downstream-migration capabilities."""
import asyncio
import json

from loom import Budget, tool
from loom.core.budget import UsageLedger
from loom.core.errors import BudgetExceeded
from loom.core.loop import AgentLoop
from loom.core.registry import ToolRegistry
from loom.harness import simple_agent
from loom.models import ScriptedModel


def test_completed_event_keeps_full_result_alongside_distilled_summary():
    async def run():
        full = "x" * 2000

        @tool(side_effect="read")
        async def big(value: str) -> str:
            """Return a long value."""
            return full

        agent = simple_agent(
            model=ScriptedModel([
                {"tool_call": {"name": "big", "arguments": {"value": "v"}}},
                {"text": "done"},
            ]),
            tools=[big],
        )
        result = await agent.run("go")
        assert result.stop_reason is None
        completed = next(e for e in result.events
                         if e.level == "tool" and e.kind == "completed")
        assert completed.data["result"] == full[:1000] + "…"
        assert completed.data["raw_result"] == full
        outcome = next(e for e in agent.loop.journal.events if e["kind"] == "tool_outcome")
        assert outcome["output"] == full

    asyncio.run(run())


def test_tool_error_still_terminates_by_default():
    async def run():
        @tool()
        async def broken(value: str) -> str:
            """Fail."""
            raise RuntimeError("backend unavailable")

        agent = simple_agent(
            model=ScriptedModel([
                {"tool_call": {"name": "broken", "arguments": {"value": "x"}}},
                {"text": "must not continue"},
            ]),
            tools=[broken],
        )
        result = await agent.run("go")
        assert result.stop_reason.code == "tool_failed"

    asyncio.run(run())


def test_continue_on_tool_error_feeds_error_envelope_back_to_model():
    async def run():
        calls = []

        @tool()
        async def broken(value: str) -> str:
            """Fail."""
            calls.append(value)
            raise RuntimeError("backend unavailable")

        model = ScriptedModel([
            {"tool_call": {"name": "broken", "arguments": {"value": "x"}}},
            {"text": "recovered"},
        ])
        agent = simple_agent(model=model, tools=[broken])
        agent.loop.continue_on_tool_error = True
        result = await agent.run("go")
        assert result.stop_reason is None
        assert result.output == "recovered"
        assert calls == ["x"]
        tool_message = next(m for m in model.calls[1].messages if m.get("role") == "tool")
        envelope = json.loads(tool_message["content"])
        assert envelope["ok"] is False
        assert envelope["tool"] == "broken"
        assert "backend unavailable" in envelope["error"]
        kinds = [e["kind"] for e in agent.loop.journal.events]
        assert kinds == ["tool_intent", "tool_failure", "tool_outcome"]
        completed = next(e for e in result.events
                         if e.level == "tool" and e.kind == "completed")
        assert json.loads(completed.data["raw_result"])["ok"] is False

    asyncio.run(run())


def test_continue_on_tool_error_does_not_swallow_budget_stops():
    async def run():
        @tool(side_effect="write")
        async def slow(value: str) -> str:
            """Sleep past the tool wall budget."""
            await asyncio.sleep(60)
            return value

        agent = simple_agent(
            model=ScriptedModel([
                {"tool_call": {"name": "slow", "arguments": {"value": "x"}}},
            ]),
            tools=[slow],
            budget=Budget(per_tool_wall_s=0.01),
        )
        agent.loop.continue_on_tool_error = True
        result = await agent.run("go")
        assert result.stop_reason.code == "tool_wall_time_exceeded"

    asyncio.run(run())


def test_total_tool_calls_cap_stops_across_distinct_tools():
    async def run():
        calls = []

        @tool()
        async def ping(value: str) -> str:
            """Ping."""
            calls.append(("ping", value))
            return value

        @tool()
        async def pong(value: str) -> str:
            """Pong."""
            calls.append(("pong", value))
            return value

        agent = simple_agent(
            model=ScriptedModel([
                {"tool_call": {"name": "ping", "arguments": {"value": "1"}}},
                {"tool_call": {"name": "pong", "arguments": {"value": "2"}}},
                {"tool_call": {"name": "ping", "arguments": {"value": "3"}}},
                {"text": "must not continue"},
            ]),
            tools=[ping, pong],
            budget=Budget(total_tool_calls=2),
        )
        result = await agent.run("go")
        assert result.stop_reason.code == "total_tool_calls_exceeded"
        assert calls == [("ping", "1"), ("pong", "2")]
        assert agent.loop.ledger.total_tool_calls == 2

    asyncio.run(run())


def test_total_tool_calls_unset_keeps_calls_unlimited():
    async def run():
        @tool()
        async def ping(value: str) -> str:
            """Ping."""
            return value

        agent = simple_agent(
            model=ScriptedModel([
                {"tool_call": {"name": "ping", "arguments": {"value": str(i)}}}
                for i in range(4)
            ] + [{"text": "done"}]),
            tools=[ping],
        )
        result = await agent.run("go")
        assert result.stop_reason is None
        assert agent.loop.ledger.total_tool_calls == 4

    asyncio.run(run())


def test_ledger_rejects_over_cap_tool_call_before_consuming_it():
    ledger = UsageLedger(Budget(total_tool_calls=1))
    ledger.reserve_step("ping")
    try:
        ledger.reserve_step("pong")
    except BudgetExceeded as exc:
        assert exc.stop_reason.code == "total_tool_calls_exceeded"
    else:
        raise AssertionError("expected BudgetExceeded")
    assert ledger.total_tool_calls == 1
    assert "pong" not in ledger.tool_calls


def test_reconcile_child_counts_toward_total_tool_calls_cap():
    parent = UsageLedger(Budget(total_tool_calls=2))
    parent.reserve_step("ping")
    child = UsageLedger(Budget())
    child.reserve_step("ping")
    parent.reconcile_child(child)
    assert parent.total_tool_calls == 2
    over = UsageLedger(Budget())
    over.reserve_step("pong")
    try:
        parent.reconcile_child(over)
    except BudgetExceeded as exc:
        assert exc.stop_reason.code == "total_tool_calls_exceeded"
    else:
        raise AssertionError("expected BudgetExceeded")
    assert parent.total_tool_calls == 2


def test_continue_on_tool_error_constructor_kwarg_defaults_to_false():
    loop = AgentLoop(ScriptedModel([]), ToolRegistry([]))
    assert loop.continue_on_tool_error is False
    enabled = AgentLoop(ScriptedModel([]), ToolRegistry([]), continue_on_tool_error=True)
    assert enabled.continue_on_tool_error is True
