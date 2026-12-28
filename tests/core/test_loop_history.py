"""Multi-turn history contracts for AgentLoop.run/resume terminal replies.

Assertions target semantic end values: the terminal assistant reply is written
back to ``loop.messages`` exactly once, empty output writes nothing, and a
repeated identical reply already present is not duplicated.
"""
from loom import ScriptedModel, simple_agent, tool
from loom.core import DeferredToolRequests


async def test_run_pure_text_multi_turn_keeps_assistant_replies():
    model = ScriptedModel(["first", "second"])
    agent = simple_agent(model=model)

    assert (await agent.run("q1")).output == "first"
    assert (await agent.run("q2")).output == "second"

    assert agent.loop.messages == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "second"},
    ]
    assert {"role": "assistant", "content": "first"} in model.calls[1].messages


async def test_run_after_tool_call_ends_with_single_assistant_reply():
    @tool(side_effect="read")
    async def echo(value: str) -> str:
        return value

    model = ScriptedModel([
        {"tool_call": {"name": "echo", "arguments": {"value": "x"}}},
        "done",
    ])
    agent = simple_agent(model=model, tools=[echo])

    assert (await agent.run("go")).output == "done"

    assert [m["role"] for m in agent.loop.messages] == ["user", "assistant", "tool", "assistant"]
    assert agent.loop.messages[-1] == {"role": "assistant", "content": "done"}
    assert [m for m in agent.loop.messages if m.get("content") == "done"] == [
        {"role": "assistant", "content": "done"}
    ]


async def test_resume_approval_writes_terminal_assistant_once_and_continues():
    @tool(side_effect="write", requires_approval=True)
    async def mutate(value: str) -> str:
        return value

    model = ScriptedModel([
        {"tool_call": {"name": "mutate", "arguments": {"value": "x"}}},
        "done",
        "next",
    ])
    agent = simple_agent(model=model, tools=[mutate])

    paused = await agent.run("go")
    assert isinstance(paused, DeferredToolRequests)
    result = await agent.resume(paused.pause_token, approve=True)

    assert result.output == "done"
    assert agent.loop.messages[-1] == {"role": "assistant", "content": "done"}
    assert sum(m.get("content") == "done" for m in agent.loop.messages) == 1

    again = await agent.run("continue")
    assert again.output == "next"
    assert sum(m.get("content") == "done" for m in agent.loop.messages) == 1
    assert agent.loop.messages[-1] == {"role": "assistant", "content": "next"}
    assert {"role": "assistant", "content": "done"} in model.calls[-1].messages


async def test_resume_rejection_writes_terminal_assistant_reply():
    @tool(side_effect="write", requires_approval=True)
    async def mutate(value: str) -> str:
        return value

    model = ScriptedModel([
        {"tool_call": {"name": "mutate", "arguments": {"value": "x"}}},
        "done",
    ])
    agent = simple_agent(model=model, tools=[mutate])

    paused = await agent.run("go")
    assert isinstance(paused, DeferredToolRequests)
    result = await agent.resume(paused.pause_token, approve=False, reason="no")

    assert result.output == "done"
    assert agent.loop.messages[-1] == {"role": "assistant", "content": "done"}
    assert sum(m.get("content") == "done" for m in agent.loop.messages) == 1
    assert any("rejected: no" in str(m.get("content")) for m in agent.loop.messages)


async def test_empty_terminal_output_does_not_append_assistant_message():
    agent = simple_agent(model=ScriptedModel([""]))

    assert (await agent.run("go")).output == ""
    assert agent.loop.messages == [{"role": "user", "content": "go"}]


async def test_repeated_identical_output_is_not_duplicated():
    model = ScriptedModel(["same", "same"])
    agent = simple_agent(model=model)

    await agent.run("a")
    await agent.run("b")
    assert [m["content"] for m in agent.loop.messages if m["role"] == "assistant"] == ["same", "same"]

    seeded = simple_agent(model=ScriptedModel(["same"]))
    seeded.loop.messages.append({"role": "assistant", "content": "same"})
    result = await seeded.loop._run_loop()
    assert result.output == "same"
    assert [m for m in seeded.loop.messages if m.get("content") == "same"] == [
        {"role": "assistant", "content": "same"}
    ]


async def test_validator_terminal_keeps_raw_text_assistant_once():
    model = ScriptedModel(['{"ok": true}'])
    agent = simple_agent(model=model, output_validator=lambda text: {"ok": True})

    result = await agent.run("go")
    assert result.output == {"ok": True}
    assert agent.loop.messages[-1] == {"role": "assistant", "content": '{"ok": true}'}
    assert sum(m.get("content") == '{"ok": true}' for m in agent.loop.messages) == 1
