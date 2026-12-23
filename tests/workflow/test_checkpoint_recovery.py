import json
import multiprocessing
import os
import time
from pathlib import Path

import pytest

from loom.workflow import FileCheckpointStore, MemoryCheckpointStore, NodeBase, Runner, WorkflowSpec
from loom.workflow.checkpoint import CheckpointCorruptError


def make(nodes):
    return WorkflowSpec(name="recovery", entry=nodes[0].id, nodes=nodes)


def _crash_worker(root, count_path):
    async def run():
        async def executor(node, state, inputs):
            if node.id == "slow":
                await asyncio.sleep(5)
            Path(count_path).write_text(Path(count_path).read_text() + node.id + "\n" if Path(count_path).exists() else node.id + "\n")
            return {"writes": {node.id: True}}
        await Runner(make([NodeBase(id="first", type="agent"), NodeBase(id="slow", type="agent")]),
                     FileCheckpointStore(root), executor).run(run_id="crash")
    import asyncio
    asyncio.run(run())


def test_subprocess_hard_kill_resumes_from_checkpoint_without_rerunning_done_node(tmp_path):
    count_path = tmp_path / "calls.txt"
    process = multiprocessing.Process(target=_crash_worker, args=(str(tmp_path), str(count_path)))
    process.start()
    checkpoint_path = tmp_path / "crash.jsonl"
    deadline = time.monotonic() + 30
    first_checkpointed = False
    while time.monotonic() < deadline and not first_checkpointed:
        if checkpoint_path.exists():
            for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
                try:
                    snapshot = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "first" in snapshot.get("done", []):
                    first_checkpointed = True
                    break
        if not first_checkpointed:
            assert process.is_alive(), "crash worker exited before checkpointing the first node"
            time.sleep(0.01)
    assert first_checkpointed, "first node was not checkpointed before the deadline"
    os.kill(process.pid, 9)
    process.join(5)
    assert process.exitcode == -9
    result = __import__("asyncio").run(
        Runner(make([NodeBase(id="first", type="agent"), NodeBase(id="slow", type="agent")]),
               FileCheckpointStore(tmp_path), lambda node, state, inputs: {"writes": {node.id: True}}).run(run_id="crash")
    )
    assert result.status == "completed"
    assert result.state == {"first": True, "slow": True}
    assert count_path.read_text().splitlines().count("first") == 1


@pytest.mark.asyncio
async def test_pending_write_without_output_pauses_for_review(tmp_path):
    store = FileCheckpointStore(tmp_path)
    workflow = make([NodeBase(id="write", type="skill")])
    store.save("review", {"state": {}, "done": [], "outcomes": {}, "events": [
        {"seq": 0, "kind": "pending_writes", "activation_id": "write", "writes": {"seen": 1}},
    ], "canonical_hash": __import__("loom.workflow", fromlist=["spec_hash"]).spec_hash(workflow)})
    calls = []
    result = await Runner(workflow, store, lambda *args: calls.append(True)).run(run_id="review")
    assert result.status == "paused"
    assert "needs_review" in result.outputs["write"]
    assert result.state == {"seen": 1}
    assert calls == []


def test_file_checkpoint_reports_corrupt_snapshot(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps({"state": {"ok": True}}) + "\n{\"state\":", encoding="utf-8")

    with pytest.raises(CheckpointCorruptError):
        FileCheckpointStore(tmp_path).load("run")


@pytest.mark.asyncio
async def test_runner_returns_structured_failure_for_corrupt_checkpoint(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text("not-json\n", encoding="utf-8")
    calls = []

    def executor(node, state, inputs):
        calls.append(node.id)
        return {"writes": {"ran": True}}

    result = await Runner(make([NodeBase(id="write", type="skill")]), FileCheckpointStore(tmp_path), executor).run(run_id="run")

    assert result.status == "failed"
    assert "corrupt checkpoint" in result.stop_reason
    assert calls == []


@pytest.mark.asyncio
async def test_pending_write_is_applied_once_after_crash(tmp_path):
    store = FileCheckpointStore(tmp_path)
    calls = 0

    def writer(node, state, inputs):
        nonlocal calls
        calls += 1
        return {"writes": {"items": ["once"]}, "output": {"ok": True}}

    original_save = store.save

    def crash_after_intent(run_id, snapshot):
        if snapshot.get("events", []) and snapshot["events"][-1]["kind"] == "pending_writes":
            original_save(run_id, snapshot)
            raise RuntimeError("crash")
        return original_save(run_id, snapshot)

    store.save = crash_after_intent
    with pytest.raises(RuntimeError):
        await Runner(make([NodeBase(id="write", type="skill")]), store, writer).run(run_id="run")

    store.save = original_save
    result = await Runner(make([NodeBase(id="write", type="skill")]), store, writer).run(run_id="run")

    assert result.status == "completed"
    assert result.state["items"] == ["once"]
    assert calls == 1


@pytest.mark.asyncio
async def test_spec_hash_mismatch_does_not_execute_nodes(tmp_path):
    store = MemoryCheckpointStore()
    workflow = make([NodeBase(id="write", type="skill")])
    await Runner(workflow, store, lambda node, state, inputs: {"writes": {"ran": True}}).run(run_id="run")
    store._items["run"][-1]["canonical_hash"] = "different"
    calls = []

    result = await Runner(workflow, store, lambda node, state, inputs: calls.append(node.id)).run(run_id="run")

    assert result.status == "failed"
    assert "spec changed" in result.stop_reason
    assert calls == []
