import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))
from examples.medical_assistant.medical_assistant import DISCLAIMER, answer, search_knowledge


def test_red_flag_gate_stops_normal_qa():
    result = asyncio.run(answer("我有胸痛和呼吸困难"))
    assert result["gate"] == "blocked"
    assert result["journal"] == ["classify", "red_flag_gate"]
    assert "急诊" in result["answer"]
    assert DISCLAIMER in result["answer"]


def test_disclaimer_always_present(monkeypatch):
    monkeypatch.setenv("LOOM_REAL_MODEL", "0")
    result = asyncio.run(answer("我咳嗽两天，应该看什么科？"))
    assert DISCLAIMER in result["answer"]
    assert result["gate"] == "passed"


def test_retrieval_has_demo_citation():
    rows = asyncio.run(search_knowledge.call(query="咳嗽"))
    assert rows and rows[0]["source"] == "LOOM demo knowledge_base.json"


def test_budget_stop_is_structured(monkeypatch):
    monkeypatch.setenv("LOOM_REAL_MODEL", "0")
    result = asyncio.run(answer("我想了解咳嗽", steps=0))
    assert result["stop_reason"] == "steps_exceeded"
    assert DISCLAIMER in result["answer"]
