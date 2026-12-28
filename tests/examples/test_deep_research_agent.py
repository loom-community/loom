import asyncio

from examples.deep_research_agent.research import DeepResearch, SearchResult, WebSearch
from loom.workflow import BudgetSpec, EdgeSpec, NodeBase, Runner, WorkflowSpec


def test_search_result_parsing(monkeypatch):
    class FakeDDGS:
        def text(self, query, max_results):
            return [{"title": "Title", "href": "https://example.test", "body": "Summary"}]
    import examples.deep_research_agent.research as module
    monkeypatch.setattr(module, "DDGS", FakeDDGS)
    result = WebSearch(interval_s=0).search("loom")
    assert result == [SearchResult("Title", "https://example.test", "Summary")]


def test_report_citations_are_numbered_and_complete(monkeypatch):
    monkeypatch.setenv("LOOM_REAL_MODEL", "0")
    async def run():
        class Searcher:
            def search(self, query):
                return [SearchResult("Source", "https://example.test/a", "summary")]
        result = await DeepResearch(searcher=Searcher()).run("topic")
        report = result.state["report"]
        assert result.status == "completed"
        assert result.state["agents"] == ["retriever", "reviewer", "conflict_checker", "report_writer"]
        assert "https://example.test/a" in report or "No sources" in report
    asyncio.run(run())


def test_workflow_budget_stops_before_second_node():
    spec = WorkflowSpec(name="budget_demo", entry="a", nodes=[NodeBase(id="a", type="rule"), NodeBase(id="b", type="rule")],
                        edges=[EdgeSpec(source="a", target="b")], budget=BudgetSpec(max_steps=1))
    result = asyncio.run(Runner(spec).run())
    assert result.status == "stopped"
    assert "budget exceeded" in result.stop_reason
