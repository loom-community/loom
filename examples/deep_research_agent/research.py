"""Deep research workflow: plan, search in parallel, cite, and synthesize."""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

try:
    from examples.model_config import make_model, print_model_mode, real_model_enabled
except ModuleNotFoundError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from model_config import make_model, print_model_mode, real_model_enabled
from loom import Budget, ScriptedModel, tool
from loom.core import PolicyMode
from loom.core.model import ModelEvent
from loom.extensions.multiagent import AgentSpec, pipeline_team

try:
    from ddgs import DDGS
except ImportError:  # pragma: no cover - exercised only without the optional extra
    DDGS = None


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


class WebSearch:
    """Read-only search with DDG backends and a bounded Wikipedia fallback.

    ``ddgs`` may select a provider through its backend chain; deployments where
    outbound search is restricted can still get public encyclopedia results.
    The fallback is deliberately narrow and does not require credentials.
    """
    _lock = threading.Lock()
    _last_call = 0.0

    def __init__(self, *, max_results: int = 5, interval_s: float = 1.0,
                 backends: tuple[str, ...] = ("duckduckgo", "brave", "bing"),
                 region: str = "wt-wt", timeout_s: float = 8.0):
        self.max_results, self.interval_s = max_results, interval_s
        self.backends, self.region, self.timeout_s = backends, region, timeout_s

    def search(self, query: str) -> list[SearchResult]:
        if not query.strip():
            return []
        if DDGS is not None:
            for backend in self.backends:
                with self._lock:
                    delay = self.interval_s - (time.monotonic() - self._last_call)
                    if delay > 0:
                        time.sleep(delay)
                    self.__class__._last_call = time.monotonic()
                    try:
                        try:
                            client = DDGS(timeout=self.timeout_s)
                        except TypeError:
                            client = DDGS()
                        try:
                            rows = client.text(query, backend=backend, region=self.region,
                                               max_results=self.max_results)
                        except TypeError:
                            # Keep simple injected test doubles compatible.
                            rows = client.text(query, max_results=self.max_results)
                        parsed = [SearchResult(str(r.get("title", "")), str(r.get("href", r.get("url", ""))),
                                             str(r.get("body", r.get("snippet", ""))))
                                  for r in rows if r.get("href", r.get("url"))]
                        if parsed:
                            return parsed
                    except Exception:
                        continue
        return self._wikipedia_fallback(query)

    def _wikipedia_fallback(self, query: str) -> list[SearchResult]:
        """Use the public MediaWiki search API when search providers are blocked."""
        endpoint = ("https://en.wikipedia.org/w/api.php?action=query&list=search"
                    f"&srsearch={quote(query)}&srlimit={self.max_results}&format=json")
        try:
            request = Request(endpoint, headers={"User-Agent": "LOOM-deep-research-demo/1.0"})
            with urlopen(request, timeout=self.timeout_s) as response:
                rows = json.loads(response.read().decode("utf-8")) ["query"]["search"]
            return [SearchResult(str(row["title"]),
                                 "https://en.wikipedia.org/wiki/" + quote(row["title"].replace(" ", "_")),
                                 re.sub(r"<[^>]+>", "", str(row.get("snippet", "")))) for row in rows]
        except (OSError, TimeoutError, UnicodeError, ValueError, KeyError, TypeError):
            return []


def fetch_page(url: str, *, timeout: float = 8.0, max_chars: int = 12_000) -> str:
    """Fetch readable text; callers can use the search snippet if this fails."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return ""
    try:
        request = Request(url, headers={"User-Agent": "LOOM-deep-research-demo/1.0"})
        with urlopen(request, timeout=timeout) as response:  # nosec B310: validated scheme
            raw = response.read(max_chars * 3).decode("utf-8", errors="replace")
        text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
        text = re.sub(r"<[^>]+>", " ", text)
        return re.sub(r"\s+", " ", text).strip()[:max_chars]
    except (OSError, TimeoutError, UnicodeError, ValueError):
        return ""


@tool(side_effect="read")
def web_search(query: str) -> list[dict[str, str]]:
    """Search DuckDuckGo and return title, URL, and summary only."""
    return [asdict(item) for item in WebSearch().search(query)]


@tool(side_effect="read")
def read_web_page(url: str) -> dict[str, str]:
    """Read a web page, falling back to an empty body when unavailable."""
    return {"url": url, "text": fetch_page(url)}


@dataclass
class ResearchRun:
    status: str
    state: dict[str, object]
    journal_ref: str
    stop_reason: object | None = None


class DeepResearch:
    """Four-agent deep research facade with a deterministic default."""

    def __init__(self, *, real_model: bool = False, budget: Budget | None = None,
                 searcher: WebSearch | None = None):
        self.real_model = real_model
        if real_model != real_model_enabled():
            raise RuntimeError("real_model must follow LOOM_REAL_MODEL")
        self.budget = budget or Budget(steps=40, tokens=12_000, per_tool=12)
        self.searcher = searcher or WebSearch()
        self.model = self._model()

    def _model(self):
        model = make_model([{"text": "The evidence supports the report below."}])
        print_model_mode(model)
        return model

    async def run(self, topic: str, *, run_id: str = "research", checkpoint_store=None):
        collected: list[dict[str, str]] = []

        @tool(side_effect="read")
        async def retrieve(query: str) -> list[dict[str, str]]:
            try:
                found = await asyncio.wait_for(
                    asyncio.to_thread(self.searcher.search, query), timeout=10
                )
            except (TimeoutError, OSError):
                found = []
            results = [asdict(item) for item in found]
            collected.extend(results)
            return results

        questions = [f"{topic}: current status and definition", f"{topic}: evidence and trade-offs",
                     f"{topic}: limitations and uncertainty"]
        retrieval_model = ScriptedModel([
            ModelEvent(kind="tool_call", tool_name="retrieve", tool_args={"query": questions[0]}),
            ModelEvent(kind="tool_call", tool_name="retrieve", tool_args={"query": questions[1]}),
            ModelEvent(kind="tool_call", tool_name="retrieve", tool_args={"query": questions[2]}),
            "Retrieved sources for the research topic.",
        ])
        review_model = make_model(["The evidence is relevant, with source quality and coverage noted."])
        conflict_model = make_model(["No unresolved contradiction was found in the available evidence."])
        report_model = make_model(["The evidence supports the report below."])
        team = pipeline_team(workers=[
            AgentSpec(name="retriever", instructions="Search for primary sources and return the retrieved evidence.",
                      model=retrieval_model, tools=(retrieve,)),
            AgentSpec(name="reviewer", instructions="Assess relevance, source quality, and evidence gaps.", model=review_model),
            AgentSpec(name="conflict_checker", instructions="Find contradictions and state what remains uncertain.", model=conflict_model),
            AgentSpec(name="report_writer", instructions="Write a cited Markdown report with conclusions and uncertainty.", model=report_model),
        ], budget=self.budget, policy=PolicyMode.EXPLORE)
        try:
            team_result = await asyncio.wait_for(
                team.run(f"Research topic: {topic}\nResearch questions: {questions}"),
                timeout=90,
            )
            team_output = team_result.output
            stop_reason = team_result.stop_reason
            workers = team_result.workers
        except TimeoutError:
            team_output = ""
            stop_reason = "team timeout"
            workers = []
        evidence = []
        seen = set()
        for item in collected:
            if item["url"] not in seen:
                seen.add(item["url"])
                item = dict(item)
                item["text"] = await asyncio.to_thread(fetch_page, item["url"]) or item["snippet"]
                evidence.append(item)
        report = team_output if _has_complete_citations(team_output, evidence) else _fallback_report(topic, evidence, prefix=team_output)
        state = {"topic": topic, "evidence": evidence, "report": report,
                 "agents": [item["name"] for item in workers]}
        return ResearchRun("completed" if stop_reason is None else "stopped", state,
                           team.journal.digest(), stop_reason)


def _synthesis_prompt(topic: str, evidence: list[dict[str, str]]) -> str:
    lines = [f"Write a detailed Markdown research report about {topic}.", "Use numbered citations [1], [2] matching URLs exactly. Include conclusions and an uncertainty section.", "Evidence:"]
    for i, item in enumerate(evidence, 1):
        lines.append(f"[{i}] {item['title']} — {item['url']}\n{item['text'][:3000]}")
    return "\n".join(lines)


def _has_complete_citations(text: str, evidence: list[dict[str, str]]) -> bool:
    return bool(evidence) and all(item["url"] in text for item in evidence)


def _fallback_report(topic: str, evidence: list[dict[str, str]], prefix: str = "") -> str:
    citations = "\n".join(f"[{i}] [{x['title']}]({x['url']}) — {x['snippet']}" for i, x in enumerate(evidence, 1))
    lead = (prefix.strip() + "\n\n") if prefix.strip() else ""
    return f"{lead}# Research: {topic}\n\n## Conclusion\nEvidence was collected, but no model synthesis was available.\n\n## Uncertainty\nPages may be unavailable or represented only by search summaries.\n\n## Sources\n{citations or 'No sources were returned.'}"


def _read_env_value(path: str, name: str) -> str | None:
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"\'')
    except OSError:
        return os.getenv(name)
    return os.getenv(name)


def main() -> None:
    topic = "replayable agent workflows"
    result = asyncio.run(DeepResearch(real_model=real_model_enabled()).run(topic))
    print(result.state.get("report", result.stop_reason or result.status))
    print(f"\n<!-- status={result.status} journal={result.journal_ref} -->")


if __name__ == "__main__":
    main()
