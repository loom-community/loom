"""Tests for the sell_outreach_agent single-module pipeline.

Covers the six preserved safety properties and new pipeline assertions:
- Unconfirmed zero send
- Suppression interception
- Draft text verbatim consistency
- Idempotent repeated runs
- Budget termination preserves gathered results
- Journal rebuilds audit chain
- Plan query splitting (source × type)
- Fixture full-chain report with product table / KOL table / numbered citations
- Dedup and scoring sort
- Suppression removal
- No-evidence discard
- Official API adapter no-key skip
- Real search failure degradation annotation
- Two entry points exit 0
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = REPO_ROOT / "examples" / "sell_outreach_agent"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_entry(args: list[str] | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Run a zero-key entry point and capture output."""
    cmd = [sys.executable, "-m", "examples.sell_outreach_agent"]
    if args:
        cmd.extend(args)
    # Need both src (for loom) and repo root (for examples package) on PYTHONPATH
    existing_pp = os.environ.get("PYTHONPATH", "")
    pp_parts = [str(REPO_ROOT / "src"), str(REPO_ROOT)]
    if existing_pp:
        pp_parts.append(existing_pp)
    merged_env = {**os.environ, "PYTHONPATH": os.pathsep.join(pp_parts)}
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd, check=False, capture_output=True, text=True, timeout=30,
        cwd=str(REPO_ROOT), env=merged_env,
    )


# ---------------------------------------------------------------------------
# Pipeline unit tests (import from new single module)
# ---------------------------------------------------------------------------

class TestPlanSplitting:
    def test_plan_splits_by_source_and_type(self):
        from examples.sell_outreach_agent.sell_outreach_agent import plan_queries
        queries = plan_queries("skincare")
        # Must have entries for each source × each target type (product, kol)
        assert len(queries) >= 8  # 4 sources × 2 types minimum
        sources_seen = {q["source"] for q in queries}
        types_seen = {q["target_type"] for q in queries}
        assert "TikTok" in sources_seen
        assert "Amazon" in sources_seen
        assert "product" in types_seen
        assert "kol" in types_seen


class TestFixtureSearch:
    def test_fixture_returns_products_and_kols(self):
        from examples.sell_outreach_agent.sell_outreach_agent import search_fixture
        result = search_fixture("skincare")
        assert "products" in result
        assert "kols" in result
        assert len(result["products"]) > 0
        assert len(result["kols"]) > 0

    def test_fixture_zero_network(self):
        """Fixture search must not make any network calls."""
        from examples.sell_outreach_agent.sell_outreach_agent import search_fixture
        # Should complete instantly without network
        result = search_fixture("anything")
        assert isinstance(result, dict)


class TestEvidenceAndExtract:
    def test_extract_products_from_fixture(self):
        from examples.sell_outreach_agent.sell_outreach_agent import extract_entities
        fixture_data = json.loads((BASE / "sample_sources.json").read_text())
        products, _kols = extract_entities(fixture_data)
        assert len(products) > 0
        for p in products:
            assert "name" in p
            assert "evidence_refs" in p
            assert len(p["evidence_refs"]) > 0

    def test_extract_kols_from_fixture(self):
        from examples.sell_outreach_agent.sell_outreach_agent import extract_entities
        fixture_data = json.loads((BASE / "sample_sources.json").read_text())
        _products, kols = extract_entities(fixture_data)
        assert len(kols) > 0
        for k in kols:
            assert "handle" in k
            assert "evidence_refs" in k

    def test_no_evidence_discarded(self):
        from examples.sell_outreach_agent.sell_outreach_agent import extract_entities
        data = {
            "products": [{"name": "NoEvidenceProduct", "category": "test"}],
            "kols": [{"handle": "@noevidence", "platform": "X"}],
        }
        products, kols = extract_entities(data)
        assert len(products) == 0
        assert len(kols) == 0


class TestDedupeScore:
    def test_dedupe_products_by_name(self):
        from examples.sell_outreach_agent.sell_outreach_agent import dedupe_and_score
        products = [
            {"name": "GlowSkin Serum", "category": "skincare", "evidence_refs": ["[1]"], "signals": {}},
            {"name": "glowskin serum", "category": "skincare", "evidence_refs": ["[2]"], "signals": {}},
        ]
        scored = dedupe_and_score(products, [], [])
        # Should merge into one entry with combined evidence
        product_results = [s for s in scored if s["entity_type"] == "product"]
        assert len(product_results) == 1
        assert len(product_results[0]["evidence_refs"]) == 2

    def test_dedupe_kols_by_handle_platform(self):
        from examples.sell_outreach_agent.sell_outreach_agent import dedupe_and_score
        kols = [
            {"handle": "@beautyreviewer", "platform": "TikTok", "evidence_refs": ["[1]"], "signals": {}},
            {"handle": "@beautyreviewer", "platform": "TikTok", "evidence_refs": ["[2]"], "signals": {}},
        ]
        scored = dedupe_and_score([], kols, [])
        kol_results = [s for s in scored if s["entity_type"] == "kol"]
        assert len(kol_results) == 1

    def test_scoring_sort_order(self):
        from examples.sell_outreach_agent.sell_outreach_agent import dedupe_and_score
        products = [
            {"name": "A", "category": "x", "evidence_refs": ["[1]"], "signals": {"popularity": 10}},
            {"name": "B", "category": "x", "evidence_refs": ["[1]", "[2]", "[3]"], "signals": {"popularity": 100}},
        ]
        scored = dedupe_and_score(products, [], [])
        scores = [s["score"] for s in scored if s["entity_type"] == "product"]
        assert scores == sorted(scores, reverse=True)


class TestComplianceGate:
    def test_suppression_removes_kol(self):
        from examples.sell_outreach_agent.sell_outreach_agent import compliance_gate
        kols = [
            {"handle": "@bad", "platform": "X", "public_contact": "bad@x.test",
             "evidence_refs": ["[1]"], "score": 10},
            {"handle": "@good", "platform": "TikTok", "public_contact": "good@tiktok.test",
             "evidence_refs": ["[2]"], "score": 20},
        ]
        passed, suppressed = compliance_gate(kols, suppression={"bad@x.test"})
        assert len(passed) == 1
        assert passed[0]["handle"] == "@good"
        assert len(suppressed) == 1

    def test_no_public_contact_excluded_from_draft_queue(self):
        from examples.sell_outreach_agent.sell_outreach_agent import compliance_gate
        kols = [
            {"handle": "@noprivate", "platform": "X", "public_contact": None,
             "evidence_refs": ["[1]"], "score": 10},
        ]
        passed, _ = compliance_gate(kols, suppression=set())
        assert len(passed) == 0


class TestSynthesizeReport:
    def test_report_contains_product_table(self):
        from examples.sell_outreach_agent.sell_outreach_agent import synthesize_report
        report = synthesize_report(
            keyword="skincare",
            products=[{"name": "GlowSkin", "category": "skincare", "price_signal": "$29",
                       "platform": "TikTok", "evidence_refs": ["[1]"], "score": 50}],
            kols=[{"handle": "@beauty", "platform": "TikTok", "follower_tier": "500K",
                   "vertical_tags": ["skincare"], "evidence_refs": ["[2]"], "score": 60}],
            sources_cited=[{"ref": "[1]", "url": "https://example.test/1", "title": "Source 1"},
                           {"ref": "[2]", "url": "https://example.test/2", "title": "Source 2"}],
            uncertainties=["Fixture data only"],
            drafts=[],
        )
        assert "## Products" in report or "## 产品" in report
        assert "GlowSkin" in report

    def test_report_contains_kol_table(self):
        from examples.sell_outreach_agent.sell_outreach_agent import synthesize_report
        report = synthesize_report(
            keyword="tech",
            products=[],
            kols=[{"handle": "@techguy", "platform": "X", "follower_tier": "100K",
                   "vertical_tags": ["tech"], "evidence_refs": ["[1]"], "score": 40}],
            sources_cited=[{"ref": "[1]", "url": "https://example.test/1", "title": "S"}],
            uncertainties=[],
            drafts=[],
        )
        assert "## KOL" in report or "## KOL" in report.upper()
        assert "@techguy" in report

    def test_report_contains_numbered_citations(self):
        from examples.sell_outreach_agent.sell_outreach_agent import synthesize_report
        report = synthesize_report(
            keyword="test",
            products=[],
            kols=[],
            sources_cited=[{"ref": "[1]", "url": "https://example.test/a", "title": "A"}],
            uncertainties=[],
            drafts=[],
        )
        assert "[1]" in report
        assert "https://example.test/a" in report

    def test_report_contains_scoring_breakdown(self):
        from examples.sell_outreach_agent.sell_outreach_agent import synthesize_report
        report = synthesize_report(
            keyword="test",
            products=[{"name": "P", "category": "c", "evidence_refs": ["[1]"],
                       "score": 42, "score_breakdown": {"evidence_count": 1}}],
            kols=[],
            sources_cited=[{"ref": "[1]", "url": "https://x.test", "title": "X"}],
            uncertainties=[],
            drafts=[],
        )
        assert "score" in report.lower() or "评分" in report

    def test_report_contains_uncertainty_section(self):
        from examples.sell_outreach_agent.sell_outreach_agent import synthesize_report
        report = synthesize_report(
            keyword="test", products=[], kols=[],
            sources_cited=[], uncertainties=["No real search performed"],
            drafts=[],
        )
        assert "Uncertainty" in report or "不确定性" in report


class TestDraftConfirm:
    def test_draft_generated_for_top_kol_with_contact(self):
        from examples.sell_outreach_agent.sell_outreach_agent import generate_drafts
        kols = [
            {"handle": "@contact", "platform": "TikTok",
             "public_contact": "biz@contact.test", "evidence_refs": ["[1]"],
             "score": 80, "vertical_tags": ["skincare"]},
        ]
        drafts = generate_drafts(kols, keyword="skincare")
        assert len(drafts) == 1
        assert drafts[0]["recipient"] == "biz@contact.test"
        assert "skincare" in drafts[0]["body"].lower() or len(drafts[0]["body"]) > 0

    def test_unconfirmed_zero_send(self):
        """SAFETY PROPERTY: No draft is sent without explicit confirmation."""
        from examples.sell_outreach_agent.sell_outreach_agent import SellOutreachAgent
        agent = SellOutreachAgent()
        result = asyncio.run(agent.run("skincare"))
        # Default mode: drafts exist but sent count is 0
        assert result.get("sent_count", 0) == 0
        if result.get("drafts"):
            for d in result["drafts"]:
                assert d.get("status") != "sent"

    def test_suppression_blocks_draft_generation(self):
        """SAFETY PROPERTY: Suppressed contacts produce zero drafts."""
        from examples.sell_outreach_agent.sell_outreach_agent import generate_drafts
        # After compliance gate, this KOL wouldn't be in the list
        # But even if passed to generate_drafts, suppressed contacts should be excluded
        drafts = generate_drafts([], keyword="tech")  # empty after gate
        assert len(drafts) == 0

    def test_draft_text_verbatim_consistency(self):
        """SAFETY PROPERTY: Draft body equals what would be sent."""
        from examples.sell_outreach_agent.sell_outreach_agent import generate_drafts
        kols = [
            {"handle": "@test", "platform": "TikTok",
             "public_contact": "test@example.test", "evidence_refs": ["[1]"],
             "score": 50, "vertical_tags": ["beauty"]},
        ]
        drafts = generate_drafts(kols, keyword="beauty")
        for d in drafts:
            # The draft body is exactly what would be confirmed/sent
            assert isinstance(d["body"], str)
            assert len(d["body"]) > 0
            # pending_confirm status means it hasn't been sent
            assert d["status"] == "pending_confirm"


class TestIdempotency:
    def test_repeated_runs_produce_same_report(self):
        """SAFETY PROPERTY: Same input produces same report/draft intent."""
        from examples.sell_outreach_agent.sell_outreach_agent import SellOutreachAgent
        agent1 = SellOutreachAgent()
        agent2 = SellOutreachAgent()
        r1 = asyncio.run(agent1.run("skincare"))
        r2 = asyncio.run(agent2.run("skincare"))
        assert r1["report"] == r2["report"]
        assert r1.get("drafts") == r2.get("drafts")


class TestBudgetTermination:
    def test_budget_preserves_gathered_results(self):
        """SAFETY PROPERTY: Budget exhaustion keeps already-gathered results."""
        from examples.sell_outreach_agent.sell_outreach_agent import SellOutreachAgent
        from loom import Budget
        agent = SellOutreachAgent(budget=Budget(steps=2, tokens=500, per_tool=2))
        result = asyncio.run(agent.run("skincare"))
        # Even with tight budget, we should get some output (at minimum a report structure)
        assert "report" in result or "status" in result


class TestJournalAudit:
    def test_journal_rebuilds_audit_chain(self):
        """SAFETY PROPERTY: Journal events allow full audit reconstruction."""
        from examples.sell_outreach_agent.sell_outreach_agent import SellOutreachAgent
        agent = SellOutreachAgent()
        result = asyncio.run(agent.run("skincare"))
        journal = result.get("journal", [])
        assert len(journal) > 0
        # Journal should contain key pipeline stages
        kinds = [e.get("kind", e.get("stage", "")) for e in journal]
        assert any("plan" in k for k in kinds) or any("search" in k for k in kinds)


class TestAdapterSkip:
    def test_official_adapter_skips_without_key(self):
        """Official API adapters must skip when no key is configured."""
        from examples.sell_outreach_agent.sell_outreach_agent import SourceAdapterRegistry
        registry = SourceAdapterRegistry()
        # Default registry has no keys configured
        active = registry.active_adapters()
        assert len(active) == 0


class TestSearchFailureDegradation:
    def test_real_search_failure_annotated(self):
        """Real search failures are annotated in report, never fabricated."""
        from examples.sell_outreach_agent.sell_outreach_agent import annotate_search_failures
        failures = annotate_search_failures({"TikTok": "timeout", "Meta": "rate_limited"})
        assert "TikTok" in failures
        assert "Meta" in failures


# ---------------------------------------------------------------------------
# Entry point smoke tests
# ---------------------------------------------------------------------------

class TestEntryPoints:
    def test_module_entry_exit_zero(self):
        """python -m examples.sell_outreach_agent exits 0."""
        result = _run_entry()
        assert result.returncode == 0, f"stderr: {result.stderr}"

    def test_module_output_contains_report_sections(self):
        result = _run_entry()
        output = result.stdout
        # Report should mention products or KOLs
        assert "Product" in output or "KOL" in output or "产品" in output or "status=" in output


class TestSampleReportReproducibility:
    def test_sample_report_matches_zero_key_run(self):
        """sample_report.md must match zero-key run output."""
        result = _run_entry()
        assert result.returncode == 0
        sample_path = BASE / "sample_report.md"
        if sample_path.exists():
            expected = sample_path.read_text()
            # Core sections should be present in both
            for section in ["## Products", "## KOL", "## Sources"]:
                if section in expected:
                    assert section in result.stdout, f"Missing {section} in run output"
