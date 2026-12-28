# Sell outreach agent

Targeted source discovery and entity extraction for product/KOL intelligence, with compliance-gated draft preparation. This demo searches specific platforms (TikTok, Meta, X, Amazon), extracts products and KOLs, scores and deduplicates them, applies compliance gates, and generates outreach drafts — all without sending anything.

```text
plan → search_parallel → evidence → extract → dedupe/score → compliance gate → synthesize → draft → confirm
         | fixture (default) / ddgs site: (LOOM_REAL_SEARCH=1)    | journal + budget
         +-------------- official API adapter protocol (opt-in, no key = skip)
```

## Run without credentials

```bash
uv run python -m examples.sell_outreach_agent
```

The module command uses local fixture data (`sample_sources.json`) with zero network and zero API keys, and exits with status 0. Output includes a Markdown report with product table, KOL table, scoring breakdown, numbered citations, uncertainty notes, and pending-confirmation drafts.

For live search with DuckDuckGo `site:` queries:

```bash
LOOM_REAL_SEARCH=1 uv run python -m examples.sell_outreach_agent "fitness tracker"
```

Search failures degrade gracefully: the source is annotated as failed in the report, and results from other sources are preserved. No data is fabricated.

For optional model-enhanced extraction/synthesis:

```bash
LOOM_REAL_MODEL=1 uv run python -m examples.sell_outreach_agent
```

Set `LOOM_MODEL_API_KEY` (or `OPENAI_API_KEY`) for an OpenAI-compatible model; without a key the example uses deterministic fallback. `LOOM_REAL_MODEL=0` forces scripted mode and `=1` requires a key. Optional `LOOM_MODEL_BASE_URL` and `LOOM_MODEL` select endpoint/model. Keys never enter logs, journals, or output.

## Official API adapters

The `SourceAdapter` protocol supports injection of official APIs (Meta Ad Library, X API, TikTok Research API, Amazon PA-API). By default, no adapters are active. When a key is configured, adapters participate in search; without keys, they are explicitly skipped and noted.

## Compliance boundaries (red lines)

- **No real sending.** Default path produces drafts only; `sent_count` is always 0. Drafts carry `status=pending_confirm`.
- **No private data.** Only publicly available commercial information is collected. Private email/phone numbers are never inferred or generated.
- **No login bypass.** Real search uses only public search results. No scraping of authenticated content.
- **Suppression respected.** Contacts on the suppression list are excluded before draft generation.
- **Evidence required.** Every entity in the report has at least one cited source URL. Entities without evidence are discarded.
- **Fixture is fictional.** `sample_sources.json` and `sample_report.md` are clearly marked as demonstration data. Never treat them as real market intelligence.
- **Human confirmation required.** Real outreach requires per-message human approval of exact recipient and copy. This example provides no real send channel.
- **No production contact.** Do not touch sell production servers from this example.

## Sample output

`sample_report.md` is the checked-in output of a zero-key fixture run. It contains:
- Product table with name, category, price signal, platform, score, and evidence references
- KOL candidate table with handle, platform, follower tier, tags, score, public contact, and evidence
- Scoring methodology with explicit weights
- Uncertainty section noting fixture-only mode
- Numbered source citation list
- Draft outreach messages marked as pending confirmation
