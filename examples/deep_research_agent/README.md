# Deep research agent

This demo is a real, runnable LOOM multi-agent application. A retriever searches with a read-only DuckDuckGo (`ddgs`) tool, a reviewer assesses evidence quality, a conflict checker identifies contradictions and uncertainty, and a report writer produces cited Markdown. Search results and page text remain untrusted evidence.

```text
retriever -> reviewer -> conflict_checker -> report_writer
     | read-only search      | shared hard budget + append-only team journal
```

Run without credentials:

```bash
PYTHONPATH=src python examples/deep_research_agent/research.py
```

For one controlled real run, provide `LOOM_MODEL_API_KEY` (or `OPENAI_API_KEY`) and set `LOOM_REAL_MODEL=1`. Optional `LOOM_MODEL_BASE_URL` and `LOOM_MODEL` select the compatible endpoint/model. `LOOM_REAL_MODEL=0` forces scripted mode; startup output never contains the key:

```bash
LOOM_MODEL_API_KEY=... LOOM_REAL_MODEL=1 PYTHONPATH=src python examples/deep_research_agent/research.py
```

The default `ScriptedModel` keeps the four-agent structure testable with zero keys. The team uses the governed `pipeline_team` extension, so all workers share one hard budget and one append-only journal. The demo intentionally treats web content as untrusted evidence: it is never executed, and search/fetch are read-only tools.

## Sample output

`sample_report.md` is the checked-in output of a real-mode run. Network evidence providers can time out in restricted environments; in that case the report explicitly records uncertainty and preserves the workflow's completed journal rather than pretending the provider answered.
