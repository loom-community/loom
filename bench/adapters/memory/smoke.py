"""Offline smoke + mutation checks (Stage 0 Lane A).

Offline (ScriptedModel, zero tokens):
 1. filesystem injection: seeded memory.md reaches the model as system msg
 2. summarization compaction triggers on seeded history (hash placeholder,
    offloaded key, read_offloaded_history tool present)
 3. summarization does NOT trigger under single-prompt stuffing
    (first user msg is protected + in tail -> middle empty)
 4. DiskFileSystem default 64KB cap rejects a LongMemEval-sized history
 5. BM25 recall on a constructed corpus; token_f1 sanity
Online mutation (small token spend, counted in lane budget):
 6. judge passes a correct answer, fails a wrong answer (constructed pair)
 7. usage capture probe: one tiny call, stream=False -> tokens > 0
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))


async def offline() -> dict:
    from loom import Budget
    from loom.core.loop import CoreJournal
    from loom.harness import simple_agent
    from loom.middleware import FilesystemMiddleware, SummarizationMiddleware
    from loom.middleware.filesystem import DiskFileSystem
    from loom.models import ScriptedModel

    out = {}
    # 1 filesystem injection
    mw = FilesystemMiddleware()
    mw.fs.write(".loom/memory.md", "SECRET_FACT: the cat is named Mochi.")
    m = ScriptedModel(["Mochi"])
    agent = simple_agent(model=m, budget=Budget(steps=4), middleware=[mw])
    r = await agent.run("What is the cat's name?")
    sent = m.calls[0].messages
    out["fs_injection"] = {
        "output": r.output,
        "system_has_memory": any("Mochi" in str(x.get("content", ""))
                                 and x.get("role") == "system" for x in sent),
        "tools": [t.get("name") for t in m.calls[0].tools],
    }
    # 2 summarization triggers on seeded messages
    journal = CoreJournal()
    mw2 = SummarizationMiddleware(journal=journal)
    m2 = ScriptedModel(["done"])
    agent2 = simple_agent(model=m2, budget=Budget(steps=4), journal=journal, middleware=[mw2])
    for i in range(60):
        agent2.loop.messages.append(
            {"role": "user" if i % 2 == 0 else "assistant",
             "content": f"turn {i} " + "x" * 300})
    await agent2.run("What happened?")
    sent2 = m2.calls[0].messages
    out["summarization_seeded"] = {
        "compaction_events": [e for e in journal.events if e.get("kind") == "history_compacted"],
        "sent_messages": len(sent2),
        "summary_placeholder": [str(x.get("content", ""))[:120] for x in sent2
                                if "loom:summary" in str(x.get("content", ""))],
        "tools": [t.get("name") for t in m2.calls[0].tools],
    }
    # 3 single-prompt stuffing: no compaction possible
    journal3 = CoreJournal()
    mw3 = SummarizationMiddleware(journal=journal3)
    m3 = ScriptedModel(["done"])
    agent3 = simple_agent(model=m3, budget=Budget(steps=4), journal=journal3, middleware=[mw3])
    await agent3.run("HISTORY " + "y" * 200_000 + "\nQuestion: ?")
    out["summarization_stuffed"] = {
        "compaction_events": [e for e in journal3.events if e.get("kind") == "history_compacted"],
        "sent_messages": len(m3.calls[0].messages),
        "sent_chars": sum(len(str(x.get("content", ""))) for x in m3.calls[0].messages),
    }
    # 4 disk cap
    import tempfile
    disk = DiskFileSystem(tempfile.mkdtemp())
    try:
        disk.write(".loom/memory.md", "z" * 460_000)
        out["disk_cap"] = {"write_460k": "accepted"}
    except ValueError as exc:
        out["disk_cap"] = {"write_460k": f"ValueError: {exc}"}
    # 5 BM25 + f1
    from common import BM25, token_f1
    bm = BM25(["the cat Mochi sleeps", "stock market fell today", "Mochi the cat eats fish"])
    out["bm25_top1_for_mochi_cat"] = bm.topk("cat Mochi", k=1)
    out["f1_exact"] = token_f1("Mochi", "Mochi")
    out["f1_wrong"] = token_f1("Rex", "Mochi")
    return out


async def online() -> dict:
    from common import judge, make_model
    from loom.core.model import ModelRequest

    model = make_model(stream=False)
    out = {}
    # 7 usage probe
    tin = tout = text = 0
    txt = ""
    async for e in model.complete(ModelRequest(
            [{"role": "user", "content": "Reply with the single word: pong"}], [])):
        if e.kind == "text":
            txt += e.text or ""
        tin += e.input_tokens or 0
        tout += e.output_tokens or 0
    out["usage_probe"] = {"text": txt.strip()[:40], "tokens_in": tin, "tokens_out": tout}
    # 6 judge mutation pair
    good = await judge(model, "What is the cat's name?", "Mochi", "The cat is named Mochi.")
    bad = await judge(model, "What is the cat's name?", "Mochi", "The cat is named Rex.")
    out["judge_mutation"] = {"correct_answer": good, "wrong_answer": bad}
    out["online_tokens"] = tin + tout + good["tokens_in"] + good["tokens_out"] \
        + bad["tokens_in"] + bad["tokens_out"]
    return out


if __name__ == "__main__":
    result = {"offline": asyncio.run(offline())}
    if "--online" in sys.argv:
        result["online"] = asyncio.run(online())
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
