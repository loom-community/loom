"""Dataset loading/normalisation for LongMemEval-S and LoCoMo.

Normalised item:
  benchmark, question_id, qtype, question, answer, abstention,
  sessions: [{sid, date, text, turns:[{role, content}]}],
  evidence_sids: [sid,...]   (LongMemEval answer_session_ids;
                              LoCoMo sessions containing evidence dia_ids)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "ablation-v3" / "data"


def _lme_session_text(date: str, turns: list[dict]) -> str:
    lines = [f"Session date: {date}"]
    for t in turns:
        who = "User" if t.get("role") == "user" else "Assistant"
        lines.append(f"{who}: {t.get('content', '')}")
    return "\n".join(lines)


def _iter_json_array(path: Path):
    """Stream a top-level JSON array without materialising all items
    (277MB file on a 3.6GB box)."""
    text = path.read_text()
    dec = json.JSONDecoder()
    i = text.index("[") + 1
    n = len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n,":
            i += 1
        if i >= n or text[i] == "]":
            return
        obj, i = dec.raw_decode(text, i)
        yield obj


def load_longmemeval(path: Path | None = None, ids: set[str] | None = None) -> list[dict]:
    items = []
    for r in _iter_json_array(path or DATA_DIR / "longmemeval_s_cleaned.json"):
        if ids is not None and r["question_id"] not in ids:
            continue
        sessions = []
        for sid, date, turns in zip(
            r["haystack_session_ids"], r["haystack_dates"], r["haystack_sessions"]
        ):
            sessions.append({
                "sid": sid, "date": date,
                "text": _lme_session_text(date, turns),
                "turns": [{"role": t.get("role", "user"), "content": t.get("content", "")}
                          for t in turns],
            })
        items.append({
            "benchmark": "longmemeval",
            "question_id": r["question_id"],
            "qtype": r["question_type"],
            "question": r["question"],
            "answer": str(r["answer"]),
            "question_date": r.get("question_date", ""),
            "abstention": r["question_id"].endswith("_abs"),
            "sessions": sessions,
            "evidence_sids": list(r.get("answer_session_ids") or []),
        })
    return items


def longmemeval_index(path: Path | None = None) -> list[dict]:
    """Lightweight id/type scan for sampling (no session text built)."""
    return [{"question_id": r["question_id"], "qtype": r["question_type"],
             "abstention": r["question_id"].endswith("_abs")}
            for r in _iter_json_array(path or DATA_DIR / "longmemeval_s_cleaned.json")]


def load_locomo(path: Path | None = None) -> list[dict]:
    raw = json.loads((path or DATA_DIR / "locomo10.json").read_text())
    items = []
    for conv in raw:
        c = conv["conversation"]
        sess_nums = sorted(
            int(m.group(1)) for k in c for m in [re.fullmatch(r"session_(\d+)", k)] if m
        )
        sessions = []
        for n in sess_nums:
            date = c.get(f"session_{n}_date_time", "")
            turns, lines = [], [f"Session {n} date: {date}"]
            for t in c[f"session_{n}"]:
                speaker, text = t.get("speaker", ""), t.get("text", "")
                lines.append(f"{speaker}: {text}")
                role = "user" if speaker == c.get("speaker_a") else "assistant"
                turns.append({"role": role, "content": f"{speaker}: {text}"})
            sessions.append({"sid": f"session_{n}", "date": date,
                             "text": "\n".join(lines), "turns": turns})
        for qi, qa in enumerate(conv["qa"]):
            ev_sids = sorted({f"session_{m.group(1)}" for e in qa.get("evidence") or []
                              for m in [re.match(r"D(\d+):", str(e))] if m})
            items.append({
                "benchmark": "locomo",
                "question_id": f"{conv['sample_id']}#qa{qi}",
                "conv_id": conv["sample_id"],
                "qa_index": qi,
                "qtype": f"cat{qa['category']}",
                "category": qa["category"],
                "question": qa["question"],
                "answer": str(qa.get("answer", "")),
                "question_date": "",
                "abstention": qa["category"] == 5,
                "sessions": sessions,
                "evidence_sids": ev_sids,
                "evidence_dia": list(qa.get("evidence") or []),
            })
    return items


def history_text(item: dict, sessions: list[dict] | None = None) -> str:
    parts = []
    for i, s in enumerate(sessions if sessions is not None else item["sessions"], 1):
        parts.append(f"### Session {i}\n{s['text']}")
    return "\n\n".join(parts)


def question_prompt(item: dict, history: str | None) -> str:
    if item["benchmark"] == "longmemeval":
        head = ("Below is a chat history between a user and an assistant across many sessions. "
                "Answer the question based only on this history. Answer concisely.\n\n"
                f"Chat history:\n{history}\n\n" if history else
                "Answer the following question concisely.\n\n")
        date = f" (current date: {item['question_date']})" if item.get("question_date") else ""
        return f"{head}Question{date}: {item['question']}\nAnswer:"
    head = ("Below is a long conversation between two people across many sessions. "
            "Answer the question based only on this conversation. "
            "Answer concisely with a short phrase.\n\n"
            f"Conversation:\n{history}\n\n" if history else
            "Answer the following question concisely with a short phrase.\n\n")
    return f"{head}Question: {item['question']}\nAnswer:"
