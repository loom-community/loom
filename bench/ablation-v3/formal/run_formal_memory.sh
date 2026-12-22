#!/bin/bash
# Lane A formal driver: all 7 configs x (LongMemEval-S 60 + LoCoMo 200).
# Resume-safe (runner dedups run_id+benchmark+config+question_id).
# Token cap effectively unbounded (user cancelled token limits 2026-12-22;
# accounting retained). Disk floor enforced inside runner per config.
set -u
cd /data/disk/loom-ablation-v3 || exit 1
echo "driver start $(date -Is) pid=$$"
df -h /data/disk | tail -1
PYTHONPATH=src /data/disk/loom/.venv/bin/python bench/adapters/memory/formal_runner.py \
  --benchmarks longmemeval,locomo \
  --configs no-memory,raw-retrieval,full-history,filesystem,summarization,deep,summarization-llm \
  --run-id formal-20261222 \
  --out bench/ablation-v3/formal/memory-results.jsonl \
  --traces-dir bench/ablation-v3/formal/traces-memory \
  --token-cap 1000000000000
echo "runner exit=$? $(date -Is)"
python3 bench/adapters/memory/summarize.py \
  bench/ablation-v3/formal/memory-results.jsonl \
  --ledger bench/ablation-v3/formal/ledger-memory.json --cap 1000000000000
echo "driver done $(date -Is)"
