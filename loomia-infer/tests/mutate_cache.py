"""Mutation harness: prove the KV gate actually detects broken cache concatenation.

Run: PYTHONPATH=src python3 -m tests.mutate_cache

It temporarily reverses the cached key order in KVCache.extend (breaking K/V pairing),
runs the targeted gate test expecting a non-zero exit, restores the original file in a
finally block, then runs the whole suite expecting zero. Exits non-zero if the mutation
survives or restoration fails, so a fake or permanently failing gate cannot pass.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "src" / "loomia_infer" / "cache.py"
ORIGINAL_LINE = "        return self._keys[layer], self._values[layer]"
MUTATED_LINE = "        return self._keys[layer][::-1], self._values[layer]"


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "unittest", *args],
        cwd=ROOT,
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )


def main() -> int:
    original = TARGET.read_text(encoding="utf-8")
    if original.count(ORIGINAL_LINE) != 1:
        print("FAIL: mutation anchor not found exactly once; harness is stale")
        return 2
    try:
        TARGET.write_text(original.replace(ORIGINAL_LINE, MUTATED_LINE), encoding="utf-8")
        mutated = run("tests.test_kv_gate")
        print("MUTATION applied: reversed cached key order in KVCache.extend")
        print(f"MUTATED gate exit={mutated.returncode} (expected non-zero)")
        tail = [line for line in mutated.stderr.strip().splitlines() if line][-4:]
        for line in tail:
            print(f"  {line}")
    finally:
        TARGET.write_text(original, encoding="utf-8")
    restored = TARGET.read_text(encoding="utf-8") == original
    print(f"RESTORED byte-identical: {restored}")
    green = run("discover", "-s", "tests", "-t", ".")
    print(f"RESTORED full suite exit={green.returncode} (expected 0)")
    for line in green.stderr.strip().splitlines()[-3:]:
        print(f"  {line}")
    killed = mutated.returncode != 0
    print(f"VERDICT: mutation_killed={killed} restored={restored} suite_green={green.returncode == 0}")
    return 0 if killed and restored and green.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())