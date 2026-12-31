"""Command-line runner for deterministic local Eval reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .adapters import LocalCheckpointAdapter, OpenAICompatibleAdapter
from .gate import GatePolicy, check_gate
from .reports import build_report, write_reports
from .scorers import score_all
from .tasks import TaskSet


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run local loomia-eval scorers")
    parser.add_argument("--tasks", required=True, type=Path)
    parser.add_argument("--expected-sha256")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--endpoint")
    parser.add_argument("--model", default="unknown")
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config-json", default="{}")
    parser.add_argument("--timestamp")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--required-metric", action="append", default=[])
    parser.add_argument("--tolerance", action="append", default=[], metavar="METRIC=VALUE")
    parser.add_argument("--json-out", required=True, type=Path)
    parser.add_argument("--markdown-out", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = json.loads(args.config_json)
        if not isinstance(config, dict):
            raise ValueError("--config-json must be an object")
        task_set = TaskSet.load(args.tasks, expected_sha256=args.expected_sha256)
        if args.checkpoint is not None:
            adapter = LocalCheckpointAdapter(args.checkpoint)
        else:
            adapter = OpenAICompatibleAdapter(
                args.endpoint,
                model=args.model,
                allow_network=args.allow_network,
            )
        results = score_all(task_set.tasks, adapter, seed=args.seed)
        report = build_report(
            task_set,
            adapter,
            results,
            seed=args.seed,
            config=config,
            timestamp=args.timestamp,
            baseline=args.baseline,
        )
        if args.baseline is not None:
            tolerances = _parse_tolerances(args.tolerance)
            gate = check_gate(
                report,
                args.baseline,
                GatePolicy(tuple(args.required_metric), tolerances),
            )
            report["gate"] = gate.to_dict()
        write_reports(report, json_path=args.json_out, markdown_path=args.markdown_out)
    except (ValueError, OSError) as exc:
        print(f"loomia-eval: {exc}", file=sys.stderr)
        return 2
    if "gate" in report and not report["gate"]["passed"]:
        return 1
    return 0


def _parse_tolerances(values: list[str]) -> dict[str, float]:
    result: dict[str, float] = {}
    for value in values:
        metric, separator, tolerance = value.partition("=")
        if not separator or not metric:
            raise ValueError("--tolerance must use METRIC=VALUE")
        result[metric] = float(tolerance)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
