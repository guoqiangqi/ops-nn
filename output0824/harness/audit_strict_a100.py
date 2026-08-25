#!/usr/bin/env python3
"""Static fail-closed audit for the strict A100 cross-check route."""

import argparse
import ast
import json
from pathlib import Path

from audit_a100_closure import config_checks, strict_plugin_checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--json-output", type=Path, required=True)
    args = parser.parse_args()

    source = args.plugin.read_text(encoding="utf-8")
    tree = ast.parse(source)
    spec = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "ApplyCamePart3TestSpec"
        ),
        None,
    )
    if spec is None:
        raise RuntimeError("ApplyCamePart3TestSpec class not found")
    required_contract = (
        'third_party = {"torch": ApplyCamePart3TorchBenchmark}',
        '"float32": {"standard": "cross_check", "level": "L1"}',
        '"float16": {"standard": "cross_check", "level": "L1"}',
        '"bfloat16": {"standard": "cross_check", "level": "L1"}',
    )
    missing = [item for item in required_contract if item not in source]
    if missing:
        raise RuntimeError(f"strict A100 TestSpec contract is incomplete: {missing}")

    report = {
        "status": "PASS",
        "plugin": str(args.plugin),
        "config": str(args.config),
        "strict_plugin": strict_plugin_checks(args.plugin),
        "endpoint": config_checks(args.config),
        "provider": "torch/cuda",
        "comparison": "cross_check/L1",
        "dtypes": ["float32", "float16", "bfloat16"],
        "eager_fallback": False,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    args.json_output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
