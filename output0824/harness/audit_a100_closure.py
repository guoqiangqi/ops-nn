#!/usr/bin/env python3
"""Fail-closed preflight for the ApplyCamePart3 A100 performance closure."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path


def csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return [row for row in csv.DictReader(stream) if row.get("testcase_name")
                and int(row.get("is_enabled", "1")) == 1]


def digest_files(files):
    digest = hashlib.sha256()
    total = 0
    for path in files:
        payload = path.read_bytes()
        digest.update(path.name.encode())
        digest.update(len(payload).to_bytes(8, "little"))
        digest.update(payload)
        total += len(payload)
    return digest.hexdigest(), total


def strict_plugin_checks(path: Path):
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    compile_calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "compile":
            compile_calls.append(node)
    if len(compile_calls) != 1:
        raise RuntimeError(f"strict plugin must contain exactly one torch.compile call, got {len(compile_calls)}")
    keywords = {item.arg: item.value for item in compile_calls[0].keywords if item.arg}
    if not isinstance(keywords.get("fullgraph"), ast.Constant) or keywords["fullgraph"].value is not True:
        raise RuntimeError("torch.compile must set literal fullgraph=True")
    if not isinstance(keywords.get("dynamic"), ast.Constant) or keywords["dynamic"].value is not True:
        raise RuntimeError("torch.compile must set literal dynamic=True")
    backend = keywords.get("backend")
    if not isinstance(backend, ast.Constant) or backend.value != "inductor":
        raise RuntimeError("torch.compile must set backend='inductor'")
    required = (
        "torch._dynamo.config.suppress_errors = False",
        "if not torch._dynamo.is_compiling()",
        "requires torch.compile(fullgraph=True)",
    )
    missing = [text for text in required if text not in source]
    if missing:
        raise RuntimeError(f"strict plugin is missing fail-closed guards: {missing}")
    benchmark = next((node for node in tree.body if isinstance(node, ast.ClassDef)
                      and node.name == "ApplyCamePart3TorchBenchmark"), None)
    if benchmark is None:
        raise RuntimeError("ApplyCamePart3TorchBenchmark class not found")
    if any(isinstance(node, (ast.Try, ast.TryStar)) for node in ast.walk(benchmark)):
        raise RuntimeError("strict benchmark must not catch compile/execution errors")
    return {"compile_calls": 1, "fullgraph": True, "dynamic": True, "backend": "inductor",
            "suppress_errors": False, "eager_guard": True, "try_blocks": 0}


def config_checks(path: Path):
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    endpoints = data.get("remote", {}).get("endpoints", [])
    if not endpoints:
        raise RuntimeError("at least one A100 endpoint is required")
    if len(endpoints) != len({(item.get("host"), item.get("port")) for item in endpoints}):
        raise RuntimeError("A100 endpoints must be unique")
    for endpoint in endpoints:
        if endpoint.get("host") not in ("127.0.0.1", "localhost"):
            raise RuntimeError("A100 endpoint must use the loopback SSH tunnel")
        if not isinstance(endpoint.get("port"), int) or endpoint["port"] <= 0:
            raise RuntimeError("A100 endpoint port is invalid")
    xpu = data.get("frameworks", {}).get("torch", {}).get("xpu", {})
    if xpu.get("torch_lib") != "cuda":
        raise RuntimeError("strict A100 endpoint must use frameworks.torch.xpu.torch_lib=cuda")
    if xpu.get("profiler") != "builtin":
        raise RuntimeError("strict A100 timing must use the builtin CUDA profiler")
    return endpoints


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--manual-data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected", type=int, default=210)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    rows = csv_rows(args.csv)
    csv_names = [row["testcase_name"] for row in rows]
    if len(rows) != args.expected or len(set(csv_names)) != args.expected:
        raise RuntimeError(f"CSV enabled/unique count is not {args.expected}: {len(rows)}/{len(set(csv_names))}")
    seeds = {part.strip() for row in rows for part in row.get("remark", "").split(";")
             if part.strip().startswith("fullgen seed=")}
    if seeds != {"fullgen seed=20260821"}:
        raise RuntimeError(f"unexpected CSV seed provenance: {sorted(seeds)}")

    case_dirs = {path.name: path for path in args.manual_data.iterdir() if path.is_dir()}
    with args.manifest.open(newline="", encoding="utf-8") as stream:
        manifest_rows = list(csv.DictReader(stream))
    manifest = {row["testcase_name"]: row for row in manifest_rows}
    expected_names = set(csv_names)
    if set(case_dirs) != expected_names or set(manifest) != expected_names:
        raise RuntimeError(
            f"name mismatch: csv={len(expected_names)} dirs={len(case_dirs)} manifest={len(manifest)}; "
            f"missing_dirs={sorted(expected_names - set(case_dirs))[:3]} "
            f"missing_manifest={sorted(expected_names - set(manifest))[:3]}")
    if len(manifest_rows) != args.expected:
        raise RuntimeError("manifest contains duplicate names")

    total_input_bytes = 0
    input_file_histogram = {}
    for name in csv_names:
        case_dir = case_dirs[name]
        inputs = sorted(case_dir.glob("input_*")) + sorted(case_dir.glob("scalar_*"))
        goldens = sorted(case_dir.glob("golden_*"))
        unexpected = [path.name for path in case_dir.iterdir()
                      if path.is_file() and path not in inputs and path not in goldens]
        if unexpected:
            raise RuntimeError(f"{name}: unexpected manual-data files {unexpected}")
        actual_sha, actual_bytes = digest_files(inputs)
        row = manifest[name]
        if actual_sha != row["input_sha256"] or actual_bytes != int(row["input_bytes"]):
            raise RuntimeError(f"{name}: input bytes differ from manifest")
        if len(inputs) != int(row["input_files"]):
            raise RuntimeError(f"{name}: input file count differs from manifest")
        golden_sha, golden_bytes = digest_files(goldens)
        if golden_sha != row["golden_sha256"] or golden_bytes != int(row["golden_bytes"]):
            raise RuntimeError(f"{name}: golden bytes differ from manifest")
        if len(goldens) != int(row["golden_files"]):
            raise RuntimeError(f"{name}: golden file count differs from manifest")
        total_input_bytes += actual_bytes
        input_file_histogram[str(len(inputs))] = input_file_histogram.get(str(len(inputs)), 0) + 1

    report = {
        "status": "PASS",
        "cases": len(csv_names),
        "unique_case_names": len(expected_names),
        "seed": 20260821,
        "manual_manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "total_input_bytes": total_input_bytes,
        "input_file_histogram": input_file_histogram,
        "strict_plugin": strict_plugin_checks(args.plugin),
        "endpoint": config_checks(args.config),
        "pairing": "same TTK replay request sends the loaded manual-data input to NPU and A100",
        "timing_field": "xpu_metrics.torch.device_us",
        "bandwidth_folded": False,
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json_output:
        args.json_output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
