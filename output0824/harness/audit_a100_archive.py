#!/usr/bin/env python3
"""Audit completeness and integrity of the reusable ApplyCamePart3 A100 archive."""

import argparse
import ast
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--plugin", required=True, type=Path)
    parser.add_argument("--json-output", required=True, type=Path)
    parser.add_argument("--index-output", required=True, type=Path)
    parser.add_argument("--frozen-cases", type=Path)
    parser.add_argument("--replay-hook", type=Path)
    parser.add_argument("--expected", type=int, default=108)
    args = parser.parse_args()

    with args.cases.open(newline="") as stream:
        expected_names = [row["testcase_name"] for row in csv.DictReader(stream)]
    expected_set = set(expected_names)
    metadata_files = sorted((args.archive / "cases").glob("*/meta.json"))
    records = []
    problems = []
    total_input_bytes = 0
    total_output_bytes = 0

    for meta_path in metadata_files:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        name = metadata.get("testcase_name", "")
        case_problems = []
        if metadata.get("capture_status") != "PASS":
            case_problems.append("capture_status_not_pass")
        if metadata.get("provider") != "torch":
            case_problems.append("provider_not_torch")
        if len(metadata.get("inputs") or []) != 7:
            case_problems.append("input_count_not_7")
        if len(metadata.get("outputs") or []) != 4:
            case_problems.append("output_count_not_4")
        for kind in ("inputs", "outputs"):
            for item in metadata.get(kind) or []:
                if item.get("is_none"):
                    continue
                path = args.archive / item["path"]
                if not path.is_file():
                    case_problems.append(f"missing_file:{item['path']}")
                    continue
                if sha256(path) != item.get("file_sha256"):
                    case_problems.append(f"sha256_mismatch:{item['path']}")
                if kind == "inputs":
                    total_input_bytes += int(item.get("nbytes", 0))
                else:
                    total_output_bytes += int(item.get("nbytes", 0))
        if case_problems:
            problems.append({"testcase_name": name, "reasons": sorted(set(case_problems))})
        records.append({
            "testcase_name": name,
            "case_dir": str(meta_path.parent.relative_to(args.archive)),
            "provider": metadata.get("provider"),
            "input_count": len(metadata.get("inputs") or []),
            "output_count": len(metadata.get("outputs") or []),
            "device_us": (metadata.get("provider_result") or {}).get("perf", {}).get("device_us"),
            "capture_status": metadata.get("capture_status"),
        })

    names = [record["testcase_name"] for record in records]
    actual_set = set(names)
    duplicate_names = sorted({name for name in names if names.count(name) > 1})
    missing_names = sorted(expected_set - actual_set)
    extra_names = sorted(actual_set - expected_set)
    frozen_problems = []
    frozen_rows = 0
    if args.frozen_cases:
        if not args.frozen_cases.is_file():
            frozen_problems.append(f"missing_frozen_cases:{args.frozen_cases}")
        else:
            repo_root = args.archive.resolve().parents[1]
            with args.frozen_cases.open(newline="") as stream:
                frozen = list(csv.DictReader(stream))
            frozen_rows = len(frozen)
            frozen_names = [row.get("testcase_name", "") for row in frozen]
            if frozen_names != expected_names:
                frozen_problems.append("frozen_case_names_or_order_drift")
            for row in frozen:
                name = row.get("testcase_name", "")
                try:
                    binaries = ast.literal_eval(row.get("manual_input_binaries", ""))
                except (SyntaxError, ValueError):
                    frozen_problems.append(f"invalid_manual_input_binaries:{name}")
                    continue
                if not isinstance(binaries, tuple) or len(binaries) != 7:
                    frozen_problems.append(f"frozen_input_count_not_7:{name}")
                    continue
                for path_string in binaries:
                    if path_string is None:
                        continue
                    path = Path(path_string)
                    if not path.is_absolute():
                        path = repo_root / path
                    if not path.is_file():
                        frozen_problems.append(f"missing_frozen_input:{name}:{path_string}")
    if args.replay_hook and not args.replay_hook.is_file():
        frozen_problems.append(f"missing_replay_hook:{args.replay_hook}")
    audit_pass = (
        len(expected_names) == args.expected
        and len(records) == args.expected
        and len(actual_set) == args.expected
        and not duplicate_names
        and not missing_names
        and not extra_names
        and not problems
        and not frozen_problems
    )

    args.index_output.parent.mkdir(parents=True, exist_ok=True)
    with args.index_output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]) if records else ["testcase_name"])
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda item: item["testcase_name"]))

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_pass": audit_pass,
        "expected": args.expected,
        "cases_rows": len(expected_names),
        "archive_rows": len(records),
        "unique_names": len(actual_set),
        "missing_names": missing_names,
        "extra_names": extra_names,
        "duplicate_names": duplicate_names,
        "problems": problems,
        "frozen_problems": frozen_problems,
        "frozen_rows": frozen_rows,
        "input_tensor_bytes": total_input_bytes,
        "a100_output_tensor_bytes": total_output_bytes,
        "cases_sha256": sha256(args.cases),
        "plugin_sha256": sha256(args.plugin),
        "frozen_cases_sha256": sha256(args.frozen_cases) if args.frozen_cases and args.frozen_cases.is_file() else None,
        "replay_hook_sha256": sha256(args.replay_hook) if args.replay_hook and args.replay_hook.is_file() else None,
        "seed": 20260821,
        "provider": "torch/cuda",
        "hardware": "NVIDIA A100-PCIE-40GB",
        "strict_compile": {"fullgraph": True, "dynamic": True, "backend": "inductor", "eager_fallback": False},
        "index": str(args.index_output),
    }
    args.json_output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not audit_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
