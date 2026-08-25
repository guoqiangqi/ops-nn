#!/usr/bin/env python3
"""Create a TTK case file that loads the archived inputs instead of RNG data."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected", type=int, default=108)
    args = parser.parse_args()

    with args.source.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if len(rows) != args.expected:
        raise RuntimeError(f"source case count is {len(rows)}, expected {args.expected}")
    if "manual_input_binaries" not in fieldnames:
        fieldnames.append("manual_input_binaries")

    archive_root = args.archive.resolve()
    repo_root = args.output.resolve().parents[2]
    seen = set()
    for row in rows:
        name = row["testcase_name"]
        if name in seen:
            raise RuntimeError(f"duplicate testcase_name: {name}")
        seen.add(name)
        meta_path = archive_root / "cases" / name / "meta.json"
        if not meta_path.is_file():
            raise RuntimeError(f"missing archive metadata: {meta_path}")
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if metadata.get("testcase_name") != name or metadata.get("capture_status") != "PASS":
            raise RuntimeError(f"archive metadata is not reusable: {name}")
        records = metadata.get("inputs") or []
        if len(records) != 7:
            raise RuntimeError(f"archived input count is not 7: {name}")
        paths = []
        for record in records:
            if record.get("is_none"):
                paths.append(None)
                continue
            absolute = archive_root / record["path"]
            if not absolute.is_file():
                raise RuntimeError(f"missing archived input: {absolute}")
            try:
                path = absolute.relative_to(repo_root)
            except ValueError:
                path = absolute
            paths.append(str(path))
        row["manual_input_binaries"] = repr(tuple(paths))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} frozen cases to {args.output}")


if __name__ == "__main__":
    main()
