#!/usr/bin/env python3
"""Extract 20 GroupedQuantMaxV2 kernel durations from msprof CSV exports."""

import argparse
import csv
import json
from pathlib import Path


NAME_COLUMNS = ("OP Name", "Op Name", "OpName", "Task Name", "Name")
DURATION_COLUMNS = ("Duration(us)", "Duration (us)", "Duration", "Task Duration(us)")


def first_present(row, candidates):
    for key in candidates:
        if key in row:
            return row[key]
    return None


def collect(profile_dir):
    matches = []
    for path in profile_dir.rglob("*.csv"):
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    name = first_present(row, NAME_COLUMNS)
                    duration = first_present(row, DURATION_COLUMNS)
                    if name and duration and "grouped_quant_max_v2" in name.lower():
                        matches.append((float(duration), str(path)))
        except (UnicodeError, ValueError, OSError):
            continue
    return matches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    matches = collect(args.profile_dir)
    if len(matches) != 20:
        raise SystemExit(f"Expected exactly 20 V2 kernel rows, found {len(matches)}. "
                         "Inspect msprof CSV schema/filters before reporting a mean.")
    values = [value for value, _ in matches]
    best10 = sorted(values)[:10]
    report = {"source": str(args.profile_dir), "calls": 20,
              "durations_us": values, "best10_mean_us": sum(best10) / 10,
              "csv_files": sorted({path for _, path in matches})}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
