#!/usr/bin/env python3
"""Drop warmup rows and summarize measured QuantMaxV2 durations."""

import argparse
import csv
import json
from pathlib import Path


NAME_COLUMNS = ("OP Type", "Op Name")
DURATION_COLUMNS = ("Task Duration(us)",)


def first_present(row, candidates):
    for key in candidates:
        if key in row:
            return row[key]
    return None


def collect(profile_dir):
    matches = []
    for path in sorted(profile_dir.rglob("op_summary_*.csv")):
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    name = first_present(row, NAME_COLUMNS)
                    duration = first_present(row, DURATION_COLUMNS)
                    if name and duration and name.lower().replace("_", "") == "quantmaxv2":
                        matches.append((float(duration), str(path)))
        except (UnicodeError, ValueError, OSError):
            continue
    return matches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile_dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup-calls", type=int, default=10,
                        help="leading target-kernel rows to discard")
    parser.add_argument("--repeat", type=int, default=20,
                        help="measured target-kernel rows expected after warmup")
    args = parser.parse_args()
    if args.warmup_calls < 0 or args.repeat <= 0:
        parser.error("warmup-calls must be >= 0 and repeat must be > 0")
    if args.repeat < 10:
        parser.error("repeat must be >= 10 for the fastest-10 metric")
    matches = collect(args.profile_dir)
    expected = args.warmup_calls + args.repeat
    if len(matches) != expected:
        raise SystemExit(f"Expected {expected} V2 kernel rows ({args.warmup_calls} warmup + "
                         f"{args.repeat} measured), found {len(matches)}. "
                         "Inspect msprof CSV schema/filters before reporting a mean.")
    warmup_values = [value for value, _ in matches[:args.warmup_calls]]
    values = [value for value, _ in matches[args.warmup_calls:]]
    best10 = sorted(values)[:min(10, len(values))]
    report = {"source": str(args.profile_dir), "warmup_calls": args.warmup_calls,
              "warmup_durations_us": warmup_values, "calls": args.repeat,
              "durations_us": values, "best10_mean_us": sum(best10) / len(best10),
              "csv_files": sorted({path for _, path in matches})}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
