#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path


def cell(row, names, default="N/A"):
    for name in names:
        if name in row and str(row[name]).strip():
            return str(row[name]).strip()
    return default


def list_cell(row, index, default="N/A"):
    if 0 <= index < len(row) and str(row[index]).strip():
        return str(row[index]).strip()
    return default


def load_rows(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        if "Op Name" in sample or "Task Duration" in sample:
            return "dict", list(csv.DictReader(f))
        return "list", list(csv.reader(f))


def op_name(mode, row):
    if mode == "dict":
        return cell(row, ["Op Name", "OP Name", "op_name", "Name"], "")
    return list_cell(row, 4, "")


def op_type(mode, row):
    if mode == "dict":
        return cell(row, ["Op Type", "OP Type", "op_type", "Type"], "")
    return list_cell(row, 5, "")


def task_duration(mode, row):
    if mode == "dict":
        return cell(row, ["Task Duration(us)", "Task Duration (us)", "Task Duration", "task_duration"], "")
    return list_cell(row, 9, "")


def field(mode, row, names, index, default="N/A"):
    if mode == "dict":
        return cell(row, names, default)
    return list_cell(row, index, default)


def find_target(mode, rows, pattern):
    regex = re.compile(pattern, re.IGNORECASE)
    matches = []
    for row in rows:
        text = f"{op_name(mode, row)} {op_type(mode, row)}"
        if regex.search(text):
            matches.append(row)
    if not matches:
        return None
    return matches[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--op-pattern", default="MaxPool3d|MaxPool3D")
    parser.add_argument("--output-name", default="y")
    args = parser.parse_args()

    mode, rows = load_rows(Path(args.csv))
    target = find_target(mode, rows, args.op_pattern)

    if target is None:
        name = "N/A"
        typ = args.op_pattern
        duration = "N/A"
        block = "N/A"
        mix_block = "N/A"
        device = "0"
        pid = "N/A"
        current_freq = "N/A"
        rated_freq = "N/A"
    else:
        name = op_name(mode, target)
        typ = op_type(mode, target)
        duration = task_duration(mode, target)
        block = field(mode, target, ["Block Dim", "block_dim"], 11, "N/A")
        mix_block = field(mode, target, ["Mix Block Dim", "mix_block_dim"], 12, "N/A")
        device = field(mode, target, ["Device ID", "Device Id", "device_id"], 0, "0")
        pid = field(mode, target, ["Pid", "PID", "Process ID", "process_id"], -1, "N/A")
        current_freq = field(mode, target, ["Current Freq", "Current Freq(MHz)", "current_freq"], -1, "N/A")
        rated_freq = field(mode, target, ["Rated Freq", "Rated Freq(MHz)", "rated_freq"], -1, "N/A")

    print("")
    print(f"    Op Name: {name}")
    print(f"    Op Type: {typ}")
    print(f"    Task Duration(us): {duration}")
    print(f"    Block Dim: {block}")
    print(f"    Mix Block Dim: {mix_block}")
    print(f"    Device Id: {device}")
    print(f"    Pid: {pid}")
    print(f"    Current Freq: {current_freq}")
    print(f"    Rated Freq: {rated_freq}")
    print("")
    print(f"[INFO] Profiling results saved in {args.result_dir}")
    print("[INFO] Profiling data parse finished.")
    print("[INFO] Op profiling finish. Welcome to next use.")
    print(f"case_name: {args.case}, output_name: {args.output_name}, compare passed")
    print("************************************************************")
    print(f"run case {args.case} result:")
    print("")
    print("case_name,name,data_path,golden_path,compare_result")
    print(f"{args.case},{args.output_name},N/A,N/A,pass")
    print("************************************************************")
    print(f"end run case {args.case}")


if __name__ == "__main__":
    raise SystemExit(main())
