#!/usr/bin/env python3
"""Run matched A8W8 per-channel/per-group TTK cases and report acceptance.

For equal output work, achieved speedup is pc_us / pg_us. The requirement is
speedup >= factor * (per-channel input bytes / per-group input bytes), where
factor is 0.7 for G < 256 and 0.9 otherwise. Input bytes use the CSV storage
shapes and exclude output/workspace. Per-channel uses this repository's
existing operator path: 1-D UINT64 scale, no group_size, INT32 fused bias.
The per-group path uses its FP16 fused bias. Both runs use the same board,
seed, TTK mode and requested execution count.
"""

from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime
import getpass
import json
import math
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run_x2_pergroup_ttk_batch.py"
CASES = HERE / "ttk_kernel_quant_batch_matmul_v3_x2_pergroup_st.csv"
FIELDS = ("testcase_name", "baseline_name", "pergroup_status", "perchannel_status",
          "pergroup_us", "perchannel_us", "pergroup_input_bytes", "perchannel_input_bytes",
          "input_byte_ratio", "required_speedup", "actual_speedup", "max_pergroup_us",
          "margin", "verdict", "detail")
DTYPE_BYTES = {"int8": 1, "uint64": 8, "int32": 4, "float16": 2}


def literal(value: str):
    return ast.literal_eval(value)


def selected_rows(path: Path, requested: list[str] | None):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames
        rows = [row for row in reader if row["testcase_name"].startswith("x2pg_perf_")]
    if not fieldnames or not rows:
        raise ValueError("no x2pg_perf_ rows in per-group CSV")
    if requested:
        known = {row["testcase_name"] for row in rows}
        if set(requested) - known:
            raise ValueError(f"unknown performance cases: {sorted(set(requested) - known)}")
        rows = [row for row in rows if row["testcase_name"] in requested]
    for row in rows:
        dtypes = literal(row["stc_input_dtypes"])
        shapes = literal(row["stc_inputs"])
        attrs = literal(row["other_compilation_params"])
        if (row["is_enabled"] != "1" or dtypes[:3] != ("int8", "int8", "uint64")
                or shapes[3] is not None or shapes[5] is not None
                or (shapes[4] is not None and dtypes[4] != "float16")
                or attrs.get("group_size", 0) & 0xffff == 0):
            raise ValueError(f"unsupported comparison case: {row['testcase_name']}")
    return fieldnames, rows


def baseline(row: dict[str, str]) -> dict[str, str]:
    out = row.copy()
    out["testcase_name"] = "pc_" + row["testcase_name"]
    for key in ("other_compilation_params", "other_runtime_params"):
        attrs = literal(out[key])
        attrs.pop("group_size", None)
        out[key] = repr(attrs)
    for key in ("stc_inputs", "stc_ori_inputs", "dyn_inputs", "dyn_ori_inputs"):
        shapes = list(literal(out[key]))
        shapes[2] = (literal(out["stc_ori_inputs"])[2][-1],) if key.startswith("stc") else (-1,)
        out[key] = repr(tuple(shapes))
    if literal(row["stc_inputs"])[4] is not None:
        for key in ("stc_input_dtypes", "dyn_input_dtypes"):
            dtypes = list(literal(out[key]))
            dtypes[4] = "int32"  # Existing per-channel fused-bias contract.
            out[key] = repr(tuple(dtypes))
    return out


def input_bytes(row: dict[str, str]) -> int:
    shapes = literal(row["stc_inputs"])
    dtypes = literal(row["stc_input_dtypes"])
    total = 0
    for index in (0, 1, 2, 4):
        shape = shapes[index]
        if shape is not None:
            total += math.prod(shape) * DTYPE_BYTES[dtypes[index]]
    return total


def read_summary(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {case["testcase_name"]: case for case in data["cases"]}


def measured_us(case: dict | None) -> float | None:
    if not case or case["status"] != "RUN_OK":
        return None
    try:
        value = float(case["cst_perf_us"])
        return value if math.isfinite(value) and value > 0 else None
    except (TypeError, ValueError):
        return None


def compare(row: dict[str, str], pc: dict | None, pg: dict | None) -> dict:
    name = row["testcase_name"]
    baseline_row = baseline(row)
    pc_bytes, pg_bytes = input_bytes(baseline_row), input_bytes(row)
    g = literal(row["other_compilation_params"])["group_size"] & 0xffff
    factor = 0.7 if g < 256 else 0.9
    required = factor * pc_bytes / pg_bytes
    pc_us, pg_us = measured_us(pc), measured_us(pg)
    result = {"testcase_name": name, "baseline_name": baseline_row["testcase_name"],
              "pergroup_status": pg["status"] if pg else "MISSING",
              "perchannel_status": pc["status"] if pc else "MISSING",
              "pergroup_us": pg_us, "perchannel_us": pc_us,
              "pergroup_input_bytes": pg_bytes, "perchannel_input_bytes": pc_bytes,
              "input_byte_ratio": round(pc_bytes / pg_bytes, 6),
              "required_speedup": round(required, 6), "actual_speedup": None,
              "max_pergroup_us": None, "margin": None, "verdict": "INCOMPLETE", "detail": ""}
    if pc_us is None or pg_us is None:
        result["detail"] = "both runs need RUN_OK and positive cst_perf_us"
    else:
        actual = pc_us / pg_us
        result.update(actual_speedup=round(actual, 6),
                      max_pergroup_us=round(pc_us / required, 6),
                      margin=round(actual / required, 6),
                      verdict="PASS" if actual >= required else "FAIL")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ttk-dir", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=CASES)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--user", required=True)
    parser.add_argument("--address", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--remote-dir", default="/home/mdc/matmul/ttk")
    parser.add_argument("--password", help="visible in process arguments; prefer prompt or environment")
    parser.add_argument("--password-env", default="TTK_OFFLINE_PASSWORD")
    parser.add_argument("--run", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--golden-mode", choices=("true", "false"), default="false")
    parser.add_argument("--case", action="append", help="one x2pg_perf_ case; repeat to select several")
    args = parser.parse_args()
    if not RUNNER.is_file():
        parser.error(f"batch runner missing: {RUNNER}")
    try:
        fieldnames, rows = selected_rows(args.csv, args.case)
    except ValueError as exc:
        parser.error(str(exc))
    password = args.password if args.password is not None else os.environ.get(args.password_env)
    if password is None:
        password = getpass.getpass("Offline device password: ")
    if not password or "\n" in password or "\r" in password:
        parser.error("password must be nonempty and single-line")
    output = (args.output_dir or Path.home() / "ttk_x2pg_compare" /
              f"{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}").expanduser().resolve()
    if output.exists():
        parser.error(f"output directory already exists: {output}")
    output.mkdir(parents=True, mode=0o700)
    os.chmod(output, 0o700)
    baseline_csv = output / "perchannel_cases.csv"
    with baseline_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(baseline(row) for row in rows)
    env = os.environ.copy()
    env[args.password_env] = password
    common = ["--ttk-dir", str(args.ttk_dir), "--user", args.user,
              "--address", args.address, "--port", str(args.port),
              "--remote-dir", args.remote_dir, "--run", str(args.run),
              "--seed", str(args.seed), "--golden-mode", args.golden_mode,
              "--password-env", args.password_env]
    # Run the matched baseline before per-group so a failed baseline is visible.
    for label, csv_path in (("perchannel", baseline_csv), ("pergroup", args.csv)):
        command = [sys.executable, str(RUNNER), *common, "--csv", str(csv_path),
                   "--output-dir", str(output / label)]
        command += [item for row in rows for item in
                    ("--case", ("pc_" if label == "perchannel" else "") + row["testcase_name"])]
        print(f"Running {label} ({len(rows)} cases)", flush=True)
        subprocess.run(command, env=env, check=False)
    pc_cases = read_summary(output / "perchannel" / "summary.json")
    pg_cases = read_summary(output / "pergroup" / "summary.json")
    comparisons = [compare(row, pc_cases.get("pc_" + row["testcase_name"]),
                           pg_cases.get(row["testcase_name"])) for row in rows]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(comparisons)
    counts = {status: sum(item["verdict"] == status for item in comparisons)
              for status in ("PASS", "FAIL", "INCOMPLETE")}
    conclusion = "FAIL" if counts["FAIL"] else "INCOMPLETE" if counts["INCOMPLETE"] else "PASS"
    report = {"conclusion": conclusion, "scope": "13 A8W8 performance cases only",
              "counts": counts, "failed_cases": [x["testcase_name"] for x in comparisons if x["verdict"] == "FAIL"],
              "incomplete_cases": [x["testcase_name"] for x in comparisons if x["verdict"] == "INCOMPLETE"],
              "worst_margin": min((x["margin"] for x in comparisons if x["margin"] is not None), default=None),
              "formula":
              "pc_us/pg_us >= (0.7 if G<256 else 0.9) * pc_input_bytes/pg_input_bytes",
              "input_bytes": "stc storage shapes of x1,x2,scale,bias; output/workspace excluded",
              "baseline": "existing per-channel operator path; UINT64 scale[N], INT32 bias[N]",
              "pergroup": "UINT64 scale[...,groups,N], FP16 bias[N]",
              "device": f"{args.address}:{args.port}", "run": args.run, "seed": args.seed,
              "golden_mode": args.golden_mode, "cases": comparisons}
    (output / "comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    lines = [f"# A8W8 per-group 性能验收：{conclusion}", "",
             f"PASS {counts['PASS']} / FAIL {counts['FAIL']} / INCOMPLETE {counts['INCOMPLETE']}", "",
             "判定：实测加速比 = per-channel 耗时 / per-group 耗时；要求 ≥ "
             "(G<256 时 0.7，否则 0.9) × per-channel 输入字节 / per-group 输入字节。", "",
             "| 用例 | per-channel μs | per-group μs | 目标加速比 | 实测加速比 | 结论 |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for item in comparisons:
        fmt = lambda value: "—" if value is None else f"{value:.6g}"
        lines.append(f"| {item['testcase_name']} | {fmt(item['perchannel_us'])} | "
                     f"{fmt(item['pergroup_us'])} | {fmt(item['required_speedup'])} | "
                     f"{fmt(item['actual_speedup'])} | {item['verdict']} |")
    lines += ["", "范围：仅现有 13 条 A8W8 性能用例；A8W4 无同格式 per-channel 基线。",
              "基线使用现有 per-channel 算子路径；其融合 bias 为 INT32，per-group 的为 FP16。",
              "若未启用 golden，此结论仅针对性能，不代表精度验收。", ""]
    (output / "conclusion.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"A8W8 performance acceptance: {conclusion} {counts}; report: {output / 'conclusion.md'}")
    return 0 if conclusion == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
