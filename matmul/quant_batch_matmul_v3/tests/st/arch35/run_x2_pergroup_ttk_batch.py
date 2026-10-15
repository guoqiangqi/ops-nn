#!/usr/bin/env python3
"""Run X2 per-group and matched per-channel TTK cases and capture results.

Golden comparison is opt-in. With --golden-mode=true, RUN_OK requires an
explicit TTK precision PASS and a non-suppressed CST_GOLD result. With the
default --golden-mode=false, RUN_OK confirms execution and timing only.
--capture-tensors collects per-group board input/output for separate NumPy comparison;
its RUN_OK confirms execution and captured tensors, not numerical accuracy.
pc_ cases are per-channel timing baselines and are not tensor-captured.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import getpass
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


CSV_NAME = "ttk_kernel_quant_batch_matmul_v3_x2_pergroup_st.csv"
CASE_NAME = re.compile(r"[A-Za-z0-9_.-]+\Z")
HOST_NAME = re.compile(r"[A-Za-z0-9.-]+\Z")
FAILURE = re.compile(r"(?:^|[_\W])(FAIL(?:URE|ED)?|ERROR|TIMEOUT|EXCEPTION)(?:$|[_\W])", re.I)
SUMMARY_FIELDS = (
    "testcase_name", "status", "return_code", "wall_seconds", "result_rows",
    "cst_perf_us", "perf_status", "precision_status", "cst_gold", "ttk_status", "ttk_metrics",
    "result_csv", "log_file", "dump_files", "detail",
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ttk-dir", type=Path, required=True, help="directory containing the real TTK run.sh")
    parser.add_argument("--csv", type=Path, default=Path(__file__).with_name(CSV_NAME))
    parser.add_argument("--output-dir", type=Path, help="new results directory; default ~/ttk_x2pg_runs/<time>-<pid>")
    parser.add_argument("--user", required=True, help="offline device SSH user, for example root")
    parser.add_argument("--address", required=True, help="offline device IP address or hostname")
    parser.add_argument("--port", type=int, required=True, help="offline device SSH port")
    parser.add_argument("--password", help="offline device password; visible in the launcher process arguments")
    parser.add_argument("--password-env", default="TTK_OFFLINE_PASSWORD",
                        help="environment variable holding the password if --password is omitted")
    parser.add_argument("--remote-dir", default="/home/mdc/matmul/ttk")
    parser.add_argument("--run", type=int, default=1, help="TTK executions per case (default: 1)")
    parser.add_argument("--seed", type=int, default=1,
                        help="positive TTK input random seed for reproducible comparisons (default: 1)")
    parser.add_argument("--pmu", choices=("0", "1", "2"),
                        help="optional TTK PMU collection; changes the profiling conditions")
    parser.add_argument("--reuse-hbm", action="store_true",
                        help="reuse HBM between TTK executions to measure a different cache scenario")
    parser.add_argument("--proc-timeout", type=int, default=0,
                        help="TTK per-case subprocess timeout in seconds (default: 0, disabled)")
    parser.add_argument("--golden-mode", choices=("false", "true"), default="false",
                        help="enable comparison with TTK's registered golden (currently fails for multiple groups)")
    parser.add_argument("--capture-tensors", action="store_true",
                        help="run without TTK golden and save TTK input/output NPY dumps for offline comparison")
    parser.add_argument("--case", action="append", help="optional case name; omit to run all enabled CSV rows")
    parser.add_argument("--stop-on-failure", action="store_true")
    args = parser.parse_args()
    args.ttk_dir = args.ttk_dir.expanduser().resolve()
    args.csv = args.csv.expanduser().resolve()
    if not (args.ttk_dir / "run.sh").is_file():
        parser.error(f"TTK run.sh is missing under {args.ttk_dir}")
    if not args.csv.is_file():
        parser.error(f"test CSV is missing: {args.csv}")
    if not CASE_NAME.fullmatch(args.user):
        parser.error("--user may contain only letters, digits, _, ., or -")
    if not HOST_NAME.fullmatch(args.address):
        parser.error("--address must be an IP address or simple hostname")
    if not 1 <= args.port <= 65535 or args.run < 1 or args.seed < 1 or args.proc_timeout < 0:
        parser.error("--port must be 1..65535, --run and --seed positive, --proc-timeout nonnegative")
    if args.capture_tensors and args.golden_mode != "false":
        parser.error("--capture-tensors requires --golden-mode=false; TTK's built-in golden cannot handle multiple groups")
    if not args.remote_dir.startswith("/") or any(c in args.remote_dir for c in "\r\n@"):
        parser.error("--remote-dir must be an absolute device path")
    return args


def load_cases(path: Path, requested: list[str] | None) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(not row.get("testcase_name") for row in rows):
        raise ValueError("CSV has no valid testcase_name rows")
    names = [row["testcase_name"] for row in rows]
    if len(names) != len(set(names)) or any(not CASE_NAME.fullmatch(name) for name in names):
        raise ValueError("CSV has duplicate or unsafe case names")
    if requested:
        unknown = set(requested) - set(names)
        if unknown:
            raise ValueError(f"unknown cases: {', '.join(sorted(unknown))}")
        selected = set(requested)
        return [name for name in names if name in selected]
    disabled = [row["testcase_name"] for row in rows if row.get("is_enabled", "1") != "1"]
    if disabled:
        raise ValueError(f"CSV contains disabled cases; cannot run all: {', '.join(disabled)}")
    return names


def read_result(path: Path, password: str) -> tuple[int, dict[str, str], str]:
    fields = {name: "" for name in ("cst_perf_us", "perf_status", "precision_status",
                                    "cst_gold", "ttk_status", "ttk_metrics")}
    if not path.is_file() or path.stat().st_size == 0:
        return 0, fields, "result CSV is absent or empty"
    try:
        with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
            rows = list(csv.DictReader(handle))
    except csv.Error as exc:
        return 0, fields, f"cannot parse result CSV: {exc}"
    if not rows:
        return 0, fields, "result CSV has no data rows"
    status_values: list[str] = []
    metrics: dict[str, str] = {}
    named_values: dict[str, list[str]] = {name: [] for name in
                                           ("cst_perf_us", "perf_status", "precision_status", "cst_gold")}
    for row in rows:
        for key, raw in row.items():
            value = str(raw or "").replace(password, "[REDACTED]")
            lower = (key or "").lower()
            if lower in named_values and value and value not in named_values[lower]:
                named_values[lower].append(value)
            if any(tag in lower for tag in ("status", "result", "state")):
                if value and value not in status_values:
                    status_values.append(value)
            if (any(tag in lower for tag in ("perf", "latency", "time", "duration"))
                    and "status" not in lower and value):
                metrics[key] = value
    for name, values in named_values.items():
        fields[name] = "; ".join(values)
    fields["ttk_status"] = "; ".join(status_values)
    fields["ttk_metrics"] = json.dumps(metrics, ensure_ascii=False)
    return len(rows), fields, ""


def has_timing(row: dict[str, object]) -> bool:
    try:
        return math.isfinite(float(row["cst_perf_us"]))
    except (TypeError, ValueError):
        return False


def npy_snapshot(root: Path) -> dict[Path, tuple[int, int, int]]:
    """Track local TTK dumps even when it overwrites an existing filename."""
    files = {}
    for path in root.rglob("*.npy"):
        try:
            stat = path.stat()
        except OSError:
            continue
        if path.is_file():
            files[path] = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
    return files


def save_new_dumps(root: Path, before: dict[Path, tuple[int, int, int]], case_dir: Path) -> list[str]:
    changed = [path for path, state in npy_snapshot(root).items() if before.get(path) != state]
    saved = []
    for path in sorted(changed):
        target = case_dir / "dump" / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        saved.append(str(target))
    return saved


def write_summary(directory: Path, results: list[dict[str, object]], selected: int,
                  golden_mode: str, capture_tensors: bool) -> None:
    csv_path = directory / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(results)
    counts = {status: sum(row["status"] == status for row in results)
              for status in ("RUN_OK", "TTK_FAILED", "GOLDEN_ERROR", "NO_RESULT", "NO_TIMING",
                             "NO_PRECISION", "NO_DUMP", "INTERRUPTED")}
    payload = {
        "selected": selected,
        "completed": len(results),
        "counts": counts,
        "golden_mode": golden_mode,
        "capture_tensors": capture_tensors,
        "precision_check_requested": golden_mode == "true",
        "precision_reported_cases": sum(bool(row["precision_status"]) for row in results),
        "timed_cases": sum(has_timing(row) for row in results),
        "total_wall_seconds": round(sum(float(row["wall_seconds"]) for row in results), 3),
        "cases": results,
    }
    (directory / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")


def main() -> int:
    args = arguments()
    try:
        names = load_cases(args.csv, args.case)
    except ValueError as exc:
        print(f"Invalid test CSV: {exc}", file=sys.stderr)
        return 2
    password = args.password if args.password is not None else os.environ.get(args.password_env)
    if password is None:
        password = getpass.getpass("Offline device password: ")
    if not password or "\n" in password or "\r" in password:
        print("Password must be nonempty and single-line", file=sys.stderr)
        return 2
    output_dir = (args.output_dir.expanduser().resolve() if args.output_dir else
                  Path.home() / "ttk_x2pg_runs" / f"{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}")
    if output_dir.exists():
        print(f"Output directory already exists: {output_dir}", file=sys.stderr)
        return 2
    if args.capture_tensors and (output_dir == args.ttk_dir or args.ttk_dir in output_dir.parents):
        print("Capture output directory must be outside the TTK directory", file=sys.stderr)
        return 2
    output_dir.mkdir(parents=True, mode=0o700)
    os.chmod(output_dir, 0o700)
    env = os.environ.copy()
    env.pop(args.password_env, None)
    env.update({
        "ASCEND_GLOBAL_LOG_LEVEL": "3",
        "ASCEND_MODULE_LOG_LEVEL": "OP=0",
        "ASCEND_SLOG_PRINT_TO_STDOUT": "1",
    })
    offline = f"{args.user}:{password}@{args.address}:{args.port}{args.remote_dir}"
    results: list[dict[str, object]] = []
    print(f"Running {len(names)} cases from {args.csv}; golden mode: {args.golden_mode}", flush=True)
    for index, name in enumerate(names, 1):
        capture_case = args.capture_tensors and not name.startswith("pc_")
        case_dir = output_dir / f"{index:03d}_{name}"
        case_dir.mkdir(mode=0o700)
        result_csv = case_dir / "result.csv"
        log_file = case_dir / "run.log"
        dumps_before = npy_snapshot(args.ttk_dir) if capture_case else {}
        command = [
            "bash", "./run.sh", str(args.csv), str(result_csv),
            f"--offline={offline}", "--device_print_level=2", "--no-memory-check",
            "-d=false", "-s=false", "-c=true",
            "--task-prof=true",
            f"--run={args.run}", f"--seed={args.seed}",
            f"--golden-mode={args.golden_mode}", f"-t={name}",
        ]
        if capture_case:
            command.extend(("--dump=in,out", "--dump-format=npy"))
        if args.pmu is not None:
            command.append(f"--pmu={args.pmu}")
        if args.reuse_hbm:
            command.append("--reuse-hbm")
        if args.proc_timeout:
            command.append(f"--proc-timeout={args.proc_timeout}")
        print(f"[{index}/{len(names)}] {name}", flush=True)
        started = time.monotonic()
        interrupted = False
        log_failure = False
        log_precision = ""
        log_gold = ""
        golden_error = False
        return_code = -1
        try:
            with log_file.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command, cwd=args.ttk_dir, env=env, stdin=subprocess.DEVNULL,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, encoding="utf-8", errors="replace", bufsize=1)
                try:
                    assert process.stdout is not None
                    for line in process.stdout:
                        safe_line = line.replace(password, "[REDACTED]")
                        log.write(safe_line)
                        if "CST_" in safe_line and FAILURE.search(safe_line):
                            log_failure = True
                        precision_match = re.search(r"\bPRECISION_STATUS:\s*(\S+)", safe_line)
                        gold_match = re.search(r"\bCST_GOLD:\s*(\S+)", safe_line)
                        if precision_match:
                            log_precision = precision_match.group(1)
                        if gold_match:
                            log_gold = gold_match.group(1)
                        if "Golden generation failure:" in safe_line:
                            golden_error = True
                    return_code = process.wait()
                except KeyboardInterrupt:
                    interrupted = True
                    process.terminate()
                    try:
                        return_code = process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        return_code = process.wait()
                    log.write("\nInterrupted by user\n")
        except OSError as exc:
            log_file.write_text(f"TTK launcher error: {exc}\n", encoding="utf-8")
        row_count, result_fields, detail = read_result(result_csv, password)
        if not result_fields["precision_status"]:
            result_fields["precision_status"] = log_precision
        if not result_fields["cst_gold"]:
            result_fields["cst_gold"] = log_gold
        dump_files = save_new_dumps(args.ttk_dir, dumps_before, case_dir) if capture_case else []
        precision = result_fields["precision_status"].strip().upper()
        gold = result_fields["cst_gold"].strip().upper()
        if interrupted:
            status = "INTERRUPTED"
        elif golden_error or gold == "GOLDEN_FAILURE":
            status = "GOLDEN_ERROR"
            detail = "TTK golden generation failed; NPU accuracy was not compared"
        elif (return_code != 0 or log_failure or FAILURE.search(result_fields["ttk_status"])
              or FAILURE.search(precision) or FAILURE.search(gold)):
            status = "TTK_FAILED"
        elif detail:
            status = "NO_RESULT"
        elif capture_case and not dump_files:
            status = "NO_DUMP"
            detail = "TTK produced no new input/output NPY dumps under --ttk-dir"
        elif not capture_case and not has_timing(result_fields):
            status = "NO_TIMING"
            detail = "TTK result has no finite cst_perf_us"
        elif args.golden_mode == "true" and (
            precision not in ("PASS", "PASSED", "SUCC", "SUCCESS")
            or gold in ("", "SUPPRESSED", "NO_OUTPUT", "OFF", "UNKNOWN")
        ):
            status = "NO_PRECISION"
            detail = "TTK did not report a confirmed, non-suppressed golden comparison"
        else:
            status = "RUN_OK"
        results.append({
            "testcase_name": name,
            "status": status,
            "return_code": return_code,
            "wall_seconds": round(time.monotonic() - started, 3),
            "result_rows": row_count,
            **result_fields,
            "result_csv": str(result_csv),
            "log_file": str(log_file),
            "dump_files": json.dumps(dump_files, ensure_ascii=False),
            "detail": detail,
        })
        write_summary(output_dir, results, len(names), args.golden_mode, args.capture_tensors)
        print(f"  {status}; wall={results[-1]['wall_seconds']}s; result_rows={row_count}", flush=True)
        if interrupted or (args.stop_on_failure and status != "RUN_OK"):
            break
    counts = {status: sum(row["status"] == status for row in results)
              for status in ("RUN_OK", "TTK_FAILED", "GOLDEN_ERROR", "NO_RESULT", "NO_TIMING",
                             "NO_PRECISION", "NO_DUMP", "INTERRUPTED")}
    print(f"Completed {len(results)}/{len(names)}: {counts}; summary: {output_dir / 'summary.csv'}")
    if args.capture_tensors:
        print("Tensor dumps were captured; RUN_OK does not verify numerical accuracy. Run offline comparison next.")
    elif args.golden_mode == "false":
        print("Golden was disabled: RUN_OK does not verify numerical accuracy.")
    return 0 if len(results) == len(names) and counts["RUN_OK"] == len(names) else 1


if __name__ == "__main__":
    raise SystemExit(main())
