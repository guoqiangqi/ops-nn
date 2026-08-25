#!/usr/bin/env python3
"""Fail-closed audit and raw NPU/A100 pairing for ApplyCamePart3 results."""

import argparse
import ast
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path


EXPECTED_OUTPUTS = 4
GENERALIZATION_EXPECTED_ROWS = 1000
PRECISION_MINIMUM_ROWS = 100
PERFORMANCE_MINIMUM_ROWS = 200
CROSS_CHECK_RESULT_FIELDS = {
    "mare", "mere", "rmse", "small_err_cnt_target",
    "small_err_cnt_third", "small_err_ratio",
}


def rows(path, required=()):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        missing = sorted(set(required) - fields)
        if missing:
            raise ValueError(f"{path}: missing required CSV columns: {', '.join(missing)}")
        return list(reader)


def mapping(value):
    """Decode either JSON or the Python-literal dictionaries emitted by TTK."""
    if not value:
        return None
    for decoder in (json.loads, ast.literal_eval):
        try:
            decoded = decoder(value)
        except (json.JSONDecodeError, SyntaxError, ValueError, TypeError):
            continue
        if isinstance(decoded, dict):
            return decoded
    return None


def positive_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def duplicate_names(data):
    counts = Counter(row.get("testcase_name", "") for row in data)
    return sorted(name for name, count in counts.items() if not name or count != 1)


def cross_check_summary(cell):
    """Audit the release-binary cross_check records produced in DATA mode.

    DATA-only XPU runs intentionally have no ``device_us``.  A complete numeric
    ``result`` on each bin output is the durable evidence that third-party DATA
    reached the comparison; unavailable DATA produces GOLDEN_FAILURE metrics
    without ``result``.
    """
    metrics = mapping(cell)
    outputs = metrics.get("bin") if isinstance(metrics, dict) else None
    if not isinstance(outputs, dict):
        outputs = {}

    routed = real = passed = level_l1 = 0
    for metric in outputs.values():
        if not isinstance(metric, dict) or metric.get("standard") != "cross_check":
            continue
        routed += 1
        result = metric.get("result")
        if isinstance(result, dict) and CROSS_CHECK_RESULT_FIELDS <= set(result):
            real += 1
        if metric.get("pass") is True:
            passed += 1
        if metric.get("level") == "L1":
            level_l1 += 1
    return {
        "routed": routed,
        "real": real,
        "passed": passed,
        "level_l1": level_l1,
    }


def xpu_timing(cell, provider="torch"):
    metrics = mapping(cell)
    if not isinstance(metrics, dict):
        return None, "invalid_xpu_metrics"
    entry = metrics.get(provider)
    if not isinstance(entry, dict):
        return None, f"missing_{provider}_provider"
    if entry.get("status") != "PASS":
        return None, f"{provider}_status_{entry.get('status', 'MISSING')}"
    device_us = positive_float(entry.get("device_us"))
    if device_us is None:
        return None, f"invalid_{provider}_device_us"
    return device_us, None


def audit_generalization(path):
    required = {
        "testcase_name", "bin_compile_s", "perf_status", "precision_status",
        "memory_oob_status", "dyn_kernel_name", "cst_kernel_name", "bin_kernel_name",
    }
    data = rows(path, required)
    duplicates = duplicate_names(data)
    binary_failures = [row["testcase_name"] for row in data
                       if row["bin_compile_s"] != "BINARY_MATCH"]
    perf_failures = [row["testcase_name"] for row in data
                     if row["perf_status"] != "PASS"]
    precision_failures = [row["testcase_name"] for row in data
                          if row["precision_status"] != "PASS"]
    memory_failures = [row["testcase_name"] for row in data
                       if row["memory_oob_status"] != "PASS"]
    failures = sorted(set(binary_failures + perf_failures + precision_failures + memory_failures))

    def profile(row):
        remark = row.get("remark", "")
        if "profile=" not in remark:
            return "unclassified"
        return remark.split("profile=", 1)[1].split(";", 1)[0] or "unclassified"

    failed_rows = [row for row in data if row["testcase_name"] in set(precision_failures)]
    coverage_pass = len(data) == GENERALIZATION_EXPECTED_ROWS and len(data) == len({
        row["testcase_name"] for row in data
    })
    return {
        "rows": len(data),
        "expected_rows": GENERALIZATION_EXPECTED_ROWS,
        "coverage_pass": coverage_pass,
        "unique_names": len({row["testcase_name"] for row in data}),
        "duplicate_names": duplicates,
        "binary_match": Counter(row["bin_compile_s"] for row in data),
        "perf": Counter(row["perf_status"] for row in data),
        "dynamic_kernels": Counter(row["dyn_kernel_name"] for row in data),
        "const_kernels": Counter(row["cst_kernel_name"] for row in data),
        "binary_kernels": Counter(row["bin_kernel_name"] for row in data),
        "precision": Counter(row["precision_status"] for row in data),
        "memory_oob": Counter(row["memory_oob_status"] for row in data),
        "precision_failure_profiles": Counter(profile(row) for row in failed_rows),
        "binary_failed_cases": binary_failures,
        "perf_failed_cases": perf_failures,
        "precision_failed_cases": precision_failures,
        "memory_oob_failed_cases": memory_failures,
        "failed_cases": failures,
        "audit_pass": coverage_pass and not duplicates and not failures,
    }


def enabled_case_names(path):
    data = rows(path, {"testcase_name", "is_enabled"})
    return [row["testcase_name"] for row in data
            if row["testcase_name"] and int(row.get("is_enabled", "1")) == 1]


def audit_precision(path, cases_path=None, expected=None):
    required = {"testcase_name", "bin_compile_s", "precision_status", "precision_metrics"}
    data = rows(path, required)
    summaries = [cross_check_summary(row["precision_metrics"]) for row in data]
    data_rows = sum(summary["real"] == EXPECTED_OUTPUTS for summary in summaries)
    valid_rows = []
    for row, summary in zip(data, summaries):
        valid_rows.append(
            row["bin_compile_s"] == "BINARY_MATCH"
            and row["precision_status"] == "PASS"
            and summary == {
                "routed": EXPECTED_OUTPUTS,
                "real": EXPECTED_OUTPUTS,
                "passed": EXPECTED_OUTPUTS,
                "level_l1": EXPECTED_OUTPUTS,
            }
        )
    duplicates = duplicate_names(data)
    failed_cases = [row["testcase_name"] for row, valid in zip(data, valid_rows) if not valid]
    result_names = [row["testcase_name"] for row in data]
    selected_names = enabled_case_names(cases_path) if cases_path else None
    if selected_names is None:
        coverage_pass = len(data) >= PRECISION_MINIMUM_ROWS and not duplicates
    else:
        required_count = expected if expected is not None else len(selected_names)
        coverage_pass = (
            len(selected_names) == required_count
            and len(set(selected_names)) == required_count
            and len(data) == required_count
            and not duplicates
            and set(result_names) == set(selected_names)
        )
    return {
        "rows": len(data),
        "minimum_rows": PRECISION_MINIMUM_ROWS,
        "expected_rows": expected,
        "case_list_rows": len(selected_names) if selected_names is not None else None,
        "case_list_exact_match": (
            set(result_names) == set(selected_names) if selected_names is not None else None
        ),
        "coverage_pass": coverage_pass,
        "unique_names": len({row["testcase_name"] for row in data}),
        "duplicate_names": duplicates,
        "binary_match": Counter(row["bin_compile_s"] for row in data),
        "precision": Counter(row["precision_status"] for row in data),
        "cross_check_output_counts": Counter(summary["routed"] for summary in summaries),
        "cross_check_real_output_counts": Counter(summary["real"] for summary in summaries),
        "cross_check_pass_output_counts": Counter(summary["passed"] for summary in summaries),
        "cross_check_l1_output_counts": Counter(summary["level_l1"] for summary in summaries),
        "cross_check_data_rows": data_rows,
        "valid_rows": sum(valid_rows),
        "failed_cases": failed_cases,
        "audit_pass": coverage_pass and all(valid_rows),
    }


def audit_performance(path, pair_output):
    required = {
        "testcase_name", "bin_perf_us", "xpu_metrics", "bin_kernel_name",
        "bin_compile_s", "perf_status", "precision_status",
    }
    data = rows(path, required)
    duplicate_set = set(duplicate_names(data))
    fields = [
        "testcase_name", "npu_kernel_us", "a100_kernel_us", "raw_g_over_n",
        "bin_kernel_name", "bin_compile_s", "precision_status", "xpu_metrics",
    ]
    paired = []
    problem_reasons = {}
    for row in data:
        name = row["testcase_name"]
        reasons = []
        npu = positive_float(row["bin_perf_us"])
        gpu, xpu_problem = xpu_timing(row["xpu_metrics"])
        if name in duplicate_set:
            reasons.append("duplicate_or_empty_testcase_name")
        if row["bin_compile_s"] != "BINARY_MATCH":
            reasons.append("release_binary_not_matched")
        if row["perf_status"] != "PASS":
            reasons.append("npu_perf_status_not_pass")
        if row["precision_status"] != "PASS":
            reasons.append("precision_status_not_pass")
        if npu is None:
            reasons.append("invalid_npu_bin_perf_us")
        if xpu_problem:
            reasons.append(xpu_problem)
        if reasons:
            problem_reasons.setdefault(name, []).extend(reasons)
            continue
        paired.append({
            "testcase_name": name,
            "npu_kernel_us": npu,
            "a100_kernel_us": gpu,
            "raw_g_over_n": gpu / npu,
            "bin_kernel_name": row["bin_kernel_name"],
            "bin_compile_s": row["bin_compile_s"],
            "precision_status": row["precision_status"],
            "xpu_metrics": row["xpu_metrics"],
        })
    with Path(pair_output).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(paired)
    problem_reasons = {
        name: sorted(set(reasons)) for name, reasons in problem_reasons.items()
    }
    ratios = sorted(row["raw_g_over_n"] for row in paired)
    coverage_pass = len(data) >= PERFORMANCE_MINIMUM_ROWS and not duplicate_set
    return {
        "rows": len(data),
        "minimum_rows": PERFORMANCE_MINIMUM_ROWS,
        "coverage_pass": coverage_pass,
        "unique_names": len({row["testcase_name"] for row in data}),
        "duplicate_names": sorted(duplicate_set),
        "paired": len(paired),
        "problems": sorted(problem_reasons),
        "problem_reasons": problem_reasons,
        "binary_match": Counter(row["bin_compile_s"] for row in data),
        "perf": Counter(row["perf_status"] for row in data),
        "precision": Counter(row["precision_status"] for row in data),
        "raw_g_over_n_min": ratios[0] if ratios else None,
        "raw_g_over_n_median": statistics.median(ratios) if ratios else None,
        "raw_g_over_n_max": ratios[-1] if ratios else None,
        "pair_output": str(pair_output),
        "bandwidth_folded": False,
        "audit_pass": coverage_pass and len(paired) == len(data),
    }


def serializable(value):
    if isinstance(value, Counter):
        return dict(value)
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("generalization", "precision", "performance"))
    parser.add_argument("result")
    parser.add_argument("--pair-output", default="performance_210_pairs.csv")
    parser.add_argument("--json-output")
    parser.add_argument("--cases")
    parser.add_argument("--expected", type=int)
    args = parser.parse_args()
    if args.kind == "generalization":
        report = audit_generalization(args.result)
    elif args.kind == "precision":
        report = audit_precision(args.result, args.cases, args.expected)
    else:
        report = audit_performance(args.result, args.pair_output)
    text = json.dumps(report, default=serializable, indent=2, ensure_ascii=False)
    print(text)
    if args.json_output:
        Path(args.json_output).write_text(text + "\n")
    if not report["audit_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
