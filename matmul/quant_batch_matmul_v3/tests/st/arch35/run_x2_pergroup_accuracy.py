#!/usr/bin/env python3
"""Evaluate X2 per-group accuracy from a golden-enabled TTK run and optional NPY pairs.

The TTK summary comes from run_x2_pergroup_ttk_batch.py --golden-mode=true.
Optional JSON manifests supply numerical arrays for INT8 and graph acceptance:
[{"case": "name", "output": "/path/out.npy", "golden": "/path/ref.npy",
  "unclipped_reference": "/path/raw.npy"}]  # INT8 only
[{"case": "graph", "output": "/path/out.npy", "golden": "/path/ref.npy"}]
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "ttk_kernel_quant_batch_matmul_v3_x2_pergroup_st.csv"
PASS_WORDS = {"PASS", "PASSED", "SUCC", "SUCCESS"}
NO_GOLD = {"", "SUPPRESSED", "NO_OUTPUT", "OFF", "UNKNOWN"}
FP16_TOLERANCE = ((0.002, 0.002),)


def load_manifest(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError(f"{path}: manifest must be a JSON list")
    result = {}
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("case"), str) or item["case"] in result:
            raise ValueError(f"{path}: missing or duplicate case")
        resolved = item.copy()
        for key in ("output", "golden", "unclipped_reference"):
            if key in resolved:
                value = Path(resolved[key])
                resolved[key] = str(value if value.is_absolute() else path.parent / value)
        result[item["case"]] = resolved
    return result


def arrays(item: dict, raw: bool = False) -> tuple[np.ndarray, ...]:
    keys = ("output", "golden", "unclipped_reference") if raw else ("output", "golden")
    values = tuple(np.load(item[key], allow_pickle=False) for key in keys)
    if any(value.shape != values[0].shape for value in values[1:]) or values[0].size == 0:
        raise ValueError("arrays must be nonempty and have identical shapes")
    if any(not np.issubdtype(value.dtype, np.number) for value in values):
        raise ValueError("arrays must be numeric")
    if any(not np.all(np.isfinite(value)) for value in values):
        raise ValueError("arrays contain NaN or Inf")
    return values


def check_int8(item: dict) -> tuple[str, dict]:
    output, golden, raw = arrays(item, raw=True)
    if output.dtype != np.int8 or golden.dtype != np.int8:
        raise ValueError("INT8 output and golden must both have dtype int8")
    error = np.abs(output.astype(np.int16) - golden.astype(np.int16))
    overflow = (raw < -128) | (raw > 127)
    within = ~overflow
    in_range_bad = int(np.count_nonzero((error > 1) & within))
    overflow_bad = int(np.count_nonzero((error > 1) & overflow))
    overflow_count = int(np.count_nonzero(overflow))
    # The 0.1% allowance is measured only among out-of-range reference samples.
    overflow_rate = overflow_bad / overflow_count if overflow_count else 0.0
    metrics = {"samples": int(error.size), "max_abs_error": int(error.max()),
               "in_range_error_gt_1": in_range_bad, "overflow_samples": overflow_count,
               "overflow_error_gt_1": overflow_bad, "overflow_error_gt_1_rate": overflow_rate}
    return ("PASS" if in_range_bad == 0 and overflow_rate <= 0.001 else "FAIL"), metrics


def check_graph(item: dict) -> tuple[str, dict]:
    output, golden = arrays(item)
    a = output.astype(np.float64).ravel()
    b = golden.astype(np.float64).ravel()
    a_norm, b_norm = np.linalg.norm(a), np.linalg.norm(b)
    if a_norm == 0 or b_norm == 0:
        cosine = 1.0 if a_norm == b_norm else 0.0
    else:
        cosine = float(np.dot(a / a_norm, b / b_norm))
    return ("PASS" if cosine > 0.99 else "FAIL"), {"samples": int(a.size), "cosine": cosine}


def check_ttk(case: dict | None, dtype: str, tolerance: tuple) -> tuple[str, str]:
    if case is None:
        return "INCOMPLETE", "TTK case missing"
    if dtype == "float16" and tolerance != FP16_TOLERANCE:
        return "FAIL", f"FP16 CSV tolerance must be {FP16_TOLERANCE}"
    if case.get("status") in ("TTK_FAILED", "INTERRUPTED") or case.get("return_code") != 0:
        return "FAIL", f"TTK execution failed: {case.get('status')}"
    if case.get("result_rows", 0) < 1:
        return "INCOMPLETE", "TTK result CSV missing"
    if str(case.get("precision_status", "")).strip().upper() not in PASS_WORDS:
        return "INCOMPLETE" if case.get("status") == "NO_PRECISION" else "FAIL", "TTK precision is not PASS"
    if str(case.get("cst_gold", "")).strip().upper() in NO_GOLD:
        return "INCOMPLETE", "TTK golden is missing or suppressed"
    if case.get("status") not in ("RUN_OK", "NO_TIMING"):
        return "FAIL", f"unexpected TTK status: {case.get('status')}"
    return "PASS", "TTK golden comparison passed"


def aggregate(statuses: list[str], required: bool = True) -> str:
    if "FAIL" in statuses:
        return "FAIL"
    if not required and not statuses:
        return "NOT_APPLICABLE"
    return "PASS" if statuses and all(s == "PASS" for s in statuses) else "INCOMPLETE"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ttk-summary", type=Path, required=True, help="golden/summary.json from the batch runner")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--int8-manifest", type=Path, help="INT8 output/golden/raw-reference NPY pairs")
    parser.add_argument("--graph-manifest", type=Path, help="ONNX+AMCT output/golden NPY pairs")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    try:
        with args.csv.open(newline="", encoding="utf-8-sig") as handle:
            rows = [row for row in csv.DictReader(handle) if row.get("is_enabled", "1") == "1"]
        if not rows or len({row["testcase_name"] for row in rows}) != len(rows):
            raise ValueError("test CSV is empty or has duplicate case names")
        summary = json.loads(args.ttk_summary.read_text(encoding="utf-8"))
        if summary.get("golden_mode") != "true":
            raise ValueError("TTK summary was not run with --golden-mode=true")
        if len({item["testcase_name"] for item in summary["cases"]}) != len(summary["cases"]):
            raise ValueError("TTK summary has duplicate case names")
        results = {item["testcase_name"]: item for item in summary["cases"]}
        int8_manifest = load_manifest(args.int8_manifest)
        graph_manifest = load_manifest(args.graph_manifest)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    verdicts = []
    for row in rows:
        name = row["testcase_name"]
        try:
            dtype = ast.literal_eval(row["output_dtypes"])[0]
            tolerance = ast.literal_eval(row["precision_tolerances"])
            if dtype not in ("float16", "int8"):
                raise ValueError(f"unsupported output dtype: {dtype}")
            status, detail = check_ttk(results.get(name), dtype, tolerance)
            metrics = {}
            if dtype == "int8":
                item = int8_manifest.get(name)
                if item is None:
                    status = aggregate([status, "INCOMPLETE"])
                    detail = "INT8 array pair and unclipped reference missing"
                else:
                    raw_status, metrics = check_int8(item)
                    status = aggregate([status, raw_status])
                    detail = "INT8 rule checked from arrays"
        except (ValueError, KeyError, OSError, TypeError, SyntaxError) as exc:
            dtype, status, detail, metrics = "UNKNOWN", "FAIL", str(exc), {}
        verdicts.append({"case": name, "dtype": dtype, "status": status, "detail": detail, **metrics})

    graphs = []
    for name, item in graph_manifest.items():
        try:
            status, metrics = check_graph(item)
            graphs.append({"case": name, "status": status, **metrics})
        except (ValueError, KeyError, OSError, TypeError) as exc:
            graphs.append({"case": name, "status": "FAIL", "detail": str(exc)})

    op_status = aggregate([item["status"] for item in verdicts])
    graph_status = aggregate([item["status"] for item in graphs])
    full_status = aggregate([op_status, graph_status])
    report = {"single_op": op_status, "graph": graph_status, "full_accuracy": full_status,
              "thresholds": {"float16": "TTK isclose atol=rtol=0.002",
                             "int8": "in-range abs error <=1; out-of-range error>1 ratio <=0.001",
                             "graph": "cosine >0.99"},
              "cases": verdicts, "graphs": graphs}
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "accuracy.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                      encoding="utf-8")
    with (args.output_dir / "accuracy.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("case", "dtype", "status", "detail"), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(verdicts)
    print(f"Single-op: {op_status}; graph: {graph_status}; full accuracy: {full_status}")
    print(f"Report: {args.output_dir / 'accuracy.json'}")
    return 0 if full_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
