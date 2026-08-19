#!/usr/bin/env python3
"""Generate strict myOpen three-way L1 and supplemental tolerance diagnostics."""

import argparse
import ast
import csv
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from three_way_precision import (
    OUTPUT_NAMES,
    fp64_golden,
    load_cases,
    load_inputs,
    numeric_array,
)


CrossCheckComparison = None
resolve_tolerance = None


FIELDS = (
    "testcase",
    "dtype",
    "shape",
    "attributes",
    "tilingKey",
    "output_index",
    "output_name",
    "mare_npu",
    "mare_gpu",
    "mare_ratio",
    "mere_npu",
    "mere_gpu",
    "mere_ratio",
    "rmse_npu",
    "rmse_gpu",
    "rmse_ratio",
    "special_values_match",
    "l1_status",
    "isclose_max_abs_error",
    "isclose_max_limit",
    "isclose_status",
    "mixed_matched_ratio",
    "mixed_max_abs_error",
    "mixed_max_abs_limit",
    "mixed_status",
    "status",
    "reason",
)


def load_ttk(ttk_path=None):
    """Load TTK from the environment or an explicitly supplied checkout."""
    global CrossCheckComparison, resolve_tolerance
    if ttk_path is not None:
        if not ttk_path.is_dir():
            raise RuntimeError(f"TTK path does not exist: {ttk_path}")
        sys.path.insert(0, str(ttk_path))
    try:
        from ttk.core_modules.comparison.cross_check import (
            CrossCheckComparison as comparison_class,
        )
        from ttk.core_modules.comparison.resolve import (
            resolve_tolerance as tolerance_resolver,
        )
    except ImportError as error:
        raise RuntimeError(
            "TTK is unavailable; install it, set PYTHONPATH, or pass --ttk-path"
        ) from error
    CrossCheckComparison = comparison_class
    resolve_tolerance = tolerance_resolver


def load_mixed_tolerance_checker(module_name, module_path=None):
    """Load the optional mixed-tolerance diagnostic without affecting L1."""
    try:
        if module_path is None:
            module = importlib.import_module(module_name)
        elif module_path.is_file():
            spec = importlib.util.spec_from_file_location(module_name, module_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot load module spec from {module_path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        else:
            if not module_path.is_dir():
                raise ImportError(f"module path does not exist: {module_path}")
            sys.path.insert(0, str(module_path))
            try:
                module = importlib.import_module(module_name)
            finally:
                sys.path.pop(0)
        return module.check_mixed_tolerance
    except (ImportError, AttributeError, OSError) as error:
        print(
            f"warning: mixed-tolerance diagnostic disabled: {error}",
            file=sys.stderr,
        )
        return None


def typed_array(value):
    """Preserve bfloat16 dtype so the canonical checker selects bf16 limits."""
    value = np.asarray(value)
    if value.dtype.kind == "V" and value.dtype.itemsize == 2:
        import ml_dtypes

        return value.view(ml_dtypes.bfloat16)
    return value


def special_values_match(*arrays):
    reference = numeric_array(np.asarray(arrays[0])).astype(np.float64)
    if any(np.asarray(value).shape != reference.shape for value in arrays[1:]):
        return False, np.zeros(reference.shape, dtype=bool)
    masks = (
        np.isnan(reference),
        np.isposinf(reference),
        np.isneginf(reference),
    )
    for value in arrays[1:]:
        candidate = numeric_array(np.asarray(value)).astype(np.float64)
        if any(not np.array_equal(mask, candidate_mask) for mask, candidate_mask in zip(
            masks,
            (np.isnan(candidate), np.isposinf(candidate), np.isneginf(candidate)),
        )):
            return False, np.zeros(reference.shape, dtype=bool)
    return True, np.isfinite(reference)


def error_metrics(actual, golden):
    relative = np.abs(actual - golden) / (np.abs(golden) + 1e-7)
    return (
        float(relative.max(initial=0.0)),
        float(relative.mean()) if relative.size else 0.0,
        float(np.sqrt(np.mean((actual - golden) ** 2))) if actual.size else 0.0,
    )


def dtype_isclose(npu, golden, dtype, finite):
    """Compute a supplemental single-golden diagnostic; it is not an L1 fallback."""
    tolerance = {
        "float32": (1.0e-4, 1.0e-4),
        "float16": (1.0e-3, 1.0e-3),
        "bfloat16": (4.0e-3, 4.0e-3),
    }
    rtol, atol = tolerance[dtype]
    if not finite.any():
        return True, 0.0, 0.0
    error = np.abs(npu[finite] - golden[finite])
    limit = atol + rtol * np.abs(golden[finite])
    return bool(np.all(error <= limit)), float(error.max(initial=0.0)), float(limit.max(initial=0.0))


def ttk_cross_check(npu, golden, gpu, dtype, output_index):
    """Run the exact TTK cross_check L1 implementation used by the gate."""
    tolerance = {dtype: {"standard": "cross_check", "level": "L1"}}
    standard = resolve_tolerance(
        tolerance,
        precision_tolerances=None,
        absolute_precision=None,
        output_dtypes=[dtype],
        compare_method=None,
    )[0]
    comparison = CrossCheckComparison(
        npu.reshape(-1),
        golden.reshape(-1),
        output_index,
        dtype,
        standard.params,
        third_party=gpu.reshape(-1),
    )
    _, _, passed, metrics = comparison.compare()
    return bool(passed), metrics


def load_tiling_keys(path):
    if path is None:
        return {}
    with path.open(newline="") as stream:
        return {
            row["testcase_name"]: row.get("bin_tiling_key", "")
            for row in csv.DictReader(stream)
        }


def build_report(cases, dump_dir, gpu_dir, npu_result, mixed_tolerance_checker=None):
    tiling_keys = load_tiling_keys(npu_result)
    rows = []
    for row in cases:
        testcase = row["testcase_name"]
        inputs = load_inputs(dump_dir, testcase)
        use_first_moment = ast.literal_eval(row["attributes"])["use_first_moment"]
        golden_outputs = fp64_golden(inputs, use_first_moment)
        output_dtypes = ast.literal_eval(row["output_dtypes"])
        for output_index, (output_name, golden) in enumerate(zip(OUTPUT_NAMES, golden_outputs)):
            npu_raw = np.load(dump_dir / f"{testcase}_bin_output_{output_index}.npy")
            gpu_raw = np.load(gpu_dir / f"{testcase}_gpu_output_{output_index}.npy")
            golden64 = np.asarray(golden, dtype=np.float64)
            if npu_raw.shape != golden64.shape and npu_raw.size == golden64.size:
                npu_raw = npu_raw.reshape(golden64.shape)
            if gpu_raw.shape != golden64.shape and gpu_raw.size == golden64.size:
                gpu_raw = gpu_raw.reshape(golden64.shape)
            npu = numeric_array(npu_raw).astype(np.float64)
            gpu = numeric_array(gpu_raw).astype(np.float64)
            special_match, finite = special_values_match(golden64, npu, gpu)
            l1_pass, cross_metrics = ttk_cross_check(
                npu, golden64, gpu, output_dtypes[output_index], output_index
            )
            ratio = cross_metrics["result"]
            isclose_pass, isclose_error, isclose_limit = dtype_isclose(
                npu, golden64, output_dtypes[output_index], finite
            )
            finite_npu = npu[finite]
            finite_gpu = gpu[finite]
            finite_golden = golden64[finite]
            npu_errors = error_metrics(finite_npu, finite_golden)
            gpu_errors = error_metrics(finite_gpu, finite_golden)
            if mixed_tolerance_checker is None:
                mixed = {
                    "is_pass": None,
                    "matched_ratio": None,
                    "max_abs_error": None,
                    "max_abs_error_limit": None,
                }
            elif special_match and finite.any():
                mixed = mixed_tolerance_checker(
                    typed_array(npu_raw)[finite], finite_golden
                )
            elif special_match:
                mixed = {
                    "is_pass": True,
                    "matched_ratio": 1.0,
                    "max_abs_error": 0.0,
                    "max_abs_error_limit": 0.0,
                }
            else:
                mixed = {
                    "is_pass": False,
                    "matched_ratio": 0.0,
                    "max_abs_error": float("inf"),
                    "max_abs_error_limit": 0.0,
                }

            mixed_pass = (
                None
                if mixed["is_pass"] is None
                else special_match and bool(mixed["is_pass"])
            )
            # myOpen verification §7.2 requires the three-way L1 ratio whenever
            # a GPU result exists.  A single-golden isclose result is diagnostic
            # only and must not turn an L1 failure into a formal PASS.
            overall_pass = special_match and l1_pass
            reasons = []
            if not l1_pass:
                reasons.append(cross_metrics.get("reason", "TTK cross_check L1 failed"))
                reasons.append(f"dtype isclose diagnostic: {'PASS' if isclose_pass else 'FAIL'}")
            if not special_match:
                reasons.append("special value mismatch")
            rows.append({
                "testcase": testcase,
                "dtype": output_dtypes[output_index],
                "shape": repr(npu_raw.shape),
                "attributes": row["attributes"],
                "tilingKey": tiling_keys.get(testcase, ""),
                "output_index": output_index,
                "output_name": output_name,
                "mare_npu": npu_errors[0],
                "mare_gpu": gpu_errors[0],
                "mare_ratio": ratio["mare"],
                "mere_npu": npu_errors[1],
                "mere_gpu": gpu_errors[1],
                "mere_ratio": ratio["mere"],
                "rmse_npu": npu_errors[2],
                "rmse_gpu": gpu_errors[2],
                "rmse_ratio": ratio["rmse"],
                "special_values_match": "PASS" if special_match else "FAIL",
                "l1_status": "PASS" if l1_pass else "FAIL",
                "isclose_max_abs_error": isclose_error,
                "isclose_max_limit": isclose_limit,
                "isclose_status": "PASS" if isclose_pass else "FAIL",
                "mixed_matched_ratio": mixed["matched_ratio"],
                "mixed_max_abs_error": mixed["max_abs_error"],
                "mixed_max_abs_limit": mixed["max_abs_error_limit"],
                "mixed_status": (
                    "SKIP" if mixed_pass is None else "PASS" if mixed_pass else "FAIL"
                ),
                "status": "PASS" if overall_pass else "FAIL",
                "reason": "; ".join(reasons),
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--dump-dir", type=Path, required=True)
    parser.add_argument("--gpu-dir", type=Path, required=True)
    parser.add_argument("--npu-result", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument(
        "--ttk-path",
        type=Path,
        help="optional TTK checkout root containing the ttk package",
    )
    parser.add_argument(
        "--mixed-tolerance-module",
        default="mixed_tolerance_check",
        help="optional diagnostic module exposing check_mixed_tolerance",
    )
    parser.add_argument(
        "--mixed-tolerance-path",
        type=Path,
        help="optional module file or import directory for mixed-tolerance diagnostics",
    )
    parser.add_argument(
        "--no-mixed-tolerance",
        action="store_true",
        help="disable the supplemental mixed-tolerance diagnostic",
    )
    args = parser.parse_args()

    load_ttk(args.ttk_path)
    mixed_tolerance_checker = None
    if not args.no_mixed_tolerance:
        mixed_tolerance_checker = load_mixed_tolerance_checker(
            args.mixed_tolerance_module, args.mixed_tolerance_path
        )
    rows = build_report(
        load_cases(args.cases),
        args.dump_dir,
        args.gpu_dir,
        args.npu_result,
        mixed_tolerance_checker,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    l1_fail = sum(row["l1_status"] == "FAIL" for row in rows)
    isclose_fail = sum(row["isclose_status"] == "FAIL" for row in rows)
    mixed_pass = sum(row["mixed_status"] == "PASS" for row in rows)
    mixed_fail = sum(row["mixed_status"] == "FAIL" for row in rows)
    mixed_skip = sum(row["mixed_status"] == "SKIP" for row in rows)
    overall_fail = sum(row["status"] == "FAIL" for row in rows)
    case_names = {row["testcase"] for row in rows}
    failed_cases = {row["testcase"] for row in rows if row["status"] == "FAIL"}
    summary = {
        "cases": len(case_names),
        "case_pass": len(case_names - failed_cases),
        "case_fail": len(failed_cases),
        "outputs": len(rows),
        "l1_pass": len(rows) - l1_fail,
        "l1_fail": l1_fail,
        "isclose_pass": len(rows) - isclose_fail,
        "isclose_fail": isclose_fail,
        "mixed_diagnostic_pass": mixed_pass,
        "mixed_diagnostic_fail": mixed_fail,
        "mixed_diagnostic_skip": mixed_skip,
        "overall_pass": len(rows) - overall_fail,
        "overall_fail": overall_fail,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(summary, ensure_ascii=False))
    raise SystemExit(1 if overall_fail else 0)


if __name__ == "__main__":
    main()
