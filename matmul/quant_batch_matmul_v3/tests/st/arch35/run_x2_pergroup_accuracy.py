#!/usr/bin/env python3
"""Evaluate X2 per-group accuracy from a TTK run or captured NPU tensors.

The summary comes from run_x2_pergroup_ttk_batch.py. Capture mode compares
board output with the repository's per-group NumPy golden, bypassing TTK's
registered golden for this operator.
Optional JSON manifests supply numerical arrays for INT8 and graph acceptance:
[{"case": "name", "output": "/path/out.npy", "golden": "/path/ref.npy",
  "unclipped_reference": "/path/raw.npy"}]  # INT8 only
[{"case": "graph", "output": "/path/out.npy", "golden": "/path/ref.npy"}]
"""

from __future__ import annotations

import argparse
import ast
import csv
import filecmp
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import ml_dtypes  # registers INT4 NPY dtype when TTK writes logical INT4 arrays


HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "ttk_kernel_quant_batch_matmul_v3_x2_pergroup_st.csv"
PASS_WORDS = {"PASS", "PASSED", "SUCC", "SUCCESS"}
NO_GOLD = {"", "SUPPRESSED", "NO_OUTPUT", "OFF", "UNKNOWN"}
FP16_TOLERANCE = ((0.002, 0.002),)  # (relative tolerance, allowed mismatch fraction)
ASSETS = HERE.parent.parent / "assets"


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


def load_capture_manifest(path: Path | None) -> dict[str, dict]:
    """Optional explicit mapping when a TTK dump filename does not identify its tensor."""
    if path is None:
        return {}
    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError("tensor manifest must be a JSON list")
    result = {}
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("case"), str) or item["case"] in result:
            raise ValueError("tensor manifest has missing or duplicate case")
        resolved = item.copy()
        for key in ("x1", "x2", "scale", "bias", "output"):
            if key in resolved:
                value = Path(resolved[key])
                resolved[key] = str(value if value.is_absolute() else path.parent / value)
        result[item["case"]] = resolved
    return result


def dump_role(path: Path) -> tuple[str, int, str | None] | None:
    name = path.stem.lower()
    match = re.search(
        r"(?:^|[_-])(?:(dyn|stc|cst|bin)[_-])?(input|in|output|out)[_-]?(\d+)(?:$|[_-])",
        name,
    )
    if not match:
        return None
    kind = "input" if match.group(2) in ("input", "in") else "output"
    return kind, int(match.group(3)), match.group(1)


def case_dump_paths(case: dict, override: dict | None) -> dict[str, str]:
    paths = {}
    raw = case.get("dump_files", "[]")
    files = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(files, list):
        raise ValueError("dump_files must be a JSON list")
    matches = {}
    for name in files:
        path = Path(name)
        role = dump_role(path)
        if role is None:
            continue
        if role[:2] == ("input", 0):
            key = "x1"
        elif role[:2] == ("input", 1):
            key = "x2"
        elif role[:2] == ("input", 2):
            key = "scale"
        elif role[:2] == ("input", 4):
            key = "bias"
        elif role[:2] == ("output", 0):
            key = "output"
        else:
            continue
        matches.setdefault(key, []).append((str(path), role[2]))
    for key, tagged_candidates in matches.items():
        if override is not None and key in override:
            continue
        preferred_modes = ("cst",) if key == "output" else ("cst", "stc")
        for mode in preferred_modes:
            preferred = [path for path, tag in tagged_candidates if tag == mode]
            if preferred:
                candidates = preferred
                break
        else:
            if any(tag is not None for _, tag in tagged_candidates):
                raise ValueError(f"no const-mode {key} dump; use --tensor-manifest")
            candidates = [path for path, _ in tagged_candidates]
        # TTK can save the same tensor in more than one dump location. Exact
        # duplicates are interchangeable; different contents remain ambiguous.
        if len(candidates) > 1 and not all(
            filecmp.cmp(candidates[0], candidate, shallow=False)
            for candidate in candidates[1:]
        ):
            raise ValueError(f"ambiguous {key} dump ({len(candidates)} different files); use --tensor-manifest")
        paths[key] = candidates[0]
    if override is not None:
        paths.update({key: override[key] for key in ("x1", "x2", "scale", "bias", "output")
                      if key in override})
    return paths


def load_shaped(path: str, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.load(path, allow_pickle=False)
    if array.size != int(np.prod(shape)):
        raise ValueError(f"{label} has {array.size} elements, expected {int(np.prod(shape))}")
    return array.reshape(shape)


def load_fp16_output(path: str, shape: tuple[int, ...]) -> np.ndarray:
    """TTK may save device FP16 output as a flat NPY array of raw bytes."""
    array = np.load(path, allow_pickle=False)
    count = int(np.prod(shape))
    if array.dtype == np.float16 and array.size == count:
        return array.reshape(shape)
    if array.dtype in (np.uint8, np.int8) and array.size == count * np.dtype(np.float16).itemsize:
        return np.ascontiguousarray(array).view("<f2").reshape(shape)
    raise ValueError(f"output dump dtype/size {array.dtype}/{array.size} is incompatible with FP16 {shape}")


def load_x2(path: str, shape: tuple[int, ...], dtype_name: str, packing: str | None) -> np.ndarray:
    array = np.load(path, allow_pickle=False)
    count = int(np.prod(shape))
    if dtype_name == "int8":
        if array.dtype != np.int8 or array.size != count:
            raise ValueError("x2 must contain the expected number of INT8 NZ elements")
        return array.reshape(shape)
    if dtype_name != "int4":
        raise ValueError(f"unsupported x2 dtype {dtype_name}")
    if array.size == count:
        # NumPy persists ml_dtypes.int4 NPY as a one-byte void dtype.
        if array.dtype.kind == "V" and array.dtype.itemsize == 1:
            array = array.view(ml_dtypes.int4)
        values = array.astype(np.int8).reshape(shape)
        if np.any((values < -8) | (values > 7)):
            raise ValueError("logical INT4 dump contains values outside [-8, 7]")
        return values.astype(ml_dtypes.int4)
    if array.size * 2 != count or array.dtype not in (np.uint8, np.int8):
        raise ValueError("INT4 dump must contain logical elements or packed bytes")
    if packing not in ("low_first", "high_first"):
        raise ValueError("packed INT4 dump requires x2_packing=low_first or high_first")
    data = array.view(np.uint8).ravel()
    low, high = data & 0x0F, data >> 4
    values = np.empty(count, dtype=np.int8)
    first, second = (low, high) if packing == "low_first" else (high, low)
    values[0::2], values[1::2] = first.astype(np.int8), second.astype(np.int8)
    values[values >= 8] -= 16
    return values.reshape(shape).astype(ml_dtypes.int4)


def check_capture(row: dict[str, str], case: dict, override: dict | None) -> tuple[str, str, dict]:
    """Compare dumped NPU output with the repository X2 per-group NumPy golden."""
    paths = case_dump_paths(case, override)
    input_shapes = ast.literal_eval(row["stc_inputs"])
    origin_shapes = ast.literal_eval(row["stc_ori_inputs"])
    output_shape = ast.literal_eval(row["stc_outputs"])[0]
    dtypes = ast.literal_eval(row["stc_input_dtypes"])
    formats = ast.literal_eval(row["stc_input_formats"])
    attrs = ast.literal_eval(row["other_compilation_params"])
    needed = {"x1", "x2", "scale", "output"} | ({"bias"} if input_shapes[4] is not None else set())
    missing = sorted(needed - paths.keys())
    if missing:
        return "INCOMPLETE", "missing dumps: " + ", ".join(missing), {}
    x1 = load_shaped(paths["x1"], input_shapes[0], "x1")
    x2 = load_x2(paths["x2"], input_shapes[1], dtypes[1],
                 override.get("x2_packing") if override else None)
    scale = load_shaped(paths["scale"], input_shapes[2], "scale")
    bias = load_shaped(paths["bias"], input_shapes[4], "bias") if input_shapes[4] is not None else None
    output = load_fp16_output(paths["output"], output_shape)
    if x1.dtype != np.int8 or scale.dtype != np.uint64 or output.dtype != np.float16:
        raise ValueError("dump dtype mismatch: expected x1 INT8, scale UINT64, output FP16")
    if bias is not None and bias.dtype != np.float16:
        raise ValueError("bias dump must be FP16")
    if not np.all(np.isfinite(output)):
        raise ValueError("NPU output contains NaN or Inf")
    if str(ASSETS) not in sys.path:
        sys.path.insert(0, str(ASSETS))
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    from qbmmv3_kernel_golden import QuantBatchMatmulV3TestSpec
    golden = QuantBatchMatmulV3TestSpec.golden(
        x1, x2, scale, bias=bias, **attrs,
        input_formats=formats, input_ori_shapes=origin_shapes,
        output_dtypes=("float16",),
    )[0]
    if golden.shape != output.shape:
        raise ValueError(f"golden shape {golden.shape} differs from NPU output {output.shape}")
    nonfinite = int(np.count_nonzero(~np.isfinite(golden)))
    if nonfinite:
        decoded_scale = (scale.astype(np.uint32) & np.uint32(0xFFFFE000)).view(np.float32)
        raise ValueError(f"golden has {nonfinite}/{golden.size} NaN/Inf values; "
                         f"decoded scale finite={bool(np.all(np.isfinite(decoded_scale)))}")
    rtol, allowed_mismatch = ast.literal_eval(row["precision_tolerances"])[0]
    atol = float(row.get("absolute_precision") or 1e-8)
    output32, golden32 = output.astype(np.float32), golden.astype(np.float32)
    error = np.abs(output32 - golden32)
    close = np.isclose(output32, golden32, rtol=rtol, atol=atol, equal_nan=False)
    bad = int(np.count_nonzero(~close))
    metrics = {"samples": int(output.size), "mismatch_count": bad,
               "mismatch_fraction": bad / output.size, "max_abs_error": float(error.max()),
               "rtol": rtol, "atol": atol, "allowed_mismatch_fraction": allowed_mismatch}
    return ("PASS" if bad / output.size <= allowed_mismatch else "FAIL"), "offline NPU/golden comparison", metrics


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
    if str(case.get("cst_gold", "")).strip().upper() == "GOLDEN_FAILURE" or case.get("status") == "GOLDEN_ERROR":
        return "INCOMPLETE", "TTK golden generation failed before numerical comparison"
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
    parser.add_argument("--ttk-summary", type=Path, required=True,
                        help="summary.json from a golden-enabled or --capture-tensors batch run")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--int8-manifest", type=Path, help="INT8 output/golden/raw-reference NPY pairs")
    parser.add_argument("--tensor-manifest", type=Path,
                        help="optional explicit x1/x2/scale/bias/output NPY mapping for captured TTK tensors")
    parser.add_argument("--graph-manifest", type=Path, help="ONNX+AMCT output/golden NPY pairs")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    try:
        with args.csv.open(newline="", encoding="utf-8-sig") as handle:
            rows = [row for row in csv.DictReader(handle) if row.get("is_enabled", "1") == "1"]
        if not rows or len({row["testcase_name"] for row in rows}) != len(rows):
            raise ValueError("test CSV is empty or has duplicate case names")
        summary = json.loads(args.ttk_summary.read_text(encoding="utf-8"))
        capture_mode = summary.get("capture_tensors") is True
        if not capture_mode and summary.get("golden_mode") != "true":
            raise ValueError("TTK summary needs --golden-mode=true or --capture-tensors")
        if len({item["testcase_name"] for item in summary["cases"]}) != len(summary["cases"]):
            raise ValueError("TTK summary has duplicate case names")
        results = {item["testcase_name"]: item for item in summary["cases"]}
        csv_names = {row["testcase_name"] for row in rows}
        unknown = sorted(results.keys() - csv_names)
        if unknown:
            raise ValueError(f"TTK summary cases absent from CSV: {', '.join(unknown)}")
        # A batch may have run only explicitly selected cases from the full CSV.
        rows = [row for row in rows if row["testcase_name"] in results]
        run_coverage = "PASS" if summary.get("selected") == summary.get("completed") == len(results) else "INCOMPLETE"
        int8_manifest = load_manifest(args.int8_manifest)
        tensor_manifest = load_capture_manifest(args.tensor_manifest)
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
            case = results.get(name)
            metrics = {}
            if capture_mode:
                if dtype != "float16" or tolerance != FP16_TOLERANCE:
                    raise ValueError("offline capture currently requires FP16 with (rtol, ptol)=(0.002, 0.002)")
                if case.get("return_code") != 0 or case.get("status") in ("TTK_FAILED", "INTERRUPTED"):
                    status, detail = "INCOMPLETE", f"TTK execution/capture failed: {case.get('status')}"
                elif case.get("status") != "RUN_OK":
                    status, detail = "INCOMPLETE", f"TTK tensor capture incomplete: {case.get('status')}"
                else:
                    try:
                        status, detail, metrics = check_capture(row, case, tensor_manifest.get(name))
                    except (ValueError, KeyError, OSError, TypeError, SyntaxError, ImportError,
                            json.JSONDecodeError) as exc:
                        status, detail = "INCOMPLETE", f"offline comparison unavailable: {exc}"
            else:
                status, detail = check_ttk(case, dtype, tolerance)
            if dtype == "int8":
                item = int8_manifest.get(name)
                if item is None:
                    status = aggregate([status, "INCOMPLETE"])
                    detail = "INT8 array pair and unclipped reference missing"
                else:
                    raw_status, metrics = check_int8(item)
                    status = aggregate([status, raw_status])
                    detail = "INT8 rule checked from arrays"
        except (ValueError, KeyError, OSError, TypeError, SyntaxError, ImportError, json.JSONDecodeError) as exc:
            dtype, status, detail, metrics = "UNKNOWN", "FAIL", str(exc), {}
        verdicts.append({"case": name, "dtype": dtype, "status": status, "detail": detail, **metrics})

    graphs = []
    for name, item in graph_manifest.items():
        try:
            status, metrics = check_graph(item)
            graphs.append({"case": name, "status": status, **metrics})
        except (ValueError, KeyError, OSError, TypeError) as exc:
            graphs.append({"case": name, "status": "FAIL", "detail": str(exc)})

    op_status = aggregate([run_coverage, *[item["status"] for item in verdicts]])
    graph_status = aggregate([item["status"] for item in graphs])
    full_status = aggregate([op_status, graph_status])
    report = {"single_op": op_status, "graph": graph_status, "full_accuracy": full_status,
              "run_coverage": run_coverage,
              "thresholds": {"float16": "isclose rtol=0.002, atol=absolute_precision (default 1e-8); mismatch fraction <=0.002",
                             "int8": "in-range abs error <=1; out-of-range error>1 ratio <=0.001",
                             "graph": "cosine >0.99"},
              "reference_mode": "offline NumPy" if capture_mode else "TTK registered golden",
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
    requested_status = full_status if args.graph_manifest else op_status
    return 0 if requested_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
