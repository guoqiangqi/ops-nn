#!/usr/bin/env python3
"""Compare captured FP16 output with NumPy golden and matched per-channel time.

The summary comes from run_x2_pergroup_ttk_batch.py. Capture mode compares
board output with the repository's per-group NumPy golden. Matching pc_ rows
provide measured per-channel latency. Graph acceptance is outside this scope.
"""

from __future__ import annotations

import argparse
import ast
import csv
import filecmp
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
import ml_dtypes  # registers INT4 NPY dtype when TTK writes logical INT4 arrays


HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "ttk_kernel_quant_batch_matmul_v3_x2_pergroup_st.csv"
FP16_TOLERANCE = ((0.002, 0.002),)  # (relative tolerance, allowed mismatch fraction)
ASSETS = HERE.parent.parent / "assets"
DTYPE_BITS = {"int4": 4, "int8": 8, "float16": 16, "int32": 32, "uint64": 64}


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


def aggregate(statuses: list[str]) -> str:
    if "FAIL" in statuses:
        return "FAIL"
    return "PASS" if statuses and all(s == "PASS" for s in statuses) else "INCOMPLETE"


def input_bytes(row: dict[str, str]) -> int:
    shapes = ast.literal_eval(row["stc_inputs"])
    dtypes = ast.literal_eval(row["stc_input_dtypes"])
    bits = sum(math.prod(shapes[i]) * DTYPE_BITS[dtypes[i]]
               for i in (0, 1, 2, 4) if shapes[i] is not None)
    if bits % 8:
        raise ValueError(f"{row['testcase_name']}: input storage is not whole bytes")
    return bits // 8


def validate_pair(pg: dict[str, str], pc: dict[str, str]) -> tuple[int, int, int]:
    name = pg["testcase_name"]
    pg_ori, pc_ori = (ast.literal_eval(row["stc_ori_inputs"]) for row in (pg, pc))
    pg_storage, pc_storage = (ast.literal_eval(row["stc_inputs"]) for row in (pg, pc))
    pg_attrs, pc_attrs = (ast.literal_eval(row["other_compilation_params"]) for row in (pg, pc))
    group = pg_attrs.pop("group_size") & 0xFFFF
    if (pg_attrs != pc_attrs or group < 64 or pg_ori[0] != pc_ori[0] or pg_ori[1] != pc_ori[1]
            or pg_ori[4] is not None or pc_ori[4] is not None
            or pg_storage[0] != pc_storage[0] or pg_storage[1] != pc_storage[1]
            or pc_ori[2] != (pg_ori[2][-1],) or pc_storage[2] != pc_ori[2]
            or pg["stc_ori_outputs"] != pc["stc_ori_outputs"]):
        raise ValueError(f"{name}: per-channel pair has unmatched work/layout or bias")
    for key in ("stc_input_dtypes", "stc_input_formats", "output_dtypes", "output_formats"):
        if ast.literal_eval(pg[key]) != ast.literal_eval(pc[key]):
            raise ValueError(f"{name}: per-channel pair differs in {key}")
    if ast.literal_eval(pg["output_dtypes"]) != ("float16",):
        raise ValueError(f"{name}: performance pair must output FP16")
    return group, input_bytes(pg), input_bytes(pc)


def measured_us(case: dict | None) -> float | None:
    if case is None or case.get("status") != "RUN_OK":
        return None
    try:
        value = float(case.get("cst_perf_us", ""))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def compare_perf(pg: dict[str, str], pc: dict[str, str],
                 pg_result: dict | None, pc_result: dict | None) -> dict:
    name = pg["testcase_name"]
    entry = {"case": name, "baseline": pc["testcase_name"],
             "pergroup_status": pg_result.get("status") if pg_result else "MISSING",
             "perchannel_status": pc_result.get("status") if pc_result else "MISSING",
             "status": "INCOMPLETE", "detail": "missing valid timing"}
    group, pg_bytes, pc_bytes = validate_pair(pg, pc)
    factor = 0.7 if group < 256 else 0.9
    target = factor * pc_bytes / pg_bytes
    pg_us, pc_us = measured_us(pg_result), measured_us(pc_result)
    entry.update(group_size=group, pergroup_input_bytes=pg_bytes, perchannel_input_bytes=pc_bytes,
                 input_byte_ratio=pc_bytes / pg_bytes, factor=factor, required_speedup=target,
                 pergroup_us=pg_us, perchannel_us=pc_us)
    if pg_us is not None and pc_us is not None:
        actual = pc_us / pg_us
        entry.update(actual_speedup=actual, max_pergroup_us=pc_us / target,
                     margin=actual / target, status="PASS" if actual >= target else "FAIL",
                     detail="measured per-channel/per-group latency ratio")
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ttk-summary", type=Path, required=True,
                        help="summary.json from --capture-tensors batch run")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--tensor-manifest", type=Path,
                        help="optional explicit x1/x2/scale/bias/output NPY mapping")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        with args.csv.open(newline="", encoding="utf-8-sig") as handle:
            rows = [row for row in csv.DictReader(handle) if row.get("is_enabled", "1") == "1"]
        row_map = {row["testcase_name"]: row for row in rows}
        if not rows or len(row_map) != len(rows):
            raise ValueError("test CSV is empty or has duplicate case names")
        summary = json.loads(args.ttk_summary.read_text(encoding="utf-8"))
        if summary.get("capture_tensors") is not True:
            raise ValueError("TTK summary must come from --capture-tensors")
        results = {item["testcase_name"]: item for item in summary["cases"]}
        if len(results) != len(summary["cases"]) or results.keys() - row_map.keys():
            raise ValueError("TTK summary has duplicate or unknown case names")
        coverage = "PASS" if summary.get("selected") == summary.get("completed") == len(results) else "INCOMPLETE"
        tensor_manifest = load_capture_manifest(args.tensor_manifest)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    accuracy = []
    for row in rows:
        name = row["testcase_name"]
        if name.startswith("pc_") or name not in results:
            continue
        case = results[name]
        metrics = {}
        try:
            if ast.literal_eval(row["output_dtypes"]) != ("float16",) or \
                    ast.literal_eval(row["precision_tolerances"]) != FP16_TOLERANCE:
                raise ValueError("case must be FP16 with (rtol, max mismatch fraction)=(0.002, 0.002)")
            if case.get("status") != "RUN_OK" or case.get("return_code") != 0:
                status, detail = "INCOMPLETE", f"TTK execution/capture: {case.get('status')}"
            else:
                status, detail, metrics = check_capture(row, case, tensor_manifest.get(name))
        except (ValueError, KeyError, OSError, TypeError, SyntaxError, ImportError,
                json.JSONDecodeError) as exc:
            status, detail = "INCOMPLETE", f"offline comparison unavailable: {exc}"
        accuracy.append({"case": name, "status": status, "detail": detail, **metrics})

    performance = []
    for row in rows:
        name = row["testcase_name"]
        if not name.startswith("x2pg_perf_") or name not in results:
            continue
        baseline = row_map.get("pc_" + name)
        if baseline is None:
            performance.append({"case": name, "status": "INCOMPLETE", "detail": "baseline CSV row missing"})
            continue
        try:
            performance.append(compare_perf(row, baseline, results.get(name), results.get(baseline["testcase_name"])))
        except (ValueError, KeyError, TypeError, SyntaxError) as exc:
            performance.append({"case": name, "status": "FAIL", "detail": str(exc)})

    accuracy_status = aggregate([coverage, *[item["status"] for item in accuracy]])
    performance_status = aggregate([item["status"] for item in performance])
    overall = aggregate([accuracy_status, performance_status])
    report = {"overall": overall, "single_op_accuracy": accuracy_status,
              "performance": performance_status, "run_coverage": coverage,
              "accuracy_rule": "FP16 isclose rtol=0.002, atol=absolute_precision(default 1e-8); mismatch fraction <=0.002",
              "performance_rule": "pc_us/pg_us >= (0.7 if G<256 else 0.9) * pc_input_bytes/pg_input_bytes",
              "input_bytes": "x1,x2,scale,bias storage bytes; INT4 packed at 4 bits; output/workspace excluded",
              "accuracy_cases": accuracy, "performance_cases": performance}
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8")
    for filename, cases in (("accuracy.csv", accuracy), ("performance.csv", performance)):
        fields = ("case", "status", "detail") if filename == "accuracy.csv" else (
            "case", "baseline", "status", "group_size", "pergroup_us", "perchannel_us",
            "pergroup_input_bytes", "perchannel_input_bytes", "required_speedup", "actual_speedup",
            "margin", "detail")
        with (args.output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(cases)
    print(f"Accuracy {accuracy_status}: {sum(x['status']=='PASS' for x in accuracy)}/{len(accuracy)}; "
          f"performance {performance_status}: {sum(x['status']=='PASS' for x in performance)}/{len(performance)}; "
          f"overall {overall}")
    print(f"Report: {args.output_dir / 'comparison.json'}")
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
