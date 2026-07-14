#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np

TOLERANCE = {
    "float16": 0.001953125,
    "float32": 0.0009765625,
    "bfloat16": 0.015625,
}


def read_tensor(path, dtype):
    if dtype == "bfloat16":
        raw = np.fromfile(path, dtype=np.uint16)
        return (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return np.fromfile(path, dtype=np.dtype(dtype)).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dtype", choices=tuple(TOLERANCE))
    parser.add_argument("actual", type=Path)
    parser.add_argument("golden", type=Path)
    parser.add_argument("--name", default="tensor")
    args = parser.parse_args()

    actual = read_tensor(args.actual, args.dtype)
    golden = read_tensor(args.golden, args.dtype)
    if actual.size != golden.size or actual.size == 0:
        print(json.dumps({"name": args.name, "result": "FAIL", "reason": "size_mismatch",
                          "actual_size": int(actual.size), "golden_size": int(golden.size)}))
        return 1
    finite = np.isfinite(actual)
    nan_count = int(np.isnan(actual).sum())
    inf_count = int(np.isinf(actual).sum())
    diff = np.abs(actual - golden)
    denominator = np.maximum(np.maximum(np.abs(actual), np.abs(golden)), 1.0e-9)
    tolerance = TOLERANCE[args.dtype]
    atol_ok = diff <= tolerance
    rtol_ok = diff / denominator <= tolerance
    failure_count = int(np.count_nonzero(~(atol_ok | rtol_ok)))
    allowed_failures = int(actual.size * tolerance)
    passed = bool(finite.all() and failure_count <= allowed_failures)
    metrics = {
        "name": args.name,
        "result": "PASS" if passed else "FAIL",
        "max_abs_error": float(np.max(diff)),
        "max_rel_error": float(np.max(diff / denominator)),
        "failure_count": failure_count,
        "allowed_failures": allowed_failures,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "elements": int(actual.size),
        "tolerance": tolerance,
    }
    print(json.dumps(metrics, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
