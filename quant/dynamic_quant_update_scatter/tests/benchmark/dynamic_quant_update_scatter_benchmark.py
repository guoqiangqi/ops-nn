#!/usr/bin/env python3
"""NumPy golden self-test and lightweight benchmark for DynamicQuantUpdateScatter."""

from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np


def _load_reference():
    golden_path = Path(__file__).resolve().parents[1] / "assets" / "golden.py"
    spec = importlib.util.spec_from_file_location("dynamic_quant_update_scatter_golden", golden_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {golden_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.dynamic_quant_update_scatter_reference


REFERENCE = _load_reference()


def _expected_quant(row, smooth=None):
    row32 = row.astype(np.float32)
    if smooth is not None:
        row32 = row32 * smooth.astype(np.float32)
    amax = np.max(np.abs(row32), initial=np.float32(0.0)).astype(np.float32)
    scale = np.float32(amax / np.float32(127.0))
    quantized = np.rint(row32 * (np.float32(127.0) / np.maximum(amax, np.float32(1.0e-12))))
    return np.clip(quantized, -127, 127).astype(np.int8), scale


def run_self_test():
    rng = np.random.default_rng(20260713)

    var = rng.integers(-50, 51, size=(4, 2, 8, 2, 16), dtype=np.int8)
    var_scale = rng.normal(size=(4, 2, 8, 2, 1)).astype(np.float32)
    updates = rng.normal(size=(4, 2, 3, 2, 16)).astype(np.float16)
    indices = np.array([0, 1, 2, 3], dtype=np.int32)
    original_var = var.copy()
    original_scale = var_scale.copy()
    out_var, out_scale = REFERENCE(var, var_scale, indices, updates, None, "update", -3)

    for batch_index in range(4):
        for head_index in range(2):
            for update_axis_index in range(3):
                for quant_index in range(2):
                    expected_q, expected_scale = _expected_quant(
                        updates[batch_index, head_index, update_axis_index, quant_index]
                    )
                    output_axis = indices[batch_index] + update_axis_index
                    np.testing.assert_array_equal(
                        out_var[batch_index, head_index, output_axis, quant_index], expected_q
                    )
                    np.testing.assert_allclose(
                        out_scale[batch_index, head_index, output_axis, quant_index, 0],
                        expected_scale,
                        rtol=1e-6,
                        atol=1e-7,
                    )

    np.testing.assert_array_equal(out_var[:, :, 7], original_var[:, :, 7])
    np.testing.assert_array_equal(out_scale[:, :, 7], original_scale[:, :, 7])

    smooth = np.linspace(0.5, 1.5, 128, dtype=np.float32).astype(np.float16)
    var = np.zeros((3, 2, 5, 128), dtype=np.int8)
    var_scale = np.zeros((3, 2, 5, 1), dtype=np.float32)
    updates = rng.normal(size=(3, 2, 2, 128)).astype(np.float16)
    updates[1, 0, 0] = np.float16(0.0)
    indices = np.array([[0, 1], [1, 0], [2, 2]], dtype=np.int64)
    out_var, out_scale = REFERENCE(var, var_scale, indices, updates, smooth, "update", -2)
    np.testing.assert_array_equal(out_var[1, 0, 0], np.zeros(128, dtype=np.int8))
    np.testing.assert_equal(out_scale[1, 0, 0, 0], np.float32(0.0))
    expected_q, expected_scale = _expected_quant(updates[2, 1, 1], smooth)
    np.testing.assert_array_equal(out_var[2, 1, 3], expected_q)
    np.testing.assert_allclose(out_scale[2, 1, 3, 0], expected_scale, rtol=1e-6, atol=1e-7)

    large_updates = rng.normal(size=(1, 1, 1, 131072)).astype(np.float16)
    large_var = np.zeros((1, 1, 2, 131072), dtype=np.int8)
    large_scale = np.zeros((1, 1, 2, 1), dtype=np.float32)
    large_out, large_scale_out = REFERENCE(
        large_var, large_scale, np.array([1], dtype=np.int32), large_updates, None, "update", -2
    )
    assert large_out.shape == large_var.shape
    assert np.isfinite(large_scale_out).all()
    print("DynamicQuantUpdateScatter golden self-test: PASS")


def run_benchmark(iterations):
    rng = np.random.default_rng(42)
    var = rng.integers(-127, 128, size=(32, 8, 16, 4096), dtype=np.int8)
    var_scale = rng.normal(size=(32, 8, 16, 1)).astype(np.float32)
    indices = np.arange(32, dtype=np.int32) % 13
    updates = rng.normal(size=(32, 8, 4, 4096)).astype(np.float16)
    smooth = rng.uniform(0.5, 1.5, size=(4096,)).astype(np.float16)
    start = time.perf_counter()
    for _ in range(iterations):
        REFERENCE(var, var_scale, indices, updates, smooth, "update", -2)
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / iterations
    print(f"NumPy golden benchmark: iterations={iterations}, average={elapsed_ms:.3f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if args.benchmark:
        run_benchmark(args.iterations)
    else:
        run_self_test()


if __name__ == "__main__":
    main()
