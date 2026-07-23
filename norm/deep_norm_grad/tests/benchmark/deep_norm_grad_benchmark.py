#!/usr/bin/env python3
"""NumPy golden and lightweight benchmark for DeepNormGrad."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

import numpy as np


def deep_norm_grad_reference(
    dy: np.ndarray,
    x: np.ndarray,
    gx: np.ndarray,
    gamma: np.ndarray,
    mean: np.ndarray,
    rstd: np.ndarray,
    alpha: float = 0.3,
) -> Dict[str, np.ndarray]:
    """Return dx, dgx, dbeta and dgamma using FP32 accumulation."""
    if dy.shape != x.shape or x.shape != gx.shape:
        raise ValueError("dy, x and gx shapes must match")
    if dy.ndim <= gamma.ndim or dy.shape[-gamma.ndim :] != gamma.shape:
        raise ValueError("gamma must match the trailing dy dimensions")

    output_dtype = x.dtype
    dy32 = dy.astype(np.float32)
    x32 = x.astype(np.float32)
    gx32 = gx.astype(np.float32)
    gamma32 = gamma.astype(np.float32)
    mean32 = mean.astype(np.float32)
    rstd32 = rstd.astype(np.float32)

    reduce_axes = tuple(range(dy.ndim - gamma.ndim, dy.ndim))
    leading_axes = tuple(range(dy.ndim - gamma.ndim))
    h = np.float32(alpha) * x32 + gx32
    normalized = (h - mean32) * rstd32
    tmp = dy32 * gamma32
    avg_tmp = np.mean(tmp, axis=reduce_axes, keepdims=True, dtype=np.float32)
    avg_tmp_norm = np.mean(
        tmp * normalized, axis=reduce_axes, keepdims=True, dtype=np.float32
    )
    dgx32 = rstd32 * (tmp - avg_tmp - normalized * avg_tmp_norm)
    dx32 = np.float32(alpha) * dgx32
    dbeta = np.sum(dy32, axis=leading_axes, dtype=np.float32)
    dgamma = np.sum(dy32 * normalized, axis=leading_axes, dtype=np.float32)
    return {
        "dx": dx32.astype(output_dtype),
        "dgx": dgx32.astype(output_dtype),
        "dbeta": dbeta.astype(np.float32),
        "dgamma": dgamma.astype(np.float32),
    }


def _forward_loss(
    x: np.ndarray,
    gx: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    dy: np.ndarray,
    alpha: float,
    epsilon: float,
) -> float:
    h = alpha * x + gx
    mean = np.mean(h, axis=-1, keepdims=True)
    variance = np.mean((h - mean) ** 2, axis=-1, keepdims=True)
    normalized = (h - mean) / np.sqrt(variance + epsilon)
    return float(np.sum((normalized * gamma + beta) * dy))


def _finite_difference(
    value: np.ndarray,
    loss_fn,
    step: float = 1e-5,
) -> np.ndarray:
    grad = np.zeros_like(value, dtype=np.float64)
    for index in np.ndindex(value.shape):
        original = value[index]
        value[index] = original + step
        positive = loss_fn()
        value[index] = original - step
        negative = loss_fn()
        value[index] = original
        grad[index] = (positive - negative) / (2.0 * step)
    return grad


def run_self_test() -> None:
    rng = np.random.default_rng(20260713)
    alpha = 0.37
    epsilon = 1e-5
    x = rng.normal(size=(2, 5)).astype(np.float64)
    gx = rng.normal(size=(2, 5)).astype(np.float64)
    gamma = rng.normal(size=(5,)).astype(np.float64)
    beta = rng.normal(size=(5,)).astype(np.float64)
    dy = rng.normal(size=(2, 5)).astype(np.float64)

    h = alpha * x + gx
    mean = np.mean(h, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(np.mean((h - mean) ** 2, axis=-1, keepdims=True) + epsilon)
    golden = deep_norm_grad_reference(
        dy.astype(np.float32),
        x.astype(np.float32),
        gx.astype(np.float32),
        gamma.astype(np.float32),
        mean.astype(np.float32),
        rstd.astype(np.float32),
        alpha,
    )

    def loss_fn():
        return _forward_loss(x, gx, gamma, beta, dy, alpha, epsilon)

    numeric_x = _finite_difference(x, loss_fn)
    numeric_gx = _finite_difference(gx, loss_fn)
    numeric_gamma = _finite_difference(gamma, loss_fn)
    numeric_beta = _finite_difference(beta, loss_fn)
    np.testing.assert_allclose(golden["dx"], numeric_x, rtol=3e-3, atol=3e-3)
    np.testing.assert_allclose(golden["dgx"], numeric_gx, rtol=3e-3, atol=3e-3)
    np.testing.assert_allclose(golden["dgamma"], numeric_gamma, rtol=3e-3, atol=3e-3)
    np.testing.assert_allclose(golden["dbeta"], numeric_beta, rtol=3e-3, atol=3e-3)

    for dtype, shape in ((np.float32, (3, 7, 1000)), (np.float16, (2, 8193))):
        x_case = rng.normal(size=shape).astype(dtype)
        gx_case = rng.normal(size=shape).astype(dtype)
        dy_case = rng.normal(size=shape).astype(dtype)
        gamma_case = rng.normal(size=shape[-1:]).astype(dtype)
        h_case = np.float32(alpha) * x_case.astype(np.float32) + gx_case.astype(
            np.float32
        )
        mean_case = np.mean(h_case, axis=-1, keepdims=True, dtype=np.float32)
        var_case = np.mean(
            (h_case - mean_case) ** 2, axis=-1, keepdims=True, dtype=np.float32
        )
        rstd_case = 1.0 / np.sqrt(var_case + np.float32(epsilon))
        result = deep_norm_grad_reference(
            dy_case, x_case, gx_case, gamma_case, mean_case, rstd_case, alpha
        )
        np.testing.assert_allclose(
            result["dx"].astype(np.float32),
            np.float32(alpha) * result["dgx"].astype(np.float32),
            rtol=2e-3 if dtype == np.float16 else 1e-5,
            atol=2e-3 if dtype == np.float16 else 1e-5,
        )
        assert all(
            np.all(np.isfinite(value.astype(np.float32))) for value in result.values()
        )
    print("DeepNormGrad golden self-test: PASS")


def run_benchmark(iterations: int) -> None:
    rng = np.random.default_rng(42)
    shape = (32, 4096)
    x = rng.normal(size=shape).astype(np.float16)
    gx = rng.normal(size=shape).astype(np.float16)
    dy = rng.normal(size=shape).astype(np.float16)
    gamma = rng.normal(size=(shape[-1],)).astype(np.float16)
    h = np.float32(0.3) * x.astype(np.float32) + gx.astype(np.float32)
    mean = np.mean(h, axis=-1, keepdims=True, dtype=np.float32)
    rstd = 1.0 / np.sqrt(
        np.mean((h - mean) ** 2, axis=-1, keepdims=True, dtype=np.float32) + 1e-6
    )
    start = time.perf_counter()
    for _ in range(iterations):
        deep_norm_grad_reference(dy, x, gx, gamma, mean, rstd)
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / iterations
    print(
        f"NumPy golden benchmark: shape={shape}, dtype=float16, average={elapsed_ms:.3f} ms"
    )


def run_npz(input_path: Path, output_path: Path, alpha: float) -> None:
    with np.load(input_path) as data:
        effective_alpha = float(data["alpha"]) if "alpha" in data.files else alpha
        result = deep_norm_grad_reference(
            data["dy"],
            data["x"],
            data["gx"],
            data["gamma"],
            data["mean"],
            data["rstd"],
            effective_alpha,
        )
    np.savez(output_path, **result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--alpha", type=float, default=0.3)
    args = parser.parse_args()

    if args.input is not None:
        if args.output is None:
            parser.error("--output is required with --input")
        run_npz(args.input, args.output, args.alpha)
        return
    if args.benchmark:
        run_benchmark(args.iterations)
        return
    run_self_test()


if __name__ == "__main__":
    main()
