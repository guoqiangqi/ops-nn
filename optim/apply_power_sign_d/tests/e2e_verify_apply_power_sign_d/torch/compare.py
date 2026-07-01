#!/usr/bin/env python3
"""
精度比对模块 - ApplyPowerSign

浮点计算: MERE/MARE Threshold 方法
"""

import torch

FLOAT_THRESHOLDS = {
    torch.float16: 2 ** (-10),
    torch.bfloat16: 2 ** (-7),
    torch.float32: 2 ** (-13),
    torch.float64: 2 ** (-13),
}


def _get_threshold(dtype: torch.dtype) -> float:
    return FLOAT_THRESHOLDS.get(dtype, 2 ** (-13))


def _compare_float(golden: torch.Tensor, actual: torch.Tensor) -> bool:
    golden_f = golden.flatten().float()
    actual_f = actual.flatten().float()

    eps = torch.finfo(golden.dtype).tiny
    relative_errors = (golden_f - actual_f).abs() / (golden_f.abs() + eps)
    mere = relative_errors.mean().item()
    mare = relative_errors.max().item()

    threshold = _get_threshold(golden.dtype)
    mare_threshold = 10 * threshold

    mere_pass = mere < threshold
    mare_pass = mare < mare_threshold
    passed = mere_pass and mare_pass

    if not passed:
        print(f"    MERE: {mere:.6e} (threshold: {threshold:.6e}) {'PASS' if mere_pass else 'FAIL'}")
        print(f"    MARE: {mare:.6e} (threshold: {mare_threshold:.6e}) {'PASS' if mare_pass else 'FAIL'}")
        diff = (golden_f - actual_f).abs()
        max_idx = diff.argmax().item()
        print(f"    max diff at [{max_idx}] Golden={golden_f[max_idx].item():.6f}, "
              f"Actual={actual_f[max_idx].item():.6f}")

    return passed


def compare_results(golden: torch.Tensor, actual: torch.Tensor) -> bool:
    """比对 golden 与实际结果"""
    if golden.dtype.is_floating_point:
        return _compare_float(golden, actual)
    else:
        return torch.equal(golden, actual)
