# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
FusedBiasLeakyReluGrad 算子 Golden 实现

TensorFlow 与 NumPy 双实现，用于 NPU 精度验证。
TF 中 LeakyReluGrad 和 BiasAddGrad 为独立算子，本文件分别实现并组合为融合算子。

校验：运行 python3 golden.py，必须输出 "All tests passed: True"

参考：
    - req_analysis_result/FusedBiasLeakyReluGrad/research/opensource/tensorflow/formula.md
    - req_analysis_result/FusedBiasLeakyReluGrad/research/opensource/tensorflow/code_design.md
"""

import numpy as np
import sys
import os

# 定位项目根
sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(
            os.path.dirname(
                os.path.dirname(
                    os.path.dirname(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    )
                )
            )
        ),
        "common",
        "scripts",
    ),
)
from golden_common import (
    compare_results,
)


# ============== LeakyReluGrad TensorFlow 实现 ==============


def tf_leaky_relu_grad_golden(gradients, features, alpha=0.2):
    """
    TensorFlow LeakyReluGrad 调用 golden
    使用 tf.raw_ops.LeakyReluGrad（无公开 tf.nn.* 接口）
    """
    import tensorflow as tf

    if isinstance(gradients, np.ndarray):
        gradients = tf.constant(gradients)
    if isinstance(features, np.ndarray):
        features = tf.constant(features)

    result = tf.raw_ops.LeakyReluGrad(
        gradients=gradients, features=features, alpha=alpha
    )

    return result.numpy() if hasattr(result, "numpy") else result


def np_leaky_relu_grad_golden(
    gradients: np.ndarray, features: np.ndarray, alpha: float = 0.2
) -> np.ndarray:
    """
    NumPy LeakyReluGrad 纯实现，与 TF 源码计算逻辑一致
    backprops = (features > 0) ? gradients : gradients * alpha
    """
    return np.where(features > 0, gradients, gradients * alpha)


# ============== BiasAddGrad TensorFlow 实现 ==============


def tf_bias_add_grad_golden(out_backprop, data_format="NHWC"):
    """
    TensorFlow BiasAddGrad 调用 golden
    使用 tf.raw_ops.BiasAddGrad（无公开 tf.nn.* 接口）
    """
    import tensorflow as tf

    if isinstance(out_backprop, np.ndarray):
        out_backprop = tf.constant(out_backprop)

    result = tf.raw_ops.BiasAddGrad(out_backprop=out_backprop, data_format=data_format)

    return result.numpy() if hasattr(result, "numpy") else result


def np_bias_add_grad_golden(
    out_backprop: np.ndarray, data_format: str = "NHWC"
) -> np.ndarray:
    """
    NumPy BiasAddGrad 纯实现
    output = sum over non-channel dimensions
    NHWC: channel 在最后一维, NCHW: channel 在 dim=1
    """
    if out_backprop.size == 0:
        channel_dim = (
            1
            if data_format == "NCHW"
            else out_backprop.shape[-1]
            if len(out_backprop.shape) > 0
            else 0
        )
        return np.zeros(channel_dim, dtype=out_backprop.dtype)

    if data_format == "NCHW":
        # sum over [B, ..., H, W] → keep C (dim=1)
        channel_idx = 1
        axes = tuple(i for i in range(out_backprop.ndim) if i != channel_idx)
        return out_backprop.sum(axis=axes)
    else:
        # NHWC: sum over all dims except last
        axes = tuple(range(out_backprop.ndim - 1))
        return out_backprop.sum(axis=axes)


# ============== FusedBiasLeakyReluGrad 组合实现 ==============


def tf_fused_bias_leaky_relu_grad_golden(
    gradients, features, alpha=0.2, data_format="NHWC"
):
    """
    TF 组合实现 FusedBiasLeakyReluGrad:
    dx = LeakyReluGrad(gradients, features, alpha)
    dbias = BiasAddGrad(gradients, data_format)
    """
    dx = tf_leaky_relu_grad_golden(gradients, features, alpha)
    dbias = tf_bias_add_grad_golden(gradients, data_format)
    return dx, dbias


def np_fused_bias_leaky_relu_grad_golden(
    gradients: np.ndarray,
    features: np.ndarray,
    alpha: float = 0.2,
    data_format: str = "NHWC",
):
    """
    NumPy 组合实现 FusedBiasLeakyReluGrad
    """
    dx = np_leaky_relu_grad_golden(gradients, features, alpha)
    dbias = np_bias_add_grad_golden(gradients, data_format)
    return dx, dbias


# ============== 校验与测试 ==============


def get_tolerance(dtype: np.dtype):
    """数据类型对应的容忍度"""
    if dtype == np.float16:
        return 1e-2, 1e-3
    elif dtype == np.float32:
        return 1e-5, 1e-5
    elif dtype == np.float64:
        return 1e-8, 1e-8
    else:
        return 1e-5, 1e-5


def run_leaky_relu_grad_tests():
    """测试 LeakyReluGrad: TF vs NumPy"""
    print("=" * 60)
    print("LeakyReluGrad 对比测试（TensorFlow vs NumPy）")
    print("=" * 60)

    test_cases = [
        ((10,), np.float32, {"alpha": 0.2}),
        ((5, 10), np.float32, {"alpha": 0.2}),
        ((2, 3, 4), np.float32, {"alpha": 0.3}),
        ((100, 100), np.float32, {"alpha": 0.1}),
        ((10, 20), np.float64, {"alpha": 0.2}),
        ((1,), np.float32, {"alpha": 0.2}),
        ((1, 1), np.float32, {"alpha": 0.5}),
        ((1000,), np.float32, {"alpha": 0.2}),
    ]

    all_passed = True
    seed = 42

    for i, (shape, dtype, params) in enumerate(test_cases):
        alpha = params.get("alpha", 0.2)
        print(f"\nTest {i + 1}: shape={shape}, dtype={dtype}, alpha={alpha}")

        try:
            np.random.seed(seed)
            x = np.random.randn(*shape).astype(dtype)
            grad = np.random.randn(*shape).astype(dtype)

            tf_result = tf_leaky_relu_grad_golden(grad, x, alpha=alpha)
            np_result = np_leaky_relu_grad_golden(grad, x, alpha=alpha)

            rtol, atol = get_tolerance(dtype)
            match, diff = compare_results(tf_result, np_result, rtol=rtol, atol=atol)

            print(f"  TF shape: {tf_result.shape}, NP shape: {np_result.shape}")
            print(f"  Match: {match}, Max diff: {diff:.2e}")

            if not match:
                all_passed = False

        except Exception as e:
            print(f"  [FAIL] Exception: {e}")
            all_passed = False

    print(f"\n{'=' * 60}")
    print(f"LeakyReluGrad all tests passed: {all_passed}")
    print("=" * 60)
    return all_passed


def run_bias_add_grad_tests():
    """测试 BiasAddGrad: TF vs NumPy"""
    print("\n" + "=" * 60)
    print("BiasAddGrad 对比测试（TensorFlow vs NumPy）")
    print("=" * 60)

    test_cases = [
        ((2, 3, 4, 5), np.float32, {"data_format": "NHWC"}),
        ((2, 3, 4, 5), np.float32, {"data_format": "NCHW"}),
        ((1, 2, 3), np.float32, {"data_format": "NHWC"}),
        ((4, 8, 16), np.float64, {"data_format": "NHWC"}),
        ((1, 10, 5, 5), np.float32, {"data_format": "NCHW"}),
    ]

    all_passed = True
    seed = 42

    for i, (shape, dtype, params) in enumerate(test_cases):
        data_format = params.get("data_format", "NHWC")
        print(f"\nTest {i + 1}: shape={shape}, dtype={dtype}, format={data_format}")

        try:
            np.random.seed(seed)
            x = np.random.randn(*shape).astype(dtype)

            tf_result = tf_bias_add_grad_golden(x, data_format=data_format)
            np_result = np_bias_add_grad_golden(x, data_format=data_format)

            rtol, atol = get_tolerance(dtype)
            match, diff = compare_results(tf_result, np_result, rtol=rtol, atol=atol)

            print(f"  TF shape: {tf_result.shape}, NP shape: {np_result.shape}")
            print(f"  Match: {match}, Max diff: {diff:.2e}")

            if not match:
                all_passed = False

        except Exception as e:
            print(f"  [FAIL] Exception: {e}")
            all_passed = False

    print(f"\n{'=' * 60}")
    print(f"BiasAddGrad all tests passed: {all_passed}")
    print("=" * 60)
    return all_passed


def run_fused_tests():
    """测试 FusedBiasLeakyReluGrad 组合: TF vs NumPy"""
    print("\n" + "=" * 60)
    print("FusedBiasLeakyReluGrad 组合对比测试（TensorFlow vs NumPy）")
    print("=" * 60)

    test_cases = [
        ((2, 3, 4, 5), np.float32, {"data_format": "NHWC", "alpha": 0.2}),
        ((2, 3, 4, 5), np.float32, {"data_format": "NCHW", "alpha": 0.2}),
        ((1, 4, 6, 6), np.float32, {"data_format": "NHWC", "alpha": 0.3}),
        ((2, 8, 4, 4), np.float64, {"data_format": "NCHW", "alpha": 0.2}),
    ]

    all_passed = True
    seed = 42

    for i, (shape, dtype, params) in enumerate(test_cases):
        alpha = params.get("alpha", 0.2)
        data_format = params.get("data_format", "NHWC")
        print(
            f"\nTest {i + 1}: shape={shape}, dtype={dtype}, format={data_format}, alpha={alpha}"
        )

        try:
            np.random.seed(seed)
            x = np.random.randn(*shape).astype(dtype)
            grad = np.random.randn(*shape).astype(dtype)

            tf_dx, tf_dbias = tf_fused_bias_leaky_relu_grad_golden(
                grad, x, alpha=alpha, data_format=data_format
            )
            np_dx, np_dbias = np_fused_bias_leaky_relu_grad_golden(
                grad, x, alpha=alpha, data_format=data_format
            )

            rtol, atol = get_tolerance(dtype)

            # 对比 dx
            dx_match, dx_diff = compare_results(tf_dx, np_dx, rtol=rtol, atol=atol)
            print(f"  dx: Match={dx_match}, Max diff={dx_diff:.2e}")

            # 对比 dbias
            db_match, db_diff = compare_results(
                tf_dbias, np_dbias, rtol=rtol, atol=atol
            )
            print(f"  dbias: Match={db_match}, Max diff={db_diff:.2e}")

            if not dx_match or not db_match:
                all_passed = False

        except Exception as e:
            print(f"  [FAIL] Exception: {e}")
            all_passed = False

    print(f"\n{'=' * 60}")
    print(f"FusedBiasLeakyReluGrad all tests passed: {all_passed}")
    print("=" * 60)
    return all_passed


if __name__ == "__main__":
    passed_lr = run_leaky_relu_grad_tests()
    passed_bias = run_bias_add_grad_tests()
    passed_fused = run_fused_tests()

    all_passed = passed_lr and passed_bias and passed_fused

    print("\n" + "=" * 60)
    print(f"All tests passed: {all_passed}")
    print("=" * 60)
