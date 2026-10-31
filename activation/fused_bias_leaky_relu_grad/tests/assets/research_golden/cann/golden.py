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
FusedBiasLeakyReluGrad 算子 Golden 实现（CANN）

纯 NumPy 实现，基于 formula.md 中的数学公式编写，用于 NPU 精度验证。

校验：运行 python3 golden.py，必须输出 "All tests passed: True"

参考：req_analysis_result/FusedBiasLeakyReluGrad/research/cann/formula.md
"""

import numpy as np
import sys
import os

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(
            os.path.dirname(
                os.path.dirname(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                )
            )
        ),
        "common",
        "scripts",
    ),
)
from golden_common import (
    validate_output_basic,
    run_test_suite,
    compare_results,
    print_failure_diagnosis,
)

NEGATIVE_SLOPE_DEFAULT = 0.2  # 来源: formula.md:常量系数, experiment_ops.h:537
SCALE_DEFAULT = (
    1.414213562373  # 来源: formula.md:常量系数, sqrt(2), experiment_ops.h:538
)


def np_FusedBiasLeakyReluGrad_golden(x: np.ndarray, **params) -> np.ndarray:
    """
    NumPy 纯实现，基于 formula.md 中的数学公式

    x 视为 features（前向特征图），在内部生成随机 y_grad（上游梯度）进行验证。

    实现要点：
        - 公式: x_grad = y_grad * scale * (1 if features > 0 else negative_slope)
        - 无特殊数值稳定性处理，直接使用 numpy 的条件选择
        - 按 formula.md 中的公式步骤组织代码
    """
    negative_slope = params.get("negative_slope", NEGATIVE_SLOPE_DEFAULT)
    scale = params.get("scale", SCALE_DEFAULT)
    seed = params.get("seed", 42)

    np.random.seed(seed)
    y_grad = np.random.randn(*x.shape).astype(x.dtype)

    # Step 1: features > 0 判断
    positive_mask = x > 0

    # Step 2: 按正负区域计算梯度系数
    coef = np.where(positive_mask, 1.0, negative_slope)

    # Step 3: x_grad = y_grad * scale * coef
    y = y_grad.astype(np.float64)
    x_grad = y * scale * coef.astype(np.float64)

    return x_grad.astype(x.dtype)


def validate_output(x: np.ndarray, y: np.ndarray, **params) -> dict:
    results = validate_output_basic(x, y, **params)

    negative_slope = params.get("negative_slope", NEGATIVE_SLOPE_DEFAULT)
    scale = params.get("scale", SCALE_DEFAULT)
    seed = params.get("seed", 42)

    np.random.seed(seed)
    y_grad = np.random.randn(*x.shape).astype(x.dtype)

    positive_mask = x > 0
    expected = np.where(
        positive_mask,
        y_grad.astype(np.float64) * scale,
        y_grad.astype(np.float64) * scale * negative_slope,
    ).astype(x.dtype)

    match, diff = compare_results(expected, y)
    results["correct_gradient"] = (match, f"max diff vs expected: {diff:.2e}")

    return results


if __name__ == "__main__":
    test_cases = [
        ((10,), np.float32),
        ((5, 10), np.float32),
        ((2, 3, 4), np.float32),
        ((100, 100), np.float32),
        ((10, 20), np.float64),
        ((10, 20), np.float16),
        ((1,), np.float32),
        ((1, 1), np.float32),
        ((1000,), np.float32),
        ((10, 20), np.float32, {"negative_slope": 0.01}),
        ((10, 20), np.float32, {"negative_slope": 0.5}),
        ((10, 20), np.float32, {"scale": 2.0}),
    ]

    passed = run_test_suite(
        golden_func=np_FusedBiasLeakyReluGrad_golden,
        test_cases=test_cases,
        validate_func=validate_output,
        op_name="FusedBiasLeakyReluGrad",
    )

    if not passed:
        print_failure_diagnosis(op_name="FusedBiasLeakyReluGrad")
