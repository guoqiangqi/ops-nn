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
leaky_relu_backward 算子 Golden 实现

PyTorch 与 NumPy 双实现，用于 NPU 精度验证。

校验：运行 python3 golden.py，必须输出 "All tests passed: True"

参考：
    - req_analysis_result/FusedBiasLeakyReluGrad/research/opensource/pytorch/formula.md
    - req_analysis_result/FusedBiasLeakyReluGrad/research/opensource/pytorch/code_design.md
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
    validate_output_basic,
    run_framework_comparison,
    print_failure_diagnosis,
)


def torch_leaky_relu_backward_golden(x, **params):
    """
    PyTorch 通过 autograd 计算 leaky_relu 反向梯度

    由于 leaky_relu_backward 不是公开 Python API，通过 forward + autograd 获得梯度。
    """
    import torch

    negative_slope = params.get("negative_slope", 0.01)

    if isinstance(x, np.ndarray):
        x_tensor = torch.from_numpy(x.copy())
    else:
        x_tensor = x.clone().detach()
    x_tensor.requires_grad_(True)

    y = torch.nn.functional.leaky_relu(x_tensor, negative_slope=negative_slope)
    grad_output = torch.ones_like(y)
    y.backward(grad_output)

    return x_tensor.grad.numpy()


def np_leaky_relu_backward_golden(x, **params):
    """
    NumPy 纯实现，与 PyTorch 源码计算逻辑一致

    公式：grad_input[i] = 1 if self[i] > 0 else negative_slope
    等效于 grad_input = grad_output * (1 if self > 0 else negative_slope) 当 grad_output 为全 1 时

    与 PyTorch kernel 源码实现逻辑一致：
    - self > 0 分支：乘 1 （即 bop）
    - self <= 0 分支：乘 negative_slope （即 bop * negval）
    """
    negative_slope = params.get("negative_slope", 0.01)
    x_f64 = x.astype(np.float64)
    result = np.where(x_f64 > 0, np.float64(1.0), np.float64(negative_slope))
    return result.astype(x.dtype)


def validate_output(x, y, **params):
    """校验输出正确性"""
    return validate_output_basic(x, y, **params)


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
        ((10, 20), np.float32, {"negative_slope": 0.2}),
        ((10, 20), np.float32, {"negative_slope": 0.0}),
        ((10, 20), np.float32, {"negative_slope": 1.0}),
    ]

    passed = run_framework_comparison(
        framework_golden=torch_leaky_relu_backward_golden,
        numpy_golden=np_leaky_relu_backward_golden,
        test_cases=test_cases,
        framework_name="PyTorch",
        op_name="leaky_relu_backward",
    )

    if not passed:
        print_failure_diagnosis(op_name="leaky_relu_backward", framework="PyTorch")
