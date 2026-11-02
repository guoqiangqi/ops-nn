# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""FusedBiasLeakyReluGrad TTK TestSpec：为 kernel 路由补 third_party 竞品声明。

交付件的 ``cpu_golden.py`` 只有 ``__golden__``（kernel），没有 ``__spec__``/``third_party``，
因此 ``--compare cross_check`` 会因"无三方声明"判 ``GOLDEN_FAILURE``。本文件只补声明，
不改动交付件原件：

- ``golden`` 直接复用交付件实现（与内核同序：Compare/Select/Mul/Muls，fp16/bf16 先升 FP32）。
- ``third_party`` 取 PyTorch 自身对该反向的算子 ``aten::leaky_relu_backward``，再乘 ``scale``。
  ``spec.yaml`` 声明 ``reference_oracle.absent=true``（无单一 API 覆盖 BiasAdd+LeakyReLU+Scale
  三合一反向），故 ``scale`` 需外部相乘；``bias`` 已并入前向保存的 ``features``，不重复加。
- 不注册 ``aclnn`` 键：``aclnnFusedBiasLeakyReluGrad`` 公开 API 当前不存在（安装树只有
  ES 接口 ``EsFusedBiasLeakyReluGrad``），按结论 aclnn 通路待算子补齐 API 后再加。

用法（需 NPU 侧＋配好 ``remote.endpoints`` 的 XPU 远端）::

    python3 -m ttk kernel -i <cases.csv> --plat=Ascend950PR_9579 \
      --plugin <本文件绝对路径> --config ttk.conf.yaml --compare cross_check
"""

import importlib.util
from pathlib import Path

import numpy as np
import torch

_spec = importlib.util.spec_from_file_location(
    "_fblrg_cpu_golden", Path(__file__).with_name("cpu_golden.py")
)
cpu_golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cpu_golden)

__spec__ = {"fused_bias_leaky_relu_grad": "FusedBiasLeakyReluGradKernelSpec"}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}

_DEFAULT_NEGATIVE_SLOPE = 0.2
_DEFAULT_SCALE = 1.414213562373


def _attr(kwargs, key, camel, default):
    return float(kwargs.get(key, kwargs.get(camel, default)))


def _third_party_torch(y_grad, features, **kwargs):
    """竞品参考：PyTorch ``aten::leaky_relu_backward`` × ``scale``（float64 累加后回原 dtype）。"""
    negative_slope = _attr(
        kwargs, "negative_slope", "negativeSlope", _DEFAULT_NEGATIVE_SLOPE
    )
    scale = _attr(kwargs, "scale", "scale", _DEFAULT_SCALE)
    yg = torch.as_tensor(np.asarray(y_grad))
    ft = torch.as_tensor(np.asarray(features))
    grad = torch.ops.aten.leaky_relu_backward(yg, ft, negative_slope, False)
    return (grad.double() * scale).to(yg.dtype).cpu().numpy()


class FusedBiasLeakyReluGradKernelSpec:
    """Kernel 路径 np.ndarray -> np.ndarray；golden 复用交付件，third_party 走 torch。"""

    def golden(y_grad, features, **kwargs):
        return cpu_golden._fused_bias_leaky_relu_grad_golden(y_grad, features, **kwargs)

    third_party = {"torch": _third_party_torch}
    tolerance = _TOLERANCE
