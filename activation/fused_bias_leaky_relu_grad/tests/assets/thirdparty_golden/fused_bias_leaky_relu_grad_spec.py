# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""FusedBiasLeakyReluGrad TTK TestSpec（kernel 路由，自包含）。

- ``golden``：numpy 手写公式，对齐内核语义（fp16/bf16 先升 FP32 → Compare/Select →
  Mul → Muls，``features==0`` 归负半轴），输出窄回算子输出 dtype。
- ``third_party``：竞品参考 ``aten::leaky_relu_backward`` × ``scale``，入口升 FP32
  对齐内核中间精度、出口窄回，与 golden 走不同实现路径（torch vs numpy）。
- 不注册 ``aclnn`` 键：``aclnnFusedBiasLeakyReluGrad`` 公开 API 当前不存在。

用法（需 NPU 侧＋配好 ``remote.endpoints`` 的 XPU 远端）::

    python3 -m ttk kernel -i <cases.csv> --plat=Ascend950PR_9579 \
      --plugin <本文件绝对路径> --config ttk.conf.yaml --compare cross_check
"""

import numpy as np
import torch

try:
    from ml_dtypes import bfloat16 as _BF16
except ImportError:
    _BF16 = None

__spec__ = {"fused_bias_leaky_relu_grad": "FusedBiasLeakyReluGradKernelSpec"}
__golden__ = {"kernel": {"fused_bias_leaky_relu_grad": "_golden"}}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}

_DEFAULT_NEGATIVE_SLOPE = 0.2
_DEFAULT_SCALE = 1.414213562373


# ---------------------------------------------------------------------------
# dtype helpers
# ---------------------------------------------------------------------------


def _is_bf16(arr):
    return arr.dtype.kind == "V" and arr.dtype.itemsize == 2


def _bf16_to_f32(arr):
    u16 = arr.view(np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).copy()


def _promote_to_fp32(arr):
    """FP16/BF16 升 FP32；FP32/FP64 保持不变（不降精度）。"""
    if arr is None:
        return None
    if arr.dtype == np.float16:
        return arr.astype(np.float32)
    if _is_bf16(arr):
        return _bf16_to_f32(arr)
    return arr


def _flatten_dtypes(output_dtypes):
    if output_dtypes and isinstance(output_dtypes[0], (list, tuple)):
        return list(output_dtypes[0])
    return list(output_dtypes or [])


def _resolve_output_dtype(kwargs, y_grad):
    flat = _flatten_dtypes(kwargs.get("output_dtypes"))
    if flat and flat[0] is not None:
        return flat[0]
    return np.asarray(y_grad).dtype


def _narrow(arr, tgt):
    if isinstance(tgt, str) and tgt in ("bfloat16", "bf16") and _BF16 is not None:
        return arr.astype(_BF16)
    return arr.astype(tgt)


def _attr(kwargs, key, camel, default):
    return float(kwargs.get(key, kwargs.get(camel, default)))


# ---------------------------------------------------------------------------
# golden / third_party
# ---------------------------------------------------------------------------


def _golden(y_grad, features, **kwargs):
    negative_slope = _attr(
        kwargs, "negative_slope", "negativeSlope", _DEFAULT_NEGATIVE_SLOPE
    )
    scale = _attr(kwargs, "scale", "scale", _DEFAULT_SCALE)

    yg = _promote_to_fp32(np.asarray(y_grad))
    ft = _promote_to_fp32(np.asarray(features))

    # Step 1: coef = where(features > 0, 1.0, negative_slope)
    coef = np.where(ft > 0, np.float32(1.0), np.float32(negative_slope))
    # Step 2/3: x_grad = y_grad * coef * scale（NPU 顺序）
    x_grad = yg * coef * np.float32(scale)

    return _narrow(x_grad, _resolve_output_dtype(kwargs, y_grad))


def _tp_to_tensor(t):
    """third_party 入参归一为 torch.Tensor（三方采集前框架可能已转 torch）。"""
    if isinstance(t, torch.Tensor):
        return t
    a = np.asarray(t)
    if _is_bf16(a) and _BF16 is not None:
        a = a.view(_BF16)
        return torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16)
    return torch.from_numpy(a)


class _TorchThirdParty:
    """竞品参考：``aten::leaky_relu_backward`` × ``scale``，入口升 FP32、出口窄回。"""

    def __init__(
        self, *, negative_slope=_DEFAULT_NEGATIVE_SLOPE, scale=_DEFAULT_SCALE, **kwargs
    ):
        self.negative_slope = float(negative_slope)
        self.scale = float(scale)

    def __call__(self, y_grad, features, **kwargs):
        yg = _tp_to_tensor(y_grad)
        ft = _tp_to_tensor(features)

        # 入口加宽：fp16/bf16 → fp32，对齐内核中间精度
        seen = []
        if yg.dtype in (torch.float16, torch.bfloat16):
            seen.append(yg.dtype)
            yg = yg.float()
        if ft.dtype in (torch.float16, torch.bfloat16):
            ft = ft.float()

        grad = torch.ops.aten.leaky_relu_backward(yg, ft, self.negative_slope, False)
        out = grad * self.scale

        # 出口窄回：对齐内核 CAST_RINT
        return out.to(seen[0]) if seen else out


class FusedBiasLeakyReluGradKernelSpec:
    """Kernel 路径 np.ndarray -> np.ndarray。"""

    golden = staticmethod(_golden)
    third_party = {"torch": _TorchThirdParty}
    tolerance = _TOLERANCE
