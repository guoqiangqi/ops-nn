#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""SyncBNTrainingUpdate golden（TestSpec 范式）。

语义（与 op_graph/sync_bn_training_update_proto.h 的 REG_OP 和 README 公式一致）：

    running_mean_update = mean * momentum + running_mean * (1 - momentum)

输入（2）：mean / running_mean
属性（1）：momentum（float，默认 0.1）
输出（1）：running_mean_update

精度口径：
- 计算在 fp32 进行（两输入任一被 TTK Promote 到 fp64 时用 fp64 出真值）；
- 输出按 TTK 下发的 output dtype 单次舍入（fp16/bf16 走 RTNE，不做中间二次舍入）；
- kernel / geir 共用同一注册键（算子蛇形名），三方参考为 torch 独立实现的同一公式。
"""

__spec__ = {
    "sync_bn_training_update": "SyncBNTrainingUpdateKernelSpec",
    "SyncBNTrainingUpdate": "SyncBNTrainingUpdateKernelSpec",
}

import numpy as np
import torch

try:
    import ml_dtypes  # 导入后 numpy 才识别 "bfloat16" dtype 名
except ImportError:  # pragma: no cover
    ml_dtypes = None

_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
}


def _to_torch(a):
    """numpy -> torch，保留入参 dtype（Promote 语义：fp64 原样保留）。"""
    if isinstance(a, torch.Tensor):
        return a
    if isinstance(a, (int, float)):
        # 标量属性（如 momentum）按 Python 数值处理
        return torch.as_tensor(a)
    if a.dtype.name == "bfloat16":
        return torch.from_numpy(a.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(a)


def _compute_dtype(*tensors):
    """任一入参为 fp64 即 Promote 模式，用 fp64 算真值；否则 fp32 对齐算子内部精度。"""
    for tensor in tensors:
        if tensor.dtype == torch.float64:
            return torch.float64
    return torch.float32


def _to_numpy(tensor, dtype_name):
    """计算结果 -> numpy；bfloat16 经 uint16 位视图无损交付。"""
    if dtype_name == "bfloat16":
        if ml_dtypes is None:
            raise RuntimeError("bfloat16 output requires the ml_dtypes package")
        bits = tensor.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        return bits.view(ml_dtypes.bfloat16)
    if dtype_name in _TORCH_DTYPE:
        tensor = tensor.to(_TORCH_DTYPE[dtype_name])
    return tensor.detach().cpu().numpy()


def _compute(mean, running_mean, momentum):
    """running_mean_update = mean * momentum + running_mean * (1 - momentum)。

    运算顺序与 README 公式一致（先乘后加），避免把 momentum 提前合并成
    (mean - running_mean) * momentum + running_mean 引入额外舍入。
    """
    m = torch.as_tensor(momentum, dtype=mean.dtype)
    one_minus_m = torch.as_tensor(1.0, dtype=mean.dtype) - m
    return mean * m + running_mean * one_minus_m


_TOL = {
    "float32": {"standard": "mix_tolerance"},
    "float16": {"standard": "mix_tolerance"},
    "bfloat16": {"standard": "mix_tolerance"},
}


class _Compose:
    """三方竞品：按同一公式用 torch 独立实现（远端 GPU 执行）。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, mean, running_mean, momentum):
        out = _compute(mean, running_mean, momentum)
        return [out.to(mean.dtype)]


class SyncBNTrainingUpdateKernelSpec:
    """kernel + geir 共用。golden 收 numpy.ndarray，返 numpy.ndarray。

    参数顺序取自 op_graph/sync_bn_training_update_proto.h：
    INPUT(mean, running_mean) + ATTR(momentum)。
    """

    def golden(*inputs, **kwargs):
        tensors = [_to_torch(a) for a in inputs]
        mean, running_mean = tensors[0], tensors[1]
        momentum = float(kwargs.get("momentum", tensors[2] if len(tensors) > 2 else 0.1))
        compute = _compute_dtype(mean, running_mean)
        out = _compute(mean.to(compute), running_mean.to(compute), momentum)

        od = kwargs.get("output_dtypes") or []
        dtype_name = od[0][0] if od and isinstance(od[0], (list, tuple)) else (od[0] if od else None)
        return [_to_numpy(out, dtype_name)]

    third_party = {"torch": _Compose}
    tolerance = _TOL


# kernel 路由的显式注册（与 add_layer_norm 等兄弟算子一致；TTK 若走 __spec__ 亦兼容）
__golden__ = {"kernel": {"sync_bn_training_update": SyncBNTrainingUpdateKernelSpec.golden}}

if __name__ == "__main__":  # 本地数值自检（不依赖 TTK/设备）
    rng = np.random.default_rng(0)
    for dt in (np.float32, np.float16):
        mean = rng.normal(size=(3, 4)).astype(dt)
        rm = rng.normal(size=(3, 4)).astype(dt)
        got = SyncBNTrainingUpdateKernelSpec.golden(mean, rm, 0.1, output_dtypes=[mean.dtype.name])[0]
        want = (mean.astype("float32") * 0.1 + rm.astype("float32") * 0.9).astype(dt)
        assert got.dtype == want.dtype, (got.dtype, want.dtype)
        np.testing.assert_allclose(got.astype("float32"), want.astype("float32"), rtol=1e-6, atol=1e-7)
        print(f"self-check {dt.__name__}: ok, max_abs_diff="
              f"{np.max(np.abs(got.astype('float32') - want.astype('float32'))):.3e}")
