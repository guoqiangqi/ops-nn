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

"""RmsNormGrad 算子测试规范（TTK TestSpec）。

kernel / GEIR = rms_norm_grad（numpy 入/出）：RMSNorm 反向。
    norm_x = x * rstd
    dgamma = sum(dy * norm_x, reduce_axes)
    dx = (dy * gamma - norm_x * mean(dy * gamma * norm_x, reduce_axes)) * rstd
归约轴为 rstd 覆盖的前导维（rstd.shape），gamma 覆盖末维（gamma.shape）；
rstd 为前向保存的 1/Rms(x)。真值在 FP64 完成。

aclnn = aclnnRmsNormGrad（torch 入/出）：out = (dx, dgamma)；
e2e = torch_npu.npu_rms_norm_grad（torch 入/出）。
无原生 torch 反向接口，所有场景用 torch 小算子拼接实现。
"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    ml_dtypes = None

__spec__ = {
    "rms_norm_grad": "RmsNormGradSpec",
    "RmsNormGrad": "RmsNormGradSpec",
    "aclnnRmsNormGrad": "AclnnRmsNormGradSpec",
    "torch_npu.npu_rms_norm_backward": "TorchRmsNormGradSpec",
}


def _np_to_torch(array):
    """numpy → torch CPU 张量（bf16 经 uint16 位视图无损转换）。"""
    array = np.ascontiguousarray(array)
    if ml_dtypes is not None and array.dtype == np.dtype(ml_dtypes.bfloat16):
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _torch_to_numpy(tensor, np_dtype):
    """torch CPU 张量 → numpy，按输出 dtype 转换（bf16 经 uint16 位视图）。"""
    np_dtype = np.dtype(np_dtype)
    if np_dtype.name == "bfloat16":
        tensor = tensor.to(torch.bfloat16).contiguous()
        return tensor.view(torch.uint16).numpy().view(np_dtype)
    return np.ascontiguousarray(tensor.numpy().astype(np_dtype, copy=False))


def _rms_norm_grad_torch(dy, x, rstd, gamma):
    """RMSNorm 反向核心（torch 张量入/出，FP64 数学参考）。"""
    dy_c = dy.to(torch.float64)
    x_c = x.to(torch.float64)
    rstd_c = rstd.to(torch.float64)
    gamma_c = gamma.to(torch.float64)

    n = rstd_c.numel()
    d = gamma_c.numel()

    if n == 0:
        # 空 batch：dx 为空（shape 同 x），dgamma 全零
        dx = torch.zeros(x_c.shape, dtype=torch.float64)
        dgamma = torch.zeros(gamma_c.shape, dtype=torch.float64)
        return dx, dgamma

    x_2d = x_c.reshape(n, d)
    gamma_2d = gamma_c.reshape(1, d)
    dy_2d = dy_c.reshape(n, d)
    rstd_2d = rstd_c.reshape(n, 1)

    norm_x = x_2d * rstd_2d
    dy_gamma = dy_2d * gamma_2d
    dgamma = torch.sum(dy_2d * norm_x, dim=0)
    dx = (
        dy_gamma - norm_x * torch.mean(dy_gamma * norm_x, dim=-1, keepdim=True)
    ) * rstd_2d

    return dx.reshape(x.shape), dgamma.reshape(gamma.shape)


class RmsNormGradXpuRef:
    """torch 三方标杆（交叉比对）：输入为设备侧 torch.Tensor，按输入 dtype 回写。"""

    def __call__(self, dy, x, rstd, gamma, **kwargs):
        dx, dgamma = _rms_norm_grad_torch(dy, x, rstd, gamma)
        return [dx.to(dy.dtype), dgamma.to(torch.float32)]


class RmsNormGradSpec:
    """kernel/GEIR 流程：numpy 入/出，输出 (dx, dgamma)。"""

    @staticmethod
    def golden(dy, x, rstd, gamma, **kwargs):
        """参数名与顺序跟随 rms_norm_grad_def.cpp 的输入（dy/x/rstd/gamma），不含输出。"""
        dy_t = _np_to_torch(dy)
        x_t = _np_to_torch(x)
        rstd_t = _np_to_torch(rstd)
        gamma_t = _np_to_torch(gamma)
        dx, dgamma = _rms_norm_grad_torch(dy_t, x_t, rstd_t, gamma_t)
        return _torch_to_numpy(dx, dy.dtype), _torch_to_numpy(dgamma, np.float32)

    third_party = {"torch": RmsNormGradXpuRef}


class AclnnRmsNormGradSpec:
    """aclnn 流程（aclnnRmsNormGrad）：torch 入/出，输出 [dx, dgamma]。"""

    @staticmethod
    def golden(dy, x, rstd, gamma, dx_out=None, dgamma_out=None, **kwargs):
        """参数跟随 aclnnRmsNormGradGetWorkspaceSize（不含 workspaceSize 与 executor）。"""
        dx, dgamma = _rms_norm_grad_torch(dy, x, rstd, gamma)
        return [dx.to(dy.dtype), dgamma.to(torch.float32)]

    third_party = {"torch": RmsNormGradXpuRef}


class TorchRmsNormGradSpec:
    """e2e 流程（torch_npu.npu_rms_norm_backward）：torch 入/出。

    torch_npu 签名：npu_rms_norm_backward(dy, self, gamma, rstd) -> (dx, dgamma)，
    参数序与 aclnnRmsNormGrad（dy, x, rstd, gamma）在 gamma/rstd 上相反。
    """

    @staticmethod
    def golden(dy, self_, gamma, rstd, **kwargs):
        dx, dgamma = _rms_norm_grad_torch(dy, self_, rstd, gamma)
        return [dx.to(dy.dtype), dgamma.to(torch.float32)]

    third_party = {"torch": RmsNormGradXpuRef}
