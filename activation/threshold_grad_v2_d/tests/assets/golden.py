#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import numpy as np
import torch

__spec__ = {
    "threshold_grad_v2_d": "ThresholdGradV2DKernelSpec",
    "aclnnThresholdBackward": "AclnnThresholdBackwardSpec",
    "torch.ops.aten.threshold_backward": "ThresholdBackwardE2eSpec",
}

__golden__ = {
    "aclnn": {
        "aclnnThresholdBackward": "aclnn_threshold_backward_golden",
    },
    "kernel": {"threshold_grad_v2_d": "threshold_grad_v2_d_golden"},
}

# 浮点走 cross_check 三方交叉校验（依赖 third_party + XPU endpoint，见文末说明）；
# 整型输出差 1 即错，走 binary_equal（cross_check 也仅支持 fp16/bf16/fp32）。
_TOL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "int8": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
}

# E2E 通路的 golden 与三方标杆同为 torch aten（ATen CPU 参照 vs XPU 竞品同源），
# cross_check 的比值判据退化（竞品误差恒 0），浮点走本地混合容差即可；
# 整型同上走 binary_equal（E2E 比对层对整型输出亦恒为逐位比对，此处显式声明）。
_TOL_E2E = {
    "float32": {"standard": "mix_tolerance"},
    "float16": {"standard": "mix_tolerance"},
    "bfloat16": {"standard": "mix_tolerance"},
    "int8": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
}

_INT32_MIN_AS_FLOAT = -2147483648.0
_INT32_MAX_AS_FLOAT = 2147483647.0


def _numpy_to_torch_tensor(array):
    if "bfloat16" in array.dtype.name:
        return torch.from_numpy(np.asarray(array).view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(np.asarray(array))


def _torch_to_numpy_tensor(tensor):
    if tensor.dtype == torch.bfloat16:
        from ml_dtypes import bfloat16

        return tensor.view(torch.int16).numpy().view(dtype=bfloat16)
    return tensor.numpy()


def _threshold_grad_v2_d_compute(grad_output, self_t, threshold):
    """backprops = features > threshold ? gradients : 0, following the kernel DAG:
    fp16/bf16/fp32/int8/uint8 inputs are cast to float32 and compared with the
    host-narrowed (float32) threshold, then the selected gradient is cast back
    (exact round-trip); int32 inputs compare in int32 against the truncated
    threshold (host rejects out-of-int32-range values, mirrored here).
    """
    grad_output, self_t = torch.broadcast_tensors(grad_output, self_t)
    thres = float(threshold)
    if grad_output.dtype == torch.int32:
        if np.isfinite(thres) and _INT32_MIN_AS_FLOAT <= thres < _INT32_MAX_AS_FLOAT:
            mask = self_t > int(thres)
        else:
            mask = self_t.to(torch.float64) > thres
    else:
        with np.errstate(over="ignore"):
            thres_f32 = np.float32(thres)
        mask = self_t.to(torch.float32) > thres_f32
    return torch.where(mask, grad_output, torch.zeros_like(grad_output))


def threshold_grad_v2_d_golden(gradients, features, threshold, **kwargs):
    """
    Kernel golden for threshold_grad_v2_d (also reused by GEIR).
    All the parameters follow @threshold_grad_v2_d_def.cpp without outputs.
    All the input Tensors are numpy.ndarray; threshold is the float attribute.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        [backprops]
    """
    grad = _numpy_to_torch_tensor(gradients)
    self_t = _numpy_to_torch_tensor(features)
    return [_torch_to_numpy_tensor(_threshold_grad_v2_d_compute(grad, self_t, threshold))]


def aclnn_threshold_backward_golden(gradOutput, selfT, threshold, out=None, **kwargs):
    """
    Aclnn golden for aclnnThresholdBackward.
    All the parameters follow aclnnThresholdBackwardGetWorkspaceSize without
    workspaceSize & executor. All the input Tensors are torch.Tensor.

    The scalar is narrowed via aclScalar::ToFloat() first; |threshold| <=
    float32 epsilon dispatches to l0op::ReluGrad (res = gradOutput * (self > 0),
    producing -0.0 for negative gradients), otherwise to
    l0op::ThresholdGradV2D (select semantics).

    Returns:
        [out]
    """
    thres = float(threshold)
    with np.errstate(over="ignore"):
        thres_f32 = float(np.float32(thres))
    if abs(thres_f32) <= np.finfo(np.float32).eps:
        result = gradOutput * (selfT > 0)
    else:
        result = _threshold_grad_v2_d_compute(gradOutput, selfT, thres_f32)
    return [result]


def _to_float(value):
    return float(value.item()) if isinstance(value, torch.Tensor) else float(value)


# ----------------------------------------------------------------------------
# torch 三方标杆（third_party["torch"]）: 用 ATen 自有的 threshold_backward 作
# 独立参照——与本仓 golden（手写公式）实现来源不同，避免 golden 与被测 kernel
# 犯同类错误掩盖精度短板。语义已对齐（torch 2.7.1 CPU 实测）:
#   - select 语义 x <= threshold ? 0 : grad（-0.0 为 +0.0，cross_check 按比值
#     判定不受影响）; NaN self 判 False 走透传 grad，与本算子 DAG 一致;
#   - 全 dtype 可跑（fp16/bf16/fp32/int32/int8/uint8），cross_check 仅浮点启用;
#   - 保持算子自身 dtype 计算（不升精度），内核误差才有可比对象。
#
# 入参绑定: 张量形参名随通路/安装而异——kernel 通路 pool key 取自安装侧
# op_info（gradients/features 或 input_gradient/input_feature 或 gradOutput/self），
# aclnn 通路取自头文件（gradOutput/self，其中 self 与 Python 保留名冲突、无法
# 按名注入），e2e 通路取自 aten schema（grad_output/self，且 pool 无 param_order、
# attrs 在前）。故张量一律经 *args 按定义顺序位置接收，threshold 属性名在所有
# 通路稳定，按关键字接收。
# ----------------------------------------------------------------------------
class _ThresholdGradTorchCompose:
    def __call__(self, *args, threshold=None, **kwargs):
        grad, self_t = args[0], args[1]
        if threshold is None and len(args) > 2:
            threshold = args[2]
        return [torch.ops.aten.threshold_backward(grad, self_t, _to_float(threshold))]


def threshold_backward_e2e_golden(gradOutput, selfT, threshold, **kwargs):
    """
    E2E golden for torch.ops.aten.threshold_backward.
    Parameters follow the aten schema (grad_output / self / threshold) without
    outputs; tensors are CPU torch.Tensor bound positionally via the param
    plan. Runs the ATen CPU kernel as the reference against the torch_npu
    dispatch (aten::threshold_backward -> aclnnThresholdBackward).

    Returns:
        [output]
    """
    return [torch.ops.aten.threshold_backward(gradOutput, selfT, _to_float(threshold))]


class ThresholdGradV2DKernelSpec:
    golden = staticmethod(threshold_grad_v2_d_golden)
    third_party = {"torch": _ThresholdGradTorchCompose}
    tolerance = _TOL


class AclnnThresholdBackwardSpec:
    golden = staticmethod(aclnn_threshold_backward_golden)
    third_party = {"torch": _ThresholdGradTorchCompose}
    tolerance = _TOL


class ThresholdBackwardE2eSpec:
    golden = staticmethod(threshold_backward_e2e_golden)
    third_party = {"torch": _ThresholdGradTorchCompose}
    tolerance = _TOL_E2E


# e2e 通路说明: torch.ops.aten.threshold_backward 的 NPU 侧由 torch_npu 的
# PrivateUse1 kernel 分派到 aclnnThresholdBackward（本算子交付的 API），golden 侧
# 走 ATen CPU kernel，两侧实现来源独立。
# ⚠️ ATen 对整型张量会把 threshold 收窄到张量 dtype（向零截断），而本算子
# int8/uint8 内核按 fp32 与 threshold 比较——负小数阈值时两者语义分叉（如
# self=-2, threshold=-2.5: ATen 判 0，本算子透传 grad），属真实语义差异，
# E2E 用例的整型 dtype 请用整数值 threshold（浮点 dtype 不受影响）。
#
# Not registered in __spec__:
# - tf / ONNX / 融合 pass: 均未交付。
#
# cross_check 运行前提（fail-closed，无 third_party 输出即 GOLDEN_FAILURE）:
# 需可达的 XPU endpoint（ttk.conf.yaml 的 remote.endpoints 或 --config 指定），
# 例如本机 CPU 服务: python3 -m ttk.remote.server.xpu_server --port 9090 --devices cpu
# 无 endpoint 环境跑浮点用例可用 --compare mixed 退回本地混合容差。
