# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU PyTorch BatchNorm forward/backward reference for TTK ACLNN cases.

Run with --plugin <operator>/tests/assets/golden.py --compare close.
Training saved statistics come from a matching PyTorch BatchNorm forward.
Disabled outputs must retain the sentinel value 13 supplied by the input hook.
"""

import numpy as np
import torch
import torch.nn.functional as F


def _as_cpu_tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    array = np.asarray(value)
    # torch.from_numpy does not accept ml_dtypes.bfloat16; fp32 is lossless here.
    if array.dtype.name == "bfloat16":
        return torch.from_numpy(array.astype(np.float32)).to(torch.bfloat16)
    return torch.from_numpy(array)


def _torch_dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        # Resolve Torch names before NumPy, which needs ml_dtypes for bfloat16.
        torch_dtype = getattr(torch, dtype, None)
        if isinstance(torch_dtype, torch.dtype):
            return torch_dtype
    return getattr(torch, np.dtype(dtype).name)


def _as_numpy(value):
    if value.dtype == torch.bfloat16:
        import ml_dtypes

        return value.float().numpy().astype(ml_dtypes.bfloat16)
    return value.numpy()


def _channel_first(value, data_format):
    value = _as_cpu_tensor(value).to(torch.float64)
    return (
        value.movedim(-1, 1).contiguous() if data_format in ("NHWC", "NDHWC") else value
    )


@torch.enable_grad()
def golden_batch_norm_grad_v3(
    grad_out,
    input,
    weight,
    running_mean,
    running_var,
    training=True,
    eps=1e-5,
    data_format="NCHW",
):
    """Use the PyTorch BatchNorm forward graph to obtain dx/dgamma/dbeta."""
    x = _channel_first(input, data_format).requires_grad_(True)
    dy = _channel_first(grad_out, data_format)
    gamma = _as_cpu_tensor(weight).to(torch.float64).requires_grad_(True)
    beta = torch.zeros_like(gamma, requires_grad=True)
    mean = None if training else _as_cpu_tensor(running_mean).to(torch.float64)
    var = None if training else _as_cpu_tensor(running_var).to(torch.float64)
    y = F.batch_norm(x, mean, var, gamma, beta, training=training, eps=eps)
    dx, dgamma, dbeta = torch.autograd.grad(y, (x, gamma, beta), grad_outputs=dy)
    if data_format in ("NHWC", "NDHWC"):
        dx = dx.movedim(1, -1)
    return dx, dgamma, dbeta


class AclnnBatchNormBackwardTestSpec:
    """ACLNN arguments follow the header; tensor output indexes are (7, 8, 9)."""

    def customize_inputs(
        grad_out,
        input,
        weight,
        running_mean,
        running_var,
        save_mean,
        save_invstd,
        training,
        eps,
        output_mask,
        grad_input,
        grad_weight,
        grad_bias,
        **kwargs,
    ):
        if training:
            data_format = kwargs.get("tensor_formats", ["NCHW"])[0]
            x = _channel_first(input, data_format)
            # Native forward exposes the same saved statistics used by F.batch_norm.
            _, mean, invstd = torch.native_batch_norm(
                x, None, None, None, None, True, 0.0, eps
            )
            for dst, value in ((save_mean, mean), (save_invstd, invstd)):
                if isinstance(dst, torch.Tensor):
                    dst.copy_(value.to(dst.dtype))
                else:
                    dst[...] = value.numpy().astype(dst.dtype)
        for output in (grad_input, grad_weight, grad_bias):
            if isinstance(output, torch.Tensor):
                output.fill_(13)
            else:
                output[...] = 13

    def golden(
        grad_out,
        input,
        weight,
        running_mean,
        running_var,
        save_mean,
        save_invstd,
        training,
        eps,
        output_mask,
        grad_input,
        grad_weight,
        grad_bias,
        **kwargs,
    ):
        initial_outputs = (grad_input, grad_weight, grad_bias)
        dtypes = kwargs.get("tensor_dtypes")
        output_dtypes = dtypes[7:10] if dtypes else [x.dtype for x in initial_outputs]
        data_format = kwargs.get("tensor_formats", ["NCHW"])[0]
        outputs = golden_batch_norm_grad_v3(
            grad_out,
            input,
            weight,
            running_mean,
            running_var,
            training,
            eps,
            data_format,
        )
        outputs = tuple(
            (value if enabled else _as_cpu_tensor(initial).clone()).to(
                _torch_dtype(dtype)
            )
            for value, enabled, initial, dtype in zip(
                outputs, output_mask, initial_outputs, output_dtypes
            )
        )
        if kwargs.get("use_numpy", False):
            return tuple(_as_numpy(value) for value in outputs)
        return outputs


def _kernel_input_format(kwargs, index=0):
    """从 CSV 下发的 input_formats / tensor_formats 取第 index 个输入的声明格式。"""
    fmts = kwargs.get("input_formats")
    if fmts is None:
        fmts = kwargs.get("tensor_formats")
    if not fmts:
        return ""
    if isinstance(fmts, str):
        fmts = (fmts,)
    try:
        return str(fmts[index]).upper() if fmts[index] is not None else ""
    except (IndexError, TypeError):
        return ""


def _kernel_channel_axis(shape, weight, fmt=""):
    """通道轴：优先用声明格式（NHWC/NDHWC 末轴，其余 1），格式缺失才按 weight 长度回退。"""
    fmt = (fmt or "").upper()
    if fmt in ("NHWC", "NDHWC", "NLC"):
        return len(shape) - 1
    if fmt in ("NCHW", "NCDHW", "NC"):
        return 1
    size = int(np.asarray(weight).size)
    if len(shape) >= 2 and shape[1] == size:
        return 1
    if shape[-1] == size:
        return len(shape) - 1
    return 1


def _kernel_cast(value, dtype_name):
    name = str(dtype_name).lower()
    if name == "bfloat16":
        import ml_dtypes  # 延迟导入，缺依赖时给出明确错误

        return np.asarray(value).astype(np.float32).astype(ml_dtypes.bfloat16)
    return np.asarray(value).astype(np.dtype(name))


def batch_norm_grad_v3_kernel_golden(
    dy, x, weight, running_mean, running_var, save_mean, save_rstd,
    is_training=True, epsilon=1e-5, output_mask=(True, True, True), **kwargs
):
    """Kernel 级真值：输入为 numpy，输出 dx/dweight/dbias（numpy）。

    语义来源 op_graph/batch_norm_grad_v3_proto.h：
      xhat = (x - save_mean) * save_rstd
      dx     = (dy - mean(dy) - xhat * mean(dy * xhat)) * save_rstd * weight
      dweight= sum(dy * xhat)   dbias = sum(dy)
    训练态用 save_mean/save_rstd，dx 含 mean(dy)/mean(dy*xhat) 修正项；推理态用
    running_mean/running_var 且梯度不经过统计量，dx = dy * rstd * weight。
    归约轴 = 除通道轴外全部轴；通道轴优先取 CSV 声明格式（input_formats/tensor_formats），
    格式缺失时按 weight 长度回退。
    output_mask 非全 true 时 kernel 不写出失能输出、无确定真值，golden 显式拒绝而不是静默给出
    与 mask 无关的值。
    """
    masks = tuple(output_mask) if output_mask is not None else (True, True, True)
    if len(masks) != 3:
        raise ValueError(f"output_mask 必须为 3 元组，实际 {masks!r}")
    if not all(masks):
        raise NotImplementedError(
            "batch_norm_grad_v3 kernel golden 不支持 output_mask 失能输出（内核不写出，无确定真值）"
        )

    x_np = np.asarray(x, dtype=np.float64)
    dy_np = np.asarray(dy, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    axis = _kernel_channel_axis(x_np.shape, weight, _kernel_input_format(kwargs, 1))
    xc = np.moveaxis(x_np, axis, 1)
    dyc = np.moveaxis(dy_np, axis, 1)
    red = (0,) + tuple(range(2, xc.ndim))
    shape = [1] * xc.ndim
    shape[1] = -1
    if is_training:
        mu = np.asarray(save_mean, dtype=np.float64).reshape(shape)
        rstd = np.asarray(save_rstd, dtype=np.float64).reshape(shape)
        xhat = (xc - mu) * rstd
        mean_dy = dyc.mean(axis=red, keepdims=True)
        mean_dy_xhat = (dyc * xhat).mean(axis=red, keepdims=True)
        dx = (dyc - mean_dy - xhat * mean_dy_xhat) * rstd * w.reshape(shape)
    else:
        # 推理态：归一化使用固定 running 统计量，梯度不经过 mean/var，dx = dy * rstd * gamma
        mu = np.asarray(running_mean, dtype=np.float64).reshape(shape)
        rstd = 1.0 / np.sqrt(np.asarray(running_var, dtype=np.float64).reshape(shape) + float(epsilon))
        xhat = (xc - mu) * rstd
        dx = dyc * rstd * w.reshape(shape)
    dx = np.moveaxis(dx, 1, axis)
    out_dtypes = kwargs.get("output_dtypes") or ()
    dy_dtype = str(np.asarray(dy).dtype)

    def _dt(i):
        if len(out_dtypes) > i and out_dtypes[i] is not None:
            return str(out_dtypes[i])
        return dy_dtype

    if not is_training:
        # 推理态 kernel（apt.cpp 两个 INFER 分支）只写 dx，dweight/dbias 输出地址根本没传入，
        # 缓冲保持框架初值；TTK 只有 golden=None 才跳过比较（comparison.validate_outputs:
        # golden None → SUPPRESSED+PASS）。这里必须返回 None，否则拿未写缓冲做逐元素比较
        # 会产生假失败（review bartonfang 2026-11-06 20:35）。
        return [_kernel_cast(dx, _dt(0)), None, None]
    dweight = (dyc * xhat).sum(axis=red)
    dbias = dyc.sum(axis=red)
    values = (dx, dweight, dbias)
    return [_kernel_cast(v, _dt(i)) for i, v in enumerate(values)]


class BatchNormGradV3KernelTestSpec:
    golden = staticmethod(batch_norm_grad_v3_kernel_golden)


__spec__ = {
    "aclnnBatchNormBackward": "AclnnBatchNormBackwardTestSpec",
    "batch_norm_grad_v3": "BatchNormGradV3KernelTestSpec",
}
