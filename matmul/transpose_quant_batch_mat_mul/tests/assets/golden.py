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
import numpy as np
from ml_dtypes import bfloat16, float8_e5m2, float8_e4m3fn

try:
    import en_dtypes

    _HAS_EN_DTYPES = True
except ImportError:
    _HAS_EN_DTYPES = False


def _unpack_fp4(arr):
    """Unpack packed fp4 (1 byte = 2 elements, low nibble first) to unpacked array."""
    raw = arr.view(np.uint8).ravel()
    shift = np.array([0, 4], dtype=np.uint8)
    nibbles = np.bitwise_and(raw.reshape([-1, 1]) >> shift, 0b00001111)
    if _HAS_EN_DTYPES:
        return nibbles.view(en_dtypes.float4_e2m1).reshape([-1]).astype(np.float32)
    manual = np.where(
        nibbles & 0x8,
        -((nibbles & 0x7).astype(np.float32)),
        (nibbles & 0x7).astype(np.float32),
    )
    return manual.ravel()


__golden__ = {
    "kernel": {"transpose_quant_batch_mat_mul": "transpose_quant_batch_mat_mul_golden"},
    "aclnn": {"aclnnTransposeQuantBatchMatMul": "transpose_quant_batch_mat_mul_golden"},
    "e2e": {
        "torch_npu.npu_transpose_quant_batchmatmul": "torch_npu_npu_transpose_quant_batchmatmul_golden",
        "torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul": "torch_cann_ops_nn_transpose_quant_batch_mat_mul_golden",
    },
}


# ACL dtype codes of the torch extension (acl_base_rt.h values, no offset).
_ACL_HIFLOAT8 = 34
_ACL_FLOAT8_E4M3FN = 36
_ACL_FLOAT8_E8M0 = 37
_ACL_FLOAT4_E2M1 = 40


def torch_cann_ops_nn_transpose_quant_batch_mat_mul_golden(
    x1,
    x2,
    bias=None,
    x1_scale=None,
    x2_scale=None,
    *args,
    **kwargs,
):
    """Golden for torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul.

    The torch interface passes raw uint8 tensors plus dtype override codes
    (x1_dtype/x2_dtype/x1_scale_dtype/x2_scale_dtype). Retag them to the real
    logical dtypes, then reuse the common kernel/aclnn golden.
    """
    x1_dtype = kwargs.pop("x1_dtype", None)
    x2_dtype = kwargs.pop("x2_dtype", None)
    x1_scale_dtype = kwargs.pop("x1_scale_dtype", None)
    x2_scale_dtype = kwargs.pop("x2_scale_dtype", None)

    def retag(x, code):
        if code is None or x is None:
            return x
        x = _to_numpy(x)
        code = int(code) & 0xFF  # torch extension passes acl_code + 256 offset
        if code == _ACL_HIFLOAT8:
            return x.view(np.uint8).view(en_dtypes.hifloat8)
        if code == _ACL_FLOAT4_E2M1:
            # packed fp4: 1 byte = 2 elements (low nibble first), spatial dim K/2.
            raw = x.reshape(-1).view(np.uint8)
            return _unpack_fp4(raw).reshape(*x.shape[:-1], x.shape[-1] * 2)
        if code == _ACL_FLOAT8_E8M0:
            return x.view(np.uint8).view(en_dtypes.float8_e8m0)
        return x

    x1 = retag(x1, x1_dtype)
    x2 = retag(x2, x2_dtype)
    x1_scale = retag(x1_scale, x1_scale_dtype)
    x2_scale = retag(x2_scale, x2_scale_dtype)

    if x1_scale is not None and str(x1_scale.dtype).endswith("e8m0"):
        x1_scale = x1_scale.view(np.uint8)
    if x2_scale is not None and str(x2_scale.dtype).endswith("e8m0"):
        x2_scale = x2_scale.view(np.uint8)

    return transpose_quant_batch_mat_mul_golden(
        x1, x2, bias, x1_scale, x2_scale, *args, **kwargs
    )


_DTYPE_ATTR_MAP = {1: np.float16, 27: bfloat16}

_FRACTAL_DIMS = {
    "float16": (16, 16),
    "bfloat16": (16, 16),
    "float32": (16, 8),
}


def _to_numpy(x):
    """Convert torch Tensor or None to numpy array (handles fp8/hifp8 via ml_dtypes)."""
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    try:
        import torch
    except ImportError:
        return np.asarray(x)
    if isinstance(x, torch.Tensor):
        dt_str = str(x.dtype)
        if x.dtype == torch.float8_e5m2:
            return x.to(torch.float32).numpy().astype(float8_e5m2)
        elif x.dtype == torch.float8_e4m3fn:
            return x.to(torch.float32).numpy().astype(float8_e4m3fn)
        elif "float8_e8m0" in dt_str:
            return x.view(torch.uint8).numpy()
        elif "hifloat8" in dt_str and _HAS_EN_DTYPES:
            return x.to(torch.float32).numpy().astype(en_dtypes.hifloat8)
        else:
            return x.numpy()
    return np.asarray(x)


def _is_fp4_dtype(arr):
    """Check if numpy array has a 4-bit float dtype."""
    if arr is None:
        return False
    dtype_str = str(arr.dtype)
    return "float4_e2m1" in dtype_str or "float4_e1m2" in dtype_str


def customize_inputs(
    x1,
    x2,
    bias=None,
    x1_scale=None,
    x2_scale=None,
    *,
    dtype=1,
    group_size=0,
    perm_x1=(1, 0, 2),
    perm_x2=(0, 1, 2),
    perm_y=(1, 0, 2),
    batch_split_factor=1,
    **kwargs,
):
    input_formats = kwargs.get("input_formats", ())
    input_ori_shapes = kwargs.get("input_ori_shapes", ())
    if len(input_formats) > 1 and input_formats[1] == "FRACTAL_NZ":
        x2_dtype_str = _dtype_to_str(x2.dtype)
        ori_shape = input_ori_shapes[1] if len(input_ori_shapes) > 1 else None
        x2 = _nz_to_nd(x2, x2_dtype_str, ori_shape)
    return x1, x2, bias, x1_scale, x2_scale


def pre_compare(*outputs, **kwargs):
    return list(outputs)


def transpose_quant_batch_mat_mul_golden(
    x1,
    x2,
    bias=None,
    x1_scale=None,
    x2_scale=None,
    *args,
    dtype=1,
    group_size=0,
    perm_x1=(1, 0, 2),
    perm_x2=(0, 1, 2),
    perm_y=(1, 0, 2),
    batch_split_factor=1,
    **kwargs,
):
    x1, x2, bias, x1_scale, x2_scale = customize_inputs(
        x1,
        x2,
        bias,
        x1_scale,
        x2_scale,
        dtype=dtype,
        group_size=group_size,
        perm_x1=perm_x1,
        perm_x2=perm_x2,
        perm_y=perm_y,
        batch_split_factor=batch_split_factor,
        **kwargs,
    )
    # ttk invokes golden as golden_func(*inputs, **kwargs) with CSV attributes as
    # kwargs; the positional forms are held in the signature defaults above.
    # aclnn path passes ALL params positionally in C header order:
    # (x1, x2, bias, x1Scale, x2Scale, dtype, groupSize, permX1, permX2, permY,
    #  batchSplitFactor, out) -- args beyond the five tensor inputs are:
    # (dtype, groupSize, permX1, permX2, permY, batchSplitFactor, out).
    if args:
        dtype = args[0]
        group_size = args[1]
        perm_x1 = tuple(args[2])
        perm_x2 = tuple(args[3])
        perm_y = tuple(args[4])
        batch_split_factor = args[5]
    dtype = kwargs.get("dtype", dtype)
    group_size = kwargs.get("groupSize", kwargs.get("group_size", group_size))
    perm_x1 = tuple(kwargs.get("permX1", perm_x1))
    perm_x2 = tuple(kwargs.get("permX2", perm_x2))
    perm_y = tuple(kwargs.get("permY", perm_y))
    batch_split_factor = kwargs.get("batchSplitFactor", batch_split_factor)
    x1, x2, bias, x1_scale, x2_scale = customize_inputs(
        _to_numpy(x1),
        _to_numpy(x2),
        _to_numpy(bias),
        _to_numpy(x1_scale),
        _to_numpy(x2_scale),
        dtype=dtype,
        group_size=group_size,
        perm_x1=perm_x1,
        perm_x2=perm_x2,
        perm_y=perm_y,
        batch_split_factor=batch_split_factor,
        **kwargs,
    )

    is_fp4 = _is_fp4_dtype(x1)
    if is_fp4:
        # For fp4, ttk may pass 3D (unpacked view) or 1D (packed storage) arrays.
        # If 3D: each element is 1 fp4 value, astype(float32) is correct.
        # If 1D: each byte has 2 packed fp4 values, need _unpack_fp4.
        if x1.ndim == 3 and x2.ndim == 3:
            # Already unpacked (view shape with itemsize=1 per fp4 element)
            x1_f32 = x1.astype(np.float32)
            x2_f32 = x2.astype(np.float32)
        else:
            # Packed 1D: unpack and infer 3D shape from scales
            x1_raw = x1.view(np.uint8).ravel()
            x2_raw = x2.view(np.uint8).ravel()
            s1 = x1_scale.reshape(-1) if x1_scale is not None else np.array([])
            s2 = x2_scale.reshape(-1) if x2_scale is not None else np.array([])
            found = False
            for B_try in [1, 2, 4, 8, 16]:
                mb_ng = s1.size // 2
                b_ng_n = s2.size // 2
                if mb_ng % B_try != 0 or b_ng_n % B_try != 0:
                    continue
                m_ng = mb_ng // B_try
                ng_n = b_ng_n // B_try
                for ng_try in sorted(
                    set(
                        [
                            m_ng // i
                            for i in range(1, min(m_ng + 1, 65))
                            if m_ng % i == 0
                        ]
                    )
                ):
                    if ng_try == 0 or ng_n % ng_try != 0:
                        continue
                    M_try = m_ng // ng_try
                    N_try = ng_n // ng_try
                    K_try = ng_try * 64
                    expected_x1 = M_try * B_try * ng_try * 32
                    expected_x2 = B_try * ng_try * 32 * N_try
                    if expected_x1 == x1_raw.size and expected_x2 == x2_raw.size:
                        x1_f32 = _unpack_fp4(x1_raw).reshape(M_try, B_try, K_try)
                        x2_f32 = _unpack_fp4(x2_raw).reshape(B_try, K_try, N_try)
                        found = True
                        break
                if found:
                    break
            if not found:
                raise ValueError(
                    f"Cannot infer fp4 shapes: x1={x1_raw.size}, x2={x2_raw.size}, s1={s1.size}, s2={s2.size}"
                )
    else:
        if _is_hifloat8_dtype(x1):
            x1_f32 = _hifloat8_to_float32(x1)
            x2_f32 = _hifloat8_to_float32(x2)
        else:
            x1_f32 = x1.astype(np.float32)
            x2_f32 = x2.astype(np.float32)

    x1_t = np.transpose(x1_f32, axes=list(perm_x1))

    if tuple(perm_x2) == (0, 2, 1):
        x2_t = np.swapaxes(x2_f32, -2, -1)
        if x2_scale is not None and x2_scale.ndim == 4:
            x2_scale = np.transpose(x2_scale, (0, 2, 1, 3))
    else:
        x2_t = x2_f32

    is_mx = _is_mx_scale(x1_scale)

    if _is_hifloat8_dtype(x1):
        acc = _hifp8_matmul(x1_t, x2_t, x2_scale)
    elif is_mx:
        acc = _mxfp8_matmul(x1_t, x2_t, x1_scale, x2_scale)
    else:
        acc = _kc_matmul(x1_t, x2_t, x1_scale, x2_scale)

    out = np.transpose(acc, axes=list(perm_y))

    output_dtypes = kwargs.get("output_dtypes", None)
    if output_dtypes is not None:
        out = _cast_output_dtype(out, output_dtypes[0])
    elif dtype == 34 and _HAS_EN_DTYPES:
        out = out.astype(en_dtypes.hifloat8)
    else:
        target_dtype = _DTYPE_ATTR_MAP.get(dtype, np.float16)
        out = out.astype(target_dtype)

    return [out]


def _is_mx_scale(scale):
    if scale is None:
        return False
    dtype_str = str(scale.dtype)
    if "e8m0" in dtype_str:
        return True
    # After _to_numpy, e8m0 scale becomes uint8; check tensor_dtypes in kwargs
    # Fallback: if scale is uint8 and 4D, assume MX
    return scale.dtype == np.uint8 and scale.ndim == 4


def _is_hifloat8_dtype(arr):
    return arr is not None and "hifloat8" in str(arr.dtype)


def _hifloat8_to_float32(arr):
    if _HAS_EN_DTYPES:
        return arr.view(en_dtypes.hifloat8).astype(np.float32)
    return arr.astype(np.float32)


def _uint64_scale_to_float32(scale):
    # HIFP8 x2Scale: uint64 whose low 32 bits hold the float32 bit pattern.
    low = scale.astype(np.uint32)
    return low.view(np.float32)


def _hifp8_matmul(x1, x2, x2_scale):
    acc = np.matmul(x1, x2)
    if x2_scale is not None:
        acc = acc * _uint64_scale_to_float32(x2_scale).astype(np.float32).reshape(
            1, 1, -1
        )
    return acc


def _e8m0_to_float(arr):
    raw = arr.view(np.uint8).astype(np.float32)
    result = np.power(2.0, raw - 127.0)
    result[raw == 255.0] = np.nan
    return result


def _kc_matmul(x1, x2, x1_scale, x2_scale):
    acc = np.matmul(x1, x2)

    if x2_scale is not None:
        acc = acc * x2_scale.astype(np.float32).reshape(1, 1, -1)

    if x1_scale is not None:
        acc = acc * x1_scale.astype(np.float32).reshape(1, -1, 1)

    return acc


def _mxfp8_matmul(x1, x2, x1_scale, x2_scale):
    B, M, K = x1.shape
    N = x2.shape[2]
    group_size_k = 32
    num_groups = K // group_size_k
    num_group_pairs = -(-num_groups // 2)  # ceil(num_groups / 2)

    x1_scale_f = _e8m0_to_float(x1_scale)
    x2_scale_f = _e8m0_to_float(x2_scale)

    # x1_scale shape: [M, B, numGroup_pairs, 2] -> flatten to [M, B, num_groups]
    x1_scale_flat = x1_scale_f.reshape(M, B, -1)
    x1_scale_flat = np.transpose(x1_scale_flat, (1, 0, 2))  # [B, M, num_groups]

    # x2_scale physical layout is [B, numGroup_pairs, N, 2] where the last dim
    # holds the e0/e1 exponents of consecutive k32-groups; reshape must keep
    # k32 = kp*2+e contiguous in the K axis (paired dim is innermost per N).
    x2_scale_flat = (
        x2_scale_f.reshape(B, num_group_pairs, N, 2)
        .transpose(0, 1, 3, 2)
        .reshape(B, -1, N)
    )

    out = np.zeros((B, M, N), dtype=np.float32)
    for g in range(num_groups):
        k_start = g * group_size_k
        k_end = (g + 1) * group_size_k
        partial = np.matmul(x1[:, :, k_start:k_end], x2[:, k_start:k_end, :])
        s1 = x1_scale_flat[:, :, g][:, :, np.newaxis]
        s2 = x2_scale_flat[:, g, :][:, np.newaxis, :]
        out += partial * s1 * s2

    return out


class TransposeQuantBatchMatMulAssets:
    golden = transpose_quant_batch_mat_mul_golden
    customize_inputs = customize_inputs
    pre_compare = pre_compare

    tolerance = {
        "float16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0,
            "max_re_rtol": 10.0,
            "rmse_rtol": 2.0,
            "small_value": 0.001,
            "small_value_atol": 1e-5,
        },
        "bfloat16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0,
            "max_re_rtol": 10.0,
            "rmse_rtol": 2.0,
            "small_value": 0.001,
            "small_value_atol": 1e-5,
        },
    }


def _dtype_to_str(dtype):
    dtype_map = {
        np.float16: "float16",
        np.float32: "float32",
        np.float64: "float64",
        bfloat16: "bfloat16",
    }
    return dtype_map.get(dtype, str(dtype))


def _cast_output_dtype(arr, dtype_name):
    dtype_map = {"float16": np.float16, "float32": np.float32, "bfloat16": bfloat16}
    if dtype_name == "hifloat8" and _HAS_EN_DTYPES:
        return arr.astype(en_dtypes.hifloat8)
    target = dtype_map.get(dtype_name)
    if target is not None:
        return arr.astype(target)
    return arr.astype(dtype_name)


def _nz_to_nd(data, dtype_str, ori_shape=None):
    m0, n0 = _FRACTAL_DIMS.get(dtype_str, (16, 16))
    shape = data.shape
    batch_dims = len(shape) - 4
    perm = list(range(batch_dims)) + [
        batch_dims + 1,
        batch_dims + 2,
        batch_dims + 0,
        batch_dims + 3,
    ]
    data = np.transpose(data, perm)
    m1 = shape[batch_dims + 1]
    m0_actual = shape[batch_dims + 2]
    n1 = shape[batch_dims + 0]
    n0_actual = shape[batch_dims + 3]
    data = data.reshape(*shape[:batch_dims], m1 * m0_actual, n1 * n0_actual)
    if ori_shape is not None:
        target_M = ori_shape[-2]
        target_N = ori_shape[-1]
        data = data[..., :target_M, :target_N]
    return data


# ===== E2E golden (torch-based, retained for e2e mode) =====


def torch_npu_npu_transpose_quant_batchmatmul_golden(
    x1,
    x2,
    dtype,
    *,
    bias=None,
    x1_scale=None,
    x2_scale=None,
    group_sizes=None,
    perm_x1=None,
    perm_x2=None,
    perm_y=None,
    batch_split_factor=None,
    **kwargs,
):
    x1 = _torch_to_numpy(x1)
    x2 = _torch_to_numpy(x2)
    bias = _torch_to_numpy(bias)
    x1_scale = _torch_to_numpy(x1_scale)
    x2_scale = _torch_to_numpy(x2_scale)
    x1_dtype = str(x1.dtype)
    x2_dtype = str(x2.dtype)
    x1_scale_dtype = ""
    if x1_scale is not None:
        x1_scale_dtype = str(x1_scale.dtype)
    pertoken_flag = (
        x1_scale is not None
        and x1_dtype in ("int8", "float8_e4m3fn", "float8_e5m2")
        and x1_scale_dtype in ("float32",)
    )

    x1 = _transpose_(x1, perm_x1)
    x2 = _transpose_(x2, perm_x2)

    x1 = _x_dtype_cope(x1, x1_dtype)
    x2 = _x_dtype_cope(x2, x2_dtype)
    if pertoken_flag:
        out = _pertoken_calculation(
            x1, x2, x1_scale, x2_scale, bias, is_bias_epilogue=False, output_dtype=dtype
        )
    else:
        raise TypeError("Please check whether this quantitative method is supported")
    out = _transpose_(out, perm_y)
    out = _out_dtype_cope(out, dtype)
    return out


def _pertoken_calculation(
    x1, x2, x1_scale, x2_scale, bias, is_bias_epilogue=False, output_dtype=2
):
    import torch

    x1 = torch.from_numpy(x1)
    x2 = torch.from_numpy(x2)
    out = torch.matmul(x1, x2)
    if bias is not None:
        bias = torch.from_numpy(bias)
    if bias is not None and (
        bias.dtype == "int32" or (bias.dtype == "float32" and not is_bias_epilogue)
    ):
        out = torch.add(out, bias)
    out = out * x2_scale.astype(np.float32)

    x1_scale = torch.from_numpy(x1_scale)
    pertoken_scale_slice = torch.unsqueeze(x1_scale, dim=1).to(torch.float32)
    out = out * pertoken_scale_slice
    if bias is not None and is_bias_epilogue:
        out = torch.tensor(out, dtype=torch.float)
        bias = torch.tensor(bias, dtype=torch.float)
        out = torch.add(out, bias)
    return out.numpy()


def _x_dtype_cope(x, x_dtype):
    if x_dtype in (
        "float8_e4m3fn",
        "float8_e5m2",
        "float4_e2m1",
        "float4_e1m2",
        "hifloat8",
    ):
        x = x.astype(np.float32)
    else:
        x = x.astype(np.int32)
    return x


def _transpose_(x, array_trans_x):
    import torch

    if isinstance(x, torch.Tensor):
        x = torch.permute(x, array_trans_x)
    elif isinstance(x, np.ndarray):
        x = np.transpose(x, array_trans_x)
    else:
        raise TypeError("This is not a tensor or an array can be transposed")
    return x


def _out_dtype_cope(out, output_dtype):
    import torch

    if output_dtype == torch.float32:
        out = out.astype(np.float32)
    elif output_dtype == torch.float16:
        out = out.astype(np.float16)
    elif output_dtype == torch.int8:
        out = np.clip(out, -128, 127)
        out = out.astype(np.int8)
    elif output_dtype == torch.bfloat16:
        out = out.astype(bfloat16)
    elif output_dtype == torch.float8_e4m3fn:
        out = out.astype(float8_e4m3fn)
    elif output_dtype == torch.int32:
        out = out.astype(np.int32)
    else:
        raise TypeError("invalid output dtype")
    return out


def _torch_to_numpy(x):
    import torch

    if isinstance(x, torch.Tensor):
        if x.dtype == torch.float8_e5m2:
            x = x.to(torch.float32).numpy().astype(float8_e5m2)
        elif x.dtype == torch.float8_e4m3fn:
            x = x.to(torch.float32).numpy().astype(float8_e4m3fn)
        else:
            x = x.numpy()
    return x
