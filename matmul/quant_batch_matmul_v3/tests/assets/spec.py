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
"""quant_batch_matmul_v3 golden 实现。

本模块按调用层次组织：
- kernel 路径：QuantBatchMatmulV3TestSpec，直接调用 qbmmv3_kernel_compute 做核心计算。
- aclnn 路径：AclnnQuantMatmulV3/V4/WeightNz TestSpec，统一经 _kernel_qbmm 调用
  qbmmv3_kernel_compute。
- e2e 路径：TorchNpuQuantMatmulTestSpec（torch_npu.npu_quant_matmul），委托
  _kernel_qbmm 计算。
- ScaleNZ 布局辅助：is_nz / scale_nz_to_nd / storage_view / full_storage /
  aclnn_mx_nz_to_nd，负责 WeightNz 与 MX scale 的 NZ→ND 转换。

三条路径共享 qbmmv3_kernel_compute。
"""

import os
import sys

import numpy as np
import torch


# ============================================================================
# matmul common test utilities
# ============================================================================

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../common/tests/st/arch35"))
import matmul_golden_util as _util


def _fast_int_matmul(x1, x2):
    """整数 matmul：numpy int32 GEMM 比 torch int32 慢 30 倍以上，且结果完全一致。

    torch.matmul 的 int32 路径支持 broadcast batch 与非连续输入，结果与
    np.matmul(int32) 逐元素相同；int8 本身不能直接用 torch.matmul（会按 int8
    溢出），必须先提升到 int32。
    """
    a = np.ascontiguousarray(x1, dtype=np.int32)
    b = np.ascontiguousarray(x2, dtype=np.int32)
    return torch.matmul(torch.from_numpy(a), torch.from_numpy(b)).numpy()


# ============================================================================
# V3 quantization input dtype constants
# ============================================================================


# PerBlock 模式支持的输入 dtype（FP8/HIF8，不含 FP4）
PERBLOCK_INPUT_DTYPE = ("float8_e4m3fn", "float8_e5m2", "hifloat8")
# MX (G-G) 模式支持的输入 dtype（FP4/FP8，不含 HIF8）
MX_INPUT_DTYPE = ("float4_e2m1", "float4_e1m2", "float8_e4m3fn", "float8_e5m2")
# 整数量化输入 dtype（走 integer cube + fixpipe 流水线）
INT_QUANT_INPUT_DTYPE = ("int8", "int4")
# 触发 epilogue 后加的浮点 bias dtype
FLOAT_BIAS_DTYPE = ("float32", "bfloat16", "float16")


# ============================================================================
# ScaleNZ layout helpers
# ============================================================================


def is_nz(formats, index):
    return bool(
        formats and len(formats) > index and formats[index] in ("NZ", "FRACTAL_NZ")
    )


def scale_nz_to_nd(data, logical_shape):
    """Decode (..., N1, Kg, 16, 2), preserving the canonical Kg/N order."""
    shape = tuple(logical_shape)
    if len(shape) < 3 or shape[-1] != 2:
        raise ValueError(f"ScaleNZ logical shape must end in (Kg, N, 2): {shape}")
    kg, n, _ = shape[-3:]
    storage_shape = shape[:-3] + ((n + 15) // 16, kg, 16, 2)
    if data.shape != storage_shape:
        raise ValueError(
            f"ScaleNZ storage shape {data.shape}, expected {storage_shape}"
        )
    values = data.swapaxes(-4, -3).reshape(shape[:-3] + (kg, storage_shape[-4] * 16, 2))
    return np.ascontiguousarray(values[..., :n, :])


def storage_view(tensor):
    """Return a writable flat view of the backing storage, on its original device."""
    if isinstance(tensor, torch.Tensor):
        count = tensor.untyped_storage().nbytes() // tensor.element_size()
        return torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
            tensor.untyped_storage(), 0, (count,), (1,)
        )
    base = tensor
    while getattr(base, "base", None) is not None:
        base = base.base
    array = np.asarray(base)
    flat = array.ravel(order="K")
    if array.size and not np.shares_memory(flat, tensor):
        raise ValueError(
            "NZ storage must have a writable contiguous backing allocation"
        )
    return flat


def full_storage(tensor):
    """Read the full storage on CPU; the returned array may be a copy."""
    return _util.to_numpy(storage_view(tensor))[0]


def aclnn_mx_nz_to_nd(tensor, *, scale=False, declared_dtype=None):
    """Decode only MX WeightNZ/ScaleNZ; other quantization modes keep their path."""
    shape = tuple(tensor.shape)
    dtype = _util.dtype_to_str(declared_dtype or tensor.dtype)
    if scale:
        if dtype != "float8_e8m0":
            raise ValueError(f"MX ScaleNZ requires E8M0, got {dtype}")
        physical = shape[:-3] + ((shape[-2] + 15) // 16, shape[-3], 16, 2)
        return scale_nz_to_nd(full_storage(tensor).reshape(physical), shape)
    c0_by_dtype = {
        "float4_e2m1": 64,
        "float4_e1m2": 64,
        "float8_e4m3fn": 32,
        "float8_e5m2": 32,
    }
    if dtype not in c0_by_dtype:
        raise ValueError(f"MX WeightNZ helper does not support {dtype}")
    c0 = c0_by_dtype[dtype]
    physical = shape[:-2] + ((shape[-1] + c0 - 1) // c0, (shape[-2] + 15) // 16, 16, c0)
    return _util.nz_to_nd(full_storage(tensor).reshape(physical), shape)


# ============================================================================
# V3-specific quantization mode determination
# ============================================================================


def determine_quant_mode(
    x1,
    x2,
    scale,
    pertoken_scale,
    scale_dtype,
    transpose_x1,
    transpose_x2,
    group_size_n,
    output_shapes,
):
    """
    判定量化模式，完全对齐 tiling 的 SetX1QuantMode + SetX2QuantMode + SetQuantMode。

    对应 tiling 代码:
    - SetX2QuantMode: tiling_base.cpp:458-483
    - SetX1QuantMode: tiling_base.cpp:484-512
    - SetQuantMode:   tiling_base.cpp:528-557

    返回:
      "G-G"             — MX (scale_dtype == float8_e8m0)
      "B-B"             — PerBlock (FP8/HIF8 + float32 + scale/pertoken 多维)
      "T-T-doublescale" — FP8/HIF8 + pertoken[-1]==1 + scale[-1]==1 → Cube: merge + 19bit 截断
      "T-C-doublescale" — FP8/HIF8 + pertoken[-1]==1 + scale[-1]==N → Mix: 分离乘法, 无截断
      "K-C"             — pertoken[-1]==M + scale[-1]==N → Mix: 分离乘法, 无截断
      "T-T"             — 无 pertoken + scale[-1]==1
      "T-C"             — 无 pertoken + scale[-1]==N
    """
    x1_dtype = _util.dtype_to_str(x1.dtype)
    is_fp8_hif8 = x1_dtype in PERBLOCK_INPUT_DTYPE

    # M, N 从 output shape 获取（infershape 保证输出为 [..., M, N]）
    out_shape = output_shapes[0] if output_shapes else None
    if out_shape is not None and len(out_shape) >= 2:
        m_size = out_shape[-2]
        n_size = out_shape[-1]
    else:
        m_size = x1.shape[-1] if transpose_x1 else x1.shape[-2]
        n_size = x2.shape[-2] if transpose_x2 else x2.shape[-1]

    # ---- X2 (scale) 模式 (SetX2QuantMode) ----
    if scale_dtype == "float8_e8m0":
        return "G-G"

    # int8 per-tile（分块 K 缩放）：pertoken/scale 均为多维（如 scale (Kg,1)、
    # pertoken (M,Kg)）时按 PerBlock 路径计算（数学上即 per-K-tile 分块累加，
    # group_size_k 分块）。与 fp8 perblock 判定条件一致，仅放开 int8 输入。
    is_int8_pertile = x1_dtype == "int8"

    scale_last = scale.shape[-1]
    is_x2_perblock = (
        (is_fp8_hif8 or is_int8_pertile)
        and scale_dtype == "float32"
        and scale.ndim > 1
        and (scale.ndim > 2 or scale.shape[0] != 1 or group_size_n > 1)
    )
    is_x2_pertensor = scale_last == 1
    is_x2_perchannel = not is_x2_pertensor and scale_last == n_size

    # ---- X1 (pertoken_scale) 模式 (SetX1QuantMode) ----
    if pertoken_scale is None:
        if is_x2_perblock:
            return "B-B"
        return "T-T" if is_x2_pertensor else "T-C"

    pertoken_last = pertoken_scale.shape[-1]

    is_x1_perblock = (
        (is_fp8_hif8 or is_int8_pertile)
        and pertoken_scale.dtype == np.float32
        and pertoken_scale.ndim > 1
    )
    if is_x1_perblock and is_x2_perblock:
        return "B-B"

    # doubleScale: 仅 FP8/HIF8 + pertoken 1维 + pertoken[-1]==1 (SetX1QuantMode line 496-497)
    is_double_scale = is_fp8_hif8 and pertoken_scale.ndim == 1 and pertoken_last == 1

    # pertoken: pertoken 1维 + pertoken[-1]==M (SetX1QuantMode line 498-499)
    is_pertoken = pertoken_scale.ndim == 1 and pertoken_last == m_size

    if is_double_scale:
        # IsCubeBasicApiCapable = isDoubleScale && !isPerChannel (tiling_util.h:132)
        if is_x2_perchannel:
            return "T-C-doublescale"  # Mix: 分离乘法, 无截断
        return "T-T-doublescale"  # Cube: merge + 19bit 截断

    if is_pertoken:
        return "K-C"  # Mix: 分离乘法, 无截断

    return "T-T" if is_x2_pertensor else "T-C"


# ============================================================================
# V3 compute functions
# ============================================================================


def compute_mx(
    x1, x2, x2_scale, x1_scale, bias, bias_dtype, transpose_x1, transpose_x2, y_dtype
):
    """
    G-G (MX) 量化模式计算。

    计算流程:
    1. x1/x2 转换为 float32
    2. 将 x1Scale(E8M0) 预乘到 x1，将 x2Scale(E8M0) 预乘到 x2（含 transpose 对齐和 K 轴 padding）
    3. matmul(x1, x2) → 结果已含 scale 效果
    4. + bias (FP32 opt)
    5. cast 到 y_dtype
    """
    # asarray 在 dtype 已匹配时不复制，避免大 tensor 的整块拷贝。
    x2_scale_mx = np.asarray(x2_scale, dtype=np.float32)
    x1_scale_mx = np.asarray(x1_scale, dtype=np.float32)
    x1 = np.asarray(x1, dtype=np.float32)
    x2 = np.asarray(x2, dtype=np.float32)

    # scale 布局（与 tiling AnalyzeMxGroupInfo 约定一致）：非 batch 维 3 维，随输入声明
    # 朝向镜像、K 轴位置放 K/64 组对（末维 pair=2）：
    #   x1_scale: no-t1 (P..,M,G,2) / t1 (P..,G,M,2)
    #   x2_scale: no-t2 (P..,G,N,2) / t2 (P..,N,G,2)
    # 统一归一为 x1 (P..,M,2G)、x2 (P..,2G,N) 后按 32-block 展开并对齐 K 轴，
    # 支持任意 batch 前缀（2D/3D 无前缀情形与旧实现代数等价）。
    if transpose_x1:
        x1 = np.swapaxes(x1, -1, -2)
        x1_scale_mx = np.swapaxes(x1_scale_mx, -3, -2)
    x1_scale_mx = x1_scale_mx.reshape(
        x1_scale_mx.shape[:-2] + (x1_scale_mx.shape[-2] * 2,)
    )

    if transpose_x2:
        x2 = np.swapaxes(x2, -1, -2)
        x2_scale_mx = x2_scale_mx.reshape(
            x2_scale_mx.shape[:-2] + (x2_scale_mx.shape[-2] * 2,)
        )
        x2_scale_mx = np.swapaxes(x2_scale_mx, -1, -2)
    else:
        x2_scale_mx = np.swapaxes(x2_scale_mx, -1, -2)
        x2_scale_mx = x2_scale_mx.reshape(
            x2_scale_mx.shape[:-3] + (x2_scale_mx.shape[-3] * 2, x2_scale_mx.shape[-1])
        )

    k_dim = x1.shape[-1]
    if _util.ceil_div(k_dim, 32) % 2 != 0:
        x1_scale_mx = x1_scale_mx[..., :-1]
        x2_scale_mx = x2_scale_mx[..., :-1, :]

    x1_scale_mx_broadcast = np.repeat(x1_scale_mx, 32, axis=-1)
    x2_scale_mx_broadcast = np.repeat(x2_scale_mx, 32, axis=-2)

    x1_dims = len(x1.shape)
    x2_dims = len(x2.shape)
    x1_pad_len = x1_scale_mx_broadcast.shape[-1] - x1.shape[-1]
    x2_pad_len = x2_scale_mx_broadcast.shape[-2] - x2.shape[-2]
    if x1_pad_len > 0:
        x1 = np.pad(
            x1,
            [(0, 0)] * (x1_dims - 1) + [(0, x1_pad_len)],
            mode="constant",
            constant_values=0,
        )
    if x2_pad_len > 0:
        x2 = np.pad(
            x2,
            [(0, 0)] * (x2_dims - 2) + [(0, x2_pad_len)] + [(0, 0)],
            mode="constant",
            constant_values=0,
        )

    x1 = x1 * x1_scale_mx_broadcast
    x2 = x2 * x2_scale_mx_broadcast

    y = np.matmul(x1, x2)
    if bias is not None:
        y = _util.cast_output_dtype(y + bias.astype(np.float32), y_dtype)
    else:
        y = _util.cast_output_dtype(y, y_dtype)
    return y


def compute_perblock(
    x1,
    x2,
    x2_scale,
    x1_scale,
    group_size_m,
    group_size_n,
    group_size_k,
    transpose_x1,
    transpose_x2,
    y_dtype,
    bias=None,
):
    """
    B-B (PerBlock) 量化模式计算。

    计算流程:
    1. x1/x2 转换为 float32
    2. 对 x1Scale/x2Scale 做 transpose 对齐 x1/x2 的行列方向
    3. broadcast 对齐 batch 维度
    4. x1Scale 沿 M 轴 repeat(groupSizeM)，x2Scale 沿 N 轴 repeat(groupSizeN)
    5. 分 K 轴 block 级累加: matmul(x1[:,k_start:k_end], x2[k_start:k_end,:]) × (x1Scale[:,k_idx] × x2Scale[k_idx,:])
    6. cast 到 y_dtype

    注: B-B 不支持 bias；仅 FP8/HIF8 可走 PerBlock（INT8/INT4 走 V4）
    """
    x1 = np.asarray(x1, dtype=np.float32)
    x2 = np.asarray(x2, dtype=np.float32)
    x1_scale_fp32 = np.asarray(x1_scale, dtype=np.float32)
    x2_scale_fp32 = np.asarray(x2_scale, dtype=np.float32)

    if transpose_x1:
        x1 = np.transpose(x1, _util.gen_axes_for_transpose(len(x1.shape) - 2, [1, 0]))
        x1_scale_fp32 = np.transpose(
            x1_scale_fp32,
            _util.gen_axes_for_transpose(len(x1_scale_fp32.shape) - 2, [1, 0]),
        )
    if transpose_x2:
        x2 = np.transpose(x2, _util.gen_axes_for_transpose(len(x2.shape) - 2, [1, 0]))
        x2_scale_fp32 = np.transpose(
            x2_scale_fp32,
            _util.gen_axes_for_transpose(len(x2_scale_fp32.shape) - 2, [1, 0]),
        )

    batch_x1 = list(x1.shape[:-2])
    batch_x2 = list(x2.shape[:-2])
    batch_x1_scale = list(x1_scale_fp32.shape[:-2])
    batch_x2_scale = list(x2_scale_fp32.shape[:-2])

    all_batches = [b for b in [batch_x1, batch_x2, batch_x1_scale, batch_x2_scale] if b]
    if not all_batches:
        batch_out = []
    else:
        max_len = max(len(b) for b in all_batches)
        batch_out = list(all_batches[0])
        for b in all_batches[1:]:
            padded_b = [1] * (max_len - len(b)) + b
            padded_out = [1] * (max_len - len(batch_out)) + batch_out
            for idx in range(max_len):
                padded_out[idx] = max(padded_out[idx], padded_b[idx])
            batch_out = padded_out

    if batch_out:
        if batch_x1 != batch_out:
            x1 = np.broadcast_to(x1, batch_out + list(x1.shape[-2:]))
        if batch_x2 != batch_out:
            x2 = np.broadcast_to(x2, batch_out + list(x2.shape[-2:]))
        if batch_x1_scale != batch_out:
            x1_scale_fp32 = np.broadcast_to(
                x1_scale_fp32, batch_out + list(x1_scale_fp32.shape[-2:])
            )
        if batch_x2_scale != batch_out:
            x2_scale_fp32 = np.broadcast_to(
                x2_scale_fp32, batch_out + list(x2_scale_fp32.shape[-2:])
            )

        batch_all = int(np.prod(batch_out))
        x1 = x1.reshape([batch_all] + list(x1.shape[-2:]))
        x2 = x2.reshape([batch_all] + list(x2.shape[-2:]))
        x1_scale_fp32 = x1_scale_fp32.reshape(
            [batch_all] + list(x1_scale_fp32.shape[-2:])
        )
        x2_scale_fp32 = x2_scale_fp32.reshape(
            [batch_all] + list(x2_scale_fp32.shape[-2:])
        )

    m = x1.shape[-2]
    k = x1.shape[-1]
    n = x2.shape[-1]

    x1_scale_m_expanded = np.repeat(x1_scale_fp32, group_size_m, axis=-2)
    x1_scale_m_expanded = x1_scale_m_expanded[..., :m, :]
    x2_scale_n_expanded = np.repeat(x2_scale_fp32, group_size_n, axis=-1)
    x2_scale_n_expanded = x2_scale_n_expanded[..., :n]

    k_loops = _util.ceil_div(k, group_size_k)
    if x1.ndim > 2:
        y = np.zeros((batch_all, m, n), dtype=np.float32)
        for i in range(batch_all):
            for k_idx in range(k_loops):
                k_start = k_idx * group_size_k
                k_end = min((k_idx + 1) * group_size_k, k)
                scale_col_row = (
                    x1_scale_m_expanded[i, :, k_idx, None]
                    * x2_scale_n_expanded[i, k_idx, None, :]
                )
                y[i] += (
                    np.matmul(x1[i, :, k_start:k_end], x2[i, k_start:k_end, :])
                    * scale_col_row
                )
        y = y.reshape(batch_out + [m, n])
    else:
        y = np.zeros((m, n), dtype=np.float32)
        for k_idx in range(k_loops):
            k_start = k_idx * group_size_k
            k_end = min((k_idx + 1) * group_size_k, k)
            scale_col_row = (
                x1_scale_m_expanded[:, k_idx, None]
                * x2_scale_n_expanded[k_idx, None, :]
            )
            y += np.matmul(x1[:, k_start:k_end], x2[k_start:k_end, :]) * scale_col_row

    if bias is not None:
        y = y + bias.astype(np.float32)
    return _util.cast_output_dtype(y, y_dtype)


def compute_pertoken(
    matmul_out, x2_scale, x1_scale, bias, bias_dtype, is_bias_vec, y_dtype, x1_dtype
):
    """
    K-C (PerToken) 量化模式计算。

    计算流程:
    1. INT32 bias 前加（int32 域加法，与硬件 fixpipe 一致）
    2. 转 float32：分离 scale 乘法（out × x2Scale × x1Scale，float32 域）
    3. float bias（非 is_bias_vec）和 is_bias_vec 的 bias 均在 scale 乘法后加入
    4. cast 到 y_dtype
    """
    out = matmul_out
    if bias is not None and bias_dtype == "int32":
        out = out + bias

    if out.dtype != np.float32:
        out = out.astype(np.float32)
    x1_scale_slice = np.asarray(x1_scale, dtype=np.float32)[:, None]
    out = out * np.asarray(x2_scale, dtype=np.float32) * x1_scale_slice

    if not is_bias_vec and bias is not None and bias_dtype in FLOAT_BIAS_DTYPE:
        out = out + np.asarray(bias, dtype=np.float32)
    if is_bias_vec and bias is not None:
        return _util.cast_output_dtype(
            out + np.asarray(bias, dtype=np.float32), y_dtype
        )
    if y_dtype == "float32":
        return out
    return _util.cast_output_dtype(out, y_dtype)


def compute_tc(
    matmul_out,
    x2_scale,
    bias,
    bias_dtype,
    do_scale_gen,
    is_bias_vec,
    y_dtype,
    pertoken_scale=None,
    x1_dtype=None,
    scale_dtype=None,
    do_merge_trunc=False,
):
    """
    T-C/T-T 量化模式计算。

    customize_inputs 已将 UINT64 scale 转为 float32 deq_scale，
    T-C-static(uint64) 和 T-C-dynamic(float32/bf16) 合并处理，bias 位置由 is_bias_vec 决定。

    doubleScale 按 kernel 流水线区分（由 do_merge_trunc 控制）：
    - Cube 路径 (do_merge_trunc=True and not is_bias_vec): merge=scale*pertoken → _util.scale_generate 19-bit 截断 → apply
      对应 qbmm_cube_on_the_fly.h:159-162: deqScale = scale * pertoken; & DEQ_SCALE_MUL
      IsNonMxCubeBasicApiCapable 排除 IsFp8OrHif8TTFloatBiasMix 场景 (tiling_util.h:176-180)
    - Mix  路径 (is_bias_vec 或 do_merge_trunc=False): 分离乘法 out*scale → *pertoken，无截断
      对应 qbmm_mix_online_dynamic.h:684-707: Muls(out, scaleScalar) → Muls(out, pertokenScalar)
      IsFp8OrHif8TTFloatBiasMix 场景 bias 在 scale 后加 (isBiasEpilogue_=True)

    计算流程:
    1. 非 is_bias_vec: + bias（int32 域/float32 域加法，反量化前加入）
    2. 转 float32
    3. doubleScale: cube 路径合并乘法 + 19-bit 截断；mix 路径分离乘法
    4. 普通 T-C/T-T: 若 do_scale_gen=True 截断 x2Scale 高 19 位 → out × x2Scale
    5. is_bias_vec 时 + float bias（fixpipe 后处理，反量化后加入）
    6. cast 到 y_dtype
    """
    out = matmul_out

    if not is_bias_vec and bias is not None:
        if bias_dtype == "int32":
            out = out + bias
        elif bias_dtype in FLOAT_BIAS_DTYPE:
            out = out.astype(np.float32) + bias.astype(np.float32)

    if out.dtype != np.float32:
        out = out.astype(np.float32)

    if pertoken_scale is not None:
        if do_merge_trunc and not is_bias_vec:
            # Cube 路径: merge + 19-bit 截断 (qbmm_cube_on_the_fly.h:159-162)
            # IsNonMxCubeBasicApiCapable 排除 IsFp8OrHif8TTFloatBiasMix 场景
            merged = np.asarray(x2_scale, dtype=np.float32) * np.asarray(
                pertoken_scale, dtype=np.float32
            )
            merged = _util.scale_generate(merged)
            if merged.ndim == 1:
                merged = np.expand_dims(merged, axis=0)
            out = out * merged
        else:
            # Mix 路径: 分离乘法, 无截断 (qbmm_mix_online_dynamic.h:684-707)
            if do_scale_gen:
                x2_scale = _util.scale_generate(x2_scale)
            if x2_scale.ndim == 1:
                x2_scale = np.expand_dims(x2_scale, axis=0)
            out = out * np.asarray(x2_scale, dtype=np.float32) * np.asarray(
                pertoken_scale, dtype=np.float32
            )
    else:
        if do_scale_gen:
            x2_scale = _util.scale_generate(x2_scale)
        if x2_scale.ndim == 1:
            x2_scale = np.expand_dims(x2_scale, axis=0)
        out = out * np.asarray(x2_scale, dtype=np.float32)

    if is_bias_vec and bias is not None:
        return _util.cast_output_dtype(
            out + np.asarray(bias, dtype=np.float32), y_dtype
        )
    if y_dtype == "float32":
        return out
    return _util.cast_output_dtype(out, y_dtype)


def compute_requant(matmul_out, x2_scale, offset, bias, bias_dtype):
    """
    Requant (y=INT8) 计算流程 — T-C 的输出 dtype 变体。

    计算流程:
    1. + INT32 bias（int32 域加法，反量化前加入）
    2. 转 float32: _util.f32_2_s9(out × x2Scale) — float32 域乘法 + 9bit 量化截断
    3. + _util.f32_2_s9(offset)（若有）
    4. clip[-128, 127] → int8

    注: 仅 INT8×INT8+UINT64 scale 支持 requant
    """
    out = matmul_out
    if bias is not None and bias_dtype == "int32":
        out = out + bias

    if out.dtype != np.float32:
        out = out.astype(np.float32)
    out = _util.f32_2_s9(out * np.asarray(x2_scale, dtype=np.float32))
    if offset is not None:
        out = _util.f32_2_s9(out) + _util.f32_2_s9(offset)
    return np.clip(out, -128, 127).astype(np.int8)


def compute_int32(matmul_out, bias, bias_dtype):
    """
    纯整数 (y=INT32) 计算流程 — scale 不参与计算的输出 dtype 变体。

    计算流程:
    1. + INT32 bias（int32 域加法）；float32 bias 在 float32 域加法
    2. cast 到 int32

    注: 仅 INT8×INT8 支持；scale 不参与，bias 位置不影响最终结果
    """
    out = matmul_out
    if bias is not None:
        if bias_dtype == "int32":
            out = out + bias
        else:
            out = out.astype(np.float32) + np.asarray(bias, dtype=np.float32)
    if out.dtype != np.int32:
        out = out.astype(np.int32)
    return out


# ============================================================================
# V3 kernel compute entry
# ============================================================================


def qbmmv3_kernel_compute(
    x1,
    x2,
    scale,
    offset,
    bias,
    pertoken_scale,
    *,
    dtype,
    transpose_x1,
    transpose_x2,
    group_size,
    **kwargs,
):
    """
    V3 kernel 级别 numpy 模拟计算入口。

    参数签名对应 V3 算子入参：x1, x2, scale, offset, bias, pertoken_scale

    根据量化模式分发到对应的 compute 函数：
    - G-G (MX): compute_mx
    - B-B (PerBlock): compute_perblock
    - K-C (PerToken): compute_pertoken
    - T-C (PerTensor/PerChannel): compute_tc / compute_requant / compute_int32
    """
    # 获取 scale 的原始 dtype（用于判断是否需要 _util.scale_generate）
    scale_dtype = kwargs.get("scale_dtype", _util.dtype_to_str(scale.dtype))

    # 获取输出 dtype
    y_dtype = kwargs.get("output_dtypes", ["float32"])[0]

    # 转换 dtype 为字符串
    x1_dtype = _util.dtype_to_str(x1.dtype)
    x2_dtype = _util.dtype_to_str(x2.dtype)
    bias_dtype = _util.dtype_to_str(bias.dtype) if bias is not None else None

    # 准备 scale（MX 模式不转 float32）
    x2_scale = scale.astype(np.float32) if scale.dtype != _util.np_fp8_e8m0 else scale
    x1_scale = pertoken_scale

    # 解包 group_size
    group_size_m, group_size_n, group_size_k = _util.unpack_groupsize(group_size)

    # 判定量化模式
    output_shapes = kwargs.get("output_ori_shapes", kwargs.get("output_shapes", ()))
    quant_mode = determine_quant_mode(
        x1,
        x2,
        x2_scale,
        x1_scale,
        scale_dtype,
        transpose_x1,
        transpose_x2,
        group_size_n,
        output_shapes,
    )

    # 判断是否需要 _util.scale_generate
    do_scale_gen = _util.needs_scale_generate(
        x1_dtype, x2_scale, bias_dtype, scale_dtype
    )

    # 判断 bias 是否为向量（影响 bias 加法位置）
    is_bias_vec = bias_dtype is not None and (
        (x1_dtype in INT_QUANT_INPUT_DTYPE and bias_dtype in FLOAT_BIAS_DTYPE)
        or (
            x1_dtype in PERBLOCK_INPUT_DTYPE
            and bias_dtype in FLOAT_BIAS_DTYPE
            and pertoken_scale is not None
        )
    )

    # 准备 offset
    if offset is not None:
        offset = offset.astype(np.float32)
        if x2_scale.shape[-1] < offset.shape[-1]:
            offset = offset[0]

    # 根据量化模式分发计算
    if quant_mode == "G-G":
        y = compute_mx(
            x1,
            x2,
            x2_scale,
            x1_scale,
            bias,
            bias_dtype,
            transpose_x1,
            transpose_x2,
            y_dtype,
        )
    elif quant_mode == "B-B":
        y = compute_perblock(
            x1,
            x2,
            x2_scale,
            x1_scale,
            group_size_m,
            group_size_n,
            group_size_k,
            transpose_x1,
            transpose_x2,
            y_dtype,
            bias,
        )
    else:
        # T-C / K-C 模式：先做 matmul
        int_input = (
            x1_dtype in INT_QUANT_INPUT_DTYPE and x2_dtype in INT_QUANT_INPUT_DTYPE
        )
        if not int_input:
            x1 = x1.astype(np.float32)
            x2 = x2.astype(np.float32)

        if transpose_x1:
            x1 = np.transpose(
                x1,
                [x for x in range(len(x1.shape) - 2)]
                + [len(x1.shape) - 1, len(x1.shape) - 2],
            )
        if transpose_x2:
            x2 = np.transpose(
                x2,
                [x for x in range(len(x2.shape) - 2)]
                + [len(x2.shape) - 1, len(x2.shape) - 2],
            )

        matmul_out = _fast_int_matmul(x1, x2) if int_input else np.matmul(x1, x2)

        # 根据输出 dtype 和量化模式选择 compute 函数
        if y_dtype == "int8":
            y = compute_requant(matmul_out, x2_scale, offset, bias, bias_dtype)
        elif y_dtype == "int32":
            y = compute_int32(matmul_out, bias, bias_dtype)
        elif quant_mode == "K-C":
            y = compute_pertoken(
                matmul_out,
                x2_scale,
                x1_scale,
                bias,
                bias_dtype,
                is_bias_vec,
                y_dtype,
                x1_dtype,
            )
        elif quant_mode == "T-T-doublescale":
            y = compute_tc(
                matmul_out,
                x2_scale,
                bias,
                bias_dtype,
                do_scale_gen,
                is_bias_vec,
                y_dtype,
                pertoken_scale=x1_scale,
                x1_dtype=x1_dtype,
                scale_dtype=scale_dtype,
                do_merge_trunc=True,
            )
        elif quant_mode == "T-C-doublescale":
            y = compute_tc(
                matmul_out,
                x2_scale,
                bias,
                bias_dtype,
                do_scale_gen,
                is_bias_vec,
                y_dtype,
                pertoken_scale=x1_scale,
                x1_dtype=x1_dtype,
                scale_dtype=scale_dtype,
                do_merge_trunc=False,
            )
        elif quant_mode in ("T-C", "T-T"):
            y = compute_tc(
                matmul_out,
                x2_scale,
                bias,
                bias_dtype,
                do_scale_gen,
                is_bias_vec,
                y_dtype,
                pertoken_scale=None,
                x1_dtype=x1_dtype,
                scale_dtype=scale_dtype,
            )
        else:
            # fallback
            if matmul_out.dtype == np.int32:
                matmul_out = matmul_out.astype(np.float32)
            y = _util.cast_output_dtype(matmul_out * x2_scale, y_dtype)

    return [y]


# ============================================================================
# shared helpers
# ============================================================================


def _out_shape(out):
    """从 out tensor 获取 output shape（用于 determine_quant_mode 推断 M/N）。"""
    if out is None:
        return ()
    (out_np,) = _util.to_numpy(out)
    if out_np is not None:
        return (out_np.shape,)
    return ()


def _kernel_qbmm(
    x1_np,
    x2_np,
    scale_np,
    offset_np,
    bias_np,
    pertoken_np,
    *,
    transpose_x1,
    transpose_x2,
    group_size,
    out_dtype,
    out_shapes,
    declared_scale_dtype=None,
    **kwargs,
):
    """调 kernel golden 做核心计算，返回 numpy 结果。"""
    temp_kwargs = dict(kwargs)
    if out_dtype:
        temp_kwargs["output_dtypes"] = [out_dtype]
    if scale_np is not None:
        temp_kwargs["scale_dtype"] = (
            declared_scale_dtype or _util.dtype_to_str(scale_np.dtype)
        )
    if out_shapes:
        temp_kwargs["output_shapes"] = out_shapes
        temp_kwargs["output_ori_shapes"] = out_shapes
    return qbmmv3_kernel_compute(
        x1_np,
        x2_np,
        scale_np,
        offset_np,
        bias_np,
        pertoken_np,
        dtype=0,
        transpose_x1=transpose_x1,
        transpose_x2=transpose_x2,
        group_size=group_size,
        **temp_kwargs,
    )[0]


# ============================================================================
# customize_inputs helpers
# ============================================================================


def _customize_inputs_impl(x1, x2, scale, offset, bias, pertoken_scale,
                           y_scale=None, **kwargs):
    """ACLNN 模式的 customize_inputs 核心逻辑（in-place 修改）。

    与 kernel 模式的 customize_inputs 逻辑一致：
    1. E8M0 NaN 清洗
    2. UINT64 scale 合理化重新生成

    ACLNN 模式不捕获返回值，需要用 write_back in-place 修改。
    """
    testcase_name = kwargs.get("testcase_name", "unknown")

    # 1. E8M0 NaN 清洗（in-place write_back）
    for tensor in [x1, x2, scale, pertoken_scale]:
        if tensor is None:
            continue
        cleaned = _util.sanitize_e8m0_scale(tensor, testcase_name)
        if cleaned is not tensor:
            _util.write_back(tensor, cleaned)

    # 2. UINT64 scale 合理化重新生成（in-place write_back）
    for tensor in [scale, y_scale]:
        if tensor is None:
            continue
        if isinstance(tensor, np.ndarray):
            scale_dt = _util.dtype_to_str(tensor.dtype)
        else:
            scale_dt = str(tensor.dtype).replace("torch.", "")
        if scale_dt in ("uint64", "int64"):
            scale_shape = tuple(tensor.shape)
            new_scale = _util.generate_u64_scale(scale_shape)
            if scale_dt == "int64":
                new_scale = new_scale.astype(np.int64)
            _util.write_back(tensor, new_scale)


# ============================================================================
# TestSpec classes
# ============================================================================


class QuantBatchMatmulV3TestSpec:
    """quant_batch_matmul_v3 算子的 TestSpec 类。"""

    @staticmethod
    def golden(
        x1,
        x2,
        scale,
        offset=None,
        bias=None,
        pertoken_scale=None,
        *,
        dtype: int,
        transpose_x1: bool = False,
        transpose_x2: bool = False,
        group_size: int = 0,
        **kwargs,
    ):
        """
        V3 kernel golden: NZ→ND 转换 + UINT64 解码 + 调用 kernel 计算。

        处理流程：
        1. customize_inputs: UINT64→deq_scale, NZ→ND
        2. 调用 qbmmv3_kernel_compute
        """
        # customize_inputs 逻辑
        if scale.dtype in (np.uint64, np.int64):
            deq_scale = _util.u64_to_deq_scale(scale)
            if offset is not None:
                offset = _util.u64_to_offset(scale)
        else:
            deq_scale = scale

        input_formats = kwargs.get("input_formats", ())
        input_ori_shapes = kwargs.get("input_ori_shapes", ())

        if len(input_formats) > 1 and input_formats[1] == "FRACTAL_NZ":
            ori_shape = input_ori_shapes[1] if len(input_ori_shapes) > 1 else None
            x2 = _util.nz_to_nd(x2, ori_shape)

        if (
            len(input_formats) > 2
            and input_formats[2] == "FRACTAL_NZ"
            and kwargs.get("scale_dtype") not in ("uint64", "int64")
        ):
            ori_shape = input_ori_shapes[2] if len(input_ori_shapes) > 2 else None
            if _util.dtype_to_str(deq_scale.dtype) == "float8_e8m0":
                deq_scale = scale_nz_to_nd(deq_scale, ori_shape)
                # compute_mx consumes the old ND contract when transpose_x2 is true.
                if transpose_x2:
                    deq_scale = np.swapaxes(deq_scale, -3, -2)
            else:
                deq_scale = _util.nz_to_nd(deq_scale, ori_shape)

        # 调用 kernel compute
        return qbmmv3_kernel_compute(
            x1,
            x2,
            deq_scale,
            offset,
            bias,
            pertoken_scale,
            dtype=dtype,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            group_size=group_size,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        scale,
        offset=None,
        bias=None,
        pertoken_scale=None,
        *,
        dtype: int,
        transpose_x1: bool = False,
        transpose_x2: bool = False,
        group_size: int = 0,
        **kwargs,
    ):
        """
        输入预处理：清洗 E8M0 NaN + UINT64 scale 生成。
        """
        testcase_name = kwargs.get("testcase_name", "unknown")
        output_dtypes = kwargs.get("output_dtypes", ["float32"])
        out_dtype = output_dtypes[0]

        # 清洗 E8M0 NaN
        x1 = _util.sanitize_e8m0_scale(x1, testcase_name)
        x2 = _util.sanitize_e8m0_scale(x2, testcase_name)
        scale = _util.sanitize_e8m0_scale(scale, testcase_name)
        pertoken_scale = _util.sanitize_e8m0_scale(pertoken_scale, testcase_name)

        # UINT64 scale 生成
        if scale.dtype in ("uint64", "int64"):
            deq_scale_shape = scale.shape
            scale_orig_dtype = scale.dtype
            # 生成随机 scale
            fp32_deq_scale = np.random.uniform(
                low=-5, high=5, size=deq_scale_shape
            ).astype(np.float32)
            uint32_deq_scale = _util.scale_generate(fp32_deq_scale).view(np.uint32)

            if out_dtype != "int8":
                scale = np.zeros(deq_scale_shape, np.uint64)
                scale |= uint32_deq_scale.astype(np.uint64)
            else:
                # INT8 输出需要 offset
                s9_offset = 0
                if offset is not None:
                    fp32_offset = np.random.uniform(
                        low=-5, high=5, size=offset.shape
                    ).astype(np.float32)
                    s9_offset = (
                        _util.f32_2_s9(fp32_offset).astype(int).reshape(offset.shape)
                    )
                    s9_offset &= 0x1FF
                    s9_offset = (
                        s9_offset[0]
                        if deq_scale_shape[-1] < offset.shape[-1]
                        else s9_offset
                    )
                scale = np.zeros(deq_scale_shape, np.uint64)
                scale |= uint32_deq_scale.astype(np.uint64)
                scale |= (np.asarray(s9_offset, dtype=np.int64) << 37).astype(np.uint64)
                scale |= 1 << 46

            if scale_orig_dtype == "int64":
                scale = scale.astype(np.int64)

        return x1, x2, scale, offset, bias, pertoken_scale


class AclnnQuantMatmulV3TestSpec:
    """aclnnQuantMatmulV3: (x1, x2, scale, offset, bias, transposeX1, transposeX2, out)

    无 pertoken_scale，group_size=0。
    """

    @staticmethod
    def golden(
        x1,
        x2,
        scale,
        offset=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        out=None,
        **kwargs,
    ):
        # 1) torch → numpy
        x1_np, x2_np, scale_np, offset_np, bias_np = _util.to_numpy(
            x1, x2, scale, offset, bias
        )

        # 2) UINT64 解码
        deq_scale, u64_offset = _util.decode_u64_scale(scale_np)
        if u64_offset is not None and offset_np is None:
            offset_np = u64_offset

        # 4) dtype + output shape 推断
        out_dtype = _util.dtype_to_str(out if out is not None else x1.dtype)
        out_shapes = _out_shape(out)

        # 5) 调 kernel golden
        return _kernel_qbmm(
            x1_np,
            x2_np,
            deq_scale,
            offset_np,
            bias_np,
            None,
            transpose_x1=transposeX1,
            transpose_x2=transposeX2,
            group_size=0,
            out_dtype=out_dtype,
            out_shapes=out_shapes,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        scale,
        offset=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        out=None,
        **kwargs,
    ):
        _customize_inputs_impl(x1, x2, scale, offset, bias, None, **kwargs)


class AclnnQuantMatmulV4TestSpec:
    """aclnnQuantMatmulV4: (x1, x2, scale, offset, pertokenScaleOptional, bias, transposeX1, transposeX2, out)

    比 V3 多 pertokenScaleOptional，group_size=0。
    """

    @staticmethod
    def golden(
        x1,
        x2,
        scale,
        offset=None,
        pertokenScaleOptional=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        out=None,
        **kwargs,
    ):
        x1_np, x2_np, scale_np, offset_np, pertoken_np, bias_np = _util.to_numpy(
            x1, x2, scale, offset, pertokenScaleOptional, bias
        )

        deq_scale, u64_offset = _util.decode_u64_scale(scale_np)
        if u64_offset is not None and offset_np is None:
            offset_np = u64_offset

        out_dtype = _util.dtype_to_str(out if out is not None else x1.dtype)
        out_shapes = _out_shape(out)

        return _kernel_qbmm(
            x1_np,
            x2_np,
            deq_scale,
            offset_np,
            bias_np,
            pertoken_np,
            transpose_x1=transposeX1,
            transpose_x2=transposeX2,
            group_size=0,
            out_dtype=out_dtype,
            out_shapes=out_shapes,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        scale,
        offset=None,
        pertokenScaleOptional=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        out=None,
        **kwargs,
    ):
        _customize_inputs_impl(
            x1, x2, scale, offset, bias, pertokenScaleOptional, **kwargs
        )


class AclnnQuantMatmulWeightNzTestSpec:
    """aclnnQuantMatmulWeightNz: (x1, x2, x1Scale, x2Scale, yScale, x1Offset, x2Offset, yOffset, bias, transposeX1, transposeX2, groupSize, out)

    参数映射: x2Scale→scale, x1Scale→pertoken_scale, x2Offset→offset
    yScale/x1Offset/yOffset 为保留参数，当前不支持。
    """

    @staticmethod
    def golden(
        x1,
        x2,
        x1Scale,
        x2Scale,
        yScale=None,
        x1Offset=None,
        x2Offset=None,
        yOffset=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        groupSize=0,
        out=None,
        **kwargs,
    ):
        x1_np, x2_np, x2Scale_np, x2Offset_np, bias_np, x1Scale_np = _util.to_numpy(
            x1, x2, x2Scale, x2Offset, bias, x1Scale
        )

        # Promote changes the numerical carrier, while MX dispatch and NZ tile
        # geometry still follow the types captured before promotion.
        declared_dtypes = kwargs.pop("_qbmm_declared_tensor_dtypes", ())
        weight_dtype = _util.dtype_to_str(
            declared_dtypes[1] if declared_dtypes else x2.dtype
        )
        scale_dtype = (
            _util.dtype_to_str(declared_dtypes[3] if declared_dtypes else x2Scale.dtype)
            if x2Scale is not None else None
        )
        formats = kwargs.get("tensor_formats", ())
        is_mx = x2Scale is not None and scale_dtype == "float8_e8m0"
        if is_mx and is_nz(formats, 1):
            x2_np = aclnn_mx_nz_to_nd(x2, declared_dtype=weight_dtype)
        if is_mx and is_nz(formats, 3):
            x2Scale_np = aclnn_mx_nz_to_nd(
                x2Scale, scale=True, declared_dtype=scale_dtype
            )
            if transposeX2:
                x2Scale_np = np.swapaxes(x2Scale_np, -3, -2)

        deq_scale, u64_offset = _util.decode_u64_scale(x2Scale_np)
        if u64_offset is not None and x2Offset_np is None:
            x2Offset_np = u64_offset

        out_dtype = _util.dtype_to_str(out if out is not None else x1.dtype)
        out_shapes = _out_shape(out)

        return _kernel_qbmm(
            x1_np,
            x2_np,
            deq_scale,
            x2Offset_np,
            bias_np,
            x1Scale_np,
            transpose_x1=transposeX1,
            transpose_x2=transposeX2,
            group_size=groupSize,
            out_dtype=out_dtype,
            out_shapes=out_shapes,
            declared_scale_dtype=scale_dtype if is_mx else None,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        x1Scale,
        x2Scale,
        yScale=None,
        x1Offset=None,
        x2Offset=None,
        yOffset=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        groupSize=0,
        out=None,
        **kwargs,
    ):
        testcase = kwargs.get("testcase")
        if testcase is not None:
            # Extra attributes reach the golden without becoming ACLNN API
            # arguments; retain this case's declaration before TTK Promote.
            testcase.attributes["_qbmm_declared_tensor_dtypes"] = tuple(
                kwargs["tensor_dtypes"]
            )
        # 对 x2Scale 和 x1Scale 做 E8M0 清洗 + UINT64 生成
        _customize_inputs_impl(x1, x2, x2Scale, x2Offset, bias, x1Scale, **kwargs)
        if (
            x2Scale is not None
            and _util.dtype_to_str(x2Scale.dtype) == "float8_e8m0"
            and is_nz(kwargs.get("tensor_formats", ()), 3)
        ):
            storage = storage_view(x2Scale)
            cleaned = _util.sanitize_e8m0_scale(
                storage, kwargs.get("testcase_name", "unknown")
            )
            if cleaned is not storage:
                _util.write_back(storage, cleaned)


# ============================================================================
# e2e helpers
# ============================================================================


# torch ScalarType enum → dtype 字符串
# npu_quant_matmul 的 output_dtype 参数使用 torch ScalarType int（不是 CANN dtype int）
_SCALAR_TYPE_TO_STR = {
    1: "int8",
    3: "int32",
    5: "float16",
    6: "float32",
    15: "bfloat16",
}


def _output_dtype_to_str(output_dtype):
    """将 output_dtype 参数（int 或 torch.dtype）转换为 dtype 字符串。

    int 值使用 torch ScalarType enum（不是 CANN dtype enum）。
    """
    if output_dtype is None:
        return None
    if isinstance(output_dtype, int):
        return _SCALAR_TYPE_TO_STR.get(output_dtype, str(output_dtype))
    # torch.dtype
    return _util.dtype_to_str(output_dtype)


# ACL_FLOAT4_E2M1：x1_dtype/x2_dtype 属性声明值（1 字节载体，2 个 fp4/字节）
_ACL_FLOAT4_E2M1 = 296
_FP4_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def _decode_fp4_nibble(code):
    val = _FP4_LUT[code & 0x7]
    return np.where(code & 0x8, -val, val).astype(np.float32)


def _decode_fp4_carrier(arr, dtype_code, axis, expect_dim):
    """uint8 载体 fp4 解码为 float32（x1_dtype/x2_dtype 属性=296 时生效）。

    两种载体约定（按 scale 逻辑维自动判定）：
      - 压缩 2 元素/字节（奇数打包维用例的 [L] 路线）：axis 维长 x2 == expect_dim，
        低半字节为前一个元素；
      - 1 元素/字节（无法压缩的奇数逻辑维）：直接按字节低半字节解码。
    """
    if arr is None or dtype_code != _ACL_FLOAT4_E2M1 or arr.dtype != np.uint8:
        return arr
    ax = axis % arr.ndim
    if expect_dim is not None and arr.shape[ax] * 2 == expect_dim:
        lo = _decode_fp4_nibble(arr & 0x0F)
        hi = _decode_fp4_nibble((arr >> 4) & 0x0F)
        stacked = np.stack([lo, hi], axis=ax + 1)
        new_shape = arr.shape[:ax] + (arr.shape[ax] * 2,) + arr.shape[ax + 1 :]
        return stacked.reshape(new_shape)
    if expect_dim == arr.shape[ax]:
        return _decode_fp4_nibble(arr & 0x0F)
    raise ValueError(
        f"FP4 carrier axis {arr.shape[ax]} cannot represent {expect_dim} elements"
    )


def _fp4_axes_and_k(x1, x2, a, b, a_dtype, b_dtype, pertoken, scale):
    """Resolve packed/unpacked K from both operands and MX group counts.

    For small K where both encodings fit the same scale group, the public
    two-elements-per-byte API convention takes precedence.
    """
    a_byte = a_dtype == _ACL_FLOAT4_E2M1 and a.dtype == np.uint8
    b_byte = b_dtype == _ACL_FLOAT4_E2M1 and b.dtype == np.uint8
    if not (a_byte or b_byte):
        return None
    if min(a.ndim, b.ndim) < 2:
        raise ValueError("FP4 matmul inputs must have at least two dimensions")

    def axis(tensor):
        strides = (
            tensor.stride()
            if hasattr(tensor, "stride")
            else tuple(s // tensor.itemsize for s in tensor.strides)
        )
        return -2 if strides[-2] == 1 and strides[-1] != 1 else -1

    aa, ba = axis(x1), axis(x2)
    a_k, b_k = a.shape[-1], b.shape[-2]
    candidates = ({a_k, 2 * a_k} if a_byte and aa == -1 else {a_k}) & (
        {b_k, 2 * b_k} if b_byte and ba == -2 else {b_k}
    )
    for tensor, kg_axis in ((pertoken, -2), (scale, -3)):
        if tensor is not None and tensor.ndim >= 3 and tensor.shape[-1] == 2:
            kg = tensor.shape[kg_axis]
            candidates = {k for k in candidates if (k + 63) // 64 == kg}
    if not candidates:
        raise ValueError("FP4 carrier K axes do not match the MX scale group counts")
    return aa, ba, max(candidates)


# ============================================================================
# TestSpec class
# ============================================================================


class QuantMatmulGraph(torch.nn.Module):
    """Expose matrix and paired scale transposes for GE fusion."""

    def __init__(self, x1, x2, scale, pertoken_scale=None, group_sizes=None):
        super().__init__()
        import torch_npu

        self.api = torch_npu.npu_quant_matmul
        is_perblock = (
            scale.dtype == torch.float32
            and scale.ndim > 1
            and pertoken_scale is not None
            and pertoken_scale.ndim > 1
            and group_sizes in ([1, 128, 128], [128, 128, 128])
        )
        plain_input_dtypes = (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2)
        is_plain = scale.ndim == 1 and x1.dtype in plain_input_dtypes and x2.dtype in plain_input_dtypes
        is_mx_fp8 = (
            x1.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            and x2.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            and scale.dtype == torch.float8_e8m0fnu
            and pertoken_scale is not None
            and pertoken_scale.dtype == scale.dtype
        )
        keep_transpose = is_perblock or is_plain or is_mx_fp8 or x1.dtype == x2.dtype == torch.int32
        self.scale_axes = (-3, -2) if is_mx_fp8 else (-1, -2)
        self.transpose_x1 = keep_transpose and x1.stride(-2) == 1 and x1.stride(-1) == x1.shape[-2]
        self.transpose_x2 = keep_transpose and x2.stride(-2) == 1 and x2.stride(-1) == x2.shape[-2]
        # Plain tensor attributes become graph inputs. Recover their physical
        # views before capture, then express the paired transposes in forward.
        self.x1_storage = x1.transpose(-1, -2) if self.transpose_x1 else None
        self.x2_storage = x2.transpose(-1, -2) if self.transpose_x2 else None
        paired_scales = is_perblock or is_mx_fp8
        self.scale_storage = scale.transpose(*self.scale_axes) if paired_scales and self.transpose_x2 else None
        self.pertoken_storage = pertoken_scale.transpose(*self.scale_axes) if paired_scales and self.transpose_x1 else None
        if is_mx_fp8:
            # GE can transpose the uint8 carrier before bitcasting it to E8M0.
            if self.scale_storage is not None:
                self.scale_storage = self.scale_storage.view(torch.uint8)
            if self.pertoken_storage is not None:
                self.pertoken_storage = self.pertoken_storage.view(torch.uint8)

    def forward(
        self, x1, x2, scale, *, offset=None, pertoken_scale=None, bias=None,
        output_dtype=None, x1_dtype=None, x2_dtype=None,
        pertoken_scale_dtype=None, scale_dtype=None, group_sizes=None, y_scale=None,
    ):
        if self.transpose_x1:
            x1 = self.x1_storage.transpose(-1, -2)
            if self.pertoken_storage is not None:
                pertoken_scale = self.pertoken_storage.transpose(*self.scale_axes)
        if self.transpose_x2:
            x2 = self.x2_storage.transpose(-1, -2)
            if self.scale_storage is not None:
                scale = self.scale_storage.transpose(*self.scale_axes)
        return self.api(
            x1, x2, scale, offset=offset, pertoken_scale=pertoken_scale, bias=bias,
            output_dtype=output_dtype, x1_dtype=x1_dtype, x2_dtype=x2_dtype,
            pertoken_scale_dtype=pertoken_scale_dtype, scale_dtype=scale_dtype,
            group_sizes=group_sizes, y_scale=y_scale,
        )


class TorchNpuQuantMatmulTestSpec:
    """torch_npu.npu_quant_matmul E2E golden。

    参数签名对齐 torch_npu.npu_quant_matmul schema:
      (x1, x2, scale, *, offset, pertoken_scale, bias,
       output_dtype, x1_dtype, x2_dtype, pertoken_scale_dtype,
       scale_dtype, group_sizes, y_scale) -> Tensor

    Golden 按逻辑视图计算；stride 仅用于确定 FP4 字节载体的打包轴。
    output_dtype 使用 torch ScalarType；x1_dtype/x2_dtype 声明 FP4 载体语义。
    """

    torch_graph = QuantMatmulGraph

    @staticmethod
    def golden(
        x1,
        x2,
        scale,
        *,
        offset=None,
        pertoken_scale=None,
        bias=None,
        output_dtype=None,
        x1_dtype=None,
        x2_dtype=None,
        pertoken_scale_dtype=None,
        scale_dtype=None,
        group_sizes=None,
        y_scale=None,
        **kwargs,
    ):
        # 1. 方向契约：e2e 通路交付的是逻辑视图值（转置语义已体现在视图数值排布中，
        #    strides 仅供框架在设备侧做派发）；而 kernel compute 采用「原始数组 +
        #    transpose 标志」约定，若此处再按 strides 推断标志传入会形成双重转置
        #    （K 维错位/广播失败）。故计算侧固定按非转置处理，M/N 从逻辑视图形状取。
        transpose_x1 = False
        transpose_x2 = False

        # 2. output_dtype → dtype 字符串
        out_dtype = _output_dtype_to_str(output_dtype)

        # 3. group_sizes → group_size int
        group_size = _util.pack_group_sizes(group_sizes)

        # 4. 委托 ACLNN _kernel_qbmm（绕过 golden() 的 _out_dtype fallback）
        # E2E 模式无 out tensor，output dtype 从 output_dtype 参数获取
        inputs_np = list(
            _util.to_numpy(x1, x2, scale, offset, pertoken_scale, bias)
        )
        # TTK Promote changes floating-point storage dtypes, but quantization
        # mode and bias placement still depend on the declared input dtypes.
        # The promoted values already represent quantized inputs; restore their
        # types before dispatch. Packed integer carriers must remain byte-exact.
        if kwargs.get("golden_mode") == "Promote":
            for i, declared_dtype in enumerate(kwargs.get("tensor_dtypes", ())[:6]):
                value = inputs_np[i]
                target = _util.dtype_to_np(declared_dtype)
                if (
                    value is not None
                    and value.dtype in (np.float32, np.float64)
                    and target is not None
                ):
                    inputs_np[i] = value.astype(target, copy=False)
        x1_np, x2_np, scale_np, offset_np, pertoken_np, bias_np = inputs_np

        if x1_dtype == 290:
            x1_np = np.ascontiguousarray(x1_np).view(_util.np_hif8)
        if x2_dtype == 290:
            x2_np = np.ascontiguousarray(x2_np).view(_util.np_hif8)
        if (
            _util.dtype_to_str(x1_np.dtype) == "int32"
            and _util.dtype_to_str(x2_np.dtype) == "int32"
        ):
            x1_np = _util.unpack_int32_to_int4(x1_np, -1)
            # A transposed int32 carrier packs eight K elements per word;
            # its logical view is (..., K/8, N), not (..., K, N/8).
            if x2_np.shape[-2] * 8 == x1_np.shape[-1]:
                x2_np = _util.unpack_int32_to_int4(x2_np.swapaxes(-1, -2), -1).swapaxes(-1, -2)
            else:
                x2_np = _util.unpack_int32_to_int4(x2_np, -1)

        # fp4 uint8 载体解码（x1_dtype/x2_dtype=296），逻辑 M/N 从 scale 获取。
        # pertoken 约定 (M,G,2)：M 在 -3；scale 约定 (G,N,2)：N 在 -2（低维约定取不到时为 None）
        if pertoken_np is None or pertoken_np.ndim < 2:
            m_expect = None
        elif pertoken_np.ndim >= 3:
            m_expect = pertoken_np.shape[-3]
        else:
            m_expect = pertoken_np.shape[-2]
        if scale_np is None or scale_np.ndim < 2:
            n_expect = None
        elif scale_np.ndim >= 3:
            n_expect = scale_np.shape[-2]
        else:
            n_expect = scale_np.shape[-1]

        packed = _fp4_axes_and_k(
            x1, x2, x1_np, x2_np, x1_dtype, x2_dtype, pertoken_np, scale_np
        )
        if packed is not None:
            a_axis, b_axis, logical_k = packed
            x1_np = _decode_fp4_carrier(
                x1_np, x1_dtype, a_axis, m_expect if a_axis == -2 else logical_k
            )
            x2_np = _decode_fp4_carrier(
                x2_np, x2_dtype, b_axis, n_expect if b_axis == -1 else logical_k
            )

        if y_scale is not None:
            (y_scale_np,) = _util.to_numpy(y_scale)
            return _load_v4_aclnn_module()._v4_compute(
                x1_np,
                x2_np,
                bias_np,
                None,
                scale_np,
                y_scale_np,
                None,
                False,
                False,
                group_size,
                out_dtype,
                **kwargs,
            )

        deq_scale, u64_offset = _util.decode_u64_scale(scale_np)
        if u64_offset is not None and offset_np is None:
            offset_np = u64_offset

        # 从 x1/x2 shape 推断 output shape（用于 determine_quant_mode 的 M/N）
        if transpose_x1:
            m = x1_np.shape[-1]
        else:
            m = x1_np.shape[-2]
        if transpose_x2:
            n = x2_np.shape[-2]
        else:
            n = x2_np.shape[-1]
        out_shapes = ((m, n),) if x1_np.ndim >= 2 else ()

        return _kernel_qbmm(
            x1_np,
            x2_np,
            deq_scale,
            offset_np,
            bias_np,
            pertoken_np,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            group_size=group_size,
            out_dtype=out_dtype,
            out_shapes=out_shapes,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        scale,
        *,
        offset=None,
        pertoken_scale=None,
        bias=None,
        output_dtype=None,
        x1_dtype=None,
        x2_dtype=None,
        pertoken_scale_dtype=None,
        scale_dtype=None,
        group_sizes=None,
        y_scale=None,
        **kwargs,
    ):
        """E2E 模式的 customize_inputs（in-place 修改）。

        与 ACLNN customize_inputs 逻辑一致：
        1. E8M0 NaN 清洗
        2. UINT64 scale 合理化重新生成

        注：e2e 路径设备侧由 ttk 依 view 逻辑值做 format cast（NZ 排布由框架生成），
        无需改写 storage，golden 直接消费 view 值即可。
        """
        _customize_inputs_impl(
            x1, x2, scale, offset, bias, pertoken_scale, y_scale=y_scale, **kwargs
        )
        # INT8 output uses requantization parameters, including the enable bit
        # and the signed nine-bit offset carried by UINT64/INT64 scale.
        if output_dtype == 1 and _util.dtype_to_str(scale.dtype) in ("uint64", "int64"):
            scale_np, offset_np = _util.to_numpy(scale, offset)
            if scale_np.size == 1 and offset_np is not None and offset_np.size > 1:
                # The scalar scale encodes the first offset, as in the kernel golden.
                offset_np = offset_np[:1]
            packed = _util.pack_u64_scale(_util.u64_to_deq_scale(scale_np), offset_np)
            _util.write_back(scale, packed.astype(scale_np.dtype))


# ============================================================================
# V5 entry (delegates to the v4 golden; loaded lazily to break the v3<->v4 import cycle)
# ============================================================================

_V4_ACLNN_MODULE = None


def _load_v4_aclnn_module():
    global _V4_ACLNN_MODULE
    if _V4_ACLNN_MODULE is None:
        import importlib.util

        path = os.path.normpath(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "../../../quant_batch_matmul_v4/tests/assets/qbmmv4_aclnn_golden.py",
            )
        )
        spec = importlib.util.spec_from_file_location(
            "qbmmv4_aclnn_golden_for_v3_e2e", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _V4_ACLNN_MODULE = module
    return _V4_ACLNN_MODULE


class AclnnQuantMatmulV5TestSpec:
    _impl = None

    @classmethod
    def _load(cls):
        if cls._impl is None:
            import importlib.util

            path = os.path.normpath(
                os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "../../../quant_batch_matmul_v4/tests/assets/qbmmv4_aclnn_golden.py",
                )
            )
            spec = importlib.util.spec_from_file_location(
                "qbmmv4_aclnn_golden_for_v3", path
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            cls._impl = module.AclnnQuantMatmulV5TestSpec
        return cls._impl

    @staticmethod
    def golden(*args, **kwargs):
        return AclnnQuantMatmulV5TestSpec._load().golden(*args, **kwargs)

    @staticmethod
    def customize_inputs(*args, **kwargs):
        return AclnnQuantMatmulV5TestSpec._load().customize_inputs(*args, **kwargs)


# ============================================================================
# TTK spec registry
# ============================================================================


__spec__ = {
    "quant_batch_matmul_v3": "QuantBatchMatmulV3TestSpec",
    "aclnnQuantMatmulV3": "AclnnQuantMatmulV3TestSpec",
    "aclnnQuantMatmulV4": "AclnnQuantMatmulV4TestSpec",
    "aclnnQuantMatmulV5": "AclnnQuantMatmulV5TestSpec",
    "aclnnQuantMatmulWeightNz": "AclnnQuantMatmulWeightNzTestSpec",
    "torch_npu.npu_quant_matmul": "TorchNpuQuantMatmulTestSpec",
}
