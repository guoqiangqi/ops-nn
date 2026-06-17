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
import en_dtypes
import ml_dtypes
np_fp4_e2m1 = en_dtypes.float4_e2m1
np_fp4_e1m2 = en_dtypes.float4_e1m2
np_hif8 = en_dtypes.hifloat8
np_mx_scale = en_dtypes.float8_e8m0
np_bfloat16 = ml_dtypes.bfloat16
np_fp8_e4m3 = ml_dtypes.float8_e4m3fn
np_fp8_e5m2 = ml_dtypes.float8_e5m2
np_int4 = ml_dtypes.int4

class QuantBatchMatmulV3Assets:
    """quant_batch_matmul_v3 算子的全部资产（每个都是可选的）"""

    def golden(x1, x2, scale, offset=None, bias=None, pertoken_scale=None,
               *, dtype: int, transpose_x1: bool = False, transpose_x2: bool = False,
               group_size: int = 0, **kwargs):
        output_dtypes = kwargs.get('output_dtypes', ['float32'])
        out_dtype_str = output_dtypes[0]

        x1_dtype = _dtype_to_str(x1.dtype)
        deq_scale_dtype = _dtype_to_str(scale.dtype)
        bias_dtype = _dtype_to_str(bias.dtype) if bias is not None else None
        deq_scale = scale
        trans_a = transpose_x1
        trans_b = transpose_x2

        group_size_m, group_size_n, group_size_k = _unpack_groupsize(group_size)

        quant_mode = _determine_quant_mode(
            x1_dtype, deq_scale_dtype, pertoken_scale, deq_scale, out_dtype_str)
        do_scale_gen = _needs_scale_generate(
            quant_mode, x1_dtype, deq_scale_dtype, deq_scale, bias_dtype)
        is_bias_vec = x1_dtype in ('int8', 'int4') and \
                      bias_dtype is not None and \
                      bias_dtype in ('bfloat16', 'float16', 'float32')

        if quant_mode == "G-G":
            deq_scale_mx = deq_scale.copy()
            pertoken_scale_mx = pertoken_scale.copy()

            x1 = x1.astype(np.float32)
            x2 = x2.astype(np.float32)
            pertoken_scale_mx = pertoken_scale_mx.astype(np.float32)
            deq_scale_mx = deq_scale_mx.astype(np.float32)

            if trans_a:
                x1 = np.swapaxes(x1, -1, -2)
                pertoken_scale_mx = np.swapaxes(pertoken_scale_mx, -1, -2)
                if len(pertoken_scale_mx.shape) == 3:
                    pertoken_scale_mx = pertoken_scale_mx.reshape(
                        pertoken_scale_mx.shape[0] * pertoken_scale_mx.shape[1],
                        pertoken_scale_mx.shape[2])
                pertoken_scale_mx = np.swapaxes(pertoken_scale_mx, -1, -2)
            else:
                if len(pertoken_scale_mx.shape) == 3:
                    pertoken_scale_mx = pertoken_scale_mx.reshape(
                        pertoken_scale_mx.shape[0],
                        pertoken_scale_mx.shape[1] * pertoken_scale_mx.shape[2])

            if trans_b:
                x2 = np.swapaxes(x2, -1, -2)
                if len(deq_scale_mx.shape) == 3:
                    deq_scale_mx = deq_scale_mx.reshape(
                        deq_scale_mx.shape[0] * deq_scale_mx.shape[1],
                        deq_scale_mx.shape[2])
                deq_scale_mx = np.swapaxes(deq_scale_mx, -1, -2)
            else:
                deq_scale_mx = np.swapaxes(deq_scale_mx, -1, -2)
                if len(deq_scale_mx.shape) == 3:
                    deq_scale_mx = deq_scale_mx.reshape(
                        deq_scale_mx.shape[0] * deq_scale_mx.shape[1],
                        deq_scale_mx.shape[2])

            k_dim = x1.shape[-1]
            if _ceil_div(k_dim, 32) % 2 != 0:
                pertoken_scale_mx = pertoken_scale_mx[:, :-1]
                deq_scale_mx = deq_scale_mx[:-1, :]

            pertoken_scale_mx_br = np.repeat(pertoken_scale_mx, 32, axis=-1)
            deq_scale_mx_br = np.repeat(deq_scale_mx, 32, axis=-2)

            x1_dims = len(x1.shape)
            x2_dims = len(x2.shape)
            x1_pad_len = pertoken_scale_mx_br.shape[-1] - x1.shape[-1]
            x2_pad_len = deq_scale_mx_br.shape[-2] - x2.shape[-2]
            if x1_pad_len > 0:
                x1 = np.pad(x1,
                             [(0, 0)] * (x1_dims - 1) + [(0, x1_pad_len)],
                             mode='constant', constant_values=0)
            if x2_pad_len > 0:
                x2 = np.pad(x2,
                             [(0, 0)] * (x2_dims - 2) + [(0, x2_pad_len)] + [(0, 0)],
                             mode='constant', constant_values=0)

            x1 = x1 * pertoken_scale_mx_br
            x2 = x2 * deq_scale_mx_br

        else:
            x1 = x1.astype(np.float32)
            x2 = x2.astype(np.float32)

            if trans_a:
                axes = _gen_axes_for_transpose(len(x1.shape) - 2, [1, 0])
                x1 = np.transpose(x1, axes)
            if trans_b:
                axes = _gen_axes_for_transpose(len(x2.shape) - 2, [1, 0])
                x2 = np.transpose(x2, axes)

        if quant_mode != "B-B":
            out = np.matmul(x1, x2)

        if quant_mode != "G-G":
            deq_scale = deq_scale.astype(np.float32)

        if offset is not None:
            offset = offset.astype(np.float32)
            if deq_scale.shape[-1] < offset.shape[-1]:
                offset = offset[0]

        if bias is not None and bias_dtype == "int32":
            out = out + bias.astype(np.int32)

        # fp8/hif8/int4 PerToken/PerBlock/TwoScale场景中, fp32 bias在反量化前加入;
        # T-C(int8/int4标准量化)场景中, fp32/bf16 bias在反量化后加入.
        if quant_mode != "T-C" and not is_bias_vec:
            if bias is not None and bias_dtype == "float32" and quant_mode != "G-G":
                out = out + bias.astype(np.float32)

        if quant_mode == "B-B":
            pertoken_scale_f = pertoken_scale.astype(np.float32)

            if trans_a:
                axes = _gen_axes_for_transpose(len(pertoken_scale_f.shape) - 2, [1, 0])
                pertoken_scale_f = np.transpose(pertoken_scale_f, axes)
            if trans_b:
                axes = _gen_axes_for_transpose(len(deq_scale.shape) - 2, [1, 0])
                deq_scale = np.transpose(deq_scale, axes)

            batch_x1 = list(x1.shape[:-2])
            batch_x2 = list(x2.shape[:-2])
            batch_ps = list(pertoken_scale_f.shape[:-2])
            batch_ds = list(deq_scale.shape[:-2])

            all_batches = [b for b in [batch_x1, batch_x2, batch_ps, batch_ds] if b]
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
                if batch_ps != batch_out:
                    pertoken_scale_f = np.broadcast_to(
                        pertoken_scale_f, batch_out + list(pertoken_scale_f.shape[-2:]))
                if batch_ds != batch_out:
                    deq_scale = np.broadcast_to(
                        deq_scale, batch_out + list(deq_scale.shape[-2:]))

                batch_all = int(np.prod(batch_out))
                x1 = x1.reshape([batch_all] + list(x1.shape[-2:]))
                x2 = x2.reshape([batch_all] + list(x2.shape[-2:]))
                pertoken_scale_f = pertoken_scale_f.reshape(
                    [batch_all] + list(pertoken_scale_f.shape[-2:]))
                deq_scale = deq_scale.reshape(
                    [batch_all] + list(deq_scale.shape[-2:]))

            m = x1.shape[-2]
            k = x1.shape[-1]
            n = x2.shape[-1]

            pertoken_scale_m = np.repeat(pertoken_scale_f, group_size_m, axis=-2)
            pertoken_scale_m = pertoken_scale_m[..., :m, :]
            deq_scale_n = np.repeat(deq_scale, group_size_n, axis=-1)
            deq_scale_n = deq_scale_n[..., :n]

            has_batch = x1.ndim > 2
            if has_batch:
                out = np.zeros((batch_all, m, n), dtype=np.float32)
                for i in range(batch_all):
                    for k_idx in range(_ceil_div(k, group_size_k)):
                        k_start = k_idx * group_size_k
                        k_end = min((k_idx + 1) * group_size_k, k)
                        pt_col = np.expand_dims(pertoken_scale_m[i, :, k_idx], axis=1)
                        ds_row = np.expand_dims(deq_scale_n[i, k_idx, :], axis=0)
                        scale_mul = pt_col * ds_row
                        out[i] += np.matmul(
                            x1[i, :, k_start:k_end], x2[i, k_start:k_end, :]) * scale_mul
            else:
                out = np.zeros((m, n), dtype=np.float32)
                for k_idx in range(_ceil_div(k, group_size_k)):
                    k_start = k_idx * group_size_k
                    k_end = min((k_idx + 1) * group_size_k, k)
                    pt_col = np.expand_dims(pertoken_scale_m[:, k_idx], axis=1)
                    ds_row = np.expand_dims(deq_scale_n[k_idx, :], axis=0)
                    scale_mul = pt_col * ds_row
                    out += np.matmul(
                        x1[:, k_start:k_end], x2[k_start:k_end, :]) * scale_mul

            out = _cast_output_dtype(out, out_dtype_str)

        elif quant_mode == "G-G":
            if bias is not None:
                out = _cast_output_dtype(out + bias.astype(np.float32), out_dtype_str)
            else:
                out = _cast_output_dtype(out, out_dtype_str)

        elif out_dtype_str == 'int8':
            out = _f32_2_s9(out * deq_scale)
            if offset is not None:
                out = _f32_2_s9(out) + _f32_2_s9(offset)
            out = np.clip(out, -128, 127).astype(np.int8)

        elif out_dtype_str == 'int32':
            out = out.astype(np.int32)

        elif out_dtype_str == 'bfloat16':
            if quant_mode == "K-C":
                if pertoken_scale.shape[0] == 1 and deq_scale.shape[0] == 1:
                    two_scale = _scale_generate(pertoken_scale * deq_scale)
                    two_scale_slice = np.expand_dims(two_scale, axis=1).astype(np.float32)
                    out = out * two_scale_slice
                else:
                    pertoken_slice = np.expand_dims(pertoken_scale, axis=1).astype(np.float32)
                    out = out * deq_scale * pertoken_slice
            elif quant_mode == "T-C":
                if do_scale_gen:
                    deq_scale = _scale_generate(deq_scale)
                if deq_scale.ndim == 1:
                    deq_scale = np.expand_dims(deq_scale, axis=1)
                out = out * deq_scale
            else:
                out = out * deq_scale

            if quant_mode == "T-C" and bias is not None and \
               bias_dtype in ("bfloat16", "float32"):
                out = _cast_output_dtype(out + bias.astype(np.float32), out_dtype_str)
            elif is_bias_vec and bias is not None:
                out = _cast_output_dtype(out + bias.astype(np.float32), out_dtype_str)
            else:
                out = _cast_output_dtype(out, out_dtype_str)

        elif out_dtype_str == 'float16':
            if quant_mode == "K-C":
                if pertoken_scale.shape[0] == 1 and deq_scale.shape[0] == 1:
                    two_scale = _scale_generate(pertoken_scale * deq_scale)
                    two_scale_slice = np.expand_dims(two_scale, axis=1).astype(np.float32)
                    out = out * two_scale_slice
                else:
                    pertoken_slice = np.expand_dims(pertoken_scale, axis=1).astype(np.float32)
                    out = out * deq_scale * pertoken_slice
            elif quant_mode == "T-C":
                if do_scale_gen:
                    deq_scale = _scale_generate(deq_scale)
                if deq_scale.ndim == 1:
                    deq_scale = np.expand_dims(deq_scale, axis=1)
                out = out * deq_scale
            else:
                out = out * deq_scale

            if is_bias_vec:
                out = _cast_output_dtype(out + bias.astype(np.float32), out_dtype_str)
            else:
                out = _cast_output_dtype(out, out_dtype_str)

        elif out_dtype_str == 'float32':
            if quant_mode == "K-C":
                if pertoken_scale.shape[0] == 1 and deq_scale.shape[0] == 1:
                    two_scale = _scale_generate(pertoken_scale * deq_scale)
                    two_scale_slice = np.expand_dims(two_scale, axis=1).astype(np.float32)
                    out = (out * two_scale_slice).astype(np.float32)
                else:
                    pertoken_slice = np.expand_dims(pertoken_scale, axis=1).astype(np.float32)
                    out = (out * deq_scale * pertoken_slice).astype(np.float32)
            elif quant_mode == "T-C":
                if do_scale_gen:
                    deq_scale = _scale_generate(deq_scale)
                if deq_scale.ndim == 1:
                    deq_scale = np.expand_dims(deq_scale, axis=1)
                out = (out * deq_scale).astype(np.float32)
            else:
                out = (out * deq_scale).astype(np.float32)

        else:
            out = _cast_output_dtype(out * deq_scale, out_dtype_str)

        return [out]

    def customize_inputs(x1, x2, scale, offset=None, bias=None, pertoken_scale=None,
                         *, dtype: int, transpose_x1: bool = False, transpose_x2: bool = False,
                         group_size: int = 0, **kwargs):

        if scale.dtype == np.uint64:
            # uint64 scale是硬件内部编码, deq_scale和offset打包在同一个64位值中;
            # 必须在原始uint64数据上分别提取, 顺序无关但都需原始数据
            deq_scale = _u64_to_deq_scale(scale)
            offset = _u64_to_offset(scale)
        else:
            deq_scale = scale

        if kwargs.get("x2_format") == "FRACTAL_NZ":
            ori_shape = kwargs.get("x2_ori_shape", None)
            x2 = _nz_to_nd(x2, ori_shape)

        if kwargs.get("scale_format") == "FRACTAL_NZ" and kwargs.get('scale_dtype') != "uint64":
            ori_shape = kwargs.get("scale_ori_shape", None)
            deq_scale = _nz_to_nd(deq_scale, ori_shape)
        return x1, x2, deq_scale, offset, bias, pertoken_scale

    def pre_compare(*outputs, **kwargs):
        return list(outputs)

    tolerance = {
        "float32": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0, "max_re_rtol": 5.0, "rmse_rtol": 2.0,
            "small_value": 1e-6, "small_value_atol": 1e-9,
        },
        "float16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0, "max_re_rtol": 10.0, "rmse_rtol": 2.0,
            "small_value": 0.001, "small_value_atol": 1e-5,
        },
        "bfloat16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0, "max_re_rtol": 10.0, "rmse_rtol": 2.0,
            "small_value": 0.001, "small_value_atol": 1e-5,
        },
        "int32": {"standard": "BinaryMatch"},
        "int8": {"standard": "IsClose", "rtol": 0, "atol": 1},
    }


def _u64_to_deq_scale(u64_scale):
    deq_u32 = u64_scale.astype(np.uint32).copy()
    deq_u32 &= np.uint32(0xFFFFE000)
    return deq_u32.view(np.float32).reshape(u64_scale.shape)


def _u64_to_offset(u64_scale):
    raw = (u64_scale.astype(np.uint64) >> np.uint64(37)) & np.uint64(0x1FF)
    sign_mask = np.uint64(0x100)
    raw = np.where(raw & sign_mask, raw - np.uint64(0x200), raw)
    return raw.astype(np.float32).reshape(u64_scale.shape)


def _scale_generate(fp32_array):
    u32 = fp32_array.view(np.uint32).copy()
    u32 &= np.uint32(0xFFFFE000)
    return u32.view(np.float32)


def _f32_2_s9(array):
    return np.clip(np.round(array), -256, 255)


def _ceil_div(a, b):
    return (a + b - 1) // b


def _unpack_groupsize(group_size):
    gs_m = (group_size >> 32) & 0xFFFF
    gs_n = (group_size >> 16) & 0xFFFF
    gs_k = group_size & 0xFFFF
    if gs_m == 0:
        gs_m = 1
    if gs_n == 0:
        gs_n = 1
    return gs_m, gs_n, gs_k


def _gen_axes_for_transpose(offset, base):
    return [x for x in range(offset)] + [x + offset for x in base]


def _determine_quant_mode(x1_dtype, deq_scale_dtype, pertoken_scale, deq_scale, out_dtype_str):
    # 量化模式命名遵循量化介绍.md:
    #   T = PerTensor, C = PerChannel, K = PerToken,
    #   G = PerGroup, B = PerBlock
    # 组合简称: T-C = pertensor-perchannel, K-C = pertoken-perchannel,
    #   G-G = pergroup-pergroup (mxFP), B-B = perblock-perblock
    #
    # T-T(pertensor-pertensor)合并到T-C: 计算公式相同(out=matmul×deq_scale),
    #   仅scale shape不同((1,) vs (N,)), numpy/torch自动广播, 无需区分.
    # K-T(pertoken-pertensor)合并到K-C: 计算公式相同(out=matmul×deq_scale×pertoken),
    #   仅pertoken shape不同((1,) vs (M,)), 同理无需区分.
    #
    # 优先级从高到低, 互斥:
    fp8_hif8_int4 = ("float8_e4m3fn", "float8_e5m2", "hifloat8", "int4")
    fp4_fp8 = ("float4_e2m1", "float4_e1m2", "float8_e4m3fn", "float8_e5m2")

    if pertoken_scale is not None and \
       x1_dtype in fp4_fp8 and \
       deq_scale_dtype == "float8_e8m0":
        return "G-G"

    if out_dtype_str == 'int8':
        return "requant"

    if out_dtype_str == 'int32':
        return "int32"

    if pertoken_scale is not None and \
       x1_dtype in fp8_hif8_int4 and \
       deq_scale_dtype == "float32":
        if deq_scale.shape[0] > 1 and pertoken_scale.shape[0] > 1:
            return "B-B"
        if deq_scale.shape[0] == 1 and pertoken_scale.shape[0] == 1:
            return "K-C"

    if pertoken_scale is not None and \
       x1_dtype in ("int8",) + fp8_hif8_int4:
        return "K-C"

    if pertoken_scale is None:
        return "T-C"

    return "T-C"


def _needs_scale_generate(quant_mode, x1_dtype, deq_scale_dtype, deq_scale, bias_dtype):
    # T-C模式下, 950硬件对int8/int4输入做fixpipe精度截断(scale_generate高19位掩码),
    # fp8/hif8输入和uint64 scale不做截断.
    # 条件: T-C + int8/int4 + 非uint64 scale + 单行scale + bias不是bf16/f32
    if quant_mode != "T-C":
        return False
    if x1_dtype not in ("int8", "int4"):
        return False
    if deq_scale_dtype in ("uint64", "int64"):
        return False
    if deq_scale.shape[0] != 1:
        return False
    if bias_dtype in ("bfloat16", "float32"):
        return False
    return True


def _cast_output_dtype(arr, dtype_name):
    dtype_map = {
        "float16": np.float16, "float32": np.float32, "int32": np.int32,
        "int8": np.int8, "bfloat16": np_bfloat16,
        "hifloat8": np_hif8, "float8_e4m3fn": np_fp8_e4m3,
    }
    target = dtype_map.get(dtype_name)
    if target is not None:
        return arr.astype(target)
    return arr.astype(dtype_name)


def _dtype_to_str(dtype):
    dtype_map = {
        np.float16: "float16", np.float32: "float32", np.float64: "float64",
        np.int8: "int8", np.int32: "int32",
        np_bfloat16: "bfloat16", np_int4: "int4",
        np_fp8_e4m3: "float8_e4m3fn", np_fp8_e5m2: "float8_e5m2",
        np_hif8: "hifloat8", np_mx_scale: "float8_e8m0",
        np_fp4_e2m1: "float4_e2m1", np_fp4_e1m2: "float4_e1m2",
    }
    return dtype_map.get(dtype, str(dtype))


def _nz_to_nd(data, ori_shape):
    # FRACTAL_NZ格式约定(与ttk框架一致): 末4维为 [n1, m1, m0, n0]
    # perm [1,2,0,3] 将 [n1,m1,m0,n0] 转为 [m1,m0,n1,n0], reshape后 m1*m0=M, n1*n0=K
    # 注意: 此perm仅对ttk约定[n1,m1,m0,n0]正确; 若数据为Ascend标准约定[n1,m0,m1,n0], perm需改为[2,1,0,3]
    # ori_shape为必传参数: NZ格式按fractal块存储, 当实际维度不整除块大小时末尾会有padding零,
    # 必须通过ori_shape裁剪去除padding, 否则padding零会参与golden计算导致结果偏小
    if ori_shape is None:
        raise ValueError("ori_shape is required for NZ→ND conversion to remove fractal padding")
    shape = data.shape
    batch_dims = len(shape) - 4
    perm = list(range(batch_dims)) + [batch_dims + 1, batch_dims + 2, batch_dims + 0, batch_dims + 3]
    data = np.transpose(data, perm)
    m1 = shape[batch_dims + 1]
    m0_actual = shape[batch_dims + 2]
    n1 = shape[batch_dims + 0]
    n0_actual = shape[batch_dims + 3]
    data = data.reshape(*shape[:batch_dims], m1 * m0_actual, n1 * n0_actual)
    target_M = ori_shape[-2]
    target_N = ori_shape[-1]
    data = data[..., :target_M, :target_N]
    return data
