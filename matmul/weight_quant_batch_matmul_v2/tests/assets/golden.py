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
__golden__ = {
        "kernel": {
            "weight_quant_batch_matmul_v2": "weight_quant_batch_matmul_v2_golden"
        },
        "e2e": {
            "torch_npu.npu_weight_quant_batchmatmul": "torch_weight_quant_batch_matmul_v2_golden"
        }
}

import copy
import os
import struct
import torch
import numpy as np
import ml_dtypes
import en_dtypes


def cvt_fp4_e2m1_to_bfloat16(x):
    Fp4e2m1ToBf16 = {
        '0': 0x0, '1': 0x3F00, '2': 0x3F80, '3': 0x3FC0,
        '4': 0x4000, '5': 0x4040, '6': 0x4080, '7': 0x40C0,
        '8': 0x8000, '9': 0xBF00, '10': 0xBF80, '11': 0xBFC0,
        '12': 0xC000, '13': 0xC040, '14': 0xC080, '15': 0xC0C0,
    }
    x = int(x)
    first_fp4val = x & 0x0f
    second_fp4val = (x >> 4) & 0x0f
    return Fp4e2m1ToBf16[str(first_fp4val)], Fp4e2m1ToBf16[str(second_fp4val)]


def cvt_fp4_e1m2_to_bfloat16(x):
    Fp4e1m2ToBf16 = {
        '0': 0x0, '1': 0x3E80, '2': 0x3F00, '3': 0x3F40,
        '4': 0x3F80, '5': 0x3FA0, '6': 0x3FC0, '7': 0x3FE0,
        '8': 0x8000, '9': 0xBE80, '10': 0xBF00, '11': 0xBF40,
        '12': 0xBF80, '13': 0xBFA0, '14': 0xBFC0, '15': 0xBFE0,
    }
    x = int(x)
    first_fp4val = x & 0x0f
    second_fp4val = (x >> 4) & 0x0f
    return Fp4e1m2ToBf16[str(first_fp4val)], Fp4e1m2ToBf16[str(second_fp4val)]


def trans_np_fp4_e2m1_tensor_to_bfloat16(in_tensor):
    shape_tensor = in_tensor.shape
    multi_shape = np.prod(shape_tensor)
    in_tensor = in_tensor.reshape(multi_shape)

    bfloat16_shape = list(shape_tensor)
    bfloat16_shape[-1] = bfloat16_shape[-1] * 2
    bfloat16_tensor = np.zeros(multi_shape * 2).astype(np.uint16)
    fp32_tensor = np.zeros(multi_shape * 2).astype(np.float32)

    for i in range(multi_shape):
        bfloat16_tensor[i * 2], bfloat16_tensor[i * 2 + 1] = cvt_fp4_e2m1_to_bfloat16(in_tensor[i])
        fp32_tensor[i * 2] = struct.unpack('!f', struct.pack('!I', bfloat16_tensor[i * 2] << 16))[0]
        fp32_tensor[i * 2 + 1] = struct.unpack('!f', struct.pack('!I', bfloat16_tensor[i * 2 + 1] << 16))[0]

    fp32_tensor = fp32_tensor.reshape(bfloat16_shape)
    return fp32_tensor


def trans_np_fp4_e1m2_tensor_to_bfloat16(in_tensor):
    shape_tensor = in_tensor.shape
    multi_shape = np.prod(shape_tensor)
    in_tensor = in_tensor.reshape(multi_shape)

    bfloat16_shape = list(shape_tensor)
    bfloat16_shape[-1] = bfloat16_shape[-1] * 2
    bfloat16_tensor = np.zeros(multi_shape * 2).astype(np.uint16)
    fp32_tensor = np.zeros(multi_shape * 2).astype(np.float32)

    for i in range(multi_shape):
        bfloat16_tensor[i * 2], bfloat16_tensor[i * 2 + 1] = cvt_fp4_e1m2_to_bfloat16(in_tensor[i])
        fp32_tensor[i * 2] = struct.unpack('!f', struct.pack('!I', bfloat16_tensor[i * 2] << 16))[0]
        fp32_tensor[i * 2 + 1] = struct.unpack('!f', struct.pack('!I', bfloat16_tensor[i * 2 + 1] << 16))[0]

    fp32_tensor = fp32_tensor.reshape(bfloat16_shape)
    return fp32_tensor


def repack_hif4_scale(scale):
    original_shape = scale.shape
    new_shape = list(original_shape[:-1]) + [original_shape[-1] * 64]
    result = np.zeros(new_shape, dtype=np.float32)

    for idx in np.ndindex(original_shape):
        scale_value = np.uint32(scale[idx])
        for k in range(64):
            new_idx = list(idx)
            new_idx[-1] = idx[-1] * 64 + k
            new_idx = tuple(new_idx)
            high_8bits = (scale_value) & 0xFF
            bits_9_to_16 = (scale_value >> 8) & 0xFF
            secd_idx = k // 8
            secd_bit = (bits_9_to_16 >> secd_idx) & 0x1
            high_16 = (scale_value >> 16) & 0xFFFF
            third_idx = k // 4
            third_bit = (high_16 >> third_idx) & 1
            m2 = high_8bits & 0x3
            e6 = high_8bits >> 2
            result[new_idx] = np.float32(
                np.power(np.float32(2), (e6 - 48) + secd_bit + third_bit)
                * np.float32(1 + (m2 >> 1) * 0.5 + (m2 & 0x1) * 0.25)
            )
    return result


def ceil_div(a, b):
    return (a + b - 1) // b


def align(a, b):
    return ceil_div(a, b) * b


PAD_C0_MAPPING = {
    "int64": 4, "uint64": 4,
    "float32": 16, "bfloat16": 16,
    "int32": 16, "uint32": 16,
    "float16": 16, "int16": 16, "uint16": 16,
    "int8": 32, "uint8": 32,
    "bool": 32, "uint1": 256,
}


def determine_c0(dtype, target_shape=None):
    if not isinstance(dtype, str) and hasattr(dtype, 'name'):
        dtype = getattr(dtype, 'name')
    if target_shape and target_shape[-1] > 0:
        return target_shape[-1]
    return PAD_C0_MAPPING.get(dtype, 16)


def nz2nd_with_padding(data, target_shape):
    if len(data.shape) == 4:
        data = np.reshape(data, (1,) + data.shape)
    nd_shape = (1,) + tuple(target_shape)
    data_shape = data.shape
    m, n = nd_shape[-2:]
    N1, M1 = data_shape[-4:-2]
    M0, N0 = data_shape[-2:]
    pad_m = 1 + (m - 1) % M0
    pad_n = 1 + (n - 1) % N0

    data = np.reshape(data, (np.prod(data_shape[:-4]),) + data_shape[-4:]).transpose((0, 2, 3, 1, 4))

    main_block = data[:, :M1 - 1, :, :N1 - 1, :]
    part_1 = data[:, M1 - 1, :pad_m, :N1 - 1, :]
    part_2 = data[:, :M1 - 1, :, N1 - 1, :pad_n]
    tail_block = data[:, M1 - 1, :pad_m, N1 - 1, :pad_n]

    A = data.shape[0]
    main_block = np.reshape(main_block, (A, (M1 - 1) * M0, (N1 - 1) * N0))
    part_1 = np.reshape(part_1, (A, pad_m, (N1 - 1) * N0))
    part_2 = np.reshape(part_2, (A, (M1 - 1) * M0, pad_n))
    tail_block = np.reshape(tail_block, (A, pad_m, pad_n))

    main_concat_part1 = np.concatenate((main_block, part_1), axis=1)
    part_2_concat_tail = np.concatenate((part_2, tail_block), axis=1)
    nd = np.concatenate((main_concat_part1, part_2_concat_tail), axis=-1)

    nd = np.reshape(nd, data_shape[:-4] + (m, n))
    nd = np.reshape(nd, target_shape)
    return nd


def trans_nz2nd_simple(input_data):
    nd_data = input_data.transpose(1, 2, 0, 3).reshape(
        input_data.shape[1] * input_data.shape[2],
        input_data.shape[0] * input_data.shape[3]
    )
    return nd_data


def f32_2_s9(array):
    array_round = np.round(array)
    array_round_clip = np.clip(array_round, -256, 255)
    return array_round_clip


def gen_axes_for_transpose(offset, base):
    return [x for x in range(offset)] + [x + offset for x in base]


def transpose_input(x, trans):
    if trans:
        array_trans = gen_axes_for_transpose(len(x.shape) - 2, [1, 0])
        if isinstance(x, torch.Tensor):
            return x.permute(*array_trans)
        return x.transpose(*array_trans)
    return x


def judge_antiquant_mode(antiquant_scale, k_dim):
    antiquant_mode = "antiquant_perchannel"
    antiquant_scale_dim_num = len(antiquant_scale.shape)
    if (antiquant_scale_dim_num == 1) and (antiquant_scale.shape[0] == 1):
        antiquant_mode = "antiquant_pertensor"
    elif antiquant_scale_dim_num == 2:
        if antiquant_scale.shape[k_dim] != 1:
            antiquant_mode = "antiquant_pergroup"
    return antiquant_mode


def judge_msd_group(x1, weight, group_size, full_soc_version):
    m, k = x1.shape
    k, n = weight.shape
    weight_dtype = weight.dtype.name

    if full_soc_version in ("Ascend910B1", "Ascend910B2"):
        coreNum = 24
    elif full_soc_version in ("Ascend910B3", "Ascend910B4"):
        coreNum = 20
    else:
        print("Current soc version is not support msd-group, full_soc_version=", full_soc_version)
        return False
    nkMax = 512 * 1024

    if weight_dtype == "int8":
        return False

    judge = ((weight_dtype == "int4") and ((group_size == 64) or (group_size == 128))) or \
            ((weight_dtype == "int8") and (group_size == 64))
    if not judge:
        return judge
    judge = ((k < 13952) and (k % group_size == 0) and (n % 64 == 0))
    if not judge:
        return judge
    if weight_dtype == "int4":
        if (k % 2 != 0):
            return False

    if weight_dtype == "int8":
        judgeG1 = align(ceil_div(int(k), coreNum // ceil_div(int(n), 2048)), group_size) \
                  * align(2 * int(m), 32) + 2 * 2048 * group_size // 2
        if judgeG1 > nkMax:
            return False
    elif weight_dtype == "int4":
        judgeG1 = align(ceil_div(int(k), coreNum // ceil_div(int(n), 2048)), group_size) \
                  * align(4 * int(m), 32) // 2 + 2 * 2048 * group_size // 2
        if judgeG1 > nkMax:
            return False

    return True


def wqbmmv2_hif4_golden(x1, x2, trans_b, bias, x2_scale, weight_format, y_dtype, ori_shapes=None, input_shapes=None):
    x1 = torch.from_numpy(x1.astype(np.float32))
    if weight_format == "FRACTAL_NZ":
        if ori_shapes is not None and input_shapes is not None:
            x2 = nz2nd_with_padding(x2, ori_shapes[1])
        else:
            x2 = trans_nz2nd_simple(x2)
    x2_scale = repack_hif4_scale(x2_scale)
    x2 = torch.from_numpy(trans_np_fp4_e1m2_tensor_to_bfloat16(x2).astype(np.float32))
    if trans_b:
        x2 = transpose_input(x2, trans_b)
        x2_scale = transpose_input(x2_scale, trans_b)
    x2 = x2 * torch.from_numpy(x2_scale.astype(np.float32))
    out = torch.matmul(x1, x2)
    if bias is not None:
        bias = bias.astype(np.float32)
        bias = torch.from_numpy(bias)
        out = out + bias
    out = out.numpy().astype(y_dtype)
    return out


def weight_quant_batch_matmul_v2_golden(x1, weight, antiquant_scale, antiquant_offset=None, quant_scale=None,
                                        quant_offset=None, bias=None, transpose_x: bool=False,
                                        transpose_weight: bool=False, antiquant_group_size: int=0,
                                        dtype: int=-1, inner_precise: int=0, **kwargs):

    trans_a = transpose_x
    trans_b = transpose_weight
    input_formats = kwargs['input_formats']
    weight_format = input_formats[1]
    output_dtypes = kwargs['output_dtypes']
    testcase_name = kwargs['testcase_name']

    x2_input_dtype = kwargs.get('input_dtypes', [None] * 7)[1]
    if x2_input_dtype is not None and x2_input_dtype == 'hifloat4':
        ori_shapes = kwargs.get('input_ori_shapes', None)
        input_shapes = kwargs.get('input_shapes', None)
        return wqbmmv2_hif4_golden(x1, weight, trans_b, bias, antiquant_scale, weight_format, x1.dtype,
                                   ori_shapes=ori_shapes, input_shapes=input_shapes)

    x1_dtype = x1.dtype
    weight_dtype = weight.dtype.name
    antiquant_scale_dtype = antiquant_scale.dtype

    if x1.dtype == "bfloat16":
        x1_tensor_dtype = torch.bfloat16
    else:
        x1_tensor_dtype = torch.float16

    soc_ver = kwargs['short_soc_version']
    full_soc_ver = kwargs['full_soc_version']

    if (trans_a is False):
        m, k = x1.shape[-2], x1.shape[-1]
    else:
        k, m = x1.shape[-2], x1.shape[-1]

    if soc_ver in ("Ascend910B", "Ascend910_93", "Ascend950") and weight_format == "ND":
        if (trans_b is False):
            k, n = weight.shape
        else:
            n, k = weight.shape

    k_dim = 1 if trans_b else 0
    antiquant_mode = judge_antiquant_mode(antiquant_scale, k_dim)

    x1_k_dim = 0 if trans_a else 1
    k_size = x1.shape[x1_k_dim]

    ori_shapes = kwargs.get('input_ori_shapes', None)
    input_shapes = kwargs.get('input_shapes', None)

    weight_format = input_formats[1]
    if (weight_format == "FRACTAL_NZ"):
        if ori_shapes is not None and input_shapes is not None:
            weight = nz2nd_with_padding(weight, ori_shapes[1])
        else:
            weight = trans_nz2nd_simple(weight)
        k_size = weight.shape[k_dim]
        if soc_ver in ["Ascend950"]:
            k_size = weight.shape[k_dim]
        if (trans_b is False):
            k, n = weight.shape
        else:
            n, k = weight.shape

    is_msd = kwargs.get('is_msd', 0)

    if (("Ascend910B" in soc_ver) or ("Ascend910_93" in soc_ver)) and (trans_a is False) and (m <= 96) \
            and ((weight_dtype == "int8") or (weight_dtype == "int4")) and (output_dtypes[0] != "int8") \
            and (antiquant_scale.dtype.name != "uint64"):
        print("msd group 高性能标志开关 inner_precise: ", inner_precise)

        if (antiquant_mode == "antiquant_pergroup"):
            group_size = antiquant_group_size
            if (m <= (group_size / 8)) and (trans_b is False):
                is_msd_group = judge_msd_group(x1, weight, group_size, full_soc_ver)
                if inner_precise == 1:
                    print("Current is 910B MSD-group High perf scence")
                    return process_int4_quant_new_m_16(x1, weight, group_size, antiquant_offset, antiquant_scale, x1_dtype, bias)
                elif (is_msd == 2):
                    print("Current is 910B MSD-group perf scence")
                    return _weight_quant_batchmatmul_msd_group(x1, weight, antiquant_scale, antiquant_offset, bias, transpose_x, transpose_weight, group_size)
                elif (is_msd_group):
                    print("Current is 910B MSD-group perf scence")
                    return _weight_quant_batchmatmul_msd_group(x1, weight, antiquant_scale, antiquant_offset, bias, transpose_x, transpose_weight, group_size)

        if (is_msd == 1):
            return _weight_quant_batchmatmul_msd_nogroup(x1, weight, antiquant_scale, antiquant_offset, quant_scale, quant_offset, bias, transpose_x, transpose_weight, weight_format, ori_shapes=ori_shapes)
        elif ((antiquant_mode == "antiquant_perchannel") and (m <= 64) and (k <= 65504) and (n <= 65504) and (k % 32 == 0) and (n % 32 == 0)):
            splitK, tilingKeyHead = ComputeSplitK(m, n, k, weight_dtype, trans_b, full_soc_ver)
            if ((tilingKeyHead == 106) and (weight_dtype == "int4")) and ((trans_b is False) or (n < 2*m)):
                print("Current tiling is 106XXX, but trans_b=false or (n < 2m) not support A16W4 msd nogroup")
            elif ((tilingKeyHead == 106) or (weight_dtype == "int4")):
                group_size_for_msd = antiquant_group_size if antiquant_group_size > 0 else 0
                return _weight_quant_batchmatmul_msd_group(x1, weight, antiquant_scale, antiquant_offset, bias, transpose_x, transpose_weight, group_size_for_msd)
            else:
                return _weight_quant_batchmatmul_msd_nogroup(x1, weight, antiquant_scale, antiquant_offset, quant_scale, quant_offset, bias, transpose_x, transpose_weight, weight_format, ori_shapes=ori_shapes)
    else:
        print("Current is normal perf scence")

    x1 = torch.from_numpy(x1.astype(np.float32))
    is_f8_input = weight_dtype in ["hifloat8", "float8_e5m2", "float8_e4m3fn"]

    is_mxfp4 = "float4" in str(weight_dtype) and str(antiquant_scale_dtype) == "float8_e8m0"
    is_fp4 = "float4" in str(weight_dtype)

    if is_fp4:
        if x1_dtype.name == "bfloat16":
            weight = torch.from_numpy(weight.astype(np.float32)).to(torch.float32)
        else:
            weight = torch.from_numpy(weight.astype(np.float32).astype(np.float16)).to(torch.float32)
        if (trans_b is False):
            k, n = weight.shape
        else:
            n, k = weight.shape
    elif is_f8_input:
        if x1_dtype.name == "bfloat16":
            weight = torch.from_numpy(weight.astype(np.float32)).to(torch.bfloat16)
        else:
            weight = torch.from_numpy(weight.astype(np.float16))
    else:
        weight = torch.from_numpy(weight.astype(np.int32)).to(torch.int32)

    custom_splitk_flag = False
    antiquant_scale_uint64 = antiquant_scale.dtype.name == "uint64"

    if x1_dtype.name == "bfloat16":
        if is_mxfp4:
            antiquant_scale = torch.from_numpy(antiquant_scale.astype(np.float32))
        elif is_f8_input:
            antiquant_scale = torch.from_numpy(antiquant_scale.astype(np.float32)).to(torch.bfloat16)
        else:
            weight = weight.to(torch.float32)
            antiquant_scale = torch.from_numpy(antiquant_scale.astype(np.float32))
    elif x1_dtype.name == "float16":
        weight = weight.to(torch.float16)
        if is_mxfp4:
            antiquant_scale = torch.from_numpy(antiquant_scale.astype(np.float32)).to(torch.float16)
        else:
            if antiquant_scale.dtype.name == "uint64":
                antiquant_scale = np.load(testcase_name + "_antiscale.npy").astype(np.float16)
                os.remove(testcase_name + "_antiscale.npy")
            antiquant_scale = torch.from_numpy(antiquant_scale)

    if trans_a:
        array_trans = gen_axes_for_transpose(len(x1.shape) - 2, [1, 0])
        x1 = x1.permute(*array_trans)
    if trans_b:
        array_trans = gen_axes_for_transpose(len(weight.shape) - 2, [1, 0])
        weight = weight.permute(*array_trans)
        if antiquant_scale.size() != torch.Size([1]):
            if antiquant_mode == "antiquant_perchannel":
                antiquant_scale = antiquant_scale.reshape(antiquant_scale.shape[0], 1)
            array_trans = gen_axes_for_transpose(len(antiquant_scale.shape) - 2, [1, 0])
            antiquant_scale = antiquant_scale.permute(*array_trans)

    if (antiquant_mode == "antiquant_pertensor") or (antiquant_mode == "antiquant_perchannel"):
        if (antiquant_offset is not None) and (len(antiquant_offset) != 0):
            if x1_dtype.name == "bfloat16":
                antiquant_offset = torch.from_numpy(antiquant_offset.astype(np.float32))
                if is_f8_input:
                    antiquant_offset = antiquant_offset.to(torch.bfloat16)
            elif x1_dtype.name == "float16":
                antiquant_offset = torch.from_numpy(antiquant_offset)
            if trans_b:
                if antiquant_offset.size() != torch.Size([1]):
                    antiquant_offset = antiquant_offset.reshape(antiquant_offset.shape[0], 1)
                    array_trans = gen_axes_for_transpose(len(antiquant_offset.shape) - 2, [1, 0])
                    antiquant_offset = antiquant_offset.permute(*array_trans)
            if custom_splitk_flag:
                if x1_dtype.name == "bfloat16":
                    weight = weight + antiquant_offset
                else:
                    weight = ((weight + antiquant_offset) * antiquant_scale).to(torch.float32)
            else:
                weight = ((weight + antiquant_offset) * antiquant_scale).to(torch.float32)
        else:
            if antiquant_scale_uint64:
                pass
            elif custom_splitk_flag:
                if x1_dtype.name == "float16":
                    weight = weight * antiquant_scale
            else:
                weight = (weight * antiquant_scale).to(torch.float32)
        if is_f8_input:
            weight = weight.to(x1_tensor_dtype)
    else:
        group_size = antiquant_group_size
        if antiquant_scale_uint64:
            # uint64 antiquant_scale in pergroup: skip per-row multiplication,
            # scale will be applied after matmul (fixpipe path)
            weight = weight.numpy()
            antiquant_scale_np = antiquant_scale.numpy()
            antiquant_offset_np = None
            if (antiquant_offset is not None) and (len(antiquant_offset) != 0):
                antiquant_offset_np = antiquant_offset.astype(np.float32) if x1_dtype.name == "bfloat16" else antiquant_offset
                if trans_b:
                    if len(antiquant_offset_np.shape) != 1:
                        antiquant_offset_np = np.transpose(antiquant_offset_np)
                for i in range(k_size):
                    group_size_dim = i // group_size
                    weight[i, :] = weight[i, :] + antiquant_offset_np[group_size_dim, :]
            weight = torch.from_numpy(weight)
            antiquant_scale = torch.from_numpy(antiquant_scale_np)
            if antiquant_offset_np is not None:
                antiquant_offset = torch.from_numpy(antiquant_offset_np)
        else:
            weight = weight.numpy()
            antiquant_scale = antiquant_scale.numpy()
            if (antiquant_offset is not None) and (len(antiquant_offset) != 0):
                if x1_dtype.name == "bfloat16":
                    antiquant_offset = antiquant_offset.astype(np.float32)
                if trans_b:
                    if len(antiquant_offset.shape) != 1:
                        antiquant_offset = np.transpose(antiquant_offset)
            for i in range(k_size):
                group_size_dim = i // group_size
                if (antiquant_offset is not None) and (len(antiquant_offset) != 0):
                    weight[i, :] = (weight[i, :] + antiquant_offset[group_size_dim, :]) * antiquant_scale[group_size_dim, :]
                else:
                    weight[i, :] = weight[i, :] * antiquant_scale[group_size_dim, :]
            weight = torch.from_numpy(weight)
            antiquant_scale = torch.from_numpy(antiquant_scale)
            if (antiquant_offset is not None) and (len(antiquant_offset) != 0):
                antiquant_offset = torch.from_numpy(antiquant_offset)

    if x1_dtype.name == "bfloat16":
        x1 = x1.to(torch.bfloat16)
        weight = weight.to(torch.bfloat16)
    elif antiquant_scale_dtype.name == "uint64":
        weight = weight.to(torch.float16)

    output_y = torch.matmul(x1.to(torch.float32), weight.to(torch.float32))

    if (custom_splitk_flag and x1_dtype.name == "bfloat16") or antiquant_scale_uint64:
        output_y = output_y * antiquant_scale

    if (bias is not None) and (bias.size != 0):
        bias = bias.astype(np.float32)
        bias = torch.from_numpy(bias)
        output_y = output_y + bias

    if x1_dtype.name == "bfloat16":
        output_y = output_y.to(torch.bfloat16).to(torch.float32)

    if output_dtypes[0] == "int8":
        quant_scale = np.load(testcase_name + "_scale.npy")
        quant_offset = np.load(testcase_name + "_quant_offset.npy")
        quant_scale = torch.from_numpy(quant_scale)
        quant_offset = torch.from_numpy(quant_offset)

        if quant_scale.shape != torch.Size([0]):
            output_y = torch.clamp(torch.round(output_y * quant_scale), -256, 255).to(torch.int16)
        if quant_offset.shape != torch.Size([0]):
            output_y = torch.clamp(output_y + torch.clamp(torch.round(quant_offset), -256, 255), -128, 127)
        else:
            output_y = torch.clamp(output_y, -128, 127)

        os.remove(testcase_name + "_scale.npy")
        os.remove(testcase_name + "_quant_offset.npy")

        output_y = output_y.numpy()
    else:
        output_y = output_y.numpy()
        output_y = output_y.astype(x1_dtype, copy=False)

    return output_y


def _weight_quant_batchmatmul_msd_group(x, w, scale, offset, bias, transpose_x, transpose_weight, group_size):
    x_dtype = x.dtype
    w_dtype = w.dtype.name

    f1 = np.float32(7.49)
    f2 = np.float32(14.98)

    if transpose_x:
        x = np.transpose(x)
    if transpose_weight:
        w = np.transpose(w)
    m, k = x.shape
    k, n = w.shape

    if offset is None:
        offset = np.zeros((scale.shape[0], scale.shape[1]), dtype=np.float32)

    sumResult = np.zeros((m, k // group_size))
    maxResult = np.zeros((m, k // group_size))
    batchScaleMulOffsetResult = []

    a1 = np.zeros((m, k), dtype=np.float32)
    for gid in range(k // group_size):
        sumResult[:, gid] = np.sum(x.astype(np.float32)[:, gid * group_size:(gid + 1) * group_size], axis=1)
        maxResult[:, gid] = np.max(abs(x[:, gid * group_size:(gid + 1) * group_size]).astype(np.float32), axis=1)
        for mIdx in range(m):
            if w_dtype == "int8":
                a1[mIdx, gid * group_size:(gid + 1) * group_size] = \
                    x[mIdx, gid * group_size:(gid + 1) * group_size].astype(np.float32) / maxResult[mIdx, gid] * 127
            elif w_dtype == "int4":
                a1[mIdx, gid * group_size:(gid + 1) * group_size] = \
                    x[mIdx, gid * group_size:(gid + 1) * group_size].astype(np.float32) / maxResult[mIdx, gid] * f1
        batchScaleMulOffsetResult.append(np.matmul(sumResult[:, gid].reshape(-1, 1),
                                                   (scale[gid, :].astype(np.float32) * offset[gid, :].astype(np.float32)
                                                    ).reshape(1, -1)))
    scaleMulOffsetResult = copy.deepcopy(batchScaleMulOffsetResult[0])

    for gid in range(1, k // group_size):
        scaleMulOffsetResult += batchScaleMulOffsetResult[gid]

    if w_dtype == "int8":
        a2 = a1 - np.round(a1)
        a2 = a2 * 254
        a2 = np.round(a2)
        a1a2 = np.concatenate([np.round(a1), a2], axis=0).astype(np.int8).reshape(2 * m, -1)
    elif w_dtype == "int4":
        a2 = a1 - np.round(a1)
        a2 = a2 * f2
        a3 = a2 - np.round(a2)
        a3 = a3 * f2
        a1a2 = np.concatenate([np.round(a1), np.round(a2), np.round(a3)], axis=0).astype(np.int8).reshape(3 * m, -1)

    batchResult = []
    for gid in range(k // group_size):
        batchResult.append(np.matmul(a1a2[:, gid * group_size:(gid + 1) * group_size].astype(np.int32),
                                     w[gid * group_size:(gid + 1) * group_size, :]).astype(np.int32))
    v4Result = np.zeros((m, n)).astype(np.float32)
    if w_dtype == "int8":
        for mIdx in range(m):
            smallIdx = m + mIdx
            v4Result[mIdx, :] = (copy.deepcopy(batchResult[0])[mIdx, :].astype(np.float32) / 127
                                 + copy.deepcopy(batchResult[0])[smallIdx, :].astype(np.float32) / (127 * 254)
                                 ) * maxResult[mIdx, 0].astype(np.float32) * scale[0, :].astype(np.float32)
            for gid in range(1, k // group_size):
                v4Result[mIdx, :] += (copy.deepcopy(batchResult[gid])[mIdx, :].astype(np.float32) / 127
                                      + copy.deepcopy(batchResult[gid])[smallIdx, :].astype(np.float32) / (127 * 254)
                                      ) * maxResult[mIdx, gid].astype(np.float32) * scale[gid, :].astype(np.float32)
    elif w_dtype == "int4":
        for gid in range(0, k // group_size):
            v4Result += (copy.deepcopy(batchResult[gid])[0:m, :].astype(np.float32) * (np.float32(1) / f1)
                         + copy.deepcopy(batchResult[gid])[m:2 * m, :].astype(np.float32) * (np.float32(1) / (f1 * f2))
                         + copy.deepcopy(batchResult[gid])[2 * m:, :].astype(np.float32) / (f1 * f2 * f2)
                         ) * maxResult[:, gid:gid + 1].astype(np.float32) * scale.astype(np.float32)[gid, :].astype(np.float32)

    y = scaleMulOffsetResult + v4Result

    if (bias is not None) and (bias.size != 0):
        y = y + bias.astype(np.float32)

    y = y.astype(x_dtype)
    return y


def _weight_quant_batchmatmul_msd_nogroup(x, weight, antiquant_scale, antiquant_offset, quant_scale, quant_offset, bias, transpose_x, transpose_weight, weight_format, ori_shapes=None):
    order = 2
    if weight_format == "FRACTAL_NZ":
        if ori_shapes is not None:
            weight = nz2nd_with_padding(weight, ori_shapes[1])
        else:
            weight = trans_nz2nd_simple(weight)
    if transpose_x:
        x = np.transpose(x)
    if transpose_weight:
        weight = np.transpose(weight)
        if antiquant_offset is not None:
            antiquant_offset = antiquant_offset.T
        antiquant_scale = antiquant_scale.T

    new_x, a_max, a_sum = msd_nogroup_pre_process(x, order)

    y = np.matmul(new_x.astype(np.int32), weight.astype(np.int32))
    y = msd_nogroup_post_process(y, a_max, a_sum, order, antiquant_offset, antiquant_scale,
                                 quant_offset, quant_scale, bias)
    return y


def msd_nogroup_pre_process(a, order):
    a_f32 = a.astype(np.float32)
    a_max = np.max(abs(a_f32), axis=1, keepdims=True) * 1.001
    res = []
    factor = [np.power(128, i + 1) for i in range(order)]
    prev_value = a_f32 / a_max

    for i in range(order):
        if i > 0:
            prev_value = prev_value - res[i - 1] / np.power(128, i)
        tmp = np.floor(factor[i] * prev_value)
        res.append(tmp)

    a_sum = np.sum(a_f32, axis=1, keepdims=True)
    return np.concatenate(res, axis=0).astype(np.int8), a_max, a_sum


def msd_nogroup_post_process(c, a_max, a_sum, order, antiquant_offset, antiquant_scale,
                             quant_offset=None, quant_scale=None, bias=None):
    c_f32 = c.astype(np.float32)
    antiquant_scale_f32 = antiquant_scale.astype(np.float32)

    order_m, _ = c.shape
    m = order_m // order

    acc_c = c_f32[:m, :] * (float(1) / float(128))
    for i in range(1, order):
        acc_c += c_f32[i * m:(i + 1) * m, :] * (np.float32(1) / np.float32(np.power(128, i + 1)))

    res = a_max * acc_c
    if antiquant_offset is not None:
        antiquant_offset_size = antiquant_offset.size
        antiquant_offset = antiquant_offset.reshape(1, antiquant_offset_size)
        antiquant_offset_f32 = antiquant_offset.astype(np.float32)
        brcb_antiquant_offset = np.matmul(a_sum, antiquant_offset_f32)
        res = res + brcb_antiquant_offset

    res = res * antiquant_scale_f32

    if bias is not None:
        res = res + bias

    return res.astype(antiquant_scale.dtype)


def ComputeSplitK(m, n, k, weight_dtype, transB, soc_version):
    if(k <= 13696) and (n <= 32000) and (weight_dtype == "int8"):
        return k, 6

    aivNum = 48
    if("Ascend910B3" in soc_version) or ("Ascend910B4" in soc_version) or ("Ascend910_93" in soc_version):
        aivNum = 40

    kBlockNum = 1
    if k//n >= 30 and (not transB):
        kBlockNum = 4

    kAlignSize = 64
    if (transB):
        if(weight_dtype == "int8"):
            kAlignSize = 512
        else:
            kAlignSize = 1024

    for kBlock in range(kBlockNum, 7):
        singleCoreK = np.int32(np.ceil(np.ceil(k/kBlock) / kAlignSize) * kAlignSize)
        if singleCoreK <= 0 or singleCoreK > 12 * 1024:
            continue
        v1BaseM = 12 * 1024 // singleCoreK
        singleNSize = 16 * 1024 * 1024 // (kBlock * 2 * m * 4)
        singleNSize = singleNSize / 256 * 256
        aivBaseN = 128
        if singleNSize > aivBaseN * aivNum:
            singleNSize = aivBaseN * aivNum
        if singleNSize > n:
            singleNSize = n
        singleCoreNSize = align(ceil_div(singleNSize, aivNum), kAlignSize)
        if singleCoreNSize > singleNSize:
            postProcessNBlockNum = 1
        else:
            postProcessNBlockNum = np.ceil(singleNSize / singleCoreNSize)
        postProcessMBlockNum = aivNum // postProcessNBlockNum
        postProcessSingleCoreM = ceil_div(m, postProcessMBlockNum)
        if postProcessSingleCoreM <= 0:
            continue
        return singleCoreK, 106
    return k, 106


def process_int4_quant_new_m_16(x, w, group_size, offset, scale, output_info, bias, Expansion=3):
    m, k = x.shape
    k, n = w.shape
    if offset is None or offset == () or offset.shape == ():
        offset = np.zeros((k // group_size, n), dtype=np.float32)
    sumResult = np.zeros((m, k // group_size)).astype(np.float32)
    maxResult = np.zeros((m, k // group_size)).astype(np.float32)
    batchScaleMulOffsetResult = []

    x = x.astype(np.float32)
    a1 = np.zeros((m, k), dtype=np.float32)
    for gid in range(k // group_size):
        sumResult[:, gid] = np.sum(x.astype(np.float32)[:, gid * group_size:(gid + 1) * group_size], axis=1)
        maxResult[:, gid] = np.max(abs(x[:, gid * group_size:(gid + 1) * group_size]).astype(np.float32), axis=1)
        a1[:, gid * group_size:(gid + 1) * group_size] = x[:, gid * group_size:(gid + 1) * group_size].astype(np.float32) / maxResult[:, gid, np.newaxis] * 7.49

        batchScaleMulOffsetResult.append(np.matmul(sumResult[:, gid].reshape(-1, 1), (scale[gid, :].astype(np.float32) * offset[gid, :].astype(np.float32)).reshape(1, -1)))
    scaleMulOffsetResult = copy.deepcopy(batchScaleMulOffsetResult[0])
    for gid in range(1, k // group_size):
        scaleMulOffsetResult += batchScaleMulOffsetResult[gid]

    a_list = []
    a_list.append(np.round(copy.deepcopy(a1)))
    for i in range(1, Expansion):
        a1 = a1 - np.round(a1)
        a1 = a1 * 14.98
        a_list.append(np.round(copy.deepcopy(a1)))

    a1a2 = np.concatenate(a_list, axis=0).astype(np.int8).reshape(Expansion * m, -1)

    batchResult = []
    for gid in range(k // group_size):
        batchResult.append(np.matmul(a1a2[:, gid * group_size:(gid + 1) * group_size].astype(np.int32), w[gid * group_size:(gid + 1) * group_size, :]).astype(np.float16))

    tResult = copy.deepcopy(batchResult[0])[0:(0 + 1) * m, :].astype(np.float16)
    for i in range(1, Expansion):
        tResult += copy.deepcopy(batchResult[0])[(i) * m:(i + 1) * m, :].astype(np.float16) * np.float16(1 / pow(14.98, i))

    v4Result = tResult.astype(np.float32) / (7.49) * maxResult[:, 0].reshape(-1, 1).astype(np.float32) * scale[0, :].reshape(1, -1).astype(np.float32)

    for gid in range(1, k // group_size):
        aResult = copy.deepcopy(batchResult[gid])[0:(0 + 1) * m, :].astype(np.float16)
        for i in range(1, Expansion):
            aResult += copy.deepcopy(batchResult[gid])[(i) * m:(i + 1) * m, :].astype(np.float16) * np.float16(1 / pow(14.98, i))
        v4Result += aResult.astype(np.float32) / (7.49) * maxResult[:, gid].reshape(-1, 1).astype(np.float32) * scale[gid, :].reshape(1, -1).astype(np.float32)

    y = scaleMulOffsetResult + v4Result
    if bias is not None:
        y = y + bias.astype(np.float32)
    y = y.astype(output_info)
    return y


def torch_weight_quant_batch_matmul_v2_golden(x, weight, antiquant_scale, antiquant_offset=None, quant_scale=None,
                                              quant_offset=None, bias=None, antiquant_group_size: int=0,
                                              inner_precise: int=0, weight_dtype: int=0, **kwargs):
    x = torch_to_numpy(x)
    weight = torch_to_numpy(weight)
    antiquant_scale = torch_to_numpy(antiquant_scale)
    antiquant_offset = torch_to_numpy(antiquant_offset)
    quant_scale = torch_to_numpy(quant_scale)
    quant_offset = torch_to_numpy(quant_offset)
    bias = torch_to_numpy(bias)

    testcase_name = kwargs.get('testcase_name', '')

    k = x.shape[1]
    x_dtype = x.dtype
    w_dtype = weight.dtype

    antiquant_scale_dtype = antiquant_scale.dtype
    antiquant_scale_uint64 = antiquant_scale_dtype.name == "uint64"
    antiquant_offset_dtype = antiquant_offset.dtype if antiquant_offset is not None else None
    is_fixpipe = antiquant_scale_uint64

    k_dim = 0
    antiquant_mode = judge_antiquant_mode(antiquant_scale, k_dim)

    x = tensor_process(x)
    weight = tensor_process(weight)
    antiquant_scale = tensor_process(antiquant_scale)
    custom_splitk_flag = False

    if antiquant_offset is not None:
        antiquant_offset = tensor_process(antiquant_offset)

    is_f8_input = w_dtype in ["hifloat8", "float8_e5m2", "float8_e4m3fn"]
    is_fp4 = "float4" in str(w_dtype)

    if is_fp4:
        is_e1m2 = "e1m2" in str(w_dtype)
        if (x_dtype in ["bfloat16", "bf16"]):
            if is_e1m2:
                weight = trans_np_fp4_e1m2_tensor_to_bfloat16(weight).astype(np.float32)
            else:
                weight = trans_np_fp4_e2m1_tensor_to_bfloat16(weight).astype(np.float32)
            antiquant_scale = antiquant_scale.astype(np.float32)
        else:
            if is_e1m2:
                weight = trans_np_fp4_e1m2_tensor_to_bfloat16(weight).astype(np.float32).astype(np.float16)
            else:
                weight = trans_np_fp4_e2m1_tensor_to_bfloat16(weight).astype(np.float32).astype(np.float16)
            antiquant_scale = antiquant_scale.astype(np.float16)
    elif is_f8_input:
        if (x_dtype in ["bfloat16", "bf16"]):
            weight = weight.astype(np.float32).astype(ml_dtypes.bfloat16)
            antiquant_scale = antiquant_scale.astype(np.float32).astype(ml_dtypes.bfloat16)
        else:
            weight = weight.astype(np.float16)
    else:
        if (x_dtype in ["bfloat16", "bf16"]):
            weight = weight.astype(np.float32)
            antiquant_scale = antiquant_scale.astype(np.float32)
        else:
            weight = weight.astype(np.float16)
            if antiquant_scale_uint64:
                if os.path.exists(testcase_name + "_antiscale.npy"):
                    antiquant_scale = np.load(testcase_name + "_antiscale.npy").astype(np.float16)
                    os.remove(testcase_name + "_antiscale.npy")
            antiquant_scale = antiquant_scale.astype(np.float16)

    if (antiquant_mode == "antiquant_pertensor") or (antiquant_mode == "antiquant_perchannel"):
        if (antiquant_offset is not None):
            if (x_dtype in ["bfloat16", "bf16"]):
                antiquant_offset = antiquant_offset.astype(np.float32)
                if is_f8_input:
                    antiquant_offset = antiquant_offset.astype(ml_dtypes.bfloat16)
            weight = weight + antiquant_offset

        if is_fixpipe:
            weight = weight.astype(np.float32)
            weight = weight * antiquant_scale
            weight = weight.astype(np.float16)
        else:
            if custom_splitk_flag:
                if x_dtype in ["float16", "fp16"]:
                    weight = weight * antiquant_scale
            else:
                weight = weight * antiquant_scale
        if is_f8_input:
            weight = weight.astype(x_dtype)
    else:
        if (antiquant_offset is not None):
            if (x_dtype in ["bfloat16", "bf16"]):
                antiquant_offset = antiquant_offset.astype(np.float32)

        if antiquant_scale_uint64:
            # uint64 antiquant_scale pergroup: skip per-row scale multiplication
            for i in range(k):
                group_size_dim = i // antiquant_group_size
                if (antiquant_offset is not None) and (len(antiquant_offset) != 0):
                    weight[i, :] = weight[i, :] + antiquant_offset[group_size_dim, :]
        else:
            for i in range(k):
                group_size_dim = i // antiquant_group_size
                if (antiquant_offset is not None) and (len(antiquant_offset) != 0):
                    weight[i, :] = (weight[i, :] + antiquant_offset[group_size_dim, :]) * antiquant_scale[group_size_dim, :]
                else:
                    weight[i, :] = weight[i, :] * antiquant_scale[group_size_dim, :]

    if (x_dtype in ["bfloat16", "bf16"]):
        weight = weight.astype(ml_dtypes.bfloat16)

    x = torch.from_numpy(x.astype(np.float32)).to(torch.float32)
    weight = torch.from_numpy(weight.astype(np.float32)).to(torch.float32)

    out = torch.matmul(x, weight).numpy()

    if (custom_splitk_flag and x_dtype in ["bfloat16", "bf16"]) or antiquant_scale_uint64:
        out = out * antiquant_scale

    if bias is not None:
        bias = tensor_process(bias)
        out = out + bias.astype(np.float32)

    if (x_dtype in ["bfloat16", "bf16"]):
        out = out.astype(ml_dtypes.bfloat16).astype(np.float32)

    if quant_scale is not None:
        quant_scale_np = quant_scale.numpy() if isinstance(quant_scale, torch.Tensor) else quant_scale
        out = f32_2_s9(out * quant_scale_np)
        if quant_offset is not None:
            quant_offset_np = quant_offset.numpy() if isinstance(quant_offset, torch.Tensor) else quant_offset
            out = out + f32_2_s9(quant_offset_np)
        out = np.clip(out, -128, 127)
        out = out.astype(np.int8)
        out = torch.from_numpy(out)
    else:
        out = torch.from_numpy(out)
        if (x_dtype in ["bfloat16", "bf16"]):
            out = out.to(torch.bfloat16)
        else:
            out = out.to(torch.float16)

    return out


def tensor_process(input_tmp):
    if input_tmp is None:
        return None
    if input_tmp.dtype == "bfloat16":
        input_tmp = input_tmp.astype(np.float32)
        input_tmp = input_tmp.astype(ml_dtypes.bfloat16)
    return input_tmp


def torch_to_numpy(x):
    if isinstance(x, torch.Tensor):
        if x.dtype == torch.float8_e5m2:
            x = x.to(torch.float32).numpy().astype(ml_dtypes.float8_e5m2)
        elif x.dtype == torch.float8_e4m3fn:
            x = x.to(torch.float32).numpy().astype(ml_dtypes.float8_e4m3fn)
        elif x.dtype == torch.bfloat16:
            x = x.to(torch.float32).numpy().astype(ml_dtypes.bfloat16)
        else:
            x = x.numpy()
    return x