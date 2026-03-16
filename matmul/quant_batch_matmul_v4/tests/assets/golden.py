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
            "quant_batch_matmul_v4": "quant_batch_matmul_v4_golden"
        }
}

import numpy as np
import struct
import ml_dtypes
import os
import tensorflow as tf
import torch
from ml_dtypes import bfloat16
from en_dtypes import float4_e1m2
from ml_dtypes import float8_e4m3fn
from ml_dtypes import float8_e5m2

def quant_batch_matmul_v4_golden(x1, x2, bias, x1_scale, x2_scale, y_scale,
                                 x1_offset, x2_offset, y_offset, x2_table,
                                 dtype:int = -1, compute_type:int = -1,
                                 transpose_x1:bool = False, transpose_x2:bool = False,
                                 group_size:int = -1, **kwargs):


    #获取需要的参数
    print("###############start to run quant_batch_matmul_v4 ttk golden #################")
    print("x1.shape === ", x1.shape)
    short_soc_version = kwargs.get('short_soc_version', 0)
    print("######soc_version == ", short_soc_version)
    input_formats = kwargs['input_formats']
    input_dtypes = kwargs['input_dtypes']
    output_dtypes = kwargs['output_dtypes']
    y_dtype = output_dtypes[0]
    weight_format = input_formats[1]
    x2_input_dtype = input_dtypes[1]
    is_hif4 = ((x2_input_dtype == 'float4_e1m2' or x2_input_dtype == 'hifloat4') and (x2_scale is not None)
        and (input_dtypes[4] == "float32"))
    testcase_name = kwargs['testcase_name']
    print(f"x2_input_dtype = {x2_input_dtype}, x2.dtype = {x2.dtype}")
    print(f"x2_scale_input_dtype = {input_dtypes[4]}, x2_scale.dtype = {x2_scale.dtype}")


    if is_hif4:
        print("######is_hif4 = ", is_hif4)
        return qbmv4_hif4_golden(x1, x2, transpose_x1, transpose_x2, bias, x1_scale, x2_scale, weight_format, y_dtype)

    is_mx = False
    if (x2_scale is not None) and (input_dtypes[4] == "float8_e8m0"): #mxfp4
        is_mx = True
        #x2 = cvt_fp4_2_fp8_2(x2, input_dtypes[1], x2.shape)
        if short_soc_version == "Ascend910_55":
            x2_out_shape = list(x2.shape)
            x2_out_shape[-1] = x2_out_shape[-1] * 2
            #print("x2 before cvt", x2)
            #x2 = cvt_fp4_2_fp8(x2, input_dtypes[1], x2_out_shape, short_soc_version)
            # print("x2 before cvt", x2, x2.dtype)
            x2 = x2.astype(np.float32)
            # print("x2 after cvt", x2, x2.dtype)

            if weight_format == "FRACTAL_NZ":
                x2 = trans_nz2nd(x2)
                # x2_scale = trans_zz2nd(x2_scale)
            #print("x2_scale in matmul =- ", x2_scale)
        else:
            if x2.dtype == "uint8":
                x2_out_shape = list(x2.shape)
                x2_out_shape[-1] = x2_out_shape[-1] * 2
                x2 = cvt_fp4_2_fp8(x2, input_dtypes[1], x2_out_shape) * 64
            else:
                x2 = x2.astype(np.float32)
            if weight_format == "FRACTAL_NZ":
                x2 = trans_nz2nd(x2)
        print("######is_mx == ", is_mx)

    else:  # 处理x2 fp4转换为fp32， TTK不支持float4_e2m1/float4_e1m2灌数据，因此需要在..input_funcs/quant_batchmatmul.py中做特殊处理
        # if input_dtypes[1] == 'float4_e2m1':
        #     #x2 = new_trans_np_fp4_e2m1_tensor_to_bfloat16(x2).astype(np.float32)
        #     x2 = trans_np_fp4_e2m1_tensor_to_bfloat16(x2).astype(np.float32)
        # elif input_dtypes[1] == 'float4_e1m2':
        #     #x2 = new_trans_np_fp4_e1m2_tensor_to_bfloat16(x2).astype(np.float32)
        #     x2 = trans_np_fp4_e1m2_tensor_to_bfloat16(x2).astype(np.float32)
        if input_dtypes[1] == 'float4_e1m2':
            #x2 = new_trans_np_fp4_e1m2_tensor_to_bfloat16(x2).astype(np.float32)
            x2 = trans_np_fp4_e1m2_tensor_to_bfloat16(x2).astype(np.float32)
        if weight_format == "FRACTAL_NZ":
            x2 = trans_nz2nd(x2)
    a8w4_pergroup = x1.dtype == "int8" and x2.dtype == "int4" and (group_size == 128 or group_size == 64)
    if transpose_x1:
        x1 = transpose_input(x1, transpose_x1)
        if (x1_scale is not None):
            x1_scale = transpose_input(x1_scale, transpose_x1)
    if transpose_x2:
        x2 = transpose_input(x2, transpose_x2)
        x2_scale = transpose_input(x2_scale, transpose_x2)
    if is_mx:
        k = x1.shape[-1]
        x1 = x1.astype(np.float32)

        for i in range(k):
            group_size_dim = i // group_size
            x1[:, i] = (x1[:, i]) * x1_scale[:, group_size_dim]
            x2[i, :] = (x2[i, :]) * x2_scale[group_size_dim, :]
        x1 = torch.from_numpy(x1.astype(np.float32))
        x2 = torch.from_numpy(x2.astype(np.float32))
        out = torch.matmul(x1, x2)
        if (bias is not None):
            out += bias
        out = out.numpy().astype(y_dtype)
    elif a8w4_pergroup:
        return a8w4_pergroup_golden(x1, x2, transpose_x2, x1_scale, x2_scale, group_size, testcase_name, y_dtype)
    else:
        # Group场景，当前只处理GroupSize=32,此处需要把一个K广播为32个数据
        x2_scale_np_broadcast = np.repeat(x2_scale, group_size, axis=-2).astype(np.float32)
        # 模拟vcvt 输出是fp8:
        # v100是x2和x2_scale mul之后先降精度为bf16，再升精度为fp32，最后cast成fp8。原因为v100缺少bf16->fp8的指令
        # v120和v130可以直接将bf16数据转成fp8
        x2_np = x2 * x2_scale_np_broadcast
        x2_np = x2_np.astype("bfloat16").astype(np.float32)
        x2_np = x2_np.astype(eval(input_dtypes[0]))

        x2 = torch.from_numpy(x2_np.astype(np.float32))
        x1 = torch.from_numpy(x1.astype(np.float32))
        out = torch.matmul(x1, x2)
        #TTK不支持灌数据满足FP8*FP4的uint64数据，因此需要在..input_funcs/quant_batchmatmul.py中做特殊处理
        fp32_deq_scale = np.load(testcase_name + "_deq_scale.npy")
        deq_scale_slice = fp32_deq_scale.reshape(1, -1)[:, :out.shape[-1]]
        print("deq_scale_slice: ", deq_scale_slice)

        out = (out * deq_scale_slice).numpy().astype(tf.bfloat16.as_numpy_dtype)
        print("############out####", out)
        if os.path.exists(testcase_name + "_deq_scale.npy"):
            os.remove(testcase_name + "_deq_scale.npy")
    return out

def qbmv4_hif4_golden(x1, x2, trans_a, trans_b, bias, x1_scale, x2_scale, weight_format, y_dtype):
    print("###############start to run qbmv4_hif4_golden ttk golden #################")

    # 处理x1矩阵和x1 scale矩阵
    if trans_a:
        x1 = transpose_input(x1, trans_a)
        if (x1_scale is not None):
            x1_scale = transpose_input(x1_scale, trans_a)

    x1 = x1.astype(np.float32)
    k = x1.shape[-1]
    for i in range(k):
        group_size_dim = i // 32 # MX类型group size = 32
        x1[:, i] = (x1[:, i]) * x1_scale[:, group_size_dim]

    x1 = torch.from_numpy(x1.astype(np.float32))

    # 处理x2矩阵和x2 scale矩阵
    ori_x2_shape = x2.shape
    if weight_format == "FRACTAL_NZ":
        x2 = trans_nz2nd(x2)
    print(f"ori_x2_shape= {ori_x2_shape}, x2.shape= = {x2.shape}")
    ori_x2_scale_shape = x2_scale.shape
    # 将hif4的scale从(n,k/64)转为(n,k)，按照2**(E6M2+E1_8+E1_16)计算出每个数的scale
    x2_scale = repack_hif4_scale(x2_scale)
    print(f"ori_x2_scale_shape= {ori_x2_scale_shape}, x2_scale.shape= = {x2_scale.shape}")

    x2 = torch.from_numpy(trans_np_fp4_e1m2_tensor_to_bfloat16(x2).astype(np.float32))
    if trans_b:
        x2 = transpose_input(x2, trans_b)
        x2_scale = transpose_input(x2_scale, trans_b)

    print(f"x2.shape = {x2.shape}, x2_scale.shape = {x2_scale.shape}")
    # x2 scale的shape已经从(n,k/gs)转为(n,k)，左矩阵不需要再按照pergroup的方式处理，直接相乘即可
    x2 = x2 * x2_scale

    out = torch.matmul(x1, x2)
    if (bias is not None):
        out += bias
    out = out.numpy().astype(y_dtype)
    return out

# kn : n1 k1 k0 n0
# nk : k1 n1 n0 k0
def trans_nz2nd(input_data):
    nd_data = input_data.transpose(1, 2, 0, 3).reshape(input_data.shape[1] * input_data.shape[2], input_data.shape[0] * input_data.shape[3])
    return nd_data

def cvt_fp4_2_fp8(x, data_type, out_shape):
    import numpy as np
    bin_8bit = [format(num, '08b') for num in x.flatten()]
    bin_4bit = [(binary_str[:4], binary_str[4:])
                    for binary_str in bin_8bit]
    fp8_e4m3 = []
    for i in bin_4bit:
        fp8_e4m3.append(fp8_e4m3_from_4bit(i[1], data_type))
        fp8_e4m3.append(fp8_e4m3_from_4bit(i[0], data_type))
    result = np.array(fp8_e4m3).reshape(out_shape).astype(np.float32)
    return result

def fp8_e4m3_from_4bit(binary_4bit, src_type):
    # print(f"binary_4bit {binary_4bit} {type(binary_4bit)}")
    if src_type == "float4_e2m1":
        binary_8bit = f"{binary_4bit[0]}00{binary_4bit[1]}{binary_4bit[2]}{binary_4bit[3]}00"
    elif src_type == "float4_e1m2":
        binary_8bit = f"{binary_4bit[0]}000{binary_4bit[1]}{binary_4bit[2]}{binary_4bit[3]}0"
    num = int(binary_8bit, 2)
    sign = (num & 0b10000000) >> 7
    exponent_encoded = (num & 0b01111000) >> 3
    mantissa = num & 0b00000111
    bias = 7
    if exponent_encoded != 0:
        # 规格化数
        result = (-1) ** sign * 2 ** (exponent_encoded - bias) * \
            (1 + mantissa * 2 ** -3)
    else:
        # 非规格化数
        result = (-1) ** sign * 2 ** (1 - bias) * (mantissa * 2 ** -3)
    return result

def trans_np_fp4_e1m2_tensor_to_bfloat16(in_tensor):

    shape_tensor = in_tensor.shape
    multi_shape = np.prod(shape_tensor)
    out_tensor = np.zeros(multi_shape)
    in_tensor = in_tensor.reshape(multi_shape)

    # 1个uint8包含两个fp4, 先拆成两个uint8
    bfloat16_shape = list(shape_tensor)
    bfloat16_shape[-1] = bfloat16_shape[-1] * 2
    bfloat16_tensor = np.zeros(multi_shape*2).astype(np.uint16)
    fp32_tensor = np.zeros(multi_shape*2).astype(np.float32)

    for i in range(multi_shape):
        bfloat16_tensor[i*2], bfloat16_tensor[i*2+1] = cvt_fp4_e1m2_to_bfloat16(in_tensor[i])
        fp32_tensor[i*2] = struct.unpack('!f',struct.pack('!I',bfloat16_tensor[i*2]<<16))[0]
        fp32_tensor[i*2+1] = struct.unpack('!f',struct.pack('!I',bfloat16_tensor[i*2+1]<<16))[0]

    fp32_tensor = fp32_tensor.reshape(bfloat16_shape)
    return fp32_tensor

def cvt_fp4_e1m2_to_bfloat16(x):
    Fp4e1m2ToBf16 = {'0': 0x0, '1': 0x3E80, '2': 0x3F00, '3':0x3F40,
                     '4': 0x3F80, '5': 0x3FA0, '6': 0x3FC0, '7':0x3FE0,
                     '8': 0x8000, '9': 0xBE80, '10': 0xBF00, '11':0xBF40,
                     '12': 0xBF80, '13': 0xBFA0, '14': 0xBFC0, '15':0xBFE0}

    x = int(x)
    first_fp4val = x & 0x0f
    second_fp4val = (x >> 4 )& 0x0f
    first_fp4str = str(first_fp4val)
    second_fp4str = str(second_fp4val)

    return Fp4e1m2ToBf16[first_fp4str], Fp4e1m2ToBf16[second_fp4str]

def transpose_input(x, trans):
    if trans:
        array_trans = gen_axes_for_transpose(len(x.shape) - 2, [1, 0])
        return x.transpose(*array_trans)
    return x

def gen_axes_for_transpose(offset, base):
    return [x for x in range(offset)] + [x + offset for x in base]

def repack_hif4_scale(scale):
    # 获取 scale 的形状
    original_shape = scale.shape

    # 计算新的形状：最后一维扩展为原来的 64 倍
    new_shape = list(original_shape[:-1]) + [original_shape[-1] * 64]

    # 创建一个空的数组，数据类型为 fp32
    result = np.zeros(new_shape, dtype=np.float32)

    # 计算每个元素的值
    for idx in np.ndindex(original_shape):
        scale_value = np.uint32(scale[idx])
        for k in range(64):
            # 计算新的索引
            new_idx = list(idx)
            new_idx[-1] = idx[-1] * 64 + k
            new_idx = tuple(new_idx)
            high_8bits = (scale_value ) & 0xFF
            bits_9_to_16 = (scale_value >> 8) & 0xFF
            secd_idx = k // 8
            secd_bit = (bits_9_to_16 >> secd_idx) & 0x1
            high_16 = (scale_value >> 16) & 0xFFFF
            third_idx = k // 4
            third_bit = (high_16 >> third_idx) & 1
            m2=high_8bits & 0x3
            e6=high_8bits >>2
            result[new_idx] = np.float32(np.power(np.float32(2),(e6-48) + secd_bit + third_bit)*np.float32(1+(m2 >> 1)*(0.5)+(m2 & 0x1)*(0.5)**(2)))
            tmp = high_8bits + secd_bit + third_bit
    return result

def a8w4_pergroup_golden(x1, x2, trans_b, x1_scale, x2_scale, group_size, testcase_name, y_dtype):

    x2 = torch.from_numpy(x2.astype(np.int32))
    x1 = torch.from_numpy(x1.astype(np.int32))

    m, k = x1.shape
    k, n = x2.shape

    out = torch.zeros((m, n), dtype=torch.float)

    baseK = group_size

    x2_scale = torch.from_numpy(np.load(testcase_name + "_x2_scale.npy"))
    x2_scale = transpose_input(x2_scale, trans_b)

    for p in range(0, k, group_size):
        p_end = min(p + group_size, k)
        A_block = x1[0:m, p:p_end]
        B_block = x2[p:p_end, 0:n]
        c = torch.matmul(A_block, B_block)
        if y_dtype == 'float16':
            d = (c * x2_scale[p // group_size, :]).to(torch.float16).to(torch.float)
        elif y_dtype == 'bfloat16':
            d = (c * x2_scale[p // group_size, :]).to(torch.bfloat16).to(torch.float)
        out += d

    out = out * x1_scale

    if os.path.exists(testcase_name + "_x2_scale.npy"):
        os.remove(testcase_name + "_x2_scale.npy")

    return out.numpy().astype(y_dtype)