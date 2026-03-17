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
__inputs__ = {
        "kernel": {
            "weight_quant_batch_matmul_v2": "weight_quant_batch_matmul_v2_inputs"
        }
}

from ml_dtypes import bfloat16
import numpy as np
import math
import struct

def weight_quant_batch_matmul_v2_inputs(x1, x2, antiquant_scale, antiquant_offset, quant_scale, quant_offset, bias, transpose_x: bool = False,
                                        transpose_weight: bool = False, antiquant_group_size: int = 0,
                                        dtype: int = -1, inner_precise: int = 0,  **kwargs):
    output_dtypes = kwargs['output_dtypes']
    input_dtypes = kwargs['input_dtypes']
    short_soc_version = kwargs['short_soc_version']
    input_ranges = kwargs['input_ranges']
    testcase_name = kwargs['testcase_name']
    if short_soc_version in ("MC62CM12A"):
        if antiquant_offset is not None:
            antiquant_offset = change_antiquant_dtype(antiquant_offset, x1.dtype, input_ranges[3])  # antiquant_offset存在时修正数值范围
        if quant_scale is not None:
            quant_scale = weight_quant_bmmv2_uint64_quant_scale_generate(quant_scale.shape, testcase_name)

        has_offset = antiquant_offset is not None
        input_antiquant_scale = wqbmm_antiquant_scale_generate(antiquant_scale.shape, has_offset, output_dtypes[0], testcase_name)
        if bias is not None:
            bias = wqbmm_bias_generate(bias, testcase_name)
        return x1, x2, input_antiquant_scale, antiquant_offset, quant_scale, quant_offset, bias
    else:
        if type(antiquant_offset) != type(None):
            antiquant_offset = change_antiquant_dtype(antiquant_offset, x1.dtype, input_ranges[3])       # antiquant_offset 存在时修正数值范围

        if antiquant_scale.dtype.name == "float8_e8m0":
            x1_mx_gm = np.random.uniform(127, 130, size=antiquant_scale.shape).astype(np.uint8)
            x1_mx = 2**(x1_mx_gm.astype(np.float64) - 127)
            antiquant_scale = x1_mx.astype("float8_e8m0")

        if antiquant_scale.dtype.name == "uint64":
            antiquant_scale = weight_quant_bmmv2_uint64_antiquant_scale_generate(antiquant_scale, input_ranges, testcase_name)

        if output_dtypes[0] == "int8":
            quant_scale = weight_quant_bmmv2_uint64_quant_scale_generate(quant_scale.shape, testcase_name)

        if x2.dtype.name == "float4_e2m1":
            from ml_dtypes import float4_e2m1fn
            x2_ori = np.random.uniform(-6, 6, size=x2.shape).astype(bfloat16)
            x2 = pack_4bits(x2_ori.astype(float4_e2m1fn)).reshape(x2.shape[:-1] + (x2.shape[-1] // 2,))

        if x2.dtype.name == 'float4_e1m2':
            x2_ori = np.random.uniform(-2, 2, size=x2.shape).astype(np.float64)
            x2 = trans_np_bfloat16_tensor_to_fp4_e1m2(x2_ori.astype(bfloat16))

        return x1, x2, antiquant_scale, antiquant_offset, quant_scale, quant_offset, bias
    
 # 伪量化算子量化参数dtype虽然是浮点,data_range要求是整型[-128,127]
def change_antiquant_dtype(antiquant_offset, x_dtype, input_data_range):
    input_range_left, input_range_right = input_data_range[0], input_data_range[1]
    input_range_left = math.ceil(input_range_left)
    input_range_right = math.ceil(input_range_right)
    if input_range_right > 127:
        input_range_right = 127
    elif input_range_left < -128:
        input_range_left = -128
    if input_range_left == input_range_right:
        if x_dtype.name in ('float16', 'bfloat16'):
            antiquant_offset = np.full(antiquant_offset.shape, input_range_left, dtype=x_dtype)
    else:
        if x_dtype.name in ('float16', 'bfloat16'):
            antiquant_offset = np.random.randint(input_range_left, input_range_right,
                                                 size=antiquant_offset.shape).astype(x_dtype)
    return antiquant_offset
    
def weight_quant_bmmv2_uint64_quant_scale_generate(scale_shape, testcase_name):
    fp32_scale = np.random.uniform(low=-5, high=5, size=scale_shape).astype(np.float32)
    fp32_quant_offset = np.random.uniform(low=-5, high=5, size=scale_shape).astype(np.float32)
    np.save(testcase_name + "_scale.npy", fp32_scale)
    np.save(testcase_name + "_quant_offset.npy", fp32_quant_offset)
    quant_pre = []
    for idx in range(fp32_scale.flatten().size):
        quant_pre.append(get_quant_pre(fp32_scale.flatten()[idx], fp32_quant_offset.flatten()[idx]))
    quant_pre = np.array(quant_pre, dtype=np.uint64).reshape(scale_shape)
    return quant_pre

def get_quant_pre(scale, offset):
    # convert float32 to uint32
    scale_binary = struct.pack('f', scale)
    scale_int = int.from_bytes(scale_binary, byteorder='little')
    # round to nearest, tie to even
    offset_round = round(offset)
    offset_round_clip = min(max(-256, offset_round), 255)
    offset_binary = struct.pack('i', offset_round_clip)
    offset_int = int.from_bytes(offset_binary, byteorder='little') & 0x1FF  # get complement of int9

    quant_pre_u64 = (1 << 46) + (offset_int << 37) + scale_int

    return quant_pre_u64

def wqbmm_antiquant_scale_generate(antiquant_scale_shape, has_offset, out_dtype, testcase_name):
    # quant_offset结果整合进antiquant_scale中，不在quant_offset中体现
    fp32_antiquant_scale = np.random.uniform(low=1, high=1, size=antiquant_scale_shape).astype(np.float32)
    fp32_antiquant_scale = (fp32_antiquant_scale / (1 << 16)).astype(np.float32)  #f16s8原始输出需要*2^-16
    uint32_antiquant_scale = np.frombuffer(fp32_antiquant_scale, np.uint32).reshape(antiquant_scale_shape)
    # 与高19位运算，模拟硬件
    uint32_antiquant_scale &= 0XFFFFE000
 
    if has_offset:
        offset_shape = (antiquant_scale_shape[-1], )
        fp32_offset = np.random.uniform(low=-5, high=5, size=offset_shape).astype(np.int8)
 
    # anitquant
    if out_dtype != "int8":
        fp32_antiquant_scale = np.frombuffer(uint32_antiquant_scale, np.float32).reshape(antiquant_scale_shape)
        np.save(testcase_name + "_antiquant_scale.npy", fp32_antiquant_scale)
        uint64_antiquant_scale = np.zeros(antiquant_scale_shape, np.uint64)
        uint64_antiquant_scale |= np.uint64(uint32_antiquant_scale)
    # requant
    elif out_dtype == "int8":
        fp32_antiquant_scale = np.frombuffer(uint32_antiquant_scale, np.float32).reshape(antiquant_scale_shape)
        np.save(testcase_name + "_antiquant_scale.npy", fp32_antiquant_scale)
 
        fp32_quant_scale = np.random.uniform(low=-5, high=5, size=antiquant_scale_shape).astype(np.float32)
        uint32_quant_scale = np.frombuffer(fp32_quant_scale, np.uint32).reshape(antiquant_scale_shape)
        fp32_quant_scale = np.frombuffer(uint32_quant_scale, np.float32).reshape(antiquant_scale_shape)
        np.save(testcase_name + "_quant_scale.npy", fp32_quant_scale)
        new_fp32_antiquant_scale = fp32_antiquant_scale * fp32_quant_scale
 
        uint32_antiquant_scale = np.frombuffer(new_fp32_antiquant_scale, np.uint32).reshape(antiquant_scale_shape)
        # 与高19位运算，模拟硬件
        uint32_antiquant_scale &= 0XFFFFE000
 
        s9_offset = 0
        if has_offset:
            np.save(testcase_name + "_offset.npy", fp32_offset)
            s9_offset = f32_2_s9(fp32_offset).astype(int).reshape(offset_shape)
            s9_offset &= 0X1FF
            s9_offset = s9_offset[0] if antiquant_scale_shape[-1] < offset_shape[-1] else s9_offset
        uint64_antiquant_scale = np.zeros(antiquant_scale_shape, np.uint64)
        uint64_antiquant_scale |= np.uint64(uint32_antiquant_scale)
        uint64_antiquant_scale |= np.uint64(s9_offset << 37)
        uint64_antiquant_scale |= 1 << 46
 
    return uint64_antiquant_scale

def f32_2_s9(array):
    array_round = np.round(array)
    array_round_clip = np.clip(array_round, -256, 255)
    return array_round_clip

def wqbmm_bias_generate(bias, testcase_name):
    bias_shape = bias.shape
    input_bias = np.random.uniform(low=-3, high=3, size=bias_shape).astype(np.float16)
    input_bias = np.frombuffer(input_bias, np.float16).reshape(bias_shape)
    np.save(testcase_name + "_bias.npy", input_bias)
    # biasDtype == int32需要手动膨胀，非浮点型计算时内部不会做膨胀
    if bias.dtype.name == "int32":
        input_bias = (input_bias * (1 << 16)).astype(np.int32)
    return input_bias

# adapt fixpipe perf, process antiquant_scale uint64 scene
def weight_quant_bmmv2_uint64_antiquant_scale_generate(antiquant_scale, input_data_ranges, testcase_name):
    scale_shape = antiquant_scale.shape

    if (len(input_data_ranges) >= 3):
        input_range_left, input_range_right = input_data_ranges[2] # 获取antiquant_scale的range范围
    else:
        input_range_left, input_range_right = input_data_ranges[1] # 取第一个range范围

    input_range_left, input_range_right = process_quant_inf_nan(input_range_left, input_range_right, -65504, 65504) # inf nan情况下上下限处理

    fp32_scale = np.random.uniform(low=input_range_left, high=input_range_right, size=scale_shape).astype(np.float16).astype(np.float32)
    np.save(testcase_name + "_antiscale.npy", fp32_scale)
    quant_pre = []
    for idx in range(fp32_scale.flatten().size):
        quant_pre.append(get_quant_pre(fp32_scale.flatten()[idx], 0))
    quant_pre = np.array(quant_pre, dtype=np.uint64).reshape(scale_shape)
    return quant_pre

def process_quant_inf_nan(input_range_left, input_range_right, low, high):
    if ("-inf" in str(input_range_left)):
        input_range_left = low
    elif ("inf" in str(input_range_left)):
        input_range_left = high
    elif ("nan" in str(input_range_left)):
        input_range_left = 0
    else:
        input_range_left = input_range_left

    if ("-inf" in str(input_range_right)):
        input_range_right = low
    elif ("inf" in str(input_range_right)):
        input_range_right = high
    elif ("nan" in str(input_range_left)):
        input_range_right = 0
    else:
        input_range_right = input_range_right

    return input_range_left, input_range_right

def pack_4bits(src: np.ndarray):
    """
    Pack int4/float4 numpy array (each int4 number stored in one byte actually) to be continuous bytes stored in uint8
    """
    if "int4" not in str(src.dtype) and "float4" not in str(src.dtype):
        raise RuntimeError(f"Dtype of source tensor only support int4/float4")
    pack_size = 2
    shift = np.array([0, 4], dtype=np.uint8)
    array = src
    if src.size % pack_size != 0:
        array = np.pad(src.flatten(), (0, pack_size - src.size % pack_size), mode='constant')
    reshaped = array.reshape([-1, 2])
    # bitwise_and is for arm
    out = np.sum(np.bitwise_and(reshaped.view(np.uint8), 0b00001111) << shift, axis=1, dtype=np.uint8)
    return out

def trans_np_bfloat16_tensor_to_fp4_e1m2(in_tensor):
    import numpy as np
    shape_tensor = in_tensor.shape
    multi_shape = np.prod(shape_tensor)
    out_tensor = np.zeros(multi_shape).astype(np.uint8)
    in_tensor = in_tensor.reshape(multi_shape)

    for i in range(multi_shape):
        out_tensor[i] = cvt_bfloat16_to_fp4_e1m2(in_tensor[i])

    out_tensor = out_tensor.astype(np.uint8)

    # 每两个fp4拼成一个uint8保存
    fp4_shape = list(shape_tensor)
    fp4_shape[-1] = fp4_shape[-1] // 2
    fp4_tensor = np.zeros(multi_shape//2).astype(np.uint8)
    for i in range(multi_shape//2):
        # fp4_tensor[i] = (out_tensor[i*2] << 4) | out_tensor[i*2+1] # 按常规顺序保存b4
        fp4_tensor[i] = (out_tensor[i*2+1] << 4) | out_tensor[i*2] # 按两两交叉顺序保存b4，比如b4两个数：0100 0010 存为b8后为0010 0100
    fp4_tensor = fp4_tensor.reshape(fp4_shape)
    return fp4_tensor

def cvt_bfloat16_to_fp4_e1m2(x):
    import math
    sRet = 0
    if x < 0.0:
        sRet = 1

    x_abs = math.fabs(x)
    x = eval(float_to_hex(x_abs))
    x = x >> 16

    ef = x >> 7 & 0xff
    mf = x & 0x7f
    mLenDelta = 7 - 2 #
    maxExp = 1 # max E encoding value of e1m2 is 3
    expBias = 1 # Exponent Bias value of e2m1/e1m2 is 1

    eRet = 0
    mRet = 0
    eNorm = 0
    if (ef == 0 and mf != 0) :
        eNorm = ef - 127 + 1 # the exp bias of subnormal bf16 is 126
    else:
        eNorm = ef - 127 # the exp bias of bf16 is 127

    if (eNorm > (maxExp - expBias)) or ((eNorm == (maxExp - expBias)) and ((mf >> mLenDelta) == 0b11)):
        return ((sRet << 3) | 0b111)
    elif eNorm <= -(expBias):
        eRet = 0
        mf = (mf | 0x80)
        mLenDelta -= eNorm + expBias - 1
        needRound = IsRoundOne(sRet, mf, mLenDelta) # determine if need to carry
        mRet = (mf >> mLenDelta)
        if (needRound) :
            mRet+=1
    else:
        eRet = (eNorm + expBias)
        needRound = IsRoundOne(sRet, mf, mLenDelta)
        mRet = (mf >> mLenDelta)
        if (needRound) :
            mRet+=1
        if (((mRet & 0b100) != 0) and (needRound)) :
            eRet+=1
            mRet = 0

    if (eRet >= 1) :
        eRet = 1
    elif (eRet == 0 and mRet == 0b100) :
        eRet+=1
        mRet = 0

    return (((sRet) << 3) | ((eRet) << 2) | ((mRet) & 3))

def float_to_hex(f):
    return hex(struct.unpack('<I',struct.pack('<f',f))[0])

def IsRoundOne(sign, man, truncLen):
    roundingTruncLen = 64
    if truncLen >= roundingTruncLen:
        mask0 = 0
    else:
        mask0 = 0x1 << truncLen
    if (truncLen > roundingTruncLen):
        mask1 = 0
    else:
        mask1 = 0x1 << (truncLen - 1)

    mask2 = mask1 - 1

    #ROUND_TO_NEAREST
    lastBit = (man & mask0) > 0      # Last bit after conversion
    truncHighBit = (man & mask1) > 0 # Highest bit in the truncated part
    truncLeft = (man & mask2) > 0    # Truncated left part (except for the highest bit)
    return truncHighBit and (truncLeft or lastBit)