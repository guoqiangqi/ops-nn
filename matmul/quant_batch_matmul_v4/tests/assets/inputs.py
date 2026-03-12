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
            "quant_batch_matmul_v4": "quant_batch_matmul_v4_inputs"
        }
}

import numpy as np
import struct
from en_dtypes import float4_e2m1

def quant_batch_matmul_v4_inputs(x1, x2, bias, x1_scale, x2_scale, y_scale,
                                 x1_offset, x2_offset, y_offset, x2_table,
                                 dtype:int = -1, compute_type:int = -1,
                                 transpose_x1:bool = False, transpose_x2:bool = False,
                                 group_size:int = -1, **kwargs):
    
    output_dtypes = kwargs['output_dtypes']
    testcase_name = kwargs['testcase_name']
    ranges = kwargs['input_ranges']

    if x1.dtype == 'float4_e2m1':
        x1_ori = np.random.uniform(0, 34, x1.shape).astype(np.float64)
        x1 = trans_np_bfloat16_tensor_to_fp4_e2m1(x1_ori.astype(bfloat16))
    elif x1.dtype == 'float4_e1m2':
        x1_ori = np.random.uniform(0, 34, x1.shape).astype(np.float64)
        x1 = trans_np_bfloat16_tensor_to_fp4_e1m2(x1_ori.astype(bfloat16))

    x2_ori_dtype = x2.dtype
    x2_data_range = ranges[1]
    print("x2_data_range == ", x2_data_range)
    if x2.dtype == 'float4_e2m1':
        from ml_dtypes import float4_e2m1fn
        x2 = np.random.uniform(*x2_data_range, x2.shape).astype(float4_e2m1fn)
    elif x2.dtype == 'float4_e1m2' or x2.dtype == 'hifloat4':
        from ml_dtypes import bfloat16
        x2_ori = np.random.uniform(*x2_data_range, size=x2.shape).astype(np.float64)
        x2 = trans_np_bfloat16_tensor_to_fp4_e1m2(x2_ori.astype(bfloat16))

    if x2_ori_dtype == "float4_e2m1":
        npu_x2 = pack_4bits(x2)
    else:
        npu_x2 = x2

    # convert scale to uint64
    if (y_scale is not None) and (y_scale.dtype == "uint64"):
        y_scale_shape = y_scale.shape
        has_offset = x1_scale is not None
        out_dtype = output_dtypes[0]
        y_scale = afp8wfp4_scale_generate(y_scale_shape, has_offset, out_dtype, testcase_name)
    # print("x1 = ", x1, x1.shape, x1.dtype, "\nx2 = ", x2,x2.shape, x2.dtype, "\nx1_scale = ", x1_scale, x1_scale.shape, x1_scale.dtype, "\nx2_scale = ", x2_scale, x2_scale.shape, x2_scale.dtype)
    if (x2_scale is not None) and (x2_scale.dtype == "uint64"):
        x2_scale = u64_scale_generate(x2_scale.shape, testcase_name)
    elif (x2_ori_dtype == 'float4_e1m2' or x2_ori_dtype == 'hifloat4') and (x2_scale is not None) and (x2_scale.dtype == "float32"):
        x2_scale = qbmv4_hif4_scale_generate(x2_scale, ranges[4])
        # x2_scale = gen_hif4_scale(x2_scale, get(context.input_data_ranges, 4))

    return (x1, npu_x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table),\
           (x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset, x2_table)

def trans_np_bfloat16_tensor_to_fp4_e2m1(in_tensor):
    import numpy as np
    shape_tensor = in_tensor.shape
    multi_shape = np.prod(shape_tensor)
    out_tensor = np.zeros(multi_shape).astype(np.uint8)
    in_tensor = in_tensor.reshape(multi_shape)

    for i in range(multi_shape):
        out_tensor[i] = cvt_bfloat16_to_fp4_e2m1(in_tensor[i])

    out_tensor = out_tensor.astype(np.uint8)

    # 每两个fp4拼成一个uint8保存
    fp4_shape = list(shape_tensor)
    fp4_shape[-1] = fp4_shape[-1] // 2
    fp4_tensor = np.zeros(multi_shape//2).astype(np.uint8)
    for i in range(multi_shape//2):
        # fp4_tensor[i] = (out_tensor[i*2] << 4) | out_tensor[i*2+1]      # 按常规顺序保存b4
        fp4_tensor[i] = (out_tensor[i*2+1] << 4) | out_tensor[i*2]      # 按两两交叉顺序保存b4，比如b4两个数：0100 0010 存为b8后为0010 0100

    fp4_tensor = fp4_tensor.reshape(fp4_shape)
    return fp4_tensor

def cvt_bfloat16_to_fp4_e2m1(x):
    import math
    sRet = 0
    if x < 0.0:
        sRet = 1

    x_abs = math.fabs(x)
    x = eval(float_to_hex(x_abs))
    x = x >> 16

    ef = (x >> 7) & 0xff
    mf = x & 0x7f
    mLenDelta = 7 - 1 #
    maxExp = 3 # max E encoding value of e2m1 is 3
    expBias = 1 # Exponent Bias value of e2m1/e1m2 is 1
    eRet = 0
    mRet = 0
    eNorm = 0
    if (ef == 0 and mf != 0) :
        eNorm = ef - 127 + 1 # the exp bias of subnormal bf16 is 126
    else:
        eNorm = ef - 127 # the exp bias of bf16 is 127

    if (eNorm > (maxExp - expBias)) or ((eNorm == (maxExp - expBias)) and ((mf >> mLenDelta) == 1)):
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

        if (((mRet & 0b10) != 0) and (needRound)) :
            eRet+=1
            mRet = 0

    if (eRet >= 3) :
        eRet = 3
    elif (eRet == 0 and mRet == 0b10) :
        eRet+=1
        mRet = 0

    return (((sRet) << 3) | ((eRet) << 1) | ((mRet) & 1))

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

def afp8wfp4_scale_generate(y_scale_shape, has_offset, out_dtype, testcase_name):
    fp32_deq_scale = np.random.uniform(low=-5, high=5, size=y_scale_shape).astype(np.float32)
    uint32_deq_scale = np.frombuffer(fp32_deq_scale, np.uint32).reshape(y_scale_shape)
    # 与高19位运算，模拟硬件
    uint32_deq_scale &= 0XFFFFE000

    fp32_deq_scale = np.frombuffer(uint32_deq_scale, np.float32).reshape(y_scale_shape)
    np.save(testcase_name + "_deq_scale.npy", fp32_deq_scale)
    uint64_deq_scale = np.zeros(y_scale_shape, np.uint64)
    uint64_deq_scale |= np.uint64(uint32_deq_scale)

    return uint64_deq_scale

def u64_scale_generate(scale_shape, testcase_name):

    fp32_deq_scale = np.random.uniform(low=-5, high=5, size=scale_shape).astype(np.float32)
    uint32_deq_scale = np.frombuffer(fp32_deq_scale, np.uint32).reshape(scale_shape)
    # 与高19位运算，模拟硬件
    uint32_deq_scale &= 0XFFFFE000

    fp32_deq_scale = np.frombuffer(uint32_deq_scale, np.float32).reshape(scale_shape)
    np.save(testcase_name + "_x2_scale.npy", fp32_deq_scale)
    uint64_deq_scale = np.zeros(scale_shape, np.uint64)
    uint64_deq_scale |= np.uint64(uint32_deq_scale)

    return uint64_deq_scale

def qbmv4_hif4_scale_generate(input_scale, scale_data_range):
    print(f"hif4 scale generate: shape = {input_scale.shape}, data_range = {scale_data_range}")
    uint32_scale = np.random.randint(*scale_data_range, size=input_scale.shape, dtype=np.uint32)

    # 高24 bits:E1_8+E1_16生成
    random_bits = np.random.randint(0, 2**24-0, size=uint32_scale.shape, dtype=np.uint32)
    random_upper = random_bits << 8

    # 低8 bits：E8(E6M2格式)生成
    lower_bits_hif4_scale = uint32_scale & 0xFF
    uint32_scale[:] = random_upper | lower_bits_hif4_scale

    return uint32_scale