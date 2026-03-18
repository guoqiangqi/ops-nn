#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
quantize golden
"""
import numpy as np
import ttk
from .registry import register_golden
import functools
from ttk.utilities import numpy_int4


@register_golden(["fake_quant_with_min_max_vars"])
def _fake_quant_with_min_max_vars(context: "ttk.UniversalTestcaseStructure"):
    import tensorflow as tf
    tf.compat.v1.disable_eager_execution()
    from tensorflow.python.ops import gen_array_ops
    input_x, input_min, input_max = context.input_arrays
    input_min_rs = np.reshape(input_min, [])
    input_max_rs = np.reshape(input_max, [])
    input0 = tf.compat.v1.placeholder(shape=input_x.shape,
                                      dtype=input_x.dtype)
    input1 = tf.compat.v1.placeholder(shape=input_min_rs.shape,
                                      dtype=input_min_rs.dtype)
    input2 = tf.compat.v1.placeholder(shape=input_max_rs.shape,
                                      dtype=input_max_rs.dtype)
    num_bits = context.other_compilation_params["num_bits"]
    narrow_range = context.other_compilation_params["narrow_range"]
    output_data = gen_array_ops.FakeQuantWithMinMaxVars(inputs=input0, min=input1, max=input2,
                                                        num_bits=num_bits,
                                                        narrow_range=narrow_range,
                                                        name="fake_quant_with_min_max_vars")

    feed_dict = {input0: input_x, input1: input_min_rs, input2: input_max_rs}

    init_op = tf.compat.v1.global_variables_initializer()

    with tf.compat.v1.Session() as sess:
        sess.run(init_op)
        res = sess.run(output_data, feed_dict=feed_dict)
    return res


def ascend_quant_v2_common(context: "ttk.UniversalTestcaseStructure", x):
    _, scale, offset = context.input_arrays  # offset is optional
    sqrt_mode = context.other_compilation_params.get("sqrt_mode", False)
    round_mode = context.other_compilation_params.get("round_mode", "round")
    dst_type = context.other_compilation_params.get("dst_type", 2)  # default int8

    cast_dtype = "float32"
    x = x.astype(cast_dtype)
    scale = scale.astype(cast_dtype)
    offset = offset.astype(cast_dtype) if offset is not None else None

    scale_rst = x * (scale ** 2) if sqrt_mode else x * scale
    if offset is not None:
        scale_rst = scale_rst + offset

    if round_mode == "round":
        round_data = np.round(scale_rst, 8) if str(context.output_dtypes[0]) in (
            "hifloat8", "float8_e5m2", "float8_e4m3fn") else np.round(scale_rst, 0)
    elif round_mode == "floor":
        round_data = np.floor(scale_rst)
    elif round_mode == "ceil":
        round_data = np.ceil(scale_rst)
    else:
        round_data = np.trunc(scale_rst)

    if dst_type == 2:
        round_data = np.clip(round_data, -128, 127)
        round_data = round_data.astype("int8", copy=False)
    elif dst_type == 29:
        from ttk.utilities.dtypes import numpy_int4
        round_data = np.clip(round_data, -8, 7)
        round_data = round_data.astype(numpy_int4(), copy=False)
    elif dst_type == 35:
        from ttk.utilities.dtypes import numpy_float8_e5m2
        round_data = round_data.astype(numpy_float8_e5m2(), copy=False)
    elif dst_type == 36:
        from ttk.utilities.dtypes import numpy_float8_e4m3fn
        round_data = round_data.astype(numpy_float8_e4m3fn(), copy=False)
    elif dst_type == 34:
        from ttk.utilities.dtypes import numpy_hifloat8
        round_data = round_data.astype(numpy_hifloat8(), copy=False)

    return round_data

@register_golden(["ascend_quant_v2"])
def _ascend_quant_v2(context: "ttk.UniversalTestcaseStructure"):
    x = context.input_arrays[0]

    return ascend_quant_v2_common(context, x)


@register_golden(["quantize"])
def _quantize(context: "ttk.UniversalTestcaseStructure"):
    x, scale, offset = context.input_arrays  # offset is optional
    dst_type_str = str(context.output_dtypes[0])
    axis = context.other_compilation_params.get("axis", 1)
    x_shape = x.shape
    scale_shape = scale.shape
    if len(x_shape) != len(scale_shape):
        # 支持per tensor，per channel，per head
        tmp_scale_shape = [1] * len(x_shape)
        tmp_scale_shape[axis] = scale_shape[0]
        scale = np.reshape(scale, tmp_scale_shape)

    cast_dtype = "float32"
    x = x.astype(cast_dtype)
    scale = scale.astype(cast_dtype)

    scale_rst = x / scale
    if offset is not None:
        offset = offset.astype(cast_dtype)
        offset = np.reshape(offset, scale.shape)
        scale_rst = scale_rst + offset

    round_data = scale_rst if dst_type_str in ("hifloat8", "float8_e5m2", "float8_e4m3fn") else np.round(scale_rst, 0)
    if dst_type_str == "int8":
        round_data = round_data.clip(-128, 127)
        round_data = round_data.astype("int8", copy=False)
    elif dst_type_str == "uint8":
        round_data = round_data.clip(0, 255)
        round_data = round_data.astype("uint8", copy=False)
    elif dst_type_str == "int32":
        round_data = np.nan_to_num(round_data, nan=0)  #CastToInt32(fp32(nan)) cpu是-2147483648，gpu是0，标杆和gpu一致
        round_data = np.clip(round_data, -2147483648, 2147483647) #CastToInt32(fp32(inf)) cpu上是-2147483648，gpu是2147483647，标杆和gpu一致
        round_data = round_data.astype("int32", copy=False)
    elif dst_type_str == "float8_e5m2":
        from ttk.utilities import numpy_float8_e5m2
        round_data = round_data.astype(numpy_float8_e5m2(), copy=False)
    elif dst_type_str == "float8_e4m3fn":
        from ttk.utilities import numpy_float8_e4m3fn
        round_data = round_data.astype(numpy_float8_e4m3fn(), copy=False)
    elif dst_type_str == "hifloat8":
        from ttk.utilities import numpy_hifloat8
        round_data = round_data.astype(numpy_hifloat8(), copy=False)

    return round_data


def To_BF16(x):
    x = np.float64(x)
    tmp = np.abs(x)
    E = np.floor(np.log2(tmp + 2 ** (-1000)))
    # E[E < -126] = -126
    E = -126 if E < -126 else E
    res = np.round(x * 2 ** (-E + 7)) * 2 ** (E - 7)
    return res


def E6M2_REC(x):
    # input: E6M2, 8-bit, >= 0
    # output: BF16, 16-bit
    # Compute: 1 / E6M2
    if np.isnan(x):
        return bfloat16(np.nan)
    else:
        E6 = np.floor(np.log2(x + 2 ** (-1000)))
        M2 = x * 2 ** (-E6 + 2) - 4

        if M2 == 0:  # 1.00
            M7 = 0.0  # binary: 000-0000
        elif M2 == 1:  # 1.25
            M7 = 77  # binary: 100-1101
        elif M2 == 2:  # 1.50
            M7 = 43  # binary: 010-1011
        elif M2 == 3:  # 1.75
            M7 = 18  # binary: 001-0010
        else:
            print('Unexpected Input')
            exit()

        if M2 == 0:
            E8 = - E6
        else:
            E8 = - E6 - 1

        res = 2 ** (E8) * (1 + M7 * 2 ** (-7))
        return res


def BF16_to_E6M2(x):
    # input Non-negative BF16
    # output E6M2
    # E6M2: 2^[-48, 15] * 1.M2, E6_offset = 48, 2^15 * 1.75 is NaN
    # E6M2_Max = 2^15 * 1.50 = 49152
    # E6M2_Min = 2^(-48)
    print(x)
    if (np.isinf(x) or np.isnan(x) or (x >= 1.625*(2**15)) or (x == 0) or (x < 2**(-48))):
        return bfloat16(np.nan)
    else:
        # x = 2 ** 15 * 1.5 if (x > 2 ** 15 * 1.5) else x  # overflow handling
        x = 2 ** (-48) if (x < 2 ** (-48)) else x  # underflow handling
        E = np.floor(np.log2(x))  # Exponent
        E6M2 = np.round(x * 2 ** (-E + 2)) * 2 ** (-2 + E)  # Round Half tie to even or away
    return E6M2

def float_to_e6m2_int(x):
    if np.isnan(x):
        return 0xFF  # 11111111 in binary
    else:
        E6 = np.floor(np.log2(x + 2 ** (-1000)))
        M2 = x * (2 ** (-E6 + 2)) - 4.0
        E6 = E6 + 48
        B8_E6M2 = np.uint8(int(E6) * 4) | np.uint8(int(M2))

        return B8_E6M2

def dynamic_quant_hifp4(x):
    from ml_dtypes import bfloat16
    #assert x.dtype == bfloat16, "input must be bfloat16"
    G = 64
    # x = np.array(x)
    # x = np.arange(1, 65, dtype=np.float32).reshape(1,64)
    shape = x.shape
    last_dim = shape[-1]
    Ncnt = np.ceil(last_dim / G).astype(int)
    # 将输入 reshape 成二维张量，以便复用当前逻辑
    x_2d = x.reshape(-1, last_dim)
    Mi = x_2d.shape[0]
    Ni = x_2d.shape[1]
    res = np.zeros((Mi, Ni))
    scale = np.zeros((Mi, Ncnt)).astype(np.float32)
    scale_uint8 = scale.view(np.uint8).reshape(Mi * Ncnt * 4)
    ksi = 0

    from en_dtypes import float4_e1m2

    for i in range(Mi):
        for j in range(Ncnt):
            ori = x_2d[i, j * G:j * G + G]
            print("xxxxxxxxxxxxxxx", x.shape, ori.shape)
            S = np.ones(G)  # sign of grp values
            S[ori < 0] = -1
            S = S.T
            tmpG = np.abs(ori)  # abs of grp values

            V16 = np.zeros(16)
            for k in range(16):
                V16[k] = np.max(tmpG[k * 4:k * 4 + 4])

            V8 = np.zeros(8)
            for k in range(8):
                V8[k] = np.max(V16[k * 2:k * 2 + 2])

            Vmax = np.max(V8).astype(bfloat16)

            # level-1 exp
            ##TODO: const_rec using a const with dtype of bfloat16
            # Const_rec = To_BF16(1 / 7)  # 7 is the max number represented by level-2&3 * S1P2
            Const_rec = np.uint16(0x3E12).view(bfloat16)

            # SF = To_BF16(Vmax * Const_rec)  # BF16*BF16：Scale Factor = Max_Value * Const_rec
            SF = Vmax * Const_rec

            E6M2 = BF16_to_E6M2(SF)
            #print(E6M2.dtype)
            E6M2_code = float_to_e6m2_int(E6M2)

            # level-2 exp
            REC_E6M2 = E6M2_REC(E6M2)

            E1_8 = (V8 * REC_E6M2) >= 4
            #print(E1_8)

            # level-3 exp
            E1_8x2 = np.zeros(16)
            for k in range(8):
                E1_8x2[k * 2:k * 2 + 2] = E1_8[k]
            E1_16 = (V16 * REC_E6M2 * 2 ** (-E1_8x2)) >= 2
            #print(E1_16)


            e6m2_uint8 = np.uint8(E6M2_code)

            scale_uint8[ksi] = e6m2_uint8
            ksi += 1


            E1_8_int = E1_8.astype(np.int32)
            E1_8_bit = np.array([
                np.packbits(E1_8_int[:8][::-1])[0],  # 第一个 uint8 packbit bit序在小端机要反过来
            ], dtype=np.uint8)
            scale_uint8[ksi] = E1_8_bit[0]
            ksi += 1

            E1_16_int = E1_16.astype(np.int32)
            E1_16_bit = np.array([
                np.packbits(E1_16_int[:8][::-1])[0],  # 第一个 uint8 packbit bit序在小端机要反过来
                np.packbits(E1_16_int[8:][::-1])[0]  # 第二个 uint8 packbit bit序在小端机要反过来
            ], dtype=np.uint8)
            scale_uint8[ksi] = E1_16_bit[0]
            ksi += 1
            scale_uint8[ksi] = E1_16_bit[1]
            ksi += 1

            #print(scale_uint8)


            DE16 = E1_16 + E1_8x2  # Fused 16 Exp offsets
            DE64 = np.zeros(G)  # Fused 64 Exp offsets
            for k in range(16):
                DE64[k * 4:k * 4 + 4] = DE16[k]
            in_grp = bfloat16(tmpG) * bfloat16(REC_E6M2) * 2 ** (-DE64) # Round Half tie to away or even


            print("yyyyyyyyyyyyyyyyyyy", res.shape, res[i * G:i * G + G, j].shape, in_grp.shape, S.shape)

            res[i, j * G:j * G + G] = S * in_grp
    res = res.astype(float4_e1m2)

    #from ttk.utilities import numpy_int4
    #res_int4 = res.view(numpy_int4())
    #print(res_int4)
    scale_shape = list(shape[:-1]) + [Ncnt]
    scale = scale.reshape(scale_shape)
    output_data = [res.reshape(shape), scale]
    return output_data

@register_golden(["dynamic_mx_quant"])
def _dynamic_mx_quant_golden(context: "ttk.UniversalTestcaseStructure"):
    from ttk.utilities import DATA_TYPE_INT_TO_STR, mx_quantize
    from ml_dtypes import bfloat16
    x = context.input_arrays[0]
    output0 = context.output_dtypes[0]
    #print("output0:",output0)

    output1 = context.output_dtypes[1]
    #print("output1:",output1)
    axis = context.other_compilation_params.get("axis", -1)
    round_mode = context.other_compilation_params.get("round_mode", "rint")
    dst_type = context.other_compilation_params.get("dst_type", 40)  # default is FP4_E2M1
    block_size = context.other_compilation_params.get("blocksize", 32)
    scale_alg = context.other_compilation_params.get("scale_alg", 0)
    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]
    if  x.dtype.name == 'bfloat16' and output0 == "hifloat4" and output1 == "float32":
        #print("hif4hif4hif4hif4hif4hif4hif4hif4hif4hif4hif4hif4hif4hif4hif4hif4hif4hif4hif4hif4hif4")
        return dynamic_quant_hifp4(x)
    else:
        #print("normalnormalnormalnormalnormalnormalnormalnormalnormalnormalnormalnormalnormalnormal")
        ret = mx_quantize(x, mx_ele_dtype=dst_type_str, axis=axis, block_size=block_size, round_mode=round_mode, scale_alg=scale_alg)
        return ret[1], ret[0]

@register_golden(["grouped_dynamic_mx_quant"])
def _grouped_dynamic_mx_quant_golden(context: "ttk.UniversalTestcaseStructure"):
    from ttk.utilities import DATA_TYPE_INT_TO_STR, grouped_mx_quantize
    x = context.input_arrays[0]
    group_idx = context.input_arrays[1]
    round_mode = context.other_compilation_params.get("round_mode", "rint")
    dst_type = context.other_compilation_params.get("dst_type", 36)
    block_size = context.other_compilation_params.get("blocksize", 32)

    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]

    ret = grouped_mx_quantize(x, group_idx, mx_ele_dtype=dst_type_str, axis=0, block_size=block_size, round_mode=round_mode)

    return ret[1], ret[0]

@register_golden(["dynamic_block_quant"])
def _dynamic_block_quant_golden(context: "ttk.UniversalTestcaseStructure"):
    from ttk.utilities import DATA_TYPE_INT_TO_STR, get_dtype_range
    from ttk.utilities import numpy_bfloat16, numpy_float8_e5m2, numpy_hifloat8, numpy_float8_e4m3fn

    x = context.input_arrays[0]
    min_scale = context.other_compilation_params.get("min_scale", 0.0)
    round_mode = context.other_compilation_params.get("round_mode", "rint")
    dst_type = context.other_compilation_params.get("dst_type", 35)  # default is FP8_E5M2
    row_block_size = context.other_compilation_params.get("row_block_size", 1)
    col_block_size = context.other_compilation_params.get("col_block_size", 128)

    def replace_inf_nan_with_zero(x):
        x_cleaned = x.copy()
        # 创建一个掩码，标记 inf 和 nan 的位置
        mask = np.isinf(x) | np.isnan(x)

        # 将 inf 和 nan 替换为 0
        x_cleaned[mask] = 0

        # 创建一个与 x 形状相同的张量，inf 和 nan 位置为 1，其余为 0
        mask_tensor = np.zeros_like(x, dtype=int)
        mask_tensor[mask] = 1

        return x_cleaned, mask_tensor

    def block_max_with_padding(x, row_block_size, col_block_size):
        # 获取数组的形状
        rows, cols = x.shape

        # 计算需要填充的行数和列数
        pad_rows = (row_block_size - rows % row_block_size) % row_block_size
        pad_cols = (col_block_size - cols % col_block_size) % col_block_size

        # 对数组进行填充，填充值为 0
        x_padded = np.pad(x, ((0, pad_rows), (0, pad_cols)),
                          mode='constant', constant_values=0)

        # 获取填充后数组的形状
        padded_rows, padded_cols = x_padded.shape

        # 计算每个块的行和列数
        row_blocks = padded_rows // row_block_size
        col_blocks = padded_cols // col_block_size

        # 初始化结果数组
        result = np.zeros((row_blocks, col_blocks))

        # 对每个块进行取最大值操作
        for i in range(row_blocks):
            for j in range(col_blocks):
                # 获取当前块
                block = x_padded[i * row_block_size:(i + 1) * row_block_size,
                        j * col_block_size:(j + 1) * col_block_size]
                # 取最大值
                result[i, j] = np.max(block)

        return result

    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]
    max_value = 0

    # 计算 max_value 根据 dst_type_str
    if dst_type_str == 'hifloat8':
        max_value = pow(2, 15)
    elif dst_type_str == 'float8_e5m2':
        max_value = (2 - pow(2, -2)) * pow(2, 15)
    elif dst_type_str == 'float8_e4m3fn':
        max_value = (2 - pow(2, -2)) * pow(2, 8)

    # 替换 inf 和 nan 为 0，并获取掩码张量
    x_cleaned, mask_tensor = replace_inf_nan_with_zero(x)

    x_abs = np.abs(x_cleaned)

    # 对数组进行分块并取最大值（包含填充操作）
    block_max = block_max_with_padding(
        x_abs, row_block_size, col_block_size)

    block_max_f32 = block_max.astype(np.float32)

    # 计算 scale
    if min_scale != 0:
        scale = np.minimum(block_max_f32 / max_value, 1/min_scale)
    else:
        scale = block_max_f32 / max_value

    # 扩展 scale，使每个块的缩放因子应用到对应的区域
    scale_expanded = np.zeros_like(x_cleaned).astype(np.float32)
    for i in range(scale.shape[0]):
        for j in range(scale.shape[1]):
            scale_expanded[i * row_block_size:(i + 1) * row_block_size,
            j * col_block_size:(j + 1) * col_block_size] = scale[i, j]

    x_f32 = x_cleaned.astype(np.float32)
    out_f32 = x_f32 / scale_expanded
    # 如果x是inf nan 输出还是inf nan
    out_f32[mask_tensor == 1] = x[mask_tensor == 1]
    max_norm = get_dtype_range(dst_type_str)[1]
    np.clip(out_f32, a_min=-max_norm, a_max=max_norm, out=out_f32)

    output_scale = scale.astype("float32")
    round_data = np.round(out_f32, 8)
    # NPU will cast NaN (with or without sign) to positive ZERO (sign is dropped)
    round_data = np.nan_to_num(round_data, nan=0.0, copy=False)

    if dst_type == 35:
        round_data = round_data.astype(numpy_float8_e5m2(), copy=False)
    elif dst_type == 36:
        round_data = round_data.astype(numpy_float8_e4m3fn(), copy=False)
    elif dst_type == 34:
        round_data = round_data.astype(numpy_hifloat8(), copy=False)

    return round_data, output_scale


@register_golden(["ascend_quant"])
def ascend_quant_golden(context: "ttk.UniversalTestcaseStructure"):
    from ttk.utilities import get_global_storage

    input_x = context.input_arrays[0]
    x_shape = input_x.shape
    dtype = input_x.dtype
    out_format = context.output_formats[0]
    scale = context.other_compilation_params["scale"]
    offset = context.other_compilation_params["offset"]
    sqrt_mode = context.other_compilation_params.get("sqrt_mode", False)
    round_mode = context.other_compilation_params.get("round_mode", "Round")
    dst_type = context.other_compilation_params.get("dst_type", 2)

    short_soc_version = get_global_storage().short_soc_version

    if short_soc_version in ["Ascend910_95", "Ascend950"]:
        cast_fp32 = input_x.astype("float32")
        scale = np.float32(scale)
        offset = np.float32(offset)

        if sqrt_mode:
            scale_rst = cast_fp32 * (scale * scale)
        else:
            scale_rst = cast_fp32 * scale
        add_offset = scale_rst + offset

        if round_mode == "Round":
            round_data = np.round(add_offset, 8) if str(context.output_dtypes[0]) in ("hifloat8", "float8_e5m2", "float8_e4m3fn") else np.rint(add_offset)
        elif round_mode == "Floor":
            round_data = np.floor(add_offset)
        elif round_mode == "Ceil":
            round_data = np.ceil(add_offset)
        else:
            round_data = np.trunc(add_offset)

        if dst_type == 2:
            round_data = np.clip(round_data, -128, 127)
            output = round_data.astype("int8", copy=False)
        elif dst_type == 29:
            from ttk.utilities.dtypes import numpy_int4
            round_data = np.clip(round_data, -8, 7)
            output = round_data.astype(numpy_int4(), copy=False)
        elif dst_type == 34:
            from ttk.utilities.dtypes import numpy_hifloat8
            output = round_data.astype(numpy_hifloat8(), copy=False)
        elif dst_type == 35:
            from ttk.utilities.dtypes import numpy_float8_e5m2
            output = round_data.astype(numpy_float8_e5m2(), copy=False)
        elif dst_type == 36:
            from ttk.utilities.dtypes import numpy_float8_e4m3fn
            output = round_data.astype(numpy_float8_e4m3fn(), copy=False)

    else:
        if out_format in ("ND", "NCHW"):
            cast_fp16 = input_x.astype("float16")
            scale = np.float32(scale).astype("float16")
            offset = np.float32(offset).astype("float16")
            if sqrt_mode:
                scale_sqrt = cast_fp16 * scale
                scale_rst = scale_sqrt * scale
            else:
                scale_rst = cast_fp16 * scale
            add_offset = scale_rst + offset
            if round_mode == "Round":
                round_data = np.rint(add_offset)
            elif round_mode == "Floor":
                round_data = np.floor(add_offset)
            elif round_mode == "Ceil":
                round_data = np.ceil(add_offset)
            else:
                round_data = np.trunc(add_offset)
            if dst_type == 2:
                round_data = np.clip(round_data, -128, 127)
                output = round_data.astype("int8")
            else:
                output = round_data.astype(numpy_int4())
        else:
            if out_format == "NC1HWC0":
                N, C1, H, W, C0 = input_x.shape
            elif out_format == "NDC1HWC0":
                N_pre, D, C1, H, W, C0 = input_x.shape
                N = N_pre * D
            elif out_format == "FRACTAL_NZ":
                N = 1
                if len(x_shape) > 4:
                    N = functools.reduce(lambda x, y: x * y, x_shape[:-4])
                C1, H, W, C0 = [x_shape[-4], x_shape[-3], x_shape[-2], x_shape[-1]]
            out_c1 = (C1 + 1) // 2
            out_shape = (N, out_c1, H, W, 32)
            output = np.zeros(shape=out_shape, dtype="int8")
            x_shape_new = (N, (C1 + 1) // 2 * 2, H, W, 16)
            input_x_new = np.zeros(shape=x_shape_new, dtype=dtype)

            for c1 in range(C1):
                if out_format == "NC1HWC0":
                    input_x_new[:, c1, :, :, :] = input_x[:, c1, :, :, :]
                elif N == 1:
                    input_x_new[0, c1, :, :, :] = input_x[c1, :, :, :]

            if dtype == "float32":
                cast_fp16 = input_x_new.astype("float16")
            else:
                cast_fp16 = input_x_new

            mul_scale = cast_fp16 * scale
            if sqrt_mode:
                mul_scale = mul_scale * scale

            add_offset = mul_scale + offset

            if round_mode == "Round":
                round_data = np.rint(add_offset)
            elif round_mode == "Floor":
                round_data = np.floor(add_offset)
            elif round_mode == "Ceil":
                round_data = np.ceil(add_offset)
            else:
                round_data = np.trunc(add_offset)

            round_data[round_data < -128] = -128
            round_data[round_data > 127] = 127

            out = round_data.astype("int8")

            out_c0 = 32
            for c1_idx in range(out_shape[1]):
                for c0_idx in range(out_c0):
                    src_c1 = (c1_idx * out_c0 + c0_idx) // 16
                    src_c0 = (c1_idx * out_c0 + c0_idx) % 16
                    output[:, c1_idx, :, :, c0_idx] = out[:, src_c1, :, :, src_c0]
            if out_format == "NDC1HWC0":
                output = output.reshape([N_pre, D, C1, H, W, C0])

    return output


@register_golden(["ascend_anti_quant"])
def ascend_anti_quant_golden(context: "ttk.UniversalTestcaseStructure"):
    input_x = context.input_arrays[0]
    x_shape = input_x.shape
    dtype = input_x.dtype
    out_format = context.output_formats[0]

    ori_c = context.other_runtime_params["ori_c"]
    scale = context.other_compilation_params["scale"]
    offset = context.other_compilation_params["offset"]
    sqrt_mode = context.other_compilation_params.get("sqrt_mode", False)

    if out_format in ("ND", "NCHW"):
        cast_fp16 = input_x.astype("float16")
        add_offset = cast_fp16 + offset
        mul_scale = add_offset * scale
        if sqrt_mode:
            mul_scale = mul_scale * scale
        output = mul_scale
    else:
        if out_format == "NC1HWC0":
            N, C1, H, W, C0 = x_shape
        elif out_format == "FRACTAL_NZ":
            N = 1
            if len(x_shape) > 4:
                N = functools.reduce(lambda x, y: x * y, x_shape[:-4])
            C1, H, W, C0 = [x_shape[-4], x_shape[-3], x_shape[-2], x_shape[-1]]
        if 0 < ori_c % 32 <= 16:
            out_c1 = (ori_c + 16 - 1) // 16
        else:
            out_c1 = C1 * 2
        out_shape = (N, out_c1, H, W, 16)
        output = np.zeros(shape=out_shape, dtype="float16")

        x_shape_new = (N, C1 ,H ,W, 32)
        input_x_new = np.zeros(shape=x_shape_new, dtype=dtype)

        if out_format == "NC1HWC0":
            input_x_new[:, :, :, :, :] = input_x[:, :, :, :, :]
        elif N == 1:
            input_x_new[0, :, :, :, :] = input_x[:, :, :, :]
        else:
            input_x_new = input_x.reshape(x_shape_new)

        cast_fp16 = input_x_new.astype("float16")
        add_offset = cast_fp16 + offset
        mul_scale = add_offset * scale
        if sqrt_mode:
            mul_scale = mul_scale * scale

        out_c0 = 16
        for c1_idx in range(out_c1):
            for c0_idx in range(out_c0):
                src_c1 = (c1_idx * out_c0 + c0_idx) // 32
                src_c0 = (c1_idx * out_c0 + c0_idx) % 32
                output[:, c1_idx, :, :, c0_idx] = mul_scale[:, src_c1, :, :, src_c0]
    return output


def dynamic_quant_common(context: "ttk.UniversalTestcaseStructure",
    x, smooth_scales=None, group_index=None, dst_type=2, quant_mode="pertoken", is_symmetrical=True):
    # get scale max const value
    scale_max =np.float32(0.0)
    scale_max_no_sym = np.float32(0.0)
    if dst_type == 2:
        scale_max = np.float32(127.0)
        scale_max_no_sym = np.float32(255.0)
    elif dst_type == 29:
        scale_max = np.float32(7.0)
        scale_max_no_sym = np.float32(15.0)
    elif dst_type == 34:
        scale_max = np.float32(32768.0)
        scale_max_no_sym = np.float32(65536.0)
    elif dst_type == 35:
        scale_max = np.float32(57344.0)
        scale_max_no_sym = np.float32(114688.0)
    elif dst_type == 36:
        scale_max = np.float32(448.0)
        scale_max_no_sym = np.float32(896.0)

    # handle smooth_scales
    if smooth_scales is not None:
        smooth_scales = smooth_scales.astype('float32')
    else:
        smooth_scales=1

    # compute
    if group_index is not None:
        x = x.reshape(-1, x.shape[-1])
        S, H = x.shape
        E = group_index.shape[0]
        input_mul = np.empty(shape=(0, H), dtype='float32')
        for row_scale in range(E):
            x_start_row = 0 if row_scale == 0 else group_index[row_scale - 1]
            x_end_row = group_index[row_scale]
            if x_start_row < x_end_row:
                mul_rows = x[x_start_row:x_end_row] * smooth_scales[row_scale]
                input_mul = np.concatenate([input_mul, mul_rows], axis=0)
    else:
        x = x.astype('float32')
        input_mul = x * smooth_scales

    offset = None
    if is_symmetrical is False:
        input_abs = input_mul
        input_max = np.max(input_abs) if quant_mode == "pertensor" else np.max(input_abs, axis=-1, keepdims=True)
        input_min = np.min(input_abs) if quant_mode == "pertensor" else np.min(input_abs, axis=-1, keepdims=True)
        scale = (input_max - input_min) * (np.float32(1.0) / scale_max_no_sym)
        offset = scale_max - (input_max / scale)
        input_scaled = input_mul / scale + offset
    else:
        input_abs = np.abs(input_mul)
        input_max = np.max(input_abs) if quant_mode == "pertensor" else np.max(input_abs, axis=-1, keepdims=True)
        scale = input_max * (np.float32(1.0) / scale_max)
        input_scaled = input_mul / scale

    # cast to dst_type
    round_data = input_scaled if str(context.output_dtypes[0]) in (
            "hifloat8", "float8_e5m2", "float8_e4m3fn") else np.round(input_scaled, 0)

    if dst_type == 2:
        round_data = round_data.astype("int8", copy=False)
    elif dst_type == 29:
        from  ttk.utilities import numpy_int4
        round_data = round_data.astype(numpy_int4(), copy=False)
    elif dst_type == 35:
        from  ttk.utilities import numpy_float8_e5m2
        round_data = round_data.astype(numpy_float8_e5m2(), copy=False)
    elif dst_type == 36:
        from  ttk.utilities import numpy_float8_e4m3fn
        round_data = round_data.astype(numpy_float8_e4m3fn(), copy=False)
    elif dst_type == 34:
        from  ttk.utilities import numpy_hifloat8
        round_data = round_data.astype(numpy_hifloat8(), copy=False)

    if is_symmetrical is False:
        output_data = [round_data, scale.squeeze(-1), offset.squeeze(-1)]
    else:
        output_data = [round_data, scale.squeeze(-1)]
    return output_data

def dynamic_quant_perchannel(context: "ttk.UniversalTestcaseStructure",
    x, smooth_scales=None, group_index=None, dst_type=2, quant_mode="perchannel", is_symmetrical=True):
    # get scale max const value
    scale_max =np.float32(0.0)
    scale_max_no_sym = np.float32(0.0)
    if dst_type == 2:
        scale_max = np.float32(127.0)
        scale_max_no_sym = np.float32(255.0)
    elif dst_type == 29:
        scale_max = np.float32(7.0)
        scale_max_no_sym = np.float32(15.0)
    elif dst_type == 34:
        scale_max = np.float32(32768.0)
        scale_max_no_sym = np.float32(65536.0)
    elif dst_type == 35:
        scale_max = np.float32(57344.0)
        scale_max_no_sym = np.float32(114688.0)
    elif dst_type == 36:
        scale_max = np.float32(448.0)
        scale_max_no_sym = np.float32(896.0)

    # handle smooth_scales
    if smooth_scales is not None:
        smooth_scales = smooth_scales.astype('float32')[:,None]
    else:
        smooth_scales=1

    # compute
    x = x.astype('float32')
    input_mul = x * smooth_scales

    offset = None
    if is_symmetrical is False:
        input_abs = input_mul
        input_max = np.max(input_abs, axis=-2, keepdims=True)
        input_min = np.min(input_abs, axis=-2, keepdims=True)
        scale = (input_max - input_min) * (np.float32(1.0) / scale_max_no_sym)
        offset = scale_max - (input_max / scale)
        input_scaled = input_mul / scale + offset
    else:
        input_abs = np.abs(input_mul)
        input_max = np.max(input_abs, axis=-2, keepdims=True)
        scale = input_max * (np.float32(1.0) / scale_max)
        input_scaled = input_mul / scale

    # cast to dst_type
    round_data = input_scaled if str(context.output_dtypes[0]) in (
            "hifloat8", "float8_e5m2", "float8_e4m3fn") else np.round(input_scaled, 0)

    if dst_type == 2:
        round_data = round_data.astype("int8", copy=False)
    elif dst_type == 29:
        from  ttk.utilities import numpy_int4
        round_data = round_data.astype(numpy_int4(), copy=False)
    elif dst_type == 35:
        from  ttk.utilities import numpy_float8_e5m2
        round_data = round_data.astype(numpy_float8_e5m2(), copy=False)
    elif dst_type == 36:
        from  ttk.utilities import numpy_float8_e4m3fn
        round_data = round_data.astype(numpy_float8_e4m3fn(), copy=False)
    elif dst_type == 34:
        from  ttk.utilities import numpy_hifloat8
        round_data = round_data.astype(numpy_hifloat8(), copy=False)

    if is_symmetrical is False:
        output_data = [round_data, scale.squeeze(-2), offset.squeeze(-2)]
    else:
        output_data = [round_data, scale.squeeze(-2)]
    return output_data

@register_golden(["dynamic_quant", "dynamic_quant_v2"])
def dynamic_quant_golden(context: "ttk.UniversalTestcaseStructure"):
    # get input
    x, smooth_scales, group_index = context.input_arrays
    # get params
    dst_type = context.other_compilation_params.get("dst_type", 2)
    quant_mode = context.other_compilation_params.get("quant_mode", "perToken")
    is_symmetrical = context.other_compilation_params.get("is_symmetrical", True)
    if quant_mode == "perchannel":
        return dynamic_quant_perchannel(context, x, smooth_scales, group_index, dst_type, quant_mode, is_symmetrical)
    return dynamic_quant_common(context, x, smooth_scales, group_index, dst_type, quant_mode, is_symmetrical)


@register_golden(["gelu_quant"])
def _gelu_quant_golden(context: "ttk.UniversalTestcaseStructure"):
    import torch
    from ttk.utilities import numpy_to_torch_tensor
    from ttk.utilities import  torch_to_numpy_tensor
    x = context.input_arrays[0]
    approximate=context.other_compilation_params.get("approximate", "none")
    quant_mode = context.other_compilation_params.get("quant_mode", "dynamic")
    round_mode = context.other_compilation_params.get("round_mode", "rint")
    dst_type = context.other_compilation_params.get("dst_type", "2")
    if x.dtype in ["float16", "bfloat16"]:
        x = x.astype(np.float32)
    x = numpy_to_torch_tensor(x)
    gelu_res = torch.nn.functional.gelu(x, approximate=approximate)
    y = torch_to_numpy_tensor(gelu_res)
    if quant_mode == 'static':
        _, scale, offset = context.input_arrays  # offset is optional

        cast_dtype = "float32"
        scale = scale.astype(cast_dtype)
        offset = offset.astype(cast_dtype) if offset is not None else None

        scale_rst = y * scale
        if offset is not None:
            scale_rst = scale_rst + offset

        round_data = scale_rst if str(context.output_dtypes[0]) in (
            "hifloat8", "float8_e5m2", "float8_e4m3fn") else np.round(scale_rst, 0)

        if dst_type == 2:
            round_data = np.clip(round_data, -128, 127)
            round_data = round_data.astype("int8", copy=False)
        elif dst_type == 35:
            from ttk.utilities.dtypes import numpy_float8_e5m2
            round_data = round_data.astype(numpy_float8_e5m2(), copy=False)
        elif dst_type == 36:
            from  ttk.utilities import numpy_float8_e4m3fn
            round_data = round_data.astype(numpy_float8_e4m3fn(), copy=False)
        elif dst_type == 34:
            from ttk.utilities.dtypes import numpy_hifloat8
            round_data = round_data.astype(numpy_hifloat8(), copy=False)

        return round_data, None
    else:
        input_scale = context.input_arrays[1]
        return dynamic_quant_common(context, y, smooth_scales = input_scale, dst_type = dst_type)

def swiglu(x, dim=-1, swiglu_mode=0, activate_left=False, clamp_limit=7.0, glu_alpha=1.702, glu_bias=1.0):
    """
    SwiGLU activation: split x along dim, compute SiLU(gate) * up
    """
    import torch
    import torch.nn.functional as F
    if swiglu_mode == 0:
        x = torch.chunk(x, 2, dim=dim)
        return F.silu(x[0]) * x[1] if activate_left else F.silu(x[1]) * x[0]
    else:
        x_0 = x[..., ::2]
        x_1 = x[..., 1::2]
        x_0 = x_0.clamp(min=None, max=clamp_limit)
        x_1 = x_1.clamp(min=-clamp_limit, max=clamp_limit)
        x_0 = x_0 * torch.sigmoid(glu_alpha * x_0)
        return x_0 * (x_1 + glu_bias)

@register_golden(["swiglu_mx_quant"])
def _swiglu_mx_quant(context: "ttk.UniversalTestcaseStructure"):
    import math
    import torch
    from ml_dtypes import bfloat16
    from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor, mx_quantize, grouped_mx_quantize
    from ttk.utilities import numpy_float4_e2m1, numpy_float4_e1m2, numpy_float8_e4m3fn, numpy_float8_e5m2, numpy_float8_e8m0

    input_x = context.input_arrays[0].reshape(context.stc_inputs[0])
    group_idx = context.input_arrays[1]
    has_group_idx = False
    if group_idx is not None:
        has_group_idx = True
    # Get attributes
    activate_left = context.other_compilation_params.get("activate_left", False)
    activate_dim = context.other_compilation_params.get("activate_dim", -1)
    swiglu_mode = context.other_compilation_params.get("swiglu_mode", 0)
    clamp_limit = context.other_compilation_params.get("clamp_limit", 7.0)
    glu_alpha = context.other_compilation_params.get("glu_alpha", 1.702)
    glu_bias = context.other_compilation_params.get("glu_bias", 1.0)
    group_mode = context.other_compilation_params.get("group_mode", 0)
    axis = context.other_compilation_params.get("axis", -1)
    dst_type = context.other_compilation_params.get("dst_type", 40)
    round_mode = context.other_compilation_params.get("round_mode", "rint")
    scale_alg = context.other_compilation_params.get("scale_alg", 0)
    max_dtype_value = context.other_compilation_params.get("max_dtype_value", 0.0)
    
    block_size = 32

    # Convert dst_type enum to string
    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]
    axis = axis if axis > 0 else axis + input_x.ndim
    activate_dim = activate_dim if activate_dim > 0 else activate_dim + input_x.ndim

    x_dtype = x.dtype
    if "float16" in str(x_dtype) or "bfloat16" in str(x_dtype):
        x_fp32 = x.astype(np.float32)
    else:
        x_fp32 = x
    
    x_t = numpy_to_torch_tensor(x_fp32)
    swiglu_result_np = torch_to_numpy_tensor(swiglu(x_t, dim=activate_dim, swiglu_mode=swiglu_mode, activate_left=activate_left, clamp_limit=clamp_limit, glu_alpha=glu_alpha, glu_bias=glu_bias))

    # Convert back to original dtype for quantization
    if "float16" in str(x_dtype):
        swiglu_result_np = swiglu_result_np.astype(np.float16, copy=False)
    elif "bfloat16" in str(x_dtype):
        swiglu_result_np = swiglu_result_np.astype(bfloat16, copy=False)

    if has_group_index:
        start = 0
        y_shape = list(input_x.shape)
        y_shape[-1] = y_shape[-1] // 2

        if dst_type_str == "float4_e2m1":
            y = np.zeros(y_shape).astype(numpy_float4_e2m1())
        elif dst_type_str == "float4_e1m2":
            y = np.zeros(y_shape).astype(numpy_float4_e1m2())
        elif  dst_type_str == "float8_e4m3fn":
            y = np.zeros(y_shape).astype(numpy_float8_e4m3fn())
        elif  dst_type_str == "float8_e5m2":
            y = np.zeros(y_shape).astype(numpy_float8_e5m2())

        y = np.nam_to_num(y, nan=0.0)
        scale_shape = y_shape
        scale_shape[-1] = math.ceil(scale_shape[-1] / 64)
        scale_shape.append(2)
        scale = np.zeros(scale_shape).astype(numpy_float8_e8m0())
        scale = np.nam_to_num(scale, nan=0.0)

        for group_value in group_idx:
            scale_part, y_part = mx_quantize(res[start : start + group_value], mx_ele_dtype=dst_type_str, axis=axis,
                                            block_size=block_size, round_mode=round_mode, scale_alg=scale_alg)
            scale_part = scale_part.reshape(*scale_part.shape[:-1], scale_part[-1] // 2, 2)
            scale[start : start + group_value, :, :] = scale_part
            y[start : start + group_value, :] = y_part
            start += group_value
    else:
        # Standard MX quantization
        scale, y = mx_quantize(
            swiglu_result_np,
            mx_ele_dtype=dst_type_str,
            axis=axis,
            block_size=block_size,
            round_mode=round_mode,
            scale_alg=scale_alg
        )
    return y, scale