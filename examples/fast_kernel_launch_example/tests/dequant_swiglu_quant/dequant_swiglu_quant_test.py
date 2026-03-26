#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
"""dequant_swiglu_quant operator: xxxxx. ----- TODO

This module provides PyTorch interface to the AscendC dequant_swiglu_quant kernel.

Usage:
    import ascend_ops
    output = torch.ops.ascend_ops.dequant_swiglu_quant(xxxxx)
"""

import logging
import numpy
import numpy as np
import torch
import torch_npu
import ml_dtypes
import pytest

try:
    import ascend_ops
    _USE_CPP_EXT = True
except ImportError:
    _USE_CPP_EXT = False
    raise RuntimeError("ascend_ops not available. Build with setup.py first.")

def numpy_bfloat16():
    try:
        # noinspection PyUnresolvedReferences
        from ml_dtypes import bfloat16
    except ModuleNotFoundError:
        try:
            # noinspection PyUnresolvedReferences
            import tensorflow
            bfloat16 = tensorflow.bfloat16.as_numpy_dtype
        except ModuleNotFoundError:
            raise RuntimeError("ml-dtypes or tensorflow is needed to support bfloat16 dtype!!! "
                               "Please install with `pip3 install ml-dtypes` "
                               "or `pip3 install tensorflow`")
    return bfloat16

def torch_to_numpy_tensor(torch_tensor) -> numpy.ndarray:
    if torch_tensor is None:
        return None
    if not isinstance(torch_tensor, torch.Tensor):
        raise RuntimeError(f"Only support torch.Tensor. "
                           f"But got {type(torch_tensor)}")
    torch_dtype = torch_tensor.dtype
    torch_dtype_str = str(torch_dtype)
    if torch_dtype == torch.bfloat16:
        t_int16 = torch_tensor.view(torch.int16)
        np_int16 = t_int16.numpy()
        return np_int16.view(dtype=numpy_bfloat16())
    elif "complex32" in torch_dtype_str:
        t_fp16 = torch_tensor.view(torch.float16)
        return t_fp16.numpy()
    elif "float8" in torch_dtype_str:
        np_dtype = eval(f"numpy_{torch_dtype_str.split('.')[-1]}()")
        np_uint8 = torch_tensor.view(torch.uint8).numpy()
        return np_uint8.view(np_dtype)
    else:
        return torch_tensor.numpy()

# 量化参数
MAX_VALUE_WITH_INT8 = 127
MIN_VALUE_WITH_INT8 = -128
MAX_VALUE_WITH_FLOAT8E5M2 = 57344
MAX_VALUE_WITH_FLOAT8E4M3 = 448
MAX_VALUE_WITH_FLOAT4E2M1 = 6
MAX_VALUE_WITH_FLOAT4E1M2 = 1.75

# 输入类型白名单
WHITE_DTYPE_X = ["int32", "float16", "bf16", "bfloat16"]
WHITE_DTYPE_WEIGHT_SCALE = ["float32"]
WHITE_DTYPE_ACTIVATION_SCALE = ["float32"]
WHITE_DTYPE_BIAS = ["int32", "float16", "bfloat16", "float32"]
WHITE_DTYPE_QUANT_SCALE = ["float32"]
WHITE_DTYPE_QUANT_OFFSET = ["float32"]
WHITE_DTYPE_GROUP_INDEX = ["int64"]
WHITE_DTYPE_ACTIVATE_LEFT = ["bool"]
WHITE_DTYPE_QUANT_MODE = ["string"]
WHITE_DTYPE_Y = ["int8", "float8", "float4"]
WHITE_DTYPE_SCALE = ["float32"]
WHITE_DTYPE_DST_TYPE = ["int32"]
WHITE_DTYPE_ROUND_MODE = ["string"]
WHITE_DTYPE_ACTIVATE_DIM = ["int32"]

QUANT_MODE_LIST = ["dynamic"]
ROUND_MODE_LIST = [0, 1, 2, 3, 4]
ROUND_MODE_MAP = {"rint": np.rint, "round": np.round, "floor": np.floor, "ceil": np.ceil, "trunc": np.trunc}

FP4X2_E1M2_MAP = {
    "0000": 0.0,
    "0001": 0.125,
    "0010": 0.25,
    "0011": 0.375,
    "0100": 1.0,
    "0101": 1.25,
    "0110": 1.5,
    "0111": 1.75,
    "1000": -0.0,
    "1001": -0.125,
    "1010": -0.25,
    "1011": -0.375,
    "1100": -1.0,
    "1101": -1.25,
    "1110": -1.5,
    "1111": -1.75,
}

FP4X2_E2M1_MAP = {
    "0000": 0.0,
    "0001": 0.0625,
    "0010": 1.0,
    "0011": 1.5,
    "0100": 2.0,
    "0101": 3.0,
    "0110": 4.0,
    "0111": 6.0,
    "1000": -0.0,
    "1001": -0.0625,
    "1010": -1.0,
    "1011": -1.5,
    "1100": -2.0,
    "1101": -3.0,
    "1110": -4.0,
    "1111": -6.0,
}

def numpy_float8_e5m2():
    try:
        # noinspection PyUnresolvedReferences
        from ml_dtypes import float8_e5m2
        return float8_e5m2
    except ModuleNotFoundError:
        raise RuntimeError("ml_dtypes is needed to support float8_e5m2 dtype!!! "
                           "Please install with `pip3 install ml-dtypes`")


def numpy_float8_e4m3fn():
    try:
        # noinspection PyUnresolvedReferences
        from ml_dtypes import float8_e4m3fn
        return float8_e4m3fn
    except ModuleNotFoundError:
        raise RuntimeError("ml_dtypes is needed to support float8_e4m3fn dtype!!! "
                           "Please install with `pip3 install ml-dtypes`")


def numpy_float8_e8m0():
    try:
        # noinspection PyUnresolvedReferences
        from en_dtypes import float8_e8m0
        return float8_e8m0
    except ModuleNotFoundError:
        raise RuntimeError("en_dtypes is needed to support float8_e8m0 dtype!!! "
                           "Please install with `pip3 install en-dtypes`")


def numpy_float4_e2m1():
    try:
        # noinspection PyUnresolvedReferences
        from en_dtypes import float4_e2m1
        return float4_e2m1
    except ModuleNotFoundError:
        raise RuntimeError("en_dtypes is needed to support float4_e2m1 dtype!!! "
                           "Please install with `pip3 install en-dtypes`")


def numpy_float4_e1m2():
    try:
        # noinspection PyUnresolvedReferences
        from en_dtypes import float4_e1m2
        return float4_e1m2
    except ModuleNotFoundError:
        raise RuntimeError("en_dtypes is needed to support float4_e1m2 dtype!!! "
                           "Please install with `pip3 install en-dtypes`")

def numpy_hifloat4():
    try:
        # noinspection PyUnresolvedReferences
        from en_dtypes import float4_e1m2
        return float4_e1m2
    except ModuleNotFoundError:
        raise RuntimeError("en_dtypes is needed to support hifloat4 dtype!!! "
                           "Please install with `pip3 install en-dtypes`")

def bf162fp4(x, dtypemod, mod):
    if x == 0:
        return np.uint8(0)
    f = 1
    x = bin(x.view(np.uint16))
    # x = bin(x)
    real_bin = x.split("b")[1]
    if len(real_bin) <= 15:
        f = 0
        count = 15 - len(real_bin)
        real_bin = '0' * count + real_bin
    else:
        real_bin = real_bin[1:]
    exp_part = real_bin[:8]
    flag_part = real_bin[8:]
    e = int(exp_part[0]) * 128 + int(exp_part[1]) * 64 + int(exp_part[2]) * 32 + int(exp_part[3]) * 16 + int(
        exp_part[4]) * 8 + int(exp_part[5]) * 4 + int(exp_part[6]) * 2 + int(exp_part[7]) * 1 - 127

    if dtypemod == 2:
        if e > 0:
            flag_part = '1' + flag_part
        else:
            flag_part = -e * '0' + '1' + flag_part
        real = flag_part[:3]
        flag = flag_part[3:]
        if mod == "CAST_RINT":
            if '1' in flag[1:]:
                if flag[0] == '0':
                    real = real
                elif real[2] == '0':
                    real = real[:-1] + '1'
                elif real[1] == '0':
                    real = real[:-2] + '10'
                elif real[0] == '0':
                    real = '100'
                else:
                    real = '111'
            else:
                if flag[0] == '1':
                    if real[2] == '1':
                        if real[1] == '0':
                            real = real[:-2] + '10'
                        else:
                            if real[0] == '0':
                                real = '100'
                            else:
                                real = '111'
            real = '0b' + '0' * 4 + str(f) + real
        elif mod == "CAST_FLOOR":
            if f == 0:
                real = real
            else:
                if '1' in flag:
                    if real[2] == '0':
                        real = real[:-1] + '1'
                    elif real[1] == '0':
                        real = real[:-2] + '10'
                    elif real[0] == '0':
                        real = '100'
                    else:
                        real = '111'
            real = '0b' + '0' * 4 + str(f) + real
        elif mod == "CAST_CEIL":
            if f == 1:
                real = real
            else:
                if '1' in flag:
                    if real[2] == '0':
                        real = real[:-1] + '1'
                    elif real[1] == '0':
                        real = real[:-2] + '10'
                    elif real[0] == '0':
                        real = '100'
                    else:
                        real = '111'
            real = '0b' + '0' * 4 + str(f) + real
        elif mod == "CAST_ROUND":
            if flag[0] == '0':
                real = real
            elif real[2] == '0':
                real = real[:-1] + '1'
            elif real[1] == '0':
                real = real[:-2] + '10'
            elif real[0] == '0':
                real = '100'
            else:
                real = '111'
            real = '0b' + '0' * 4 + str(f) + real
        elif mod == "CAST_TRUNC":
            real = '0b' + '0' * 4 + str(f) + real
    else:
        if e > 1:
            flag_part = '11' + flag_part
        elif e == 1:
            flag_part = '10' + flag_part
        else:
            flag_part = -e * '0' + '01' + flag_part
        real = flag_part[:3]
        flag = flag_part[3:]
        if mod == "CAST_RINT":
            if '1' in flag[1:]:
                if flag[0] == '0':
                    real = real
                elif real[2] == '0':
                    real = real[:-1] + '1'
                elif real[1] == '0':
                    real = real[:-2] + '10'
                elif real[0] == '0':
                    real = '100'
                else:
                    real = '111'
            else:
                if flag[0] == '1':
                    if real[2] == '1':
                        if real[1] == '0':
                            real = real[:-2] + '10'
                        else:
                            if real[0] == '0':
                                real = '100'
                            else:
                                real = '111'
            real = '0b' + '0' * 4 + str(f) + real
        elif mod == "CAST_FLOOR":
            if f == 0:
                real = real
            else:
                if '1' in flag:
                    if real[2] == '0':
                        real = real[:-1] + '1'
                    elif real[1] == '0':
                        real = real[:-2] + '10'
                    elif real[0] == '0':
                        real = '100'
                    else:
                        real = '111'
            real = '0b' + '0' * 4 + str(f) + real
        elif mod == "CAST_CEIL":
            if f == 1:
                real = real
            else:
                if '1' in flag:
                    if real[2] == '0':
                        real = real[:-1] + '1'
                    elif real[1] == '0':
                        real = real[:-2] + '10'
                    elif real[0] == '0':
                        real = '100'
                    else:
                        real = '111'
            real = '0b' + '0' * 4 + str(f) + real
        elif mod == "CAST_ROUND":
            if flag[0] == '0':
                real = real
            elif real[2] == '0':
                real = real[:-1] + '1'
            elif real[1] == '0':
                real = real[:-2] + '10'
            elif real[0] == '0':
                real = '100'
            else:
                real = '111'
            real = '0b' + '0' * 4 + str(f) + real
        elif mod == "CAST_TRUNC":
            real = '0b' + '0' * 4 + str(f) + real
    real1 = int(real, 2)
    real1 = np.uint8(real1)
    return real1, real


def cast(c, dtype):
    if dtype == 'float16':
        c = np.array(c).astype(np.float16)
    elif dtype == 'float32':
        c = np.array(c).astype(np.float32)
    elif dtype == 'int32':
        c = np.array(c).astype(np.int32)
    elif dtype == 'uint32':
        c = np.array(c).astype(np.uint32)
    elif dtype == 'int16':
        c = np.array(c).astype(np.int16)
    elif dtype == 'uint16':
        c = np.array(c).astype(np.uint16)
    elif dtype == 'int8':
        c = np.array(c).astype(np.int8)
    elif dtype == 'uint8':
        c = np.array(c).astype(np.uint8)
    elif dtype == 'int64':
        c = np.array(c).astype(np.int64)
    elif dtype == 'uint64':
        c = np.array(c).astype(np.uint64)
    return c


def transform_bfloat16_2_fp4(input_datas, dtypemod):
    raw_shape = input_datas.shape
    input_datas = input_datas.astype(bfloat16).reshape(-1)

    s = [0] * len(input_datas)
    ss = [""] * len(input_datas)
    # s = cast(s, "float32")
    dtypemod = 2
    mod = "CAST_RINT"
    input_datas[-1] = 0.148438

    for i in range(len(input_datas)):
        if dtypemod == 2:  # fp4_e1m2
            if input_datas[i] > 1.75:
                s[i] = 1.75
                ss[i] = "0b00000111"
            elif input_datas[i] < -1.75:
                s[i] = -1.75
                ss[i] = "'0b00001111'"
            elif input_datas[i] == np.nan:
                s[i] = 0
                ss[i] = "0b00000000"
            else:
                bb = bf162fp4(input_datas[i], dtypemod, mod)
                s[i], ss[i] = bb[0], bb[1]
        elif dtypemod == 3:  # fp4_e2m1
            if input_datas[i] > 6:
                s[i] = 6
                ss[i] = "0b00000111"
            elif input_datas[i] < -6:
                s[i] = -6
                ss[i] = "0b00001111"
            elif input_datas[i] == np.nan:
                s[i] = 0
                ss[i] = "0b00000000"
            else:
                bb = bf162fp4(input_datas[i], dtypemod, mod)
                s[i], ss[i] = bb[0], bb[1]

    res_fp4 = []
    for binary in ss:
        if dtypemod == 2:  # fp4_e1m2
            res_fp4.append(FP4X2_E1M2_MAP[binary[-4:]])
        if dtypemod == 3:
            res_fp4.append(FP4X2_E2M1_MAP[binary[-4:]])

    res = np.array(res_fp4).astype(bfloat16).reshape(raw_shape)

    return res, ss


def check_params(params, name, default_value, white_list, optional="aaa"):
    """
    功能实现：校验输入参数是否为空，数据类型是否满足要求
    :param white_list:
    :param params:
    :param optional:
    :param name:
    :param default_value:
    :return:
    """

    input_param = params.get(name, default_value)
    print(name, "**********", input_param)
    if input_param == default_value or input_param is None:
        return False if optional == "required" else True

    if not isinstance(input_param, np.ndarray):
        print(f"输入{name}不是一个numpy.ndarray，请检查！")
        return False

    data_type = str(input_param.dtype)
    if data_type not in white_list:
        print(f"输入{name}的数据类型不满足要求，支持的数据类型为：{white_list}，当前的数据类型为：{data_type}")
        return False

    return True


def check_x(params):
    """
    功能实现：x的相关约束
    :param params:
    :return:
    """
    x = params.get("x")
    x_type = str(x.dtype)

    if x_type in ["float16", "bfloat16"]:
        if params.get("activation_scale") is not None or params.get("weight_scale") is not None or params.get(
                "bias") is not None:
            print(f"当输入x的数据类型为：{x_type}时，不允许输入：activation_scale，weight_scale，bias！")
            return False
    if x_type == "int32":
        if params.get("weight_scale") is None:
            print(f"当输入x的数据类型为：{x_type}时，weight_scale必须输入！")
            return False
    # 校验x的shape
    activate_dim = params.get("activate_dim")
    if activate_dim is not None:
        x_shape = x.shape
        if abs(activate_dim) > len(x_shape):
            print(f"activate_dim的维度已经超过了x的维度，无法在swishGlu的时候进行切分")
            return False

        split_dim = x_shape[activate_dim]
        if split_dim % 2 != 0:
            print(f"activate_dim对应的轴不是偶数，无法进行切分！")
            return False

    return True


def check_weight_scale(params):
    """
    功能实现：weight_scale的相关约束
    :param params:
    :return:
    """
    weight_scale = params.get("weight_scale")

    if weight_scale is None:
        return True

    weight_scale_dim = weight_scale.ndim
    weight_scale_shape = weight_scale.shape

    if weight_scale_dim > 2:
        print(f"weight_scale的维度应该 ≤ 2，请检查！")
        return False

    activate_dim = params.get("activate_dim")
    if activate_dim is not None:
        if activate_dim != -1:
            x = params.get("x")
            x_shape = x.shape
            if weight_scale_dim == 1:
                if weight_scale_shape[0] != x_shape[-1]:
                    print(f"weight_scale的shape：{weight_scale_shape} 与输入x的shape：{x_shape} 不满足计算要求！")
                    return False
            elif weight_scale_dim == 2:
                if weight_scale_shape[0] != 1:
                    print(f"weight_scale_dim = 2时，weight_scale的shape：{weight_scale_shape}，第一维的shape应该为：1")
                    return False
            else:
                pass

    return True


def check_input_params(params):
    """
    功能实现：tiling校验，判断输入参数是否合法，是否满足约束
    :param params:
    :return:
    """

    safe_index = True

    # 校验输入参数x
    x_name = "x"
    x_default_value = "xxx"
    x_optional = "required"
    safe_index = check_params(params, x_name, x_default_value, WHITE_DTYPE_X, x_optional)
    if not safe_index:
        print(f"输入参数x基础校验失败！！！")
        return safe_index
    safe_index = check_x(params)
    if not safe_index:
        print(f"输入参数x约束校验失败！！！")
        return safe_index

    # 校验输入参数weight_scale
    weight_scale_name = "weight_scale"
    weight_scale_default_value = "xxx"
    weight_scale_optional = "xxx"
    safe_index = check_params(params, weight_scale_name, weight_scale_default_value, WHITE_DTYPE_WEIGHT_SCALE,
                              weight_scale_optional)
    if not safe_index:
        print(f"输入参数weight_scale基础校验失败！！！")
        return safe_index
    safe_index = check_weight_scale(params)
    if not safe_index:
        print(f"输入参数weight_scale约束校验失败")
        return safe_index

    return safe_index


class DequantSwigluQuant:
    def __init__(self, params: dict):
        self.params = params
        self.x = params.get("x")
        self.x_dtype = str(self.x.dtype) if self.x is not None else ""
        self.raw_x_shape = self.x.shape if self.x is not None else []
        self.activation_scale = params.get("activation_scale")
        self.weight_scale = params.get("weight_scale")
        self.quant_scale = params.get("quant_scale")
        self.bias = params.get("bias")
        self.bias_type = str(self.bias.dtype) if self.bias is not None else ""
        self.quant_offset = params.get("quant_offset")
        self.group_indexs = params.get("group_index")
        self.group_indexs_two = []
        if self.group_indexs is not None:
            self.group_indexs_two = np.arange(self.group_indexs.shape[0])
        self.activate_left = params.get("activate_left", False)
        self.quant_mode = params.get("quant_mode", "dynamic")
        self.activate_dim = params.get("activate_dim", -1)
        self.swiglu_mode = params.get("swiglu_mode", 0)
        self.clamp_limit = params.get("clamp_limit", 7.0)
        self.glu_alpha = params.get("glu_alpha", 1.702)
        self.glu_bias = params.get("glu_bias", 1.0)
        if params.get("activate_dim", -1) < 0:
            self.activate_dim = self.activate_dim + len(self.raw_x_shape)
        self.dst_type = params.get("dst_type", 2)
        self.round_mode = params.get("round_mode", "rint")

    def transform_input(self, x):
        """
        功能实现：对输入x进行reshape
        :param x:
        :return:
        """
        import torch
        if isinstance(x, np.ndarray):
            # 首先判断输入x的维度是不是大于等于两维,如果大于等于两维的话，都降维到两维
            if len(x.shape) >= 2:
                xx = torch.from_numpy(x.reshape(-1, x.shape[-1]))
                # self.x = x
        elif isinstance(x, torch.Tensor):
            xx = torch.reshape(x, (-1, x.shape[-1]))

        return xx

    def transform_activate_scale(self, activation_scale):
        import torch
        """
        功能实现：对输入activate_scale进行形状转换
        :return:
        """
        if activation_scale is not None and len(activation_scale.shape) >= 1:
            activation_scale = activation_scale.reshape(-1, 1)

        return torch.from_numpy(activation_scale) if activation_scale is not None else None

    def get_max_num(self):
        """
        功能实现：获取clamp时的最大值参数
        :return:
        """
        if self.dst_type == 2:
            return MAX_VALUE_WITH_INT8
        if self.dst_type == 35:
            return MAX_VALUE_WITH_FLOAT8E5M2
        if self.dst_type == 36:
            return MAX_VALUE_WITH_FLOAT8E4M3
        if self.dst_type == 40:
            return MAX_VALUE_WITH_FLOAT4E2M1
        if self.dst_type == 41:
            return MAX_VALUE_WITH_FLOAT4E1M2
        if self.dst_type == 34:
            return 32768

    def dequant(self, x_part, bias_part, weight_scale_part, activation_scale_part=None):
        """
        功能实现：实现反量化操作
        :param x_part:
        :param weight_scale_part:
        :param activation_scale_part:
        :return:
        """
        import torch
        # 首先判断输入x的数据类型
        # x:int32 bias:int32 则直接先进行相加，再做反量化
        if self.x_dtype == "int32":
            if self.bias_type == "int32" and bias_part is not None:
                x_part = x_part + bias_part
            # x_part cast -> float
            x_part = x_part.to(torch.float32)

            # 进行反量化操作
            if activation_scale_part is not None:
                x_part = x_part * weight_scale_part
                x_part = x_part * activation_scale_part
            else:
                if weight_scale_part is not None:
                    x_part = x_part * weight_scale_part

            if self.bias_type != "int32" and self.bias_type != "" and bias_part is not None:
                x_part = x_part + bias_part.to(torch.float32)
        else:
            # x不是int32类型，不用进行反量化，直接cast -> float
            x_part = x_part.to("float32")

        return x_part

    def dynamic_quant(self, y, group_index):
        """
        功能实现：对x进行动态量化
        :param y:
        :param group_index:
        :return:
        """
        import torch
        # 首先判断是否静态量化，静态量化只需要增加quant_offset
        if self.quant_mode == "static":
            if self.quant_scale is not None:
                if self.quant_scale.shape[-1] == 1:
                    if self.quant_scale.shape[0] * self.quant_scale.shape[1] == 1:
                        # 判断quant_scale:[1]
                        y = torch.mul(y, self.quant_scale.to(torch.float32))
                    else:
                        y = torch.mul(y, self.quant_scale[group_index].to(torch.float32))
                else:
                    y = torch.div(y, self.quant_scale[group_index].to(torch.float32))
            if self.quant_offset is not None:
                if self.quant_offset.shape[-1] == 1:
                    if self.quant_offset.shape[0] * self.quant_offset.shape[1] == 1:
                        # 判断quant_scale:[1]
                        y = torch.add(y, self.quant_offset.to(torch.float32))
                    else:
                        y = torch.add(y, self.quant_offset[group_index].to(torch.float32)) 

                else:
                    y = torch.add(y, self.quant_offset[group_index].to(torch.float32))
            dynamic_scale = None
        else:
            # 首先判断有没有动态量化系数
            if self.quant_scale is not None and self.activate_dim == (len(self.raw_x_shape) - 1):
                y = torch.mul(y, self.quant_scale[group_index].to(torch.float32))
            # activate_dim != 尾轴 时，不需要group_index
            if self.quant_scale is not None and self.activate_dim != (len(self.raw_x_shape) - 1):
                y = torch.mul(y, self.quant_scale.to(torch.float32))

            # 首先求y的绝对值，以防负数最大值没有被考虑到
            abs = torch.abs(y)
            # 然后求每个group中的最大值
            max_values = torch.amax(abs, dim=-1)
            # 动态量化参数
            max_value = self.get_max_num()
            dynamic_scale = max_values / max_value
            # 进行动态量化，因为除以dynamic_scale，等价于乘以 MAX_VALUE_WITH_INT8 / max_values
            max_values = max_value / max_values
            y = y * max_values.unsqueeze(1)

        return y, dynamic_scale

    def dynamic_quant_last_dim(self, y, group_index):
        """
        功能实现：对x进行动态量化
        :param y:
        :param group_index:
        :return:
        """
        import torch
        # 首先判断是否静态量化，静态量化只需要增加quant_offset
        if self.quant_mode == "static":
            y = y + self.quant_offset.to(torch.float32)
            dynamic_scale = None
            raise RuntimeError("Something bad happened")
        else:
            # 首先判断有没有动态量化系数
            if self.quant_scale is not None and self.activate_dim == (len(self.raw_x_shape) - 1):
                # y = y * self.quant_scale[group_index].to(torch.float32)
                y = torch.mul(y, self.quant_scale[group_index].to(torch.float32))
            # activate_dim != 尾轴 时，不需要group_index
            if self.quant_scale is not None and self.activate_dim != (len(self.raw_x_shape) - 1):
                y = torch.mul(y, self.quant_scale.to(torch.float32))

            # 首先求y的绝对值，以防负数最大值没有被考虑到
            abs = torch.abs(y)
            # 然后求每个group中的最大值
            max_values = torch.amax(abs, dim=-1, keepdim=True)
            # 动态量化参数
            max_value = self.get_max_num()
            dynamic_scale = max_values / max_value
            # 进行动态量化，因为除以dynamic_scale，等价于乘以 MAX_VALUE_WITH_INT8 / max_values
            max_values = max_value / max_values
            y = y * max_values

        return y, dynamic_scale

    def transform_group_indexs(self, x):
        """
        功能实现：对group_index进行转换处理
        :param x:
        :param group_index:
        :return:
        """

        if self.group_indexs is None:
            self.group_indexs = np.array([x.shape[0]])
            self.group_indexs_two =  np.array([0])
        else:
            if len(self.group_indexs.shape) == 2:
                self.group_indexs_two =  self.group_indexs[:, 0]
                self.group_indexs = self.group_indexs[:, -1].reshape(-1)
                
    def transform_quant_offset(self, quant_offset):
        """
        功能实现：对quant_offset进行转换处理
        :param quant_offset:
        :return:
        """
        import torch
        if self.quant_offset is not None:
            if self.quant_offset.ndim == 1:
                if self.group_indexs is not None:
                    self.quant_offset = self.quant_offset.reshape(-1, 1)
                else:
                    self.quant_offset = self.quant_offset.reshape(1, -1)

            self.quant_offset = torch.from_numpy(self.quant_offset)

    def transform_quant_scale(self):
        """
        :return:
        """
        import torch
        if self.quant_scale is not None:
            if self.quant_scale.ndim == 1:
                if self.group_indexs is not None:
                    self.quant_scale = self.quant_scale.reshape(-1, 1)  # [G, 1]
                else:
                    self.quant_scale = self.quant_scale.reshape(1, -1)  # [1, H]

            self.quant_scale = torch.from_numpy(self.quant_scale)

    def transform_params(self):
        """
        功能实现：对输入参数进行转换
        :return:
        """
        import torch
        # 将weight_scale转换成tensor
        if self.weight_scale is not None:
            if self.weight_scale.ndim == 1:
                self.weight_scale = self.weight_scale.reshape(1, self.weight_scale.shape[0])
            elif self.weight_scale.ndim == 2 and self.weight_scale.shape[-1] == 1:
                self.weight_scale = self.weight_scale.reshape(1, self.weight_scale.shape[0])
            self.weight_scale = torch.from_numpy(self.weight_scale) if self.weight_scale is not None else None
        # 将group_indexs转换成tensor
        self.group_indexs = torch.from_numpy(self.group_indexs) if self.group_indexs is not None else None
        # 将activate_scale转换成tensor
        self.activation_scale = self.transform_activate_scale(self.activation_scale)
        # 将bias转换成tensor
        if self.bias is None:
            self.bias = None
        else:
            if "bfloat" in str(self.bias.dtype):
                self.bias = torch.from_numpy(self.bias.astype(np.float32))
            else:
                self.bias = torch.from_numpy(self.bias)
            if self.bias.ndim == 1:
                self.bias = self.bias.reshape(1, -1)

        # # 转换一下group_index
        # self.transform_group_indexs(x)
        # 转换一下quant_offset
        self.transform_quant_offset(self.quant_offset)
        # 转换一下quant_scale
        self.transform_quant_scale()

    def dsq_int_with_activate_dim(self, x, off_set, res_y, res_scale):
        """
        功能实现：
        :param x:
        :param off_set:
        :param res_y:
        :param res_scale:
        :return:
        """
        import torch
        # activate_dim = -1，则直接合轴到2维，然后在-1轴上面进行切分，处理，计算
        if self.activate_dim == (len(self.raw_x_shape) - 1):
            # 对x进行合轴，变成2维的tensor
            x = self.transform_input(x)
            # 如果没有指定group_index，则全部进行反量化操作
            self.transform_group_indexs(x)
            for index in range(self.group_indexs.shape[0]):
                index1 = self.group_indexs_two[index]
                group_index = self.group_indexs[index]
                if group_index <= 0:
                    continue
      
                # 先不对x_part进行数据类型转换，在反量化中进行cast -> float32
                x_part = x[off_set: off_set + group_index]
                weight_scale_part = self.weight_scale[index1].to(
                    torch.float32) if self.weight_scale is not None else None
                activation_scale_part = self.activation_scale[off_set: off_set + group_index].to(
                    torch.float32) if self.activation_scale is not None else None

                bias_part = None
                if self.bias is not None:
                    bias_part = self.bias[index1]
                # 反量化操作
                x_part = self.dequant(x_part, bias_part, weight_scale_part, activation_scale_part)

                if self.swiglu_mode == 1:
                    # 变体swiglu根据奇偶分块
                    self_tensor = x_part[..., ::2]
                    other = x_part[..., 1::2]
                else:
                    # 切分为两块，然后进行swishGlu操作，根据activate_dim进行切分，此时的activate_dim = -1
                    # 判断是激活左块还是右块
                    out = torch.chunk(x_part, 2, dim=-1)
                    if self.activate_left:
                        self_tensor = out[0]
                        other = out[1]
                    else:
                        self_tensor = out[1]
                        other = out[0]

                # 开始进行swishGlu操作
                if self.swiglu_mode == 1:
                    self_tensor = self_tensor.clamp(min=None, max=self.clamp_limit)
                    other = other.clamp(min=-self.clamp_limit, max=self.clamp_limit)
                    self_tensor = self_tensor * torch.sigmoid(self.glu_alpha * self_tensor)
                    y1 = self_tensor * (other + self.glu_bias)
                else:
                    y1 = torch.nn.functional.silu(self_tensor) * other

                # 开始进行量化操作
                y, y_scale = self.dynamic_quant(y1, index1)
                if self.quant_mode == "dynamic":
                    # 将y的输出最大最小值进行限制
                    if self.dst_type == 2:
                        y = torch.clamp(y, min=MIN_VALUE_WITH_INT8, max=MAX_VALUE_WITH_INT8)
                    else:
                        y = torch.clamp(y, min=self.get_max_num() * -1, max=self.get_max_num())
                else:
                    if self.dst_type == 2:
                        y = torch.clamp(y, min=MIN_VALUE_WITH_INT8, max=MAX_VALUE_WITH_INT8)
                    else:
                        pass
                # 对y进行四舍五入操作
                # y = torch.round(y)

                # 将结果赋值到输出res_y中
                res_y[off_set: (off_set + group_index)] = y
                # 将动态量化参数复制到res_scale中
                if y_scale is not None:
                    res_scale[off_set: (off_set + group_index)] = y_scale
                # off_set计数增加
                off_set += group_index
        else:
            # activate_dim != -1，不需要group_index，反量化正常计算，swishGlu时要根据指定activate_dim进行切分:
            # 样例：X:[BS, 2N, 2H], activate_dim = -2, 则切分为:[BS, N, 2H], [BS, N, 2H], 然后统一reshape为：2 * [BS*N*2, H], 然后再进行swishGlu
            # 首先确保activate_dim
            if abs(self.activate_dim) <= len(x.shape):
                if x.shape[self.activate_dim] % 2 == 0:
                    # 对x进行合轴，变成2维的tensor
                    x = self.transform_input(x)
                    # 记录一下按照-1轴合轴之后，第一维的shape
                    raw_x_dim1 = x.shape[0]
                    # 首先进行反量化操作，全部都进行反量化，不使用group_index
                    weight_scale = self.weight_scale.to(torch.float32) if self.weight_scale is not None else None
                    activation_scale = self.activation_scale.to(
                        torch.float32) if self.activation_scale is not None else None

                    # 反量化操作
                    x = self.dequant(x, self.bias, weight_scale, activation_scale)
                    # 重新reshape到原x的shape，方便后续进行按照activate_dim切分
                    x2 = torch.reshape(x, self.raw_x_shape)

                    # 按照指定activate_dim进行切分
                    if self.activate_left:
                        x_left, x_right = torch.chunk(x2, 2, dim=self.activate_dim)
                    else:
                        x_right, x_left = torch.chunk(x2, 2, dim=self.activate_dim)

                    # 开始进行swishGlu操作
                    y = torch.nn.functional.silu(x_left) * x_right
                    # 开始进行量化操作
                    y, y_scale = self.dynamic_quant_last_dim(y, raw_x_dim1)
                    # 将y的输出最大最小值进行限制
                    if self.dst_type == 2:
                        y = torch.clamp(y, min=MIN_VALUE_WITH_INT8, max=MAX_VALUE_WITH_INT8)
                    else:
                        y = torch.clamp(y, min=self.get_max_num() * -1, max=self.get_max_num())
                    # 对y进行四舍五入操作
                    # y = torch.round(y)

                    # 将结果赋值到输出res_y中，没有group_index，直接赋值
                    res_y = y
                    # 将动态量化参数复制到res_scale中，没有group_index，直接赋值
                    res_scale = y_scale

        return res_y, res_scale

    def dsq_half_bf16_with_activate_dim(self, x, off_set, res_y, res_scale):
        """
        功能实现：输入x：float16、bfloat16
        :param x:
        :param off_set:
        :param res_y:
        :param res_scale:
        :return:
        """
        import torch
       
        # activate_dim = -1，则直接合轴到2维，然后在-1轴上面进行切分，处理，计算
        if self.activate_dim == (len(self.raw_x_shape) - 1):
            # 对x进行合轴，变成2维的tensor
            x = self.transform_input(x)
            # 如果没有指定group_index，则全部进行反量化操作
            self.transform_group_indexs(x)

            for index in range(self.group_indexs.shape[0]):
                index1 = self.group_indexs_two[index]
                group_index = self.group_indexs[index]
                if group_index <= 0:
                    continue
    
                # 不用进行反量化，直接cast -> float32
                x_part = x[off_set: off_set + group_index].to(torch.float32)

                if self.swiglu_mode == 1:
                    # 变体swiglu根据奇偶分块
                    self_tensor = x_part[..., ::2]
                    other = x_part[..., 1::2]
                else:
                    # 切分为两块，然后进行swishGlu操作，根据activate_dim进行切分，此时的activate_dim = -1
                    # 判断是激活左块还是右块
                    out = torch.chunk(x_part, 2, dim=-1)
                    if self.activate_left:
                        self_tensor = out[0]
                        other = out[1]
                    else:
                        self_tensor = out[1]
                        other = out[0]

                # 开始进行swishGlu操作
                if self.swiglu_mode == 1:
                    self_tensor = self_tensor.clamp(min=None, max=self.clamp_limit)
                    other = other.clamp(min=-self.clamp_limit, max=self.clamp_limit)
                    self_tensor = self_tensor * torch.sigmoid(self.glu_alpha * self_tensor)
                    y1 = self_tensor * (other + self.glu_bias)
                else:
                    y1 = torch.nn.functional.silu(self_tensor) * other


                # 开始进行量化操作
                y, y_scale = self.dynamic_quant(y1, index1)
                # 将y的输出最大最小值进行限制
                if self.quant_mode == "dynamic":
                    if self.dst_type == 2:
                        y = torch.clamp(y, min=MIN_VALUE_WITH_INT8, max=MAX_VALUE_WITH_INT8)
                    else:
                        y = torch.clamp(y, min=self.get_max_num() * -1, max=self.get_max_num())
                else:
                    if self.dst_type == 2:
                        y = torch.clamp(y, min=MIN_VALUE_WITH_INT8, max=MAX_VALUE_WITH_INT8)
                    else:
                        pass
                # 对y进行四舍五入操作
                # y = torch.round(y)

                # 将结果赋值到输出res_y中
                res_y[off_set: off_set + group_index] = y
                # 将动态量化参数复制到res_scale中
                if y_scale is not None:
                    res_scale[off_set: off_set + group_index] = y_scale
                # off_set计数增加
                off_set += group_index
        else:
            # activate_dim != -1，不需要group_index，不需要反量化，直接cast，swishGlu时要根据指定activate_dim进行切分:
            # 样例：X:[BS, 2N, 2H], activate_dim = -2, 则切分为:[BS, N, 2H], [BS, N, 2H], 然后统一reshape为：2 * [BS*N*2, H], 然后再进行swishGlu
            # 首先确保activate_dim
            if self.activate_dim <= len(x.shape):
                if x.shape[self.activate_dim] % 2 == 0:
                    # 对x进行合轴，变成2维的tensor
                    x = self.transform_input(x)
                    # 记录一下按照-1轴合轴之后，第一维的shape
                    raw_x_dim1 = x.shape[0]

                    # 重新reshape到原x的shape, 不需要进行反量化，直接cast -> float32
                    x2 = torch.reshape(x, self.raw_x_shape).to(torch.float32)

                    # 按照指定activate_dim进行切分
                    if self.activate_left:
                        x_left, x_right = torch.chunk(x2, 2, dim=self.activate_dim)
                    else:
                        x_right, x_left = torch.chunk(x2, 2, dim=self.activate_dim)

                    # 开始进行swishGlu操作
                    y = torch.nn.functional.silu(x_left) * x_right
                    # 开始进行量化操作
                    y, y_scale = self.dynamic_quant_last_dim(y, raw_x_dim1)
                    # 将y的输出最大最小值进行限制
                    if self.dst_type == 2:
                        y = torch.clamp(y, min=MIN_VALUE_WITH_INT8, max=MAX_VALUE_WITH_INT8)
                    else:
                        y = torch.clamp(y, min=self.get_max_num() * -1, max=self.get_max_num())
                    # 对y进行四舍五入操作
                    # y = torch.round(y)

                    # 将结果赋值到输出res_y中，没有group_index，直接赋值
                    res_y = y
                    # 将动态量化参数复制到res_scale中，没有group_index，直接赋值
                    res_scale = y_scale

        return res_y, res_scale

    def create_output(self, x):
        """
        功能实现：根据activate_dim构建输出y和scale的shape
        :return:
        """
        import torch
        if self.activate_dim == (len(self.raw_x_shape) - 1):
            # 初始化输出y，x按照-1合轴之后：[BS, 2H]， y：[BS, H]
            tmp = torch.ones_like(x, dtype=torch.float32)
            tmp2 = torch.reshape(tmp, (-1, tmp.shape[-1]))
            res_y = torch.ones([tmp2.shape[0], tmp2.shape[1] // 2], dtype=torch.float32)
            # 初始化动态量化参数
            res_scale = torch.ones([tmp2.shape[0]], dtype=torch.float32)
        else:
            x_shape = list(x.shape)
            x_shape[self.activate_dim] = x_shape[self.activate_dim] // 2
            a = x_shape[:-1]
            res_scale = torch.ones(a, dtype=torch.float32)
            res_y = torch.ones(x_shape, dtype=torch.float32)

        return res_y, res_scale

    def transform_fp4(self, input, dst_type_str):
        """
        功能实现：将输出转换为fp4类型
        """
        np_dtype = bfloat16_conversion([dst_type_str])[0]
        tmp1 = input.astype(numpy.float32).astype(numpy_bfloat16())
        tmp2 = tmp1.astype(numpy.float32).astype(np_dtype)

        return tmp2

    def transform_output(self, input):
        """
        功能实现：根据指定的输出数据类型，对计算结果的数据类型进行转换，并支持round模式
        :param input:
        :return:
        """
        import torch
        DST_TYPE_MAP = {2: np.int8} #, 35: numpy_float8_e5m2(), 36: numpy_float8_e4m3fn(),
                        #40: numpy_float4_e2m1(), 41: numpy_float4_e1m2()}
        # 先进行溢出模式处理
        # 如果dst_type = 2, y = int8
        if self.dst_type == 2:
            input = ROUND_MODE_MAP[self.round_mode](input)
            tmp = input.to(torch.int8).numpy()
            return tmp
        elif self.dst_type == 40 or self.dst_type == 41:
            if self.dst_type == 40:
                tmp = self.transform_fp4(input.numpy(), "float4_e2m1")
            elif self.dst_type == 41:
                tmp = self.transform_fp4(input.numpy(), "float4_e1m2")
            # tmp = ROUND_MODE_MAP[self.round_mode](tmp)
            return tmp
        elif self.dst_type == 34:
            tmp = input.numpy().astype(numpy_hifloat8(), copy=False)
            return tmp
        else:
            tmp = input.numpy().astype(DST_TYPE_MAP[self.dst_type])
            return tmp

    def dsq(self, x):
        """
        功能实现：
        :param x:
        :return:
        """
        import torch
        # 将x转换成tensor，先不进行维度转换
        # x = self.transform_input(x)
        # 对bfloat16类型进行转换
        if "bfloat16" in str(x.dtype):
            x = x.astype(np.float32)

        x = torch.from_numpy(x)

        # 构造输出y和scale的参数
        res_y, res_scale = self.create_output(x)

        # 判断校验是否通过
        # if not self.check_index:
        #     return res_y, res_scale

        # 对输入进行转换：np -> tensor
        self.transform_params()

        # 开始对指定的分组进行反量化-slu-量化操作
        off_set = 0
        print("=" * 100)
        print(f"参数初始化完成！")
        print(
            f"x: {self.x_dtype}, bias:{self.bias_type}, activate_left: {self.activate_left}，{type(self.activate_left)}")
        print(
            f"quant_mode: {self.quant_mode}, activate_dim: {self.activate_dim}, dst_type: {self.dst_type}, round_mode: {self.round_mode}")
        print("=" * 100)
        print(f"开始进行计算：")
        # 输入类型为int32时，activate_dim有值，反量化->swishGlu->量化
        if "int32" in self.x_dtype:
            res_y, res_scale = self.dsq_int_with_activate_dim(x, off_set, res_y, res_scale)
            print("=" * 100)
            print(f"计算完成1！")

            return self.transform_output(res_y), res_scale.numpy()
        # 输入类型不为int32时，swishGlu->量化，不需要做反量化操作
        else:
            res_y, res_scale = self.dsq_half_bf16_with_activate_dim(x, off_set, res_y, res_scale)
            print("=" * 100)
            print(f"计算完成2！")
            return self.transform_output(res_y), res_scale.numpy()


def dequant_swiglu_quant_cpu(input_x, input_weight_scale=None, input_activate_scale=None, input_bias=None, input_quant_scale=None, \
    input_quant_offset=None, input_group_index=None, activate_left=False, quant_mode='static', dst_type=2,\
    round_mode="rint", activate_dim=-1, swiglu_mode=0, clamp_limit=7.0, glu_alpha=1.702, glu_bias=1.0):

    input_x = torch_to_numpy_tensor(input_x)
    input_weight_scale = torch_to_numpy_tensor(input_weight_scale)
    input_activate_scale = torch_to_numpy_tensor(input_activate_scale)
    input_bias = torch_to_numpy_tensor(input_bias)
    input_quant_scale = torch_to_numpy_tensor(input_quant_scale)
    input_quant_offset = torch_to_numpy_tensor(input_quant_offset)
    input_group_index = torch_to_numpy_tensor(input_group_index)

    input_activate_dim = activate_dim
    print("*-*" * 200)
    print(
        f"从excel表格中获取到的属性为：quant_mode:{quant_mode}, activate_left:{activate_left}, dst_type:{dst_type}, round_mode:{round_mode}, input_activate_dim:{input_activate_dim}")

    if input_quant_scale is not None and "bfloat16" in str(input_quant_scale.dtype):
        input_quant_scale = input_quant_scale.astype(np.float32)
    if input_quant_offset is not None and "bfloat16" in str(input_quant_offset.dtype):
        input_quant_offset = input_quant_offset.astype(np.float32)

    input_params = {"x": input_x, "activation_scale": input_activate_scale, "weight_scale": input_weight_scale,
                    "quant_scale": input_quant_scale, "quant_offset": input_quant_offset, "group_index": input_group_index,
                    "activate_dim": input_activate_dim, "activate_left": activate_left, "quant_mode": quant_mode,
                    "bias": input_bias, "dst_type": dst_type, "round_mode": round_mode, "swiglu_mode": swiglu_mode, 
                    "clamp_limit": clamp_limit, "glu_alpha": glu_alpha, "glu_bias": glu_bias, }

    model = DequantSwigluQuant(input_params)
    res, max_res = model.dsq(input_x)
    return torch.from_numpy(res), torch.from_numpy(max_res)

def test_dsq_interface_exist():
    """
    Test that the 'ascend_ops.add' operator is present in torch.ops.
    This existence test asserts that the custom operator registered under the
    'ascend_ops' namespace is discoverable from Python via torch.ops.ascend_ops.add.
    It does not exercise operator functionality — only that the Python binding
    and registration are available.
    Rationale:
    The presence of this test guards against a common failure mode where an
    operator is implemented and registered in C++/ATen but is not exposed to
    the Python torch.ops namespace due to mismatches between the PyTorch
    operator schema and the C++ registration signature (argument names, types,
    or overloads). Such schema/signature inconsistencies can cause the
    operator to be hidden or not exported to Python, breaking consumers that
    expect to call torch.ops.ascend_ops.add. This test will fail loudly if the
    binding is missing, prompting investigation into schema/registration issues.
    """
    # This test specifically protects against discrepancies between the
    # PyTorch operator schema and the C++ signature/registration that can
    # prevent the operator from being visible in torch.ops.ascend_ops.
    print(torch.ops.ascend_ops.dequant_swiglu_quant)
    assert hasattr(torch.ops.ascend_ops, "dequant_swiglu_quant"), "The 'dequant_swiglu_quant' operator is not registered in the 'torch.ops.ascend_ops' namespace."


@pytest.mark.skipif(not torch.npu.is_available(), reason="NPU device not found")
def test_dsq_operator():
    logging.basicConfig(level=logging.INFO)
    torch.npu.set_device(0)

    rowLen = 64
    colLen = 512
    x = torch.randn(rowLen, colLen, dtype=torch.float16).npu()
    weight_scale = torch.randn(colLen * 2, dtype=torch.float).npu()
    activation_scale = None
    bias = None
    quant_scale = None #torch.randn(1, dtype=torch.float).npu()
    quant_offset = None
    group_index = None

    activate_left = False
    quant_mode = 0 #"static"
    dst_type = 2 # int8
    round_mode = 0 # "rint"

    out_y_npu, out_scale_npu = torch.ops.ascend_ops.dequant_swiglu_quant(x, weight_scale=weight_scale, activation_scale=activation_scale, 
        bias=bias, quant_scale=quant_scale, quant_offset=quant_offset, group_index=group_index,
        activate_left=activate_left, quant_mode=quant_mode, dst_type=dst_type, round_mode=round_mode,
        activate_dim=-1, swiglu_mode=0, clamp_limit=7.0, glu_alpha=1.702, glu_bias=1.0)

    out_y_cpu, out_scale_cpu = dequant_swiglu_quant_cpu(x.cpu(), weight_scale.cpu(), activation_scale, bias, quant_scale,
        quant_offset, group_index, activate_left=activate_left, quant_mode="static", dst_type=dst_type)

    print(f"InputShape: {x.shape}")
    print(f"out_y_npu shape: {out_y_npu.shape} out_scale_npu shape:{out_scale_npu.shape}")
    print(f"Match out_y result: {torch.allclose(out_y_npu.cpu(), out_y_cpu, atol=1e-5)}")
    if "int32" in str(x.dtype):
        print(f"Match out_scale result: {torch.allclose(out_scale_npu.cpu(), out_scale_cpu, atol=1e-5)}")
    print(f"Max diff: {(out_y_npu.cpu() - out_y_cpu).abs().max().item()}")
