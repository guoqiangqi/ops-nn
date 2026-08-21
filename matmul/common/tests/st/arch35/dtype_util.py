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
"""通用数据类型映射工具类"""

import numpy as np
import en_dtypes
import ml_dtypes


class DTypeMapping:
    """
    数据类型映射基类

    子类通过覆盖 _INT_TO_NP 和 _STR_TO_NP 定义具体映射关系。
    基类提供通用的查找方法，子类无需重复实现。
    """

    _INT_TO_NP = {}
    _STR_TO_NP = {}

    @classmethod
    def int_to_np(cls, value):
        """int → np_dtype，未找到返回 None"""
        return cls._INT_TO_NP.get(value)

    @classmethod
    def str_to_np(cls, dtype_str):
        """str → np_dtype，未找到返回 None"""
        return cls._STR_TO_NP.get(dtype_str)


class AclDTypeMapping(DTypeMapping):
    """
    CANN aclDataType → numpy dtype 映射

    来源: acl_base_rt.h
    """

    _INT_TO_NP = {
        0: np.float32,  # ACL_FLOAT
        1: np.float16,  # ACL_FLOAT16
        2: np.int8,  # ACL_INT8
        3: np.int32,  # ACL_INT32
        4: np.uint8,  # ACL_UINT8
        6: np.int16,  # ACL_INT16
        7: np.uint16,  # ACL_UINT16
        8: np.uint32,  # ACL_UINT32
        9: np.int64,  # ACL_INT64
        10: np.uint64,  # ACL_UINT64
        27: ml_dtypes.bfloat16,  # ACL_BF16
        29: ml_dtypes.int4,  # ACL_INT4
        34: en_dtypes.hifloat8,  # ACL_HIFLOAT8
        35: ml_dtypes.float8_e5m2,  # ACL_FLOAT8_E5M2
        36: ml_dtypes.float8_e4m3fn,  # ACL_FLOAT8_E4M3FN
        37: en_dtypes.float8_e8m0,  # ACL_FLOAT8_E8M0
        40: en_dtypes.float4_e2m1,  # ACL_FLOAT4_E2M1
        41: en_dtypes.float4_e1m2,  # ACL_FLOAT4_E1M2
    }

    _STR_TO_NP = {
        "float16": np.float16,
        "float32": np.float32,
        "int8": np.int8,
        "int16": np.int16,
        "int32": np.int32,
        "int64": np.int64,
        "uint8": np.uint8,
        "uint16": np.uint16,
        "uint32": np.uint32,
        "uint64": np.uint64,
        "bfloat16": ml_dtypes.bfloat16,
        "int4": ml_dtypes.int4,
        "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
        "float8_e5m2": ml_dtypes.float8_e5m2,
        "float8_e8m0": en_dtypes.float8_e8m0,
        "hifloat8": en_dtypes.hifloat8,
        "float4_e2m1": en_dtypes.float4_e2m1,
        "float4_e1m2": en_dtypes.float4_e1m2,
    }
