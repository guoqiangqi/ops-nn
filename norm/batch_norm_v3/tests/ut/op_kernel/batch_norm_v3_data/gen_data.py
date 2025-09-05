#!/usr/bin/python
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

import sys
import numpy as np
import tensorflow as tf

case_list = {
    "case1" : {"x":[1, 4, 2, 8192], "y":[1, 4, 2, 8192]},
    "case2" : {"x":[8, 4 ,2, 1024], "y":[8, 4 ,2, 1024]},
}

def gen_golden_data_simple(param, dtype):
    x = np.random.random(param["x"]).astype(dtype)
    value = np.random.random(param["y"]).astype(dtype)
    x.tofile("x.bin")
    value.tofile("value.bin")
    value.tofile("y_golden.bin")

DTYPE_MAP = {
    "bfloat16":tf.bfloat16.as_numpy_dtype,
    "float16":np.float16,
    "float":np.float32,
    "int8":np.int8,
    "uint8":np.uint8,
    "int16":np.int16,
    "uint16":np.uint16,
    "int32":np.int32,
    "uint32":np.uint32,
    "uint64":np.uint64,
    "int64":np.int64,
    "bool":np.bool_
}

if __name__ == "__main__":
    case_name = sys.argv[1]
    dtype = sys.argv[2]
    param = case_list.get(case_name)
    dtype = DTYPE_MAP.get(dtype)
    print("[case_name]: ", case_name, "[dtype]: ", dtype)
    print("param:", param)
    gen_golden_data_simple(param, dtype)