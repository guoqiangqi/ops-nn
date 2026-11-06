#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import os
import numpy as np
import re
import ml_dtypes


def parse_str_to_shape_list(shape_str):
    shape_list = []
    shape_str_arr = re.findall(r"\{([0-9 ,]+)\}", shape_str)
    for shape_str in shape_str_arr:
        single_shape = [int(x) for x in shape_str.split(",")]
        shape_list.append(single_shape)
    return shape_list


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
        "bfloat16_t": ml_dtypes.bfloat16,
    }
    np_type = d_type_dict[d_type]
    shape_list = parse_str_to_shape_list(shape_str)
    for index, shape in enumerate(shape_list):
        # Keep x away from -1 so log1p(-1) = -inf (and its bf16 cast saturation) is not exercised here.
        tmp_input = np.clip(np.random.rand(*shape) * 2 - 1, -0.9, None).astype(np_type)
        # Same formula as the implementation: log(1 + x). Compute with the dtype actually consumed by
        # the kernel (fp16/half uses fp16; bf16 casts to fp32 internally).
        if d_type == "bfloat16_t":
            tmp_golden = np.log(tmp_input.astype(np.float32) + 1.0).astype(np_type)
        else:
            tmp_golden = np.log(tmp_input + np_type(1.0)).astype(np_type)

        tmp_input.tofile(f"{d_type}_input_t_foreach_log1p_{index}.bin")
        tmp_golden.tofile(f"{d_type}_golden_t_foreach_log1p_{index}.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    # 清理bin文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])
