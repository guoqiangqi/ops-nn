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
import glob
import os
import sys

import numpy as np

curr_dir = os.path.dirname(os.path.realpath(__file__))


def compare_data(golden_file_lists, output_file_lists, d_type):
    # dtype 契约校验（issue #9485）：未知 dtype 此前静默走 1/100 精度，
    # dtype 拼错（如 fp16/bf16）时以错误精度误判。
    dtype_precision = {"float16": 1 / 100, "float32": 1 / 10000}
    if d_type not in dtype_precision:
        raise ValueError(
            f"unsupported dtype '{d_type}', expected one of {sorted(dtype_precision)}"
        )
    precision = dtype_precision[d_type]
    np_dtype = np.float16 if d_type == "float16" else np.float32

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        # 文件存在性预检（issue #9488）：np.fromfile 对缺失文件报裸
        # FileNotFoundError 无路径上下文，排障成本高。
        for path in (gold, out):
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"compare_data: required binary file not found: {path}"
                )
        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        # 元素数一致性校验（issue #9487）：长度不等时直接判失败——
        # 此前 np.isclose 广播失败抛裸异常，且 zip 对文件列表（而非元素）
        # 配对无法暴露单文件内的截断。
        if tmp_out.size != tmp_gold.size:
            print(
                f"FAILED! element count mismatch: output {tmp_out.size}, golden {tmp_gold.size} ({out})"
            )
            data_same = False
            continue
        diff_res = np.isclose(tmp_out, tmp_gold, precision, 0, True)
        diff_idx = np.where(~diff_res)[0]
        if len(diff_idx) == 0:
            print("PASSED!")
        else:
            print("FAILED!")
            for idx in diff_idx[:5]:
                print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
            data_same = False
    return data_same


def get_file_lists(dtype):
    golden_file_lists = sorted(glob.glob(curr_dir + "/*golden*.bin"))
    output_file_lists = sorted(glob.glob(curr_dir + "/*output*.bin"))
    return golden_file_lists, output_file_lists


def process(d_type):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    result = compare_data(golden_file_lists, output_file_lists, d_type)
    sys.exit(0 if result else 1)


if __name__ == "__main__":
    process(sys.argv[1])

