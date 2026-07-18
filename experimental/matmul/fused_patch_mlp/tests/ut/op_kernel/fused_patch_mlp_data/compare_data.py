#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import numpy as np
import glob
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))


def unpack_bf16(u16):
    """bfloat16 的 uint16 位表示 -> float32。"""
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def compare_data(golden_file_lists, output_file_lists, d_type):
    is_bf16 = d_type == "bfloat16"
    if d_type == "float16":
        np_dtype = np.float16
        precision = 1 / 100
    elif d_type == "float32":
        np_dtype = np.float32
        precision = 1 / 10000
    elif is_bf16:
        np_dtype = np.uint16  # bf16 以 uint16 位存储，读入后解包为 float32
        precision = 4 / 100  # bf16 尾数仅 8 位，放宽容差
    else:
        np_dtype = np.float32
        precision = 1 / 100

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        if is_bf16:
            tmp_out = unpack_bf16(tmp_out)
            tmp_gold = unpack_bf16(tmp_gold)
        diff_res = np.isclose(tmp_out, tmp_gold, precision, precision, True)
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
    # 没有产出文件 / 数量不匹配 视为失败，避免“空比较”被误判为通过
    if not golden_file_lists or not output_file_lists:
        print(
            f"FAILED! missing bin: golden={golden_file_lists}, output={output_file_lists}"
        )
        return False
    if len(golden_file_lists) != len(output_file_lists):
        print(
            f"FAILED! count mismatch: golden={len(golden_file_lists)}, "
            f"output={len(output_file_lists)}"
        )
        return False
    return compare_data(golden_file_lists, output_file_lists, d_type)


if __name__ == "__main__":
    # 以退出码传递比较结果，让 UT 框架真正据此判定通过/失败
    ok = process(sys.argv[1])
    sys.exit(0 if ok else 1)
