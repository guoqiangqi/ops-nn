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

import numpy as np
import sys

tiling_params = [
1, 0, 1, 12, 2, 1, 1, 524288, 1, 4, 1152, 1, 144, 1, 16, 16, 1, 32, 32, 1, 2, 2, 1, 1, 2, 2, 0, 0, 0, 0, 0, 0, 1, 1, 1, 8, 2,
2, 2, 1, 1, 96, 64, 64, 16, 8, 16, 1, 1, 2, 2, 1, 8192, 0, 1, 1, 96, 8, 1, 0, 8, 0]


# fmap_resident_case1 tiling（66 字段，与 host Conv3dBpFilterV2FmapResidentTiling 产物逐字段一致；
# 来源：ttk tiling dump ground truth docs/ttk_run_reports/result_20260909_171353.csv——防
# "tiling 喂错类=崩但无结论力"教训（P-12 四轮 golden 实验 v2））。
# PERF_PLAN 方案 0（M 粒度 32→64）同步字段：baseM 32→64(idx34) / al1Bound 1536→3072(idx44) /
# singleCoreM 32→64(idx53) / mLoad 32→64(idx62)；其余字段与 dump 一致
# PERF_PLAN 方案 2（A1 窗口批量装载）同步字段：al1Pbuffer 2→1(idx32，A1 单槽) /
# al1Bound 3072→15360(idx44，=batchExtent×dout×⌈36/k0⌉×k0×RES_M=1×6×40×64 窗口元素数)；
# singleCoreBatch=6(idx56) 与 batchExtent=1(idx63) 语义不变（=窗口 bd 数）
fmap_resident_case1_params = [
    8, 384, 384, 24, 24, 6, 6, 6, 6, 6, 6, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 8, 2, 2, 2, 1, 1, 64,
    16, 288, 16, 8, 16, 3, 3, 0, 55296, 15360, 1, 1, 1, 32, 6, 6, 0, 32, 64, 288, 36, 6, 0, 32, 0, 48, 0, 64, 1, 0, 0
]

# streamK case2 对照实验 tiling（62 字段实测 dump：probe_12/baseline_fp_cases.csv key=1
# 产物 + W4 尾部默认 32 1 0 0——streamK 不消费尾部；用于 mock 数值可信度对照）
streamk_case2_params = [
    8, 768, 768, 768, 768, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 8, 2, 2, 1, 2, 2, 256,
    16, 144, 16, 8, 16, 1, 1, 0, 432, 4096, 1, 1, 1, 256, 3, 3, 1, 32, 256, 144, 9, 1, 0, 16, 0, 12, 0, 32, 1, 0, 0
]

params_info = {
    "conv_stdit_01_fp32": tiling_params,
    "fmap_resident_case1": fmap_resident_case1_params,
    "streamk_case2": streamk_case2_params,

}

def main():
    params_list = params_info[sys.argv[1]]   # python gen_tiling.py case0  sys.argv[1]="case0"

    # adapt to new tiling fields (streamkType/coreStreamK)
    if len(params_list) == 62:
        params_list = params_list + [0, 0, 0, 0, 0, 0, 0, 0]
    elif len(params_list) == 68:
        params_list = params_list + [0, 0]

    base_params = np.array(params_list[:], dtype=np.int32)

    tiling_file = open("tiling.bin", "wb")
    base_params.tofile(tiling_file)
    # attention_score_core_params.tofile(tiling_file)
    # transposeTilingDataTailCore.tofile(tiling_file)


if __name__ == '__main__':
    main()
