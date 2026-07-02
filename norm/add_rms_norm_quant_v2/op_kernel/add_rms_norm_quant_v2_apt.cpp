/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_quant_v2_apt.cpp
 * \brief
 */
#include "../add_rms_norm_quant/arch35/add_rms_norm_quant_regbase.h"
#include "../add_rms_norm_quant/arch35/add_rms_norm_quant_regbase_perf.h"
#include "../add_rms_norm_quant/arch35/add_rms_norm_quant_regbase_split_reduce.h"

using namespace AddRmsNormQuant;
using namespace AscendC;

#ifndef DTYPE_ZERO_POINTS2
#define DTYPE_ZERO_POINTS2 float
#endif

#ifndef DTYPE_ZERO_POINTS1
#define DTYPE_ZERO_POINTS1 DTYPE_ZERO_POINTS2
#endif

#define INIT_AND_PROCESS_REGBASE                                                                                    \
    do {                                                                                                            \
        op.Init(x1, x2, gamma, scales1, scales2, zero_points1, zero_points2, bias, y1, y2, x, res_out, tilingData); \
        op.Process();                                                                                               \
    } while (0)

extern "C" __global__ __aicore__ void add_rms_norm_quant_v2(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR scales1,
                                                            GM_ADDR scales2, GM_ADDR zero_points1, GM_ADDR zero_points2,
                                                            GM_ADDR bias, GM_ADDR y1, GM_ADDR y2, GM_ADDR x,
                                                            GM_ADDR res_out, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (TILING_KEY_IS(1000) || TILING_KEY_IS(1010) || TILING_KEY_IS(1020) || TILING_KEY_IS(1030) ||
        TILING_KEY_IS(1040) || TILING_KEY_IS(1050) || TILING_KEY_IS(1060) || TILING_KEY_IS(1070) ||
        TILING_KEY_IS(1100) || TILING_KEY_IS(1110) || TILING_KEY_IS(1120) || TILING_KEY_IS(1130) ||
        TILING_KEY_IS(1140) || TILING_KEY_IS(1150) || TILING_KEY_IS(1160) || TILING_KEY_IS(1170) ||
        TILING_KEY_IS(2000) || TILING_KEY_IS(2010) || TILING_KEY_IS(2020) || TILING_KEY_IS(2030) ||
        TILING_KEY_IS(2040) || TILING_KEY_IS(2050) || TILING_KEY_IS(2060) || TILING_KEY_IS(2070) ||
        TILING_KEY_IS(2100) || TILING_KEY_IS(2110) || TILING_KEY_IS(2120) || TILING_KEY_IS(2130) ||
        TILING_KEY_IS(2140) || TILING_KEY_IS(2150) || TILING_KEY_IS(2160) || TILING_KEY_IS(2170)) {
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormQuantRegbaseTilingData, tilingDataIn, tiling);
        const AddRmsNormQuantRegbaseTilingData* __restrict tilingData = &tilingDataIn;
        KernelAddRmsNormQuantRegbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1> op(&pipe);
        INIT_AND_PROCESS_REGBASE;
    } else if (TILING_KEY_IS(1001) || TILING_KEY_IS(1011) || TILING_KEY_IS(1021) || TILING_KEY_IS(1031) ||
               TILING_KEY_IS(1041) || TILING_KEY_IS(1051) || TILING_KEY_IS(1061) || TILING_KEY_IS(1071) ||
               TILING_KEY_IS(1101) || TILING_KEY_IS(1111) || TILING_KEY_IS(1121) || TILING_KEY_IS(1131) ||
               TILING_KEY_IS(1141) || TILING_KEY_IS(1151) || TILING_KEY_IS(1161) || TILING_KEY_IS(1171) ||
               TILING_KEY_IS(2001) || TILING_KEY_IS(2011) || TILING_KEY_IS(2021) || TILING_KEY_IS(2031) ||
               TILING_KEY_IS(2041) || TILING_KEY_IS(2051) || TILING_KEY_IS(2061) || TILING_KEY_IS(2071) ||
               TILING_KEY_IS(2101) || TILING_KEY_IS(2111) || TILING_KEY_IS(2121) || TILING_KEY_IS(2131) ||
               TILING_KEY_IS(2141) || TILING_KEY_IS(2151) || TILING_KEY_IS(2161) || TILING_KEY_IS(2171)) {
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormQuantRegbaseTilingData, tilingDataIn, tiling);
        const AddRmsNormQuantRegbaseTilingData* __restrict tilingData = &tilingDataIn;
        KernelAddRmsNormQuantRegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1> op(&pipe);
        INIT_AND_PROCESS_REGBASE;
    } else if (TILING_KEY_IS(1002) || TILING_KEY_IS(1012) || TILING_KEY_IS(1022) || TILING_KEY_IS(1032) ||
               TILING_KEY_IS(1042) || TILING_KEY_IS(1052) || TILING_KEY_IS(1062) || TILING_KEY_IS(1072) ||
               TILING_KEY_IS(1102) || TILING_KEY_IS(1112) || TILING_KEY_IS(1122) || TILING_KEY_IS(1132) ||
               TILING_KEY_IS(1142) || TILING_KEY_IS(1152) || TILING_KEY_IS(1162) || TILING_KEY_IS(1172) ||
               TILING_KEY_IS(2002) || TILING_KEY_IS(2012) || TILING_KEY_IS(2022) || TILING_KEY_IS(2032) ||
               TILING_KEY_IS(2042) || TILING_KEY_IS(2052) || TILING_KEY_IS(2062) || TILING_KEY_IS(2072) ||
               TILING_KEY_IS(2102) || TILING_KEY_IS(2112) || TILING_KEY_IS(2122) || TILING_KEY_IS(2132) ||
               TILING_KEY_IS(2142) || TILING_KEY_IS(2152) || TILING_KEY_IS(2162) || TILING_KEY_IS(2172)) {
        GET_TILING_DATA_WITH_STRUCT(AddRmsNormQuantRegbaseTilingData, tilingDataIn, tiling);
        const AddRmsNormQuantRegbaseTilingData* __restrict tilingData = &tilingDataIn;
        KernelAddRmsNormQuantRegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1> op(&pipe);
        INIT_AND_PROCESS_REGBASE;
    }
}
