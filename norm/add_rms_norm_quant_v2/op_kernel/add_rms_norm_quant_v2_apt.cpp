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
 * \brief V2 950 kernel entry point (arch35 regbase)
 *
 * V2 uses FULL tiling key as template parameter (e.g., 1040, 2040)
 * so that HAS_RES_OUT = (TILING_KEY / 1000) >= 2 works correctly.
 *
 * TilingKey encoding: key = 1000 + tilingType + 10*inputKey + 100*hasBeta + 1000*hasResOut
 *   - tilingType (ones):    0=Normal, 1=Split, 2=Perf
 *   - inputKey (tens):      (hasZP1<<2)|(hasS2<<1)|hasZP2 → 0..7
 *   - hasBeta (hundreds):   0 or 1
 *   - hasResOut (thousands): 0 or 1 (V2 extension)
 *
 * Key ranges:
 *   - 1xxx (hasResOut=false): identical to V1
 *   - 2xxx (hasResOut=true):  V2 new res_out path
 *
 * All 16 inputKey×hasBeta combinations × 3 tilingType × 2 hasResOut = 96 branches.
 */
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310 || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 5102)
#include "arch35/add_rms_norm_quant_v2_regbase.h"
#include "arch35/add_rms_norm_quant_v2_regbase_perf.h"
#include "arch35/add_rms_norm_quant_v2_regbase_split_reduce.h"
#endif

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310 || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 5102)
using namespace AddRmsNormQuantV2;
#endif
using namespace AscendC;

#define INIT_AND_PROCESS_V2                                                                                     \
    do {                                                                                                        \
        op.Init(x1, x2, gamma, scales1, scales2, zero_points1, zero_points2, beta, y1, y2, x, res_out, tilingData); \
        op.Process();                                                                                           \
    } while (0)

#ifndef DTYPE_ZERO_POINTS2
#define DTYPE_ZERO_POINTS2 float
#endif

#ifndef DTYPE_ZERO_POINTS1
#define DTYPE_ZERO_POINTS1 DTYPE_ZERO_POINTS2
#endif

extern "C" __global__ __aicore__ void add_rms_norm_quant_v2(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR scales1, GM_ADDR scales2, GM_ADDR zero_points1, GM_ADDR zero_points2,
    GM_ADDR beta, GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR res_out, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310 || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 5102)
    GET_TILING_DATA_WITH_STRUCT(AddRmsNormQuantV2RegbaseTilingData, tilingDataIn, tiling);
    const AddRmsNormQuantV2RegbaseTilingData* __restrict tilingData = &tilingDataIn;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    // ========================================================================
    // inputKey=0: no scales2, no zp1, no zp2
    // ========================================================================

    // --- inputKey=0, !beta: keys 1000/1001/1002 + 2000/2001/2002 ---
    #if !defined(ORIG_DTYPE_BETA) && !defined(ORIG_DTYPE_SCALES2) && !defined(ORIG_DTYPE_ZERO_POINTS1) && !defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1000)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1000> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1001)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1001> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1002)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1002> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2000)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2000> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2001)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2001> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2002)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2002> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // --- inputKey=0, beta: keys 1100/1101/1102 + 2100/2101/2102 ---
    #if defined(ORIG_DTYPE_BETA) && !defined(ORIG_DTYPE_SCALES2) && !defined(ORIG_DTYPE_ZERO_POINTS1) && !defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1100)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1100> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1101)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1101> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1102)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1102> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2100)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2100> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2101)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2101> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2102)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2102> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // ========================================================================
    // inputKey=1: no scales2, no zp1, has zp2
    // ========================================================================

    // --- inputKey=1, !beta: keys 1010/1011/1012 + 2010/2011/2012 ---
    #if !defined(ORIG_DTYPE_BETA) && !defined(ORIG_DTYPE_SCALES2) && !defined(ORIG_DTYPE_ZERO_POINTS1) && defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1010)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1010> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1011)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1011> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1012)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1012> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2010)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2010> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2011)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2011> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2012)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2012> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // --- inputKey=1, beta: keys 1110/1111/1112 + 2110/2111/2112 ---
    #if defined(ORIG_DTYPE_BETA) && !defined(ORIG_DTYPE_SCALES2) && !defined(ORIG_DTYPE_ZERO_POINTS1) && defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1110)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1110> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1111)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1111> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1112)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1112> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2110)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2110> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2111)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2111> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2112)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2112> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // ========================================================================
    // inputKey=2: has scales2, no zp1, no zp2
    // ========================================================================

    // --- inputKey=2, !beta: keys 1020/1021/1022 + 2020/2021/2022 ---
    #if !defined(ORIG_DTYPE_BETA) && defined(ORIG_DTYPE_SCALES2) && !defined(ORIG_DTYPE_ZERO_POINTS1) && !defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1020)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1020> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1021)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1021> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1022)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1022> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2020)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2020> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2021)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2021> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2022)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2022> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // --- inputKey=2, beta: keys 1120/1121/1122 + 2120/2121/2122 ---
    #if defined(ORIG_DTYPE_BETA) && defined(ORIG_DTYPE_SCALES2) && !defined(ORIG_DTYPE_ZERO_POINTS1) && !defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1120)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1120> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1121)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1121> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1122)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1122> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2120)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2120> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2121)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2121> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2122)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2122> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // ========================================================================
    // inputKey=3: has scales2, no zp1, has zp2
    // ========================================================================

    // --- inputKey=3, !beta: keys 1030/1031/1032 + 2030/2031/2032 ---
    #if !defined(ORIG_DTYPE_BETA) && defined(ORIG_DTYPE_SCALES2) && !defined(ORIG_DTYPE_ZERO_POINTS1) && defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1030)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1030> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1031)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1031> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1032)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1032> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2030)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2030> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2031)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2031> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2032)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2032> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // --- inputKey=3, beta: keys 1130/1131/1132 + 2130/2131/2132 ---
    #if defined(ORIG_DTYPE_BETA) && defined(ORIG_DTYPE_SCALES2) && !defined(ORIG_DTYPE_ZERO_POINTS1) && defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1130)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1130> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1131)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1131> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1132)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1132> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2130)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2130> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2131)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2131> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2132)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2132> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // ========================================================================
    // inputKey=4: no scales2, has zp1, no zp2
    // ========================================================================

    // --- inputKey=4, !beta: keys 1040/1041/1042 + 2040/2041/2042 ---
    #if !defined(ORIG_DTYPE_BETA) && !defined(ORIG_DTYPE_SCALES2) && defined(ORIG_DTYPE_ZERO_POINTS1) && !defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1040)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1040> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1041)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1041> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1042)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1042> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2040)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2040> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2041)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2041> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2042)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2042> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // --- inputKey=4, beta: keys 1140/1141/1142 + 2140/2141/2142 ---
    #if defined(ORIG_DTYPE_BETA) && !defined(ORIG_DTYPE_SCALES2) && defined(ORIG_DTYPE_ZERO_POINTS1) && !defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1140)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1140> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1141)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1141> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1142)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1142> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2140)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2140> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2141)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2141> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2142)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2142> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // ========================================================================
    // inputKey=5: no scales2, has zp1, has zp2
    // ========================================================================

    // --- inputKey=5, !beta: keys 1050/1051/1052 + 2050/2051/2052 ---
    #if !defined(ORIG_DTYPE_BETA) && !defined(ORIG_DTYPE_SCALES2) && defined(ORIG_DTYPE_ZERO_POINTS1) && defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1050)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1050> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1051)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1051> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1052)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1052> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2050)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2050> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2051)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2051> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2052)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2052> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // --- inputKey=5, beta: keys 1150/1151/1152 + 2150/2151/2152 ---
    #if defined(ORIG_DTYPE_BETA) && !defined(ORIG_DTYPE_SCALES2) && defined(ORIG_DTYPE_ZERO_POINTS1) && defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1150)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1150> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1151)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1151> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1152)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1152> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2150)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2150> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2151)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2151> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2152)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2152> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // ========================================================================
    // inputKey=6: has scales2, has zp1, no zp2
    // ========================================================================

    // --- inputKey=6, !beta: keys 1060/1061/1062 + 2060/2061/2062 ---
    #if !defined(ORIG_DTYPE_BETA) && defined(ORIG_DTYPE_SCALES2) && defined(ORIG_DTYPE_ZERO_POINTS1) && !defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1060)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1060> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1061)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1061> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1062)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1062> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2060)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2060> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2061)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2061> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2062)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2062> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // --- inputKey=6, beta: keys 1160/1161/1162 + 2160/2161/2162 ---
    #if defined(ORIG_DTYPE_BETA) && defined(ORIG_DTYPE_SCALES2) && defined(ORIG_DTYPE_ZERO_POINTS1) && !defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1160)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1160> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1161)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1161> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1162)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1162> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2160)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2160> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2161)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2161> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2162)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2162> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // ========================================================================
    // inputKey=7: has scales2, has zp1, has zp2
    // ========================================================================

    // --- inputKey=7, !beta: keys 1070/1071/1072 + 2070/2071/2072 ---
    #if !defined(ORIG_DTYPE_BETA) && defined(ORIG_DTYPE_SCALES2) && defined(ORIG_DTYPE_ZERO_POINTS1) && defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1070)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1070> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1071)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1071> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1072)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1072> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2070)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2070> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2071)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2071> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2072)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2072> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

    // --- inputKey=7, beta: keys 1170/1171/1172 + 2170/2171/2172 ---
    #if defined(ORIG_DTYPE_BETA) && defined(ORIG_DTYPE_SCALES2) && defined(ORIG_DTYPE_ZERO_POINTS1) && defined(ORIG_DTYPE_ZERO_POINTS2)
        if (TILING_KEY_IS(1170)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1170> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1171)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1171> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(1172)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 1172> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2170)) {
            KernelAddRmsNormQuantV2Regbase<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2170> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2171)) {
            KernelAddRmsNormQuantV2RegbaseSpiltReduce<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2171> op(&pipe);
            INIT_AND_PROCESS_V2;
        } else if (TILING_KEY_IS(2172)) {
            KernelAddRmsNormQuantV2RegbasePerf<DTYPE_X1, DTYPE_Y1, DTYPE_SCALES1, DTYPE_ZERO_POINTS1, 2172> op(&pipe);
            INIT_AND_PROCESS_V2;
        }
    #endif

#endif
}
