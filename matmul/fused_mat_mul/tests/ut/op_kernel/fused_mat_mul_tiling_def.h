/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _TEST_FUSED_MAT_MUL_TILING_H_
#define _TEST_FUSED_MAT_MUL_TILING_H_

#include "kernel_tiling/kernel_tiling.h"
#include <string>

struct TestMatMulV3BasicTilingData {
    uint32_t usedCoreNum = 0;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t mL1 = 0;
    uint32_t nL1 = 0;
    uint32_t kL1 = 0;
    uint32_t baseM = 0;
    uint32_t baseN = 0;
    uint32_t baseK = 0;
    uint32_t skSingleCoreK = 0;
    uint32_t mTailCnt = 0;
    uint32_t nTailCnt = 0;
    uint32_t mBaseTailSplitCnt = 1;
    uint32_t nBaseTailSplitCnt = 1;
    uint32_t mTailMain = 1;
    uint32_t nTailMain = 1;
    uint8_t isHf32 = 0;
    uint8_t l1BufferNum = 0;
    uint8_t l0cDB = 1; // 默认不开db为1
    uint8_t ubDB = 1; // ub默认不开db为1
};

inline void InitFusedMatMulTilingData(uint8_t* tiling, TestMatMulV3BasicTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(TestMatMulV3BasicTilingData));
}

#define GET_TILING_DATA(tiling_data, tiling_arg)                                                        \
    TestMatMulV3BasicTilingData tiling_data;                                                 \
    InitFusedMatMulTilingData(tiling_arg, &tiling_data)
#endif  // _TEST_FUSED_MAT_MUL_TILING_H_