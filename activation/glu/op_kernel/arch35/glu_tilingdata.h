/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. 
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file glu_tilingdata.h
 * \brief Ascend950 (arch35) GLU operator tiling data structure
 */

#ifndef GLU_TILINGDATA_ARCH35_H_
#define GLU_TILINGDATA_ARCH35_H_

#include <cstdint>

struct GluTilingDataArch35 {
    int64_t group;           // Number of groups
    int64_t loopNum;         // Number of loops
    int64_t tailLoopNum;     // Tail loop number
    int64_t nLastTailGroup;  // Number of last tail groups
    int64_t lastTailGroup;   // Last tail group
    int64_t splitSize;       // Split size
    int64_t realCoreNum;     // Real core number
    int64_t numPerCore;      // Number per core
    int64_t blockSize;       // Block size
    int64_t tilingKey;       // Tiling key
    int64_t ny;              // Total elements in split dimension
    uint32_t isDoubleBuffer; // Is double buffer enabled
};

#endif // GLU_TILINGDATA_ARCH35_H_
