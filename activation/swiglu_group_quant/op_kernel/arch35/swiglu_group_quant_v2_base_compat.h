/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NN_SWIGLU_GROUP_QUANT_V2_BASE_COMPAT_H
#define OPS_NN_SWIGLU_GROUP_QUANT_V2_BASE_COMPAT_H

#include <cstdint>

// The unchanged V1 base header contains non-template tiling helpers after the numerical primitives used by V2.
// A V2 kernel build does not generate the V1 tiling-data declaration, so provide its declaration locally only to
// parse those unused helpers. No object of this type is created and V2 continues to use SwigluGroupQuantV2TilingData.
struct SwigluGroupQuantTilingData {
    int64_t bs;
    int64_t d;
    int64_t splitD;
    int64_t scaleCol;
    int64_t rowOfFormerBlock;
    int64_t rowOfTailBlock;
    int64_t rowLoopOfFormerBlock;
    int64_t rowLoopOfTailBlock;
    int64_t rowFactor;
    int64_t tailRowFactorOfFormerBlock;
    int64_t tailRowFactorOfTailBlock;
    int64_t dLoop;
    int64_t dFactor;
    int64_t tailDFactor;
    int64_t roundScale;
    int64_t outputOrigin;
    float clampLimit;
    int64_t hasClampLimit;
    int64_t g;
    int64_t ubSize;
    int64_t gLoop;
    int64_t gFactor;
    int64_t tailGFactor;
    int64_t coreNum;
};

#endif
