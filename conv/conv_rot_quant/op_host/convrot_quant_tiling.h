/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, * WITHOUT WARRANTIES OF ANY KIND, * either express or implied.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __OP_HOST_CONVROT_QUANT_TILING_H__
#define __OP_HOST_CONVROT_QUANT_TILING_H__

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

// AIC和AIV核数量常量
constexpr uint32_t AIC_CORE_NUM = 24;
constexpr uint32_t AIV_CORE_NUM = 48;
// constexpr int64_t BASE_M = 128;
constexpr int64_t BASE_M = 128;
constexpr int64_t LOOP_BASE_M = 6;
constexpr int64_t BASE_K = 256;
constexpr int64_t MAX_K_NO_SPLIT = 384;
constexpr int64_t STEP_LOOP = 6;

// AIV核处理常量

struct ConvRotQuantCompileInfo {
    uint64_t aicNum{0UL};
    uint64_t aivNum{0UL};
    uint64_t ubSize{0UL};
    uint64_t l1Size{0UL};
    uint64_t l2Size{0UL};
    uint64_t l0CSize{0UL};
    uint64_t l0ASize{0UL};
    uint64_t l0BSize{0UL};
};

BEGIN_TILING_DATA_DEF(ConvRotQuantTilingData)
    // 公共参数
    TILING_DATA_FIELD_DEF(int32_t, M);
    TILING_DATA_FIELD_DEF(int32_t, N);
    TILING_DATA_FIELD_DEF(int32_t, K);
    TILING_DATA_FIELD_DEF(int32_t, totalBaseMBlocks);
    TILING_DATA_FIELD_DEF(int32_t, loopM);
    TILING_DATA_FIELD_DEF(int8_t, dstType);
    TILING_DATA_FIELD_DEF(int64_t, BASE_M);
    TILING_DATA_FIELD_DEF(int64_t, stepLoop);

    // AIC核参数
    TILING_DATA_FIELD_DEF(int32_t, numBlocks);
    TILING_DATA_FIELD_DEF(int32_t, virtualM);
    TILING_DATA_FIELD_DEF(int32_t, aicCoreNum);
    TILING_DATA_FIELD_DEF(int32_t, aivCoreNum);
    TILING_DATA_FIELD_DEF(int32_t, rowsPerCore);
    TILING_DATA_FIELD_DEF(int32_t, kSplitSize);
    TILING_DATA_FIELD_DEF(int32_t, kSplitCount);

    // AIV核参数
    TILING_DATA_FIELD_DEF(uint32_t, vecbaseM);
    TILING_DATA_FIELD_DEF(uint32_t, vecloopM);
    TILING_DATA_FIELD_DEF(uint32_t, multiRowNumHeadCore);
    TILING_DATA_FIELD_DEF(uint32_t, headCoreNum);

    TILING_DATA_FIELD_DEF(uint32_t, rowPerCubeHeadCore);
    TILING_DATA_FIELD_DEF(uint32_t, rowPerCubeTailCore);
    TILING_DATA_FIELD_DEF(uint32_t, rowPerVectorTailCore);
    TILING_DATA_FIELD_DEF(uint32_t, rowPerVectorLastCore);
    TILING_DATA_FIELD_DEF(uint32_t, offsetEle);

    TILING_DATA_FIELD_DEF(uint32_t, loopPerHeadCore);
    TILING_DATA_FIELD_DEF(uint32_t, loopPerTailCore);
    TILING_DATA_FIELD_DEF(uint32_t, ubSize);

    // Matmul tiling (AIC核使用)
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, matmulTiling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ConvRotQuant, ConvRotQuantTilingData);

} // namespace optiling

#endif // __OP_HOST_CONVROT_QUANT_TILING_H__