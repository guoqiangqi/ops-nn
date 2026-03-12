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
    TILING_DATA_FIELD_DEF(int64_t, M);                  // X 的原始行数
    TILING_DATA_FIELD_DEF(int64_t, N);                  // X 的原始列数
    TILING_DATA_FIELD_DEF(int64_t, K);                  // Rot 矩阵维度
    TILING_DATA_FIELD_DEF(int64_t, numBlocks);
    TILING_DATA_FIELD_DEF(int64_t, virtualM);    // 每个原始行变成多少虚拟行 = N/K
    TILING_DATA_FIELD_DEF(int64_t, coreNum);            // 核数
    TILING_DATA_FIELD_DEF(int64_t, rowsPerCore);
    TILING_DATA_FIELD_DEF(int8_t, dstType);             // 输出数据类型（0=INT8, 1=INT4）

    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, matmulTiling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ConvRotQuant, ConvRotQuantTilingData);

} // namespace optiling

#endif // __OP_HOST_CONVROT_QUANT_TILING_H__
