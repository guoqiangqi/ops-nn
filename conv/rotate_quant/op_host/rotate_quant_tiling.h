/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef __OP_HOST_ROTATE_QUANT_TILING_H
#define __OP_HOST_ROTATE_QUANT_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

constexpr int64_t STEP_LOOP = 16;

struct RotateQuantCompileInfo {
    uint64_t aicNum{0UL};
    uint64_t aivNum{0UL};
    uint64_t ubSize{0UL};
    uint64_t l1Size{0UL};
    uint64_t l2Size{0UL};
    uint64_t l0CSize{0UL};
    uint64_t l0ASize{0UL};
    uint64_t l0BSize{0UL};
};

template <typename T1, typename T2>
__aicore__ inline T1 CeilDiv(T1 a, T2 b)
{
    a = int64_t(a);
    b = int64_t(b);
    return T1(b == 0 ? a : (a + b - 1) / b);
};

BEGIN_TILING_DATA_DEF(RotateQuantTilingData)

    TILING_DATA_FIELD_DEF(int32_t, M);
    TILING_DATA_FIELD_DEF(int32_t, N);
    TILING_DATA_FIELD_DEF(int32_t, K);
    TILING_DATA_FIELD_DEF(int32_t, loopM);
    TILING_DATA_FIELD_DEF(int64_t, dstType);
    TILING_DATA_FIELD_DEF(int64_t, stepLoop);
    TILING_DATA_FIELD_DEF(int32_t, numBlocks);
    TILING_DATA_FIELD_DEF(int32_t, aicCoreNum);
    TILING_DATA_FIELD_DEF(int32_t, aivCoreNum);
    TILING_DATA_FIELD_DEF(uint32_t, multiRowNumHeadCore);
    TILING_DATA_FIELD_DEF(uint32_t, headCoreNum);
    TILING_DATA_FIELD_DEF(uint32_t, rowPerHeadCore);
    TILING_DATA_FIELD_DEF(uint32_t, rowPerCubeHeadCore);
    TILING_DATA_FIELD_DEF(uint32_t, rowPerCubeTailCore);
    TILING_DATA_FIELD_DEF(uint32_t, rowPerVectorTailCore);
    TILING_DATA_FIELD_DEF(uint32_t, rowPerVectorLastCore);
    TILING_DATA_FIELD_DEF(uint32_t, lastUbRows);
    TILING_DATA_FIELD_DEF(uint32_t, ubSize);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, matmulTiling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RotateQuant, RotateQuantTilingData);

} // namespace optiling

#endif // __OP_HOST_ROTATE_QUANT_TILING_H__