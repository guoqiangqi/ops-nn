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
 * \file foreach_acos.cpp
 * \brief arch35 kernel entry: routes to the flat RegBase ForeachAcos implementation.
 */

#include "foreach_acos_regbase.h"
#include "foreach_acos_tiling_key.h"
#include "../../foreach_utils/arch35/foreach_flat_tiling_data.h"

using namespace NsForeachAcosRegbase;

// The flat schema must not silently grow past the reserved UB / the host-side capacity check.
// (sizeof is 3656 on the toolchain: uint32 tileElems + 4B padding + 256*int64 +
//  2*80*uint16 + 2*80*int64.)
static_assert(sizeof(ForeachFlatTilingData) == 3656,
              "ForeachFlatTilingData layout changed; revisit the flat tiling UB reserve");

// Must match FOREACH_ACOS_TPL_SCH_MODE_* in foreach_acos_tiling_key.h (FLOAT=0, FLOAT16=1, BF16=2).
enum class ForeachAcosTilingKey : uint32_t {
    TILING_KEY_FLOAT = 0,
    TILING_KEY_FLOAT16 = 1,
    TILING_KEY_BF16 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void foreach_acos(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;

    // An all-empty tensor list carries no work; the flat tiling encodes that as
    // tensorEndOffsetList[0] == -1.  Reading the sentinel straight from the tiling GM buffer keeps the
    // prologue of the empty-list cases at the device launch floor.
    if (reinterpret_cast<__gm__ const ForeachFlatTilingData*>(tiling)->tensorEndOffsetList[0] ==
        static_cast<int64_t>(-1)) {
        return;
    }

    REGISTER_TILING_DEFAULT(ForeachFlatTilingData);
    GET_TILING_DATA_WITH_STRUCT(ForeachFlatTilingData, tilingData, tiling);

    TPipe pipe;
    if constexpr (schMode == static_cast<uint32_t>(ForeachAcosTilingKey::TILING_KEY_FLOAT)) {
        ForeachFlatRegbase::FlatFlowKernel<float, float, ForeachFlatTilingData, 1, AcosPolicy<float>> op;
        op.Init(&tilingData, &pipe);
        op.Process(x, y);
        pipe.Destroy();
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachAcosTilingKey::TILING_KEY_FLOAT16)) {
        ForeachFlatRegbase::FlatFlowKernel<half, float, ForeachFlatTilingData, 1, AcosPolicy<half>> op;
        op.Init(&tilingData, &pipe);
        op.Process(x, y);
        pipe.Destroy();
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachAcosTilingKey::TILING_KEY_BF16)) {
        ForeachFlatRegbase::FlatFlowKernel<bfloat16_t, float, ForeachFlatTilingData, 1, AcosPolicy<bfloat16_t>> op;
        op.Init(&tilingData, &pipe);
        op.Process(x, y);
        pipe.Destroy();
    }
}