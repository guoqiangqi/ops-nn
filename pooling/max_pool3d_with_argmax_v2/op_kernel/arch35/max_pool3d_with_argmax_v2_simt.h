/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file max_pool3d_with_argmax_v2_simt.h
 * \brief max_pool3d_with_argmax_v2 implied by simt (thin wrapper over the shared SIMT kernel)
 */

#ifndef MAX_POOL3D_WITH_ARGMAX_V2_SIMT_H
#define MAX_POOL3D_WITH_ARGMAX_V2_SIMT_H

#include "kernel_operator.h"
#include "../inc/load_store_utils.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "max_pool3d_with_argmax_v2_tiling_struct.h"
#include "simt_api/asc_simt.h"
#include "../../../pool_with_argmax_common/arch35/max_pool_with_argmax_simt.h"

namespace MaxPool3DWithArgmaxV2WithSimt {
using namespace AscendC;
using MaxPoolWithArgmaxSimtNameSpace::MaxPoolWithArgmaxSimt;
using MaxPoolWithArgmaxSimtNameSpace::MaxPoolWithArgmaxSimtParams;

constexpr uint32_t DEFAULT_THREAD_DIM = 256;

template <typename VALUE_T, typename INDICES_T, int64_t Format_T, bool useINT64Index,
          uint32_t threadDim = DEFAULT_THREAD_DIM>
class MaxPool3DWithArgmaxV2Simt {
public:
    __aicore__ inline MaxPool3DWithArgmaxV2Simt(
        const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2SimtTilingData* __restrict tilingData)
        : simt_(BuildParams(tilingData))
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices) { simt_.Init(x, y, indices); }
    __aicore__ inline void Process() { simt_.Process(); }

private:
    __aicore__ inline static MaxPoolWithArgmaxSimtParams BuildParams(
        const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2SimtTilingData* __restrict tilingData)
    {
        MaxPoolWithArgmaxSimtParams params;
        params.nDim = tilingData->nDim;
        params.cDim = tilingData->cDim;
        params.dInDim = tilingData->dInDim;
        params.hInDim = tilingData->hInDim;
        params.wInDim = tilingData->wInDim;
        params.dOutDim = tilingData->dOutDim;
        params.hOutDim = tilingData->hOutDim;
        params.wOutDim = tilingData->wOutDim;
        params.kSizeD = tilingData->kSizeD;
        params.kSizeH = tilingData->kSizeH;
        params.kSizeW = tilingData->kSizeW;
        params.stridesD = tilingData->stridesD;
        params.stridesH = tilingData->stridesH;
        params.stridesW = tilingData->stridesW;
        params.padD = tilingData->padD;
        params.padH = tilingData->padH;
        params.padW = tilingData->padW;
        params.dilationD = tilingData->dilationD;
        params.dilationH = tilingData->dilationH;
        params.dilationW = tilingData->dilationW;
        return params;
    }

private:
    MaxPoolWithArgmaxSimt<VALUE_T, INDICES_T, 3, static_cast<int>(Format_T), useINT64Index, threadDim> simt_;
};
} // namespace MaxPool3DWithArgmaxV2WithSimt

#endif // MAX_POOL3D_WITH_ARGMAX_V2_SIMT_H