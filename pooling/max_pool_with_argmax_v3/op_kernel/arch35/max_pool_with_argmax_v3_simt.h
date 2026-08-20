/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file max_pool_with_argmax_v3_simt.h
 * \brief max_pool_with_argmax_v3 implied by simt (thin wrapper over the shared SIMT kernel)
 */

#ifndef CANN_MAX_POOL_WITH_ARGMAX_V3_SIMT_H
#define CANN_MAX_POOL_WITH_ARGMAX_V3_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/kernel_utils.h"
#include "simt_api/asc_simt.h"
#include "../../../pool_with_argmax_common/arch35/max_pool_with_argmax_simt.h"

#ifdef __CCE_KT_TEST__
#define LAUNCH_BOUND(threads)
#endif

using namespace AscendC;

template <typename VALUE_T, typename INDICES_T, int Format_T, bool useINT64Index>
class MaxPoolWithArgmaxV3 {
public:
    __aicore__ inline MaxPoolWithArgmaxV3(const MaxPoolWithArgmaxV3SimtTilingData* __restrict tilingData)
        : simt_(BuildParams(tilingData))
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax) { simt_.Init(x, y, argmax); }
    __aicore__ inline void Process() { simt_.Process(); }

private:
    __aicore__ inline static MaxPoolWithArgmaxSimtNameSpace::MaxPoolWithArgmaxSimtParams BuildParams(
        const MaxPoolWithArgmaxV3SimtTilingData* __restrict tilingData)
    {
        MaxPoolWithArgmaxSimtNameSpace::MaxPoolWithArgmaxSimtParams params;
        params.nDim = tilingData->nDim;
        params.cDim = tilingData->cDim;
        params.dInDim = 1;
        params.hInDim = tilingData->hInDim;
        params.wInDim = tilingData->wInDim;
        params.dOutDim = 1;
        params.hOutDim = tilingData->hOutDim;
        params.wOutDim = tilingData->wOutDim;
        params.kSizeD = 1;
        params.kSizeH = tilingData->kSizeH;
        params.kSizeW = tilingData->kSizeW;
        params.stridesD = 1;
        params.stridesH = tilingData->stridesH;
        params.stridesW = tilingData->stridesW;
        params.padD = 0;
        params.padH = tilingData->padH;
        params.padW = tilingData->padW;
        params.dilationD = 1;
        params.dilationH = tilingData->dilationH;
        params.dilationW = tilingData->dilationW;
        return params;
    }

private:
    MaxPoolWithArgmaxSimtNameSpace::MaxPoolWithArgmaxSimt<VALUE_T, INDICES_T, 2, Format_T, useINT64Index> simt_;
};

#endif // CANN_MAX_POOL_WITH_ARGMAX_V3_SIMT_H