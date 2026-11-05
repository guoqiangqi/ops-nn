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
 * \file scatter_elements_v2_fast.h
 * \brief CB1: C1 (rank-1, full-size) fast path with `asc_stcg` (L2-only store).
 *
 * Design reference: docs/DESIGN.md 6.3 / docs/probes/combo-CB1.md.  The V2 template never copies
 * data->y, so one launch is exactly
 *
 *     y[indices[i]] = updates[i]        i in [0, M)
 *
 * The only change against the baseline is the final store: `asc_stcg` writes to L2 without
 * allocating in DCache, which removes the write-allocate round trip measured by D0/CB1.
 * The tiling routes only 950 / reduction=none / deterministic=0 / rank==1 / C1-sized inputs here
 * (TilingKey 31xxxxx); 350 and arch22 keep the old key and the old implementation.
 */

#ifndef ASCENDC_SCATTER_ELEMENTS_V2_FAST_H_
#define ASCENDC_SCATTER_ELEMENTS_V2_FAST_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "simt_api/asc_simt.h"

namespace ScatterElements {
using namespace AscendC;

constexpr uint32_t FAST_STORE_THREADS = 1024;

template <typename VAL_T, typename IDX_T, const uint32_t THREADS>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) inline void SimtScatterStcg(__gm__ IDX_T* indices, __gm__ VAL_T* updates,
                                                                         __gm__ VAL_T* y, int64_t allAxis)
{
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < allAxis; i += stride) {
        asc_stcg(y + static_cast<int64_t>(indices[i]), updates[i]);
    }
}

template <typename VAL_T, typename IDX_T>
class KernelScatterElementsFast {
public:
    __aicore__ inline KernelScatterElementsFast(const ScatterElementsV2AscTilingData* tilingData)
        : tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR indices, GM_ADDR updates, GM_ADDR y)
    {
        indices_ = reinterpret_cast<__gm__ IDX_T*>(indices);
        updates_ = reinterpret_cast<__gm__ VAL_T*>(updates);
        y_ = reinterpret_cast<__gm__ VAL_T*>(y);
    }

    __aicore__ inline void Process()
    {
        const int64_t allAxis = tilingData_->allAxis;
        if (allAxis <= 0) {
            return;
        }
        asc_vf_call<SimtScatterStcg<VAL_T, IDX_T, FAST_STORE_THREADS>>(
            dim3(FAST_STORE_THREADS), indices_, updates_, y_, allAxis);
    }

private:
    const ScatterElementsV2AscTilingData* tilingData_;
    __gm__ IDX_T* indices_{nullptr};
    __gm__ VAL_T* updates_{nullptr};
    __gm__ VAL_T* y_{nullptr};
};

} // namespace ScatterElements

#endif // ASCENDC_SCATTER_ELEMENTS_V2_FAST_H_
