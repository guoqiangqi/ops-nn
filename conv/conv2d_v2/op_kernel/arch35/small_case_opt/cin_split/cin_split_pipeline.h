/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * CinSplitPipeline: entry point for the cin-direction L1-split variant. Wires
 * the spatial scheme module selected by IsHwMode (M-mode / HW-mode) together
 * with the cin-split L1 strategy.
 */
#ifndef CIN_SPLIT_PIPELINE_H
#define CIN_SPLIT_PIPELINE_H

#include "cin_split_processor.h"
#include "../spatial/m_scheme.h"
#include "../spatial/hw_scheme.h"

namespace small_conv {

template <typename FmapT, typename WeightT, typename BiasT, typename OutputT, typename Output1T, bool IsNHWCin,
          bool IsNHWCout, ConvFormat WeightFmt, bool IsHwMode, typename TilingData>
struct CinSplitPipeline {
    using Traits = SmallTraits<FmapT, WeightT, BiasT, OutputT, Output1T>;
    using BlockCtxT = BlockCtx<Traits, IsNHWCin, IsNHWCout, WeightFmt>;
    using Scheme = typename SchemeSelect<IsHwMode, HwScheme<BlockCtxT, TilingData>,
                                         MScheme<BlockCtxT, TilingData>>::Type;

    __aicore__ inline void operator()(const TilingData& tiling, GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                      const ExtendParams* ep) const
    {
        // HF32 mode: set before any compute. 按tiling的hf32Enable显式使能/清零,
        // 与Conv2dBase/full_mn_kernel路径保持一致; 不显式清零时控制寄存器位会
        // 残留上一次kernel的值, 导致L0A/L0B取数是否做HF32舍入不可复现.
        if (tiling.hf32Enable) {
            SetHF32Mode(tiling.hf32Enable);
            SetHF32TransMode(tiling.hf32TransMode);
        } else {
            SetHF32Mode(0);
            SetHF32TransMode(0);
        }
        BlockScheduler<BlockCtxT, TilingData, Scheme> scheduler;
        BlockCtxT blockCtx = scheduler(tiling);
        if (!blockCtx.active || blockCtx.actualCo == 0)
            return;
        CinSplitProcessor<BlockCtxT, TilingData, Scheme> processor;
        processor(blockCtx, tiling, x, filter, bias, y, ep);
    }
};

} // namespace small_conv

#endif // CIN_SPLIT_PIPELINE_H
