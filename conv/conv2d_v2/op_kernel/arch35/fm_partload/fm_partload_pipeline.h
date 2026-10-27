/**
 * FmPartloadPipeline: entry point for the FM-partload (weight one-shot) variant.
 */
#ifndef FM_PARTLOAD_PIPELINE_H
#define FM_PARTLOAD_PIPELINE_H

#include "fm_partload_processor.h"

namespace small_conv {

template <typename FmapT, typename WeightT, typename BiasT, typename OutputT, typename Output1T,
          bool IsNHWCin, bool IsNHWCout, ConvFormat WeightFmt, bool IsHwMode, typename TilingData>
struct FmPartloadPipeline {
    using Traits = SmallTraits<FmapT, WeightT, BiasT, OutputT, Output1T>;
    using BlockCtxT = BlockCtx<Traits, IsNHWCin, IsNHWCout, WeightFmt, IsHwMode>;

    __aicore__ inline void operator()(const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        BlockScheduler<BlockCtxT, TilingData> scheduler;
        BlockCtxT bc = scheduler(tiling);
        if (!bc.active || bc.actualCo == 0) return;
        FmPartloadProcessor<BlockCtxT, TilingData> processor;
        processor(bc, tiling, x, filter, bias, y, ep);
    }
};

}  // namespace small_conv

#endif  // FM_PARTLOAD_PIPELINE_H
