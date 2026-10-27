/**
 * CinSplitPipeline: entry point for the cin-direction L1-split variant.
 */
#ifndef CIN_SPLIT_PIPELINE_H
#define CIN_SPLIT_PIPELINE_H

#include "cin_split_processor.h"

namespace small_conv {

template <typename FmapT, typename WeightT, typename BiasT, typename OutputT, typename Output1T,
          bool IsNHWCin, bool IsNHWCout, ConvFormat WeightFmt, bool IsHwMode, typename TilingData>
struct CinSplitPipeline {
    using Traits = SmallTraits<FmapT, WeightT, BiasT, OutputT, Output1T>;
    using BlockCtxT = BlockCtx<Traits, IsNHWCin, IsNHWCout, WeightFmt, IsHwMode>;

    __aicore__ inline void operator()(const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        BlockScheduler<BlockCtxT, TilingData> scheduler;
        BlockCtxT bc = scheduler(tiling);
        if (!bc.active || bc.actualCo == 0) return;
        CinSplitProcessor<BlockCtxT, TilingData> processor;
        processor(bc, tiling, x, filter, bias, y, ep);
    }
};

}  // namespace small_conv

#endif  // CIN_SPLIT_PIPELINE_H
