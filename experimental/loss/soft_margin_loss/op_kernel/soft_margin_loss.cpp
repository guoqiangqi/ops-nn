/**
 * \file soft_margin_loss_arch32.cpp
 * \brief SoftMarginLoss kernel entry point (arch32 architecture - Ascend910B)
 *
 * Iteration 1: Implements FLOAT32_NONE path.
 * Iteration 2: Implements FLOAT32_REDUCE path (mean/sum with workspace reduction).
 * Iteration 3: Implements FLOAT16_NONE and FLOAT16_REDUCE paths (half I/O, float compute).
 */

#include "soft_margin_loss.h"

enum class SoftMarginLossTilingKey : uint32_t
{
    TILING_KEY_FLOAT32_NONE = 0,    // float32 + reduction=none
    TILING_KEY_FLOAT32_REDUCE = 1,  // float32 + reduction=mean/sum
    TILING_KEY_FLOAT16_NONE = 2,    // float16 + reduction=none (iteration 3)
    TILING_KEY_FLOAT16_REDUCE = 3,  // float16 + reduction=mean/sum (iteration 3)
};

template <uint32_t schMode>
__global__ __aicore__ void soft_margin_loss(GM_ADDR selfInput, GM_ADDR targetInput,
                                             GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftMarginLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftMarginLossTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(SoftMarginLossTilingKey::TILING_KEY_FLOAT32_NONE)) {
        NsSoftMarginLoss::SoftMarginLossNone op;
        op.Init(selfInput, targetInput, output, &tilingData);
        op.Process();
    }
    // Iteration 2: FLOAT32_REDUCE (mean/sum with workspace cross-core reduction)
    if constexpr (schMode == static_cast<uint32_t>(SoftMarginLossTilingKey::TILING_KEY_FLOAT32_REDUCE)) {
        NsSoftMarginLoss::SoftMarginLossReduce op;
        op.Init(selfInput, targetInput, output, workspace, &tilingData);
        op.Process();
    }
    // Iteration 3: FLOAT16_NONE
    if constexpr (schMode == static_cast<uint32_t>(SoftMarginLossTilingKey::TILING_KEY_FLOAT16_NONE)) {
        NsSoftMarginLoss::SoftMarginLossNoneFp16 op;
        op.Init(selfInput, targetInput, output, &tilingData);
        op.Process();
    }
    // Iteration 3: FLOAT16_REDUCE
    if constexpr (schMode == static_cast<uint32_t>(SoftMarginLossTilingKey::TILING_KEY_FLOAT16_REDUCE)) {
        NsSoftMarginLoss::SoftMarginLossReduceFp16 op;
        op.Init(selfInput, targetInput, output, workspace, &tilingData);
        op.Process();
    }
}
