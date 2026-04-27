#ifndef SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_DATA_H
#define SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_DATA_H

#include <cstdint>

struct SigmoidCrossEntropyWithLogitsGradV2TilingData {
    uint64_t smallCoreDataNum;
    uint64_t bigCoreDataNum;
    uint64_t finalBigTileNum;
    uint64_t finalSmallTileNum;
    uint64_t tileDataNum;
    uint64_t smallTailDataNum;
    uint64_t bigTailDataNum;
    uint64_t tailBlockNum;
    float globalScale;
    uint32_t has_weight;
    uint32_t has_pos_weight;
    uint32_t dtype_enum;
    uint32_t fp32_lite_mode;
};

#endif // SIGMOID_CROSS_ENTROPY_WITH_LOGITS_GRAD_V2_TILING_DATA_H
