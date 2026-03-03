#ifndef L1_LOSS_GRAD_TILING_DATA_H
#define L1_LOSS_GRAD_TILING_DATA_H

#include <cstdint>

struct L1LossGradTilingData {
    uint64_t smallCoreDataNum;
    uint64_t bigCoreDataNum;
    uint64_t finalBigTileNum;
    uint64_t finalSmallTileNum;
    uint64_t tileDataNum;
    uint64_t smallTailDataNum;
    uint64_t bigTailDataNum;
    uint64_t tailBlockNum;
    float scaleValue;
    uint64_t dtype;
};
#endif