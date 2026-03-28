#ifndef _SOFT_SHRINK_GRAD_TILING_DATA_H_
#define _SOFT_SHRINK_GRAD_TILING_DATA_H_

struct SoftShrinkGradTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    float lambd = 0.5f;
};

#endif
