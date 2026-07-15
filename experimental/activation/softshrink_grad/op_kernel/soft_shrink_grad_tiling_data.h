/*!
 * \file soft_shrink_grad_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _SOFTSHRINKGRAD_TILING_DATA_H_
#define _SOFTSHRINKGRAD_TILING_DATA_H_

struct SoftShrinkGradTilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 0;  // 每个核最多处理的元素数量
    int32_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
    float lambd = 0.5f;       // Softshrink 阈值
};
#endif
