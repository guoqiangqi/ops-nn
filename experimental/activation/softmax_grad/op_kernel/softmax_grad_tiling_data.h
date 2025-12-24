#ifndef SOFTMAX_GRAD_TILING_DATA_H
#define SOFTMAX_GRAD_TILING_DATA_H

struct SoftmaxGradTilingData {
    int64_t outer;      // ∏ shape[0:axis)
    int64_t axisSize;   // shape[axis]
    int64_t inner;      // ∏ shape(axis+1:)
    uint32_t needCoreNum;
    uint32_t tileSize;  // axis 方向每次处理元素数（<= PP_ELEMENT_NUM）
};

#endif // SOFTMAX_GRAD_TILING_DATA_H
