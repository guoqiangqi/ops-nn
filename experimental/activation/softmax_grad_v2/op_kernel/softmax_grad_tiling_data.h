    /**
     * SoftmaxGradV2 tiling data struct (host/kernel shared), extracted from softmax_grad_v2.h
     */
    #ifndef SOFTMAX_GRAD_TILING_DATA_H
    #define SOFTMAX_GRAD_TILING_DATA_H

    struct SoftmaxGradV2TilingData {
    int64_t batchSize;    // N: 行数 = ∏(非归约维)
    int64_t lastDimSize;  // D: 每行长度 = ∏(归约维)
    uint32_t needCoreNum; // 使用的 AICORE 核数
    uint32_t tileSize;    // D 方向每次处理的最大元素数（可由 Host 预估）
};

    #endif // SOFTMAX_GRAD_TILING_DATA_H
