/*!
 * \file max_unpool3d_fused_tiling_data.h
 * \brief tiling data struct
 */
#ifndef __MAX_UNPOOL3D_FUSED_TILING_DATA_H__
#define __MAX_UNPOOL3D_FUSED_TILING_DATA_H__

struct MaxUnpool3dFusedTilingData {
    int64_t rows;          // 独立散射行数 = N*C
    int64_t m;             // 每行输出元素数
    int64_t k;             // 每行更新元素数
    int64_t tileLen;       // 单个输出 tile 的元素数（2 的幂）
    int64_t numTiles;      // ceil(m / tileLen)
    int64_t shift;         // log2(tileLen)
    int64_t usedCoreNum;   // 实际使用核数 = min(rows, coreNum)
    int64_t frontCoreNum;  // 前 frontCoreNum 个核各多处理 1 行
    int64_t rowsPerCore;   // 每核基础行数
    int64_t fifoDepth;     // 每桶 UB FIFO 深度 D（16 的倍数）
    int64_t bktStride;     // 每核 GM 桶区容量(条目数) = k + 16*numTiles
};
#endif
