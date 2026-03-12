#ifndef __PP_MATMUL_NZ_TILING_DATA_H__
#define __PP_MATMUL_NZ_TILING_DATA_H__

#include "kernel_tiling/kernel_tiling.h"

struct OpShapeNz {
    uint32_t batchSize;
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint32_t m0;
    uint32_t k0;
    uint32_t n0;
};

#pragma pack(push, 8)
struct PpMatmulFp16NzTilingData {
    OpShapeNz opShape;
    uint32_t mLoop;
    uint32_t kLoop;
    uint32_t nLoop;
    uint32_t coreLoop;
    uint32_t swizzlCount;
    uint32_t tilingKey;
    uint32_t blockDim;
    uint32_t swizzlDirect;
    uint32_t splitk;
};
#pragma pack(pop)

#endif
