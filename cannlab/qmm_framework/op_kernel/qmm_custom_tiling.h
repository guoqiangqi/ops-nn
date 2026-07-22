#ifndef QMM_CUSTOM_TILING_H
#define QMM_CUSTOM_TILING_H

#ifndef __CCE_AICORE__
#include <cstdint>
#endif

#include "kernel_tiling/kernel_tiling.h"

#pragma pack(push, 8)
struct alignas(8) QmmCustomTilingData {
    uint64_t localMemSize;
    TCubeTiling cubeTilingData;
    uint32_t isPertoken;
    uint32_t isPerTensor;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t ubCalcM;
    uint32_t ubCalcN;
};
#pragma pack(pop)

#endif // QMM_CUSTOM_TILING_H
