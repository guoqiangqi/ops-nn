#ifndef OPS_OP_KERNEL_SWIGLU_GATED_MLP_TILING_H_
#define OPS_OP_KERNEL_SWIGLU_GATED_MLP_TILING_H_
#include "adv_api/kernel_tiling.h"

namespace optiling {
constexpr uint64_t SGM_TILING_KEY_FP16 = 0;
constexpr uint64_t SGM_TILING_KEY_BF16 = 1;
constexpr uint64_t SGM_TILING_KEY_FP32 = 2;

struct SwigluGatedMlpTilingData {
    uint64_t m;
    uint64_t k;
    uint64_t n;
    uint64_t twoN;
    uint64_t baseM;
    uint64_t baseN;
    uint64_t mBlockCnt;
    uint64_t nBlockCnt;
    uint64_t totalBlockCnt;
    uint32_t hasBias;
    uint32_t transposeWeight;
    uint32_t usedCoreNum;
    uint32_t reserved;
    TCubeTiling mmTiling;
};
}  // namespace optiling
#endif
