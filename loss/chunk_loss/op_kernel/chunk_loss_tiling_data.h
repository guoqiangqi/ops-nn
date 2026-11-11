/**
 * Kernel-side tiling mirror of op_host/chunk_loss_tiling.h.
 * Kept under op_kernel so opc/src_copy can see it (no ../op_host in the package tree).
 */
#ifndef CHUNK_LOSS_TILING_DATA_H_
#define CHUNK_LOSS_TILING_DATA_H_

#include "kernel_tiling/kernel_tiling.h"

#ifndef __CCE_KT_KERNEL__
#include <cstdint>
#endif

struct ChunkLossTilingData {
    uint32_t m;
    uint32_t h;
    uint32_t v;
    uint32_t aicNum;
    float alpha;
    int64_t ignoreIndex;
};

#endif
