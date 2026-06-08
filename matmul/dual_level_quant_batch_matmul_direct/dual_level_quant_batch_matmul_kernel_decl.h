/**
 * dual_level_quant_batch_matmul_kernel_decl.h
 *
 * Host-compatible forward declarations for kernel entry points.
 * This file does NOT include any device-only SDK headers.
 * It only declares the kernel functions so that host code can launch them via <<<>>>.
 */
#ifndef DUAL_LEVEL_QUANT_BATCH_MATMUL_KERNEL_DECL_H
#define DUAL_LEVEL_QUANT_BATCH_MATMUL_KERNEL_DECL_H

#include <cstdint>
#include "kernel/dual_level_quant_batch_matmul_tilingdata.h"

// GM_ADDR is the Ascend C global memory pointer type.
// On the host side with BiSheng compiler, it resolves to __gm__ uint8_t*
// which is compatible with device pointers from aclrtMalloc.
typedef __gm__ uint8_t* GM_ADDR;

// Kernel entry point declarations (defined in entry.h, compiled with -xasc)
__global__ __aicore__ void dual_level_quant_batch_matmul_fp16(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Level0Scale, GM_ADDR x1Level1Scale,
    GM_ADDR x2Level0Scale, GM_ADDR x2Level1Scale,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
    const DualLevelQuantBatchMatmulBasicTilingData tilingData);

__global__ __aicore__ void dual_level_quant_batch_matmul_bf16(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Level0Scale, GM_ADDR x1Level1Scale,
    GM_ADDR x2Level0Scale, GM_ADDR x2Level1Scale,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
    const DualLevelQuantBatchMatmulBasicTilingData tilingData);

#endif // DUAL_LEVEL_QUANT_BATCH_MATMUL_KERNEL_DECL_H
