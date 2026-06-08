/**
 * dual_level_quant_batch_matmul_launcher.h
 *
 * Host-side declarations for kernel launch wrappers.
 * This header does NOT use any Ascend C device-only attributes.
 * GM_ADDR is typedef'd for use with -xasc compiled code.
 */
#ifndef DUAL_LEVEL_QUANT_BATCH_MATMUL_LAUNCHER_H
#define DUAL_LEVEL_QUANT_BATCH_MATMUL_LAUNCHER_H

#include <cstdint>
#include "kernel/dual_level_quant_batch_matmul_tilingdata.h"

/**
 * Launch the MxFP4 x MxFP4 matmul kernel (fp16 output) via <<<>>>.
 * All pointer arguments should be device memory addresses from aclrtMalloc.
 * Parameters use uint8_t* (compatible with GM_ADDR when compiled with -xasc).
 */
void launch_dual_level_quant_batch_matmul_fp16(
    uint8_t* x1, uint8_t* x2,
    uint8_t* x1Level0Scale, uint8_t* x1Level1Scale,
    uint8_t* x2Level0Scale, uint8_t* x2Level1Scale,
    uint8_t* bias, uint8_t* y,
    uint8_t* workspace,
    const DualLevelQuantBatchMatmulBasicTilingData& tilingData,
    uint32_t blockDim, void* stream);

#endif // DUAL_LEVEL_QUANT_BATCH_MATMUL_LAUNCHER_H
