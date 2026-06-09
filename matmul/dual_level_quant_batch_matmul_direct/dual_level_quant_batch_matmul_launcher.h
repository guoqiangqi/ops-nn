/**
 * dual_level_quant_batch_matmul_launcher.h
 *
 * Host-side declarations for kernel launch wrappers.
 */
#ifndef DUAL_LEVEL_QUANT_BATCH_MATMUL_LAUNCHER_H
#define DUAL_LEVEL_QUANT_BATCH_MATMUL_LAUNCHER_H

#include <cstdint>
#include "kernel/dual_level_quant_batch_matmul_tilingdata.h"

/**
 * Launch the MxFP4 x MxFP4 matmul kernel (fp16 output, no bias).
 */
void launch_dual_level_quant_batch_matmul_fp16(
    uint8_t* x1, uint8_t* x2,
    uint8_t* x1L0Scale, uint8_t* x1L1Scale,
    uint8_t* x2L0Scale, uint8_t* x2L1Scale,
    uint8_t* y, uint8_t* workspace,
    const DualLevelQuantBatchMatmulBasicTilingData& tilingData,
    uint32_t blockDim, void* stream);

/**
 * Launch the MxFP4 x MxFP4 matmul kernel (fp16 output, with bias).
 */
void launch_dual_level_quant_batch_matmul_fp16_bias(
    uint8_t* x1, uint8_t* x2,
    uint8_t* x1L0Scale, uint8_t* x1L1Scale,
    uint8_t* x2L0Scale, uint8_t* x2L1Scale,
    uint8_t* bias, uint8_t* y, uint8_t* workspace,
    const DualLevelQuantBatchMatmulBasicTilingData& tilingData,
    uint32_t blockDim, void* stream);

/**
 * Launch the MxFP4 x MxFP4 matmul kernel (bf16 output, no bias).
 */
void launch_dual_level_quant_batch_matmul_bf16(
    uint8_t* x1, uint8_t* x2,
    uint8_t* x1L0Scale, uint8_t* x1L1Scale,
    uint8_t* x2L0Scale, uint8_t* x2L1Scale,
    uint8_t* y, uint8_t* workspace,
    const DualLevelQuantBatchMatmulBasicTilingData& tilingData,
    uint32_t blockDim, void* stream);

/**
 * Launch the MxFP4 x MxFP4 matmul kernel (bf16 output, with bias).
 */
void launch_dual_level_quant_batch_matmul_bf16_bias(
    uint8_t* x1, uint8_t* x2,
    uint8_t* x1L0Scale, uint8_t* x1L1Scale,
    uint8_t* x2L0Scale, uint8_t* x2L1Scale,
    uint8_t* bias, uint8_t* y, uint8_t* workspace,
    const DualLevelQuantBatchMatmulBasicTilingData& tilingData,
    uint32_t blockDim, void* stream);

#endif // DUAL_LEVEL_QUANT_BATCH_MATMUL_LAUNCHER_H
