/**
 * dual_level_quant_batch_matmul_launcher.cpp
 *
 * Compiled with -xasc. Provides host-callable launch wrappers.
 */

#include "kernel/arch35/dual_level_quant_batch_matmul_entry.h"
#include "kernel/dual_level_quant_batch_matmul_tilingdata.h"

void launch_dual_level_quant_batch_matmul_fp16(
    uint8_t* x1, uint8_t* x2,
    uint8_t* x1L0Scale, uint8_t* x1L1Scale,
    uint8_t* x2L0Scale, uint8_t* x2L1Scale,
    uint8_t* y, uint8_t* workspace,
    const DualLevelQuantBatchMatmulBasicTilingData& tilingData,
    uint32_t blockDim, void* stream)
{
    dual_level_quant_batch_matmul_fp16<<<blockDim, nullptr, stream>>>(
        (GM_ADDR)x1, (GM_ADDR)x2,
        (GM_ADDR)x1L0Scale, (GM_ADDR)x1L1Scale,
        (GM_ADDR)x2L0Scale, (GM_ADDR)x2L1Scale,
        (GM_ADDR)y, (GM_ADDR)workspace, tilingData);
}

void launch_dual_level_quant_batch_matmul_fp16_bias(
    uint8_t* x1, uint8_t* x2,
    uint8_t* x1L0Scale, uint8_t* x1L1Scale,
    uint8_t* x2L0Scale, uint8_t* x2L1Scale,
    uint8_t* bias, uint8_t* y, uint8_t* workspace,
    const DualLevelQuantBatchMatmulBasicTilingData& tilingData,
    uint32_t blockDim, void* stream)
{
    dual_level_quant_batch_matmul_fp16_bias<<<blockDim, nullptr, stream>>>(
        (GM_ADDR)x1, (GM_ADDR)x2,
        (GM_ADDR)x1L0Scale, (GM_ADDR)x1L1Scale,
        (GM_ADDR)x2L0Scale, (GM_ADDR)x2L1Scale,
        (GM_ADDR)bias, (GM_ADDR)y, (GM_ADDR)workspace, tilingData);
}

void launch_dual_level_quant_batch_matmul_bf16(
    uint8_t* x1, uint8_t* x2,
    uint8_t* x1L0Scale, uint8_t* x1L1Scale,
    uint8_t* x2L0Scale, uint8_t* x2L1Scale,
    uint8_t* y, uint8_t* workspace,
    const DualLevelQuantBatchMatmulBasicTilingData& tilingData,
    uint32_t blockDim, void* stream)
{
    dual_level_quant_batch_matmul_bf16<<<blockDim, nullptr, stream>>>(
        (GM_ADDR)x1, (GM_ADDR)x2,
        (GM_ADDR)x1L0Scale, (GM_ADDR)x1L1Scale,
        (GM_ADDR)x2L0Scale, (GM_ADDR)x2L1Scale,
        (GM_ADDR)y, (GM_ADDR)workspace, tilingData);
}

void launch_dual_level_quant_batch_matmul_bf16_bias(
    uint8_t* x1, uint8_t* x2,
    uint8_t* x1L0Scale, uint8_t* x1L1Scale,
    uint8_t* x2L0Scale, uint8_t* x2L1Scale,
    uint8_t* bias, uint8_t* y, uint8_t* workspace,
    const DualLevelQuantBatchMatmulBasicTilingData& tilingData,
    uint32_t blockDim, void* stream)
{
    dual_level_quant_batch_matmul_bf16_bias<<<blockDim, nullptr, stream>>>(
        (GM_ADDR)x1, (GM_ADDR)x2,
        (GM_ADDR)x1L0Scale, (GM_ADDR)x1L1Scale,
        (GM_ADDR)x2L0Scale, (GM_ADDR)x2L1Scale,
        (GM_ADDR)bias, (GM_ADDR)y, (GM_ADDR)workspace, tilingData);
}
