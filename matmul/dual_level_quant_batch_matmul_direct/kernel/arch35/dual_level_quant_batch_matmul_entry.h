/**
 * dual_level_quant_batch_matmul_entry.h
 *
 * <<<>>> direct-invoke entry points for dual_level_quant_batch_matmul.
 * Provides 4 variants: fp16/bf16 output × no-bias/bias.
 */
#ifndef DUAL_LEVEL_QUANT_BATCH_MATMUL_ENTRY_H
#define DUAL_LEVEL_QUANT_BATCH_MATMUL_ENTRY_H

#include "../dual_level_quant_batch_matmul_local_deps.h"
#include "../dual_level_quant_batch_matmul_tilingdata.h"
#include "dual_level_quant_batch_matmul_basic_block_controller.h"

using DualLevelQuantBatchMatmul::Arch35::DualLevelQuantBatchMatmulBasicBlockController;

// Helper macro for common kernel preamble
#define ENTRY_PREAMBLE() \
    if (workspace == nullptr) return; \
    AscendC::InitSocState(); \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

// ============================================================================
// fp16 output, no bias
// ============================================================================
__global__ __aicore__ void dual_level_quant_batch_matmul_fp16(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1L0Scale, GM_ADDR x1L1Scale,
    GM_ADDR x2L0Scale, GM_ADDR x2L1Scale,
    GM_ADDR y, GM_ADDR workspace,
    const DualLevelQuantBatchMatmulBasicTilingData tilingData)
{
#if !defined(__NPU_HOST__)
    ENTRY_PREAMBLE();
    DualLevelQuantBatchMatmulBasicBlockController<
        fp4x2_e2m1_t, fp4x2_e2m1_t, AscendC::fp8_e8m0_t, float, AscendC::fp8_e8m0_t, float,
        float, half, false, true, false> op;
    op.Init(x1, x2, x1L0Scale, x1L1Scale, x2L0Scale, x2L1Scale, nullptr, y, &tilingData);
    op.Process();
#endif
}

// ============================================================================
// fp16 output, with bias
// ============================================================================
__global__ __aicore__ void dual_level_quant_batch_matmul_fp16_bias(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1L0Scale, GM_ADDR x1L1Scale,
    GM_ADDR x2L0Scale, GM_ADDR x2L1Scale,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
    const DualLevelQuantBatchMatmulBasicTilingData tilingData)
{
#if !defined(__NPU_HOST__)
    ENTRY_PREAMBLE();
    DualLevelQuantBatchMatmulBasicBlockController<
        fp4x2_e2m1_t, fp4x2_e2m1_t, AscendC::fp8_e8m0_t, float, AscendC::fp8_e8m0_t, float,
        float, half, false, true, true> op;
    op.Init(x1, x2, x1L0Scale, x1L1Scale, x2L0Scale, x2L1Scale, bias, y, &tilingData);
    op.Process();
#endif
}

// ============================================================================
// bf16 output, no bias
// ============================================================================
__global__ __aicore__ void dual_level_quant_batch_matmul_bf16(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1L0Scale, GM_ADDR x1L1Scale,
    GM_ADDR x2L0Scale, GM_ADDR x2L1Scale,
    GM_ADDR y, GM_ADDR workspace,
    const DualLevelQuantBatchMatmulBasicTilingData tilingData)
{
#if !defined(__NPU_HOST__)
    ENTRY_PREAMBLE();
    DualLevelQuantBatchMatmulBasicBlockController<
        fp4x2_e2m1_t, fp4x2_e2m1_t, AscendC::fp8_e8m0_t, float, AscendC::fp8_e8m0_t, float,
        float, bfloat16_t, false, true, false> op;
    op.Init(x1, x2, x1L0Scale, x1L1Scale, x2L0Scale, x2L1Scale, nullptr, y, &tilingData);
    op.Process();
#endif
}

// ============================================================================
// bf16 output, with bias
// ============================================================================
__global__ __aicore__ void dual_level_quant_batch_matmul_bf16_bias(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1L0Scale, GM_ADDR x1L1Scale,
    GM_ADDR x2L0Scale, GM_ADDR x2L1Scale,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
    const DualLevelQuantBatchMatmulBasicTilingData tilingData)
{
#if !defined(__NPU_HOST__)
    ENTRY_PREAMBLE();
    DualLevelQuantBatchMatmulBasicBlockController<
        fp4x2_e2m1_t, fp4x2_e2m1_t, AscendC::fp8_e8m0_t, float, AscendC::fp8_e8m0_t, float,
        float, bfloat16_t, false, true, true> op;
    op.Init(x1, x2, x1L0Scale, x1L1Scale, x2L0Scale, x2L1Scale, bias, y, &tilingData);
    op.Process();
#endif
}

#endif // DUAL_LEVEL_QUANT_BATCH_MATMUL_ENTRY_H
