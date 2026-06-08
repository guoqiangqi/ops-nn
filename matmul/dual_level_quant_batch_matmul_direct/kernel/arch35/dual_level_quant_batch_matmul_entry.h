/**
 * dual_level_quant_batch_matmul_entry.h
 *
 * <<<>>> direct-invoke entry point for dual_level_quant_batch_matmul.
 *
 * Replaces the original extern "C" __global__ entry that used:
 *   - GET_TILING_DATA_WITH_STRUCT / KERNEL_TASK_TYPE_DEFAULT / REGISTER_TILING_DEFAULT
 *   - DTYPE_X1, DTYPE_X2 etc. macros from the registration framework
 *
 * Each entry function corresponds to one template variant from the original
 * ASCENDC_TPL_SEL configuration. Currently provides:
 *   - dual_level_quant_batch_matmul_fp16: MxFP4 x MxFP4, transA=false, transB=true, no bias, weight NZ, output fp16
 *   - dual_level_quant_batch_matmul_bf16: same but output bf16
 */
#ifndef DUAL_LEVEL_QUANT_BATCH_MATMUL_ENTRY_H
#define DUAL_LEVEL_QUANT_BATCH_MATMUL_ENTRY_H

#include "../dual_level_quant_batch_matmul_local_deps.h"
#include "../dual_level_quant_batch_matmul_tilingdata.h"
#include "dual_level_quant_batch_matmul_basic_block_controller.h"

using DualLevelQuantBatchMatmul::Arch35::DualLevelQuantBatchMatmulBasicBlockController;

// ============================================================================
// Entry: MxFP4 x MxFP4, transA=false, transB=true, no bias, weight NZ, output fp16
// ============================================================================
__global__ __aicore__ void dual_level_quant_batch_matmul_fp16(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Level0Scale, GM_ADDR x1Level1Scale,
    GM_ADDR x2Level0Scale, GM_ADDR x2Level1Scale,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
    const DualLevelQuantBatchMatmulBasicTilingData tilingData)
{
#if !defined(__NPU_HOST__)
    if (workspace == nullptr) {
        return;
    }

    AscendC::InitSocState();
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    DualLevelQuantBatchMatmulBasicBlockController<
        fp4x2_e2m1_t, fp4x2_e2m1_t,
        AscendC::fp8_e8m0_t, float,
        AscendC::fp8_e8m0_t, float,
        float, half,
        false, true, false>
        op;
    op.Init(x1, x2, x1Level0Scale, x1Level1Scale, x2Level0Scale, x2Level1Scale, bias, y, &tilingData);
    op.Process();
#endif
}

// ============================================================================
// Entry: MxFP4 x MxFP4, transA=false, transB=true, no bias, weight NZ, output bf16
// ============================================================================
__global__ __aicore__ void dual_level_quant_batch_matmul_bf16(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Level0Scale, GM_ADDR x1Level1Scale,
    GM_ADDR x2Level0Scale, GM_ADDR x2Level1Scale,
    GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
    const DualLevelQuantBatchMatmulBasicTilingData tilingData)
{
#if !defined(__NPU_HOST__)
    if (workspace == nullptr) {
        return;
    }

    AscendC::InitSocState();
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    DualLevelQuantBatchMatmulBasicBlockController<
        fp4x2_e2m1_t, fp4x2_e2m1_t,
        AscendC::fp8_e8m0_t, float,
        AscendC::fp8_e8m0_t, float,
        float, bfloat16_t,
        false, true, false>
        op;
    op.Init(x1, x2, x1Level0Scale, x1Level1Scale, x2Level0Scale, x2Level1Scale, bias, y, &tilingData);
    op.Process();
#endif
}

#endif // DUAL_LEVEL_QUANT_BATCH_MATMUL_ENTRY_H
