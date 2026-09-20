/**
 * =============================================================================
 * ops-nn/optim/lstm_block_cell_grad/op_kernel/arch35/lstm_block_cell_grad.cpp
 * =============================================================================
 * Role: Ascend C kernel entry point for LSTMBlockCellGrad on arch35 (Ascend
 *        950).  TilingKey-templated entry (proto.md §3 / DevView.md「Kernel
 *        入口分发骨架」, quoted verbatim by Kernel.md §1):
 *
 *        template <int32_t DTYPE, bool USE_PEEPHOLE> LSTMBlockCellGrad —
 *        the two TPL parameters map one-to-one (and in order) onto the
 *        tilingKey bit segments declared in lstm_block_cell_grad_struct.h
 *        (DTYPE bit[0..1] / USE_PEEPHOLE bit[2]); instantiated for all 4
 *        tilingKey combinations {0, 1, 4, 5} via the ASCENDC_TPL_SEL rows.
 *
 *        The DTYPE segment resolves to the C++ dtype T at compile time
 *        (float32 -> float / float16 -> half); the kernel body therefore has
 *        zero runtime dtype/attr branching (DevView.md「def 驱动 dtype 设计」).
 *
 * Contents:
 *   - REGISTER_NONE_TILING + KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)
 *     + GET_TILING_DATA_WITH_STRUCT(LSTMBlockCellGradTilingData, ...): the
 *     13-field design TilingData (Task 25, shared with the host TilingFunc).
 *   - if constexpr dispatch to NsLSTMBlockCellGrad::LSTMBlockCellGradKernel
 *     <float/half, USE_PEEPHOLE> Init/Process (Task 28.1.4 implementation).
 *
 * Parameters (GM_ADDR = device global-memory pointers; order = OpDef order):
 *   16 inputs  : x, cs_prev, h_prev, w, wci, wcf, wco, b,
 *                i, cs, f, o, ci, co, cs_grad, h_grad
 *   5 outputs  : cs_prev_grad, dicfo, wci_grad, wcf_grad, wco_grad
 *   workspace  — device workspace buffer (no user segment for key=0)
 *   tiling     — serialised LSTMBlockCellGradTilingData (host TilingFunc)
 *
 * Operator name variants:
 *   - OpType / entry: LSTMBlockCellGrad  (verbatim TF name; opInterface.value
 *     in the OpDef binds this entry symbol, proto.md §3)
 *   - snake_case:     lstm_block_cell_grad (test project names, tf_plugin file)
 *   - UPPER_SNAKE:    LSTM_BLOCK_CELL_GRAD
 *   - camelCase:      lstmBlockCellGrad
 * =============================================================================
 */

#include "kernel_operator.h"
#include "lstm_block_cell_grad_struct.h"       // TPL DECL/SEL — tilingKey {0,1,4,5} instances
#include "lstm_block_cell_grad.h"       // unified kernel class template (Task 28.1.4)
#include "lstm_block_cell_grad_tiling_data.h"  // 13-field TilingData summary struct

/**
 * LSTMBlockCellGrad: tilingKey-templated kernel entry (proto.md §3).
 *
 * Template parameters (one-to-one with the tilingKey bit segments, in order —
 * lstm_block_cell_grad_struct.h):
 *   DTYPE        — 0 = float32 (组合 1), 1 = float16 (组合 2)
 *   USE_PEEPHOLE — the use_peephole attr (bit[2])
 */
template <int32_t DTYPE, bool USE_PEEPHOLE>
__global__ __aicore__ void LSTMBlockCellGrad(
    GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w,
    GM_ADDR wci, GM_ADDR wcf, GM_ADDR wco, GM_ADDR b,
    GM_ADDR i, GM_ADDR cs, GM_ADDR f, GM_ADDR o, GM_ADDR ci, GM_ADDR co,
    GM_ADDR cs_grad, GM_ADDR h_grad,
    GM_ADDR cs_prev_grad, GM_ADDR dicfo, GM_ADDR wci_grad, GM_ADDR wcf_grad, GM_ADDR wco_grad,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // REGISTER_NONE_TILING must precede GET_TILING_DATA_WITH_STRUCT (the macro
    // resolves the struct type name; see broadcast-kernel-entrance.md).
    REGISTER_NONE_TILING;

    // AIV-only task type — mandatory for TPL-templated kernels.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    AscendC::TPipe pipe;

    // Deserialise the TilingData summary struct (design 13-field layout,
    // shared with the host TilingFunc).
    GET_TILING_DATA_WITH_STRUCT(LSTMBlockCellGradTilingData, tilingData, tiling);

    // TPL template parameters -> kernel instance mapping: the DTYPE segment
    // resolves to the C++ dtype at compile time, USE_PEEPHOLE to bool; no
    // runtime dtype/attr branching inside the kernel body.
    if constexpr (DTYPE == LSTM_BLOCK_CELL_GRAD_DTYPE_FP32) {          // 组合 1：float32 -> key 0/4
        NsLSTMBlockCellGrad::LSTMBlockCellGradKernel<float, USE_PEEPHOLE> op;
        op.Init(cs_prev, wci, wcf, wco, i, cs, f, o, ci, co, cs_grad, h_grad,
                cs_prev_grad, dicfo, wci_grad, wcf_grad, wco_grad, workspace, &tilingData, &pipe);
        op.Process();
    } else if constexpr (DTYPE == LSTM_BLOCK_CELL_GRAD_DTYPE_FP16) {   // 组合 2：float16 -> key 1/5
        NsLSTMBlockCellGrad::LSTMBlockCellGradKernel<half, USE_PEEPHOLE> op;
        op.Init(cs_prev, wci, wcf, wco, i, cs, f, o, ci, co, cs_grad, h_grad,
                cs_prev_grad, dicfo, wci_grad, wcf_grad, wco_grad, workspace, &tilingData, &pipe);
        op.Process();
    }
    // bfloat16 / fp64 / integer dtypes are rejected by the host-side dtype
    // validation (dtype_not_supported, Interface.md) — unreachable here.
    // x / h_prev / w / b do not enter the gradient formulas (Overview.md
    // 「算子定义」: their gradients are rebuilt by the caller via one dicfo
    // matmul outside the operator); they only participate in the host-side
    // shape contract checks — not copied in, not consumed: explicit (void)
    // to silence -Werror=unused-parameter.
    (void)x;
    (void)h_prev;
    (void)w;
    (void)b;
}
