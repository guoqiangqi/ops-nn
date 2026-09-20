/**
 * =============================================================================
 * ops-nn/optim/lstm_block_cell_grad/op_host/arch35/lstm_block_cell_grad_tiling_arch35.h
 * =============================================================================
 * Role: Header for the host-side tiling of the LSTMBlockCellGrad operator on
 *        the ascend950 (arch35) platform.  Contains the
 *        LSTMBlockCellGradCompileInfo struct (TilingParse carrier: coreNum /
 *        ubSize) and the declarations of the runtime tiling entry and the
 *        compile-time tiling prepare functions
 *        (docs/LstmBlockCellGrad/design/HostTiling.md §8).
 *
 * Contents:
 *   - Include guard: LSTM_BLOCK_CELL_GRAD_TILING_ARCH35_H
 *   - struct LSTMBlockCellGradCompileInfo — platform info carrier filled by
 *     TilingPrepareForLSTMBlockCellGrad() during graph compilation.
 *   - Declaration of optiling::TilingFuncLSTMBlockCellGrad(gert::TilingContext*)
 *     — the runtime tiling callback (HostTiling.md §9: platform query → shape
 *     extraction → negative validation → empty-tensor short-circuit → tilingKey
 *     determination → multi-core split → UB bTile×cTile solving → fill
 *     TilingData → SetTilingKey/SetBlockDim/SetWorkspaceSize；无 SyncAll，各分支均不设置 SetScheduleMode).
 *   - Declaration of optiling::TilingPrepareForLSTMBlockCellGrad(
 *     gert::TilingParseContext*) — compile-time platform info extraction.
 *
 * NOTE: the runtime TilingFunc does NOT consume LSTMBlockCellGradCompileInfo —
 *   platform facts (coreNum / ubSize / sysWorkspaceSize) are re-queried via
 *   context->GetPlatformInfo() + platform_ascendc::PlatformAscendC on every
 *   call (HostTiling.md §9; the aclnn/UT path may carry a stale or dummy
 *   CompileInfo, so the tiling math must never depend on it).
 *
 * Operator name variants:
 *   - PascalCase:   LSTMBlockCellGrad  (OpType / registration name)
 *   - snake_case:   lstm_block_cell_grad
 *   - UPPER_SNAKE:  LSTM_BLOCK_CELL_GRAD
 *   - camelCase:    lstmBlockCellGrad
 * =============================================================================
 */

#ifndef LSTM_BLOCK_CELL_GRAD_TILING_ARCH35_H
#define LSTM_BLOCK_CELL_GRAD_TILING_ARCH35_H

#include <cstdint>

// tiling_context.h / tiling_parse_context.h: gert::TilingContext /
// gert::TilingParseContext (and ge::graphStatus transitively).
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/tiling_parse_context.h"

namespace optiling {

/**
 * LSTMBlockCellGradCompileInfo — platform information for the tiling compile
 * phase.  Populated by TilingPrepareForLSTMBlockCellGrad() with platform
 * hardware facts (number of AIV cores, UB bytes per core); read-only during
 * tiling (the runtime TilingFunc does not depend on it, see file header NOTE).
 *
 * Fields:
 *   coreNum — number of available AIV (AI Vector) cores on the NPU
 *   ubSize  — size of the Unified Buffer (UB) in bytes per core
 */
struct LSTMBlockCellGradCompileInfo {
    uint64_t coreNum;  // AIV core count (HostTiling.md §5: batch-axis core split)
    uint64_t ubSize;   // UB bytes per core (HostTiling.md §4: bTile×cTile budget)
};

/**
 * TilingFuncLSTMBlockCellGrad: the runtime tiling callback for
 * LSTMBlockCellGrad on ascend950 (registered via
 * IMPL_OP_OPTILING(LSTMBlockCellGrad).Tiling(...)).
 *
 * Parameters:
 *   context — [in/out] tiling context providing input shapes/dtypes/attrs and
 *             platform info, and accepting LSTMBlockCellGradTilingData,
 *             tilingKey, blockDim, workspace sizes and schedule mode.
 *
 * Returns:
 *   ge::GRAPH_SUCCESS on success; ge::GRAPH_FAILED on negative validation
 *   (null input / rank violation / shape contract violation / dtype not
 *   supported — BranchRoute.md 分支优先级第 1 步, no tilingKey routing) or on
 *   invalid platform info / unsolvable UB budget (defensive).
 */
ge::graphStatus TilingFuncLSTMBlockCellGrad(gert::TilingContext* context);

/**
 * TilingPrepareForLSTMBlockCellGrad: compile-time preparation callback
 * (registered via IMPL_OP_OPTILING(LSTMBlockCellGrad)
 * .TilingParse<LSTMBlockCellGradCompileInfo>(...)).
 *
 * Fills LSTMBlockCellGradCompileInfo from the compile-time platform info.
 *
 * Returns:
 *   ge::GRAPH_SUCCESS on success, ge::GRAPH_FAILED on null context members.
 */
ge::graphStatus TilingPrepareForLSTMBlockCellGrad(gert::TilingParseContext* context);

} // namespace optiling

#endif // LSTM_BLOCK_CELL_GRAD_TILING_ARCH35_H
