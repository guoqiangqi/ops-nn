/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * =============================================================================
 * thnn_fused_gru_cell_package/op_kernel/arch35/thnn_fused_gru_cell_struct.h
 * =============================================================================
 * Role: Ascend C template parameter (TPL) declarations for ThnnFusedGruCell on
 *        arch35 (Ascend 950).  The kernel entry
 *        `template<int RANK> __global__ __aicore__ void thnn_fused_gru_cell(...)`
 *        (proto.md §3) is instantiated by the build system's inner TPL
 *        enumeration driven by the ASCENDC_TPL_* macros below.
 *
 * Contents (aligned with docs/thnn_fused_gru_cell/DESIGN.md §6.1):
 *   - THNN_FUSED_GRU_CELL_RANK_4 / THNN_FUSED_GRU_CELL_RANK_8: the two
 *     exhaustive values of the RANK template parameter.
 *   - ASCENDC_TPL_ARGS_DECL(ThnnFusedGruCell, ...): declares RANK as a UINT
 *     template parameter (default 8) enumerable over {4, 8}.
 *   - ASCENDC_TPL_SEL(...): instantiates only the RANK_4 row (tilingKey=0,
 *     sub-kernel suffix `_0`).  RANK_8 stays in the DECL enumeration domain as
 *     a designed gap: this operator's inputs are fixed rank ≤ 2 (effective
 *     rank ≤ 4 after pad-and-squeeze), so the host never selects RANK_8.
 *
 * TilingKey bit encoding (GET_TPL_TILING_KEY):
 *   UINT parameters are encoded by their index in the DECL enumeration list,
 *   not by their value: RANK_4 (value 4) → index 0 → tilingKey = 0.
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell  (ASCENDC_TPL_ARGS_DECL first argument)
 *   - snake_case:   thnn_fused_gru_cell
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 * =============================================================================
 */

#ifndef THNN_FUSED_GRU_CELL_STRUCT_H_
#define THNN_FUSED_GRU_CELL_STRUCT_H_

// template_argument.h: ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL macros.
#include "ascendc/host_api/tiling/template_argument.h"

// ---------------------------------------------------------------------------
// RANK template parameter exhaustive values
//   (paradigm convention: Rank=4 common case, Rank=8 fallback).
// ---------------------------------------------------------------------------
#define THNN_FUSED_GRU_CELL_RANK_4 4
#define THNN_FUSED_GRU_CELL_RANK_8 8

// ---------------------------------------------------------------------------
// ASCENDC_TPL_ARGS_DECL — declares the compile-time template argument list.
//   RANK is a UINT template parameter (default 8), UI_LIST enumerable {4, 8}.
//   Bit encoding: GET_TPL_TILING_KEY encodes by DECL list index —
//     value 4 → index 0 → tilingKey=0 (sub-kernel `_0`);
//     value 8 → index 1 → tilingKey=1 (not instantiated — designed gap).
// ---------------------------------------------------------------------------
ASCENDC_TPL_ARGS_DECL(ThnnFusedGruCell, ASCENDC_TPL_UINT_DECL(RANK, 8, ASCENDC_TPL_UI_LIST, THNN_FUSED_GRU_CELL_RANK_4,
                                                              THNN_FUSED_GRU_CELL_RANK_8));

// ---------------------------------------------------------------------------
// ASCENDC_TPL_SEL — template specialisation selectors.
//   Only the RANK_4 row is instantiated (tilingKey=0, sub-kernel suffix `_0`).
//   RANK_8 (index 1 → key=1) intentionally produces no ARGS_SEL block: this
//   operator's inputs are fixed rank ≤ 2 (rank≠2 is rejected by the front
//   validation chain), so effective rank is always ≤ 4 and the host never
//   selects RANK_8 — a designed gap recognised by the encoding mechanism.
// ---------------------------------------------------------------------------
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, THNN_FUSED_GRU_CELL_RANK_4)));

#endif // THNN_FUSED_GRU_CELL_STRUCT_H_
