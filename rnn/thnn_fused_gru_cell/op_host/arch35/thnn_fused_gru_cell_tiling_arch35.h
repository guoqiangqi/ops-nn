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
 * thnn_fused_gru_cell_package/op_host/arch35/thnn_fused_gru_cell_tiling_arch35.h
 * =============================================================================
 * Role: Tiling compile-time info header for ThnnFusedGruCell on arch35
 *        (Ascend 950).  Declares the ThnnFusedGruCellCompileInfo struct that
 *        TilingParse (TilingPrepareForThnnFusedGruCell, graph-compile time)
 *        fills and the runtime TilingFunc reads via
 *        context->GetCompileInfo<ThnnFusedGruCellCompileInfo>().
 *
 *        The runtime tiling entry lives in thnn_fused_gru_cell_tiling_arch35.cpp
 *        (TilingFuncThnnFusedGruCell, registered via
 *        IMPL_OP_OPTILING(ThnnFusedGruCell).Tiling(...).TilingParse<...>(...))
 *        and implements DESIGN.md §9「Host 侧 Tiling 方案」+ §8「分支判定与
 *        场景覆盖」:
 *          - §9.7 校验链（空指针 → dtype → format → 维度上限 → shape 关系，
 *            任一失败报错返回，先于 tilingKey 路由）；
 *          - §9.7 空 Tensor 防御兜底（numel==0 → totalTiles=0/numCores=0 +
 *            SetBlockDim(1)，严禁 SetBlockDim(0)）；
 *          - §9.6 PadAndSqueezeGateSpace（门控元素空间 (B,H)，左补 1 至 RANK=4）；
 *          - §9.8 FindSplitAxis UB 单切分（perBufElems 按 fp32 口径 = 13104）+
 *            §9.9 MultiCoreSplit 核间均衡（numCores = min(totalTiles, coreNum)）；
 *          - §9.11 填 ThnnFusedGruCellTilingData<4>（§7 字段，不增不删）+
 *            SetBlockDim(numCores) + SetTilingKey(GET_TPL_TILING_KEY(RANK_4)) →
 *            key=0（dtype 不进 tilingKey，范式红线 §6）；
 *          - §9.10/§9.11 workspace[0] = 0（无 Host 侧 Workspace 需求，显式置零）。
 *
 * Contents:
 *   - Include guard: THNN_FUSED_GRU_CELL_TILING_ARCH35_H
 *   - struct ThnnFusedGruCellCompileInfo { uint64_t coreNum; uint64_t ubSize; }
 *     (byte layout pinned by DESIGN.md §9.12; the tiling UT injects a
 *     byte-compatible mirror through OpTilingContextBuilder::CompileInfo).
 *
 * Operator name variants:
 *   - PascalCase:   ThnnFusedGruCell
 *   - snake_case:   thnn_fused_gru_cell
 *   - UPPER_SNAKE:  THNN_FUSED_GRU_CELL
 *   - camelCase:    thnnFusedGruCell
 *
 * To create a new operator (e.g. FooBar), replace:
 *   THNN_FUSED_GRU_CELL_TILING_ARCH35_H → FOO_BAR_TILING_ARCH35_H
 *   ThnnFusedGruCellCompileInfo → FooBarCompileInfo
 * =============================================================================
 */

#ifndef THNN_FUSED_GRU_CELL_TILING_ARCH35_H
#define THNN_FUSED_GRU_CELL_TILING_ARCH35_H

#include <cstdint>

namespace optiling {

/**
 * ThnnFusedGruCellCompileInfo — platform information for the tiling compile
 * phase (DESIGN.md §9.12).  Populated once by TilingPrepareForThnnFusedGruCell()
 * at graph-compile time and read-only at runtime by the TilingFunc.
 *
 * Fields:
 *   coreNum — number of available AIV (AI Vector) cores on the NPU
 *             (PlatformAscendC::GetCoreNumAiv; 核数)
 *   ubSize  — per-core Unified Buffer size in bytes
 *             (PlatformAscendC::GetCoreMemSize(UB); ascend950 名义 262144 →
 *             perBufBytes = (ubSize / PHYS_NODES=5) & ~31 = 52416, DESIGN §9.2)
 *
 * Layout constraint: must stay exactly { uint64_t; uint64_t } — the tiling UT
 * injects a byte-compatible mirror struct, and the aclnn 通路 may skip
 * TilingParse entirely (GetCompileInfo returns null → the TilingFunc falls back
 * to GetPlatformInfo() + PlatformAscendC).
 */
struct ThnnFusedGruCellCompileInfo {
    uint64_t coreNum; // AIV 核数（GetCoreNumAiv）
    uint64_t ubSize;  // per-core UB 字节数（GetCoreMemSize(UB)）
};

} // namespace optiling

#endif // THNN_FUSED_GRU_CELL_TILING_ARCH35_H
