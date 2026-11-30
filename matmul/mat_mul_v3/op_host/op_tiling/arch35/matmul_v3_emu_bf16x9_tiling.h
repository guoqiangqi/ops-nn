/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file matmul_v3_emu_bf16x9_tiling.h
 * \brief FP32 emulated BF16x9 high-precision matmul tiling template (arch3510).
 *        AIV split -> wks GM -> AIC 9-mmad -> wks GM -> AIV merge (MIX 1:2).
 */
#pragma once

#include "matmul_v3_base_tiling_advanced.h"

namespace optiling {
namespace matmul_v3_advanced {

class MatMulV3EmuBf16x9Tiling : public MatMulV3BaseTiling {
public:
    MatMulV3EmuBf16x9Tiling(gert::TilingContext* context, MatMulTilingCfg& cfg) : MatMulV3BaseTiling(context, cfg) {};

    ~MatMulV3EmuBf16x9Tiling() override = default;

protected:
    bool IsCapable() override;

    ge::graphStatus DoOpTiling() override;

    uint64_t GetTilingKey() const override;

    ge::graphStatus GetTilingData(TilingResult& tiling) const override;

    std::vector<size_t> GetWorkspaceSize() const override;

    ge::graphStatus GetTilingDataProcess(MatMulEmuBf16x9TilingData& tilingData) const override;

private:
    // Tile geometry: 16-mult, budgets from emu_wks_layout.h
    //   L0C: baseM*baseN <= 16384 (4 fp32 buckets)
    //   L0A/L0B: baseM*baseK <= 10922 / baseK*baseN <= 10922 (3 slots each)
    //   L1: 6*(teA+teB)*2B <= 512KB
    //   UB: 6*max(teA,teB) B <= 248KB
    static constexpr uint64_t EMU_TILE_CAP = 128UL;
    static constexpr uint64_t EMU_KL0 = 64UL;
    static constexpr uint64_t EMU_L0A_LIMIT = 10922UL;
    static constexpr uint64_t EMU_L0C_LIMIT = 16384UL;
    static constexpr uint64_t EMU_L1_SIZE = 512UL * 1024UL;
    static constexpr uint64_t EMU_UB_LIMIT = 248UL * 1024UL;
    static constexpr uint64_t EMU_BASIC_BLOCK = 16UL;
    static constexpr uint64_t EMU_PAD_TOL_DEN = 8UL; // rel padding tolerance 1/8
    static constexpr uint64_t EMU_KSPLIT_MAX = 8UL;
    static constexpr uint64_t SINGLE_KT_AUTO_TARGET = 8UL; // 8 segments/chunk (512 K elems, reference AUTO_SINGLEKT)
    static constexpr uint64_t EMU_WORKSPACE_ALIGN = 512UL;

    uint64_t baseM_ = 0;
    uint64_t baseN_ = 0;
    uint64_t baseK_ = 0;
    uint64_t kSplit_ = 1UL;
    uint64_t singleKT_ = 0UL;
    uint64_t waves_ = 1UL;
    uint64_t numAic_ = 0UL;
    uint64_t aivLanes_ = 0UL;
    uint64_t workspaceBytes_ = 0;

    uint64_t PickTileEdge(uint64_t v) const;
    uint64_t PickBaseK() const;
    void CalcKSplit();
    void CalcSingleKT();
    void CalcWaves();
    uint64_t CalcWorkspaceBytes() const;
};

} // namespace matmul_v3_advanced
} // namespace optiling
