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
    // Tile geometry (device-swept rules on the emu kernel budgets, see
    // emu_wks_layout.h): 16-mult baseM/baseN/baseK, 16-mult kl0 dividing baseK.
    //   L0C: 4 fp32 buckets    -> baseM*baseN*4B <= l0CSize
    //   L0A/L0B: 3 beat slots  -> baseM*kl0*2B / kl0*baseN*2B <= l0ASize/l0BSize
    //   L1: 6+6 segment slots  -> 6*(baseM+baseN)*baseK*2B <= l1Size
    //   UB: prologue fp32+bf16 -> 6*max(baseM,baseN)*baseK bytes <= ubSize
    static constexpr uint64_t EMU_TILE_CAP = 128UL; // keeps kl0 at 64 and baseK headroom (device sweep)
    static constexpr uint64_t EMU_BASIC_BLOCK = 16UL;
    static constexpr uint64_t EMU_COMPONENT_COUNT = 3UL; // 3 BF16 components = 3 L0 slots / (3 x DB) L1 slots
    // L0C/acc bucket count: must match the kernel build (ops-tensor
    // emu_wks_layout.h EMU_WKS_ACC_COUNT). 3 = lossless normalized split
    // (default; 9 mmads fold into scale buckets 1 / 2^8 / 2^16), 4 = legacy
    // differential split (EMU_BF16X9_LEGACY_DIFF_SPLIT=1).
    static constexpr uint64_t EMU_ACC_COUNT = 3UL;
    static constexpr uint64_t EMU_BF16_SIZE = 2UL;
    static constexpr uint64_t EMU_FP32_SIZE = 4UL;
    static constexpr uint64_t EMU_PROLOGUE_BYTES_PER_ELEM = 6UL; // fp32 in + bf16 out
    static constexpr uint64_t EMU_KL0_MAX = 64UL;                // device-verified L0 beat cap
    static constexpr uint64_t EMU_KL0_ALIGN_BYTES = 256UL;       // kl0 floor alignment (256B of bf16)
    static constexpr uint64_t EMU_KL0_CANDIDATES[] = {128UL, 64UL, 32UL, 16UL};
    static constexpr uint64_t EMU_BEATS_MAX = 8UL;   // ASWT stepK cap (CalL1Tiling maxStepK)
    static constexpr uint64_t EMU_BASEK_MAX = 128UL; // 192 loses 8% on 1024x4096x256 (device sweep)
    static constexpr uint64_t EMU_KSPLIT_MAX = 8UL;
    static constexpr uint64_t
        EMU_SINGLE_CORE_K_MIN = 512UL; // L0C chunk floor in K elements (device-swept precision/perf knee)
    static constexpr uint64_t
        EMU_SINGLE_CORE_K_MAX = 4096UL; // L0C chunk cap (2*sqrt(groupK) rounded up, see CalcSingleKT)
    static constexpr uint64_t
        EMU_ACC_CNT_MAX = 8UL; // interleaved GM chains per (bucket, group, tile), long chains only
    static constexpr uint64_t EMU_ACC_REGION_MAX = 64UL * 1024UL * 1024UL; // accumulator region (= merge traffic) cap
    static constexpr uint64_t EMU_WORKSPACE_ALIGN = 512UL;

    uint64_t baseM_ = 0;
    uint64_t baseN_ = 0;
    uint64_t baseK_ = 0;
    uint64_t kl0_ = EMU_KL0_MAX;
    uint64_t kSplit_ = 1UL;
    uint64_t singleKT_ = 1UL; // segments per L0C chunk = singleCoreK / baseK
    uint64_t accCnt_ = 1UL;   // interleaved GM chains, exact (TwoSum) merge
    uint64_t waves_ = 1UL;
    uint64_t numAic_ = 0UL;
    uint64_t aivLanes_ = 0UL;
    uint64_t workspaceBytes_ = 0UL;

    void PickTileMN();
    uint64_t PickKL0() const;
    uint64_t PickBaseK(uint64_t kl0) const;
    void CalcKSplit();
    void CalcSingleKT();
    uint64_t CalcAccCnt() const;
    void CalcWaves();
    uint64_t CalcWorkspaceBytes() const;
};

} // namespace matmul_v3_advanced
} // namespace optiling
