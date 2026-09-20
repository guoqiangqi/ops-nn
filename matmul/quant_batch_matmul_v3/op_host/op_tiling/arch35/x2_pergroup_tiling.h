/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file x2_pergroup_tiling.h
 * \brief A8W8/A8W4 X2 Per-Group tiling strategy for 1952 (DAV_RESV).
 */
#pragma once

#include <cstdint>
#include <vector>

#include "../quant_batch_matmul_v3_tiling_base.h"
#include "quant_batch_matmul_v3_tiling_util.h"
#include "matmul/quant_batch_matmul_v3/op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"
// Provides the QuantBatchMatmulV3Arch35TilingKey namespace plus TPL_* / GET_TPL_TILING_KEY
#include "matmul/quant_batch_matmul_v3/op_kernel/arch35/quant_batch_matmul_v3_apt_tiling_key.h"

namespace optiling {

// Per-group quantization along K: each group runs one integer matmul followed by an on-the-fly FixPipe
// dequantization, and the per-group results are accumulated in FP32 in the AIV UB.
// Only 1952 (supportMmadS8S4 == true) takes this strategy.
//
// Core split: 2D tiling over M/N plus batch. The kernel derives its own indices from blockIdx;
// the adaptive sliding window is not used.
class X2PerGroupTiling : public QuantBatchMatmulV3TilingBase {
public:
    explicit X2PerGroupTiling(gert::TilingContext* context);
    ~X2PerGroupTiling() override = default;

    // Call order of TilingBaseClass::DoTiling() (see common/inc/op_host/tiling_base.h:71-97):
    //   GetShapeAttrsInfo -> GetPlatformInfo -> IsCapable -> DoOpTiling
    //   -> DoLibApiTiling -> GetWorkspaceSize -> PostTiling -> GetTilingKey
    // NOTE: GetShapeAttrsInfo runs before GetPlatformInfo, which is the opposite of the numbered comments
    //       found in several headers of this repository.
    ge::graphStatus GetShapeAttrsInfo() override;   // 1
    ge::graphStatus GetPlatformInfo() override;     // 2
    ge::graphStatus DoOpTiling() override;          // 4 (3 is IsCapable)
    ge::graphStatus DoLibApiTiling() override;      // 5
    ge::graphStatus GetWorkspaceSize() override;    // 6
    ge::graphStatus PostTiling() override;          // 7
    uint64_t GetTilingKey() const override;         // 8, invoked by SetTilingKey at the end of DoTiling

protected:
    bool IsCapable() override;
    bool CheckDtype() const override;
    bool CheckShape(const std::vector<gert::Shape*>& mandatoryShape, const gert::StorageShape* biasShape,
                    const gert::StorageShape* pertokenShape, const std::vector<int64_t>& dimValueOfMKN) const override;

private:
    // Returns false when clearing the raw tiling data fails; the result is kept in resetFailed_ so
    // DoOpTiling() can fail early instead of writing into a dirty buffer.
    bool Reset();
    // 1952 requires AIC:AIV = 1:1. The base class provides no hook for it, so DoOpTiling() calls it first.
    bool CheckCoreNum() const;
    bool CalcBaseBlock();
    bool CalcL1Tiling();
    void CalcCoreSplit();
    // Snap kAL1 / kBL1 to a factor of G so that an L1 tile never crosses a group boundary
    // (design doc 6.4, plan P8 v1: multiples of G spanning several groups are excluded for now).
    void AlignL1StepToGroup();
    // Re-check the total L1 usage (A + B + scale + bias) once stepK is settled.
    bool RecheckL1Budget() const;
    // Degradation retry around RecheckL1Budget: shrink stepK (halve + re-floor to a factor of G) and
    // re-derive the depth until the budget fits; fails only when both stepKs are already 1.
    bool FitL1Budget();
    uint64_t GetGroupCntInL1(uint32_t stepK) const;
    void SetTilingData();
    uint64_t GetBatchMode() const;
    uint64_t GetKernelType() const;
    uint64_t GetApiLevel() const;

    DequantBmm::QuantBatchMatmulV3BasicAPITilingData tilingDataSelf_;
    DequantBmm::QuantBatchMatmulV3BasicAPITilingData& tilingData_;
    BasicRunInfoTiling basicTiling_;
    uint64_t mCnt_ = 1UL;   // number of base blocks along M
    uint64_t nCnt_ = 1UL;   // number of base blocks along N
    bool resetFailed_ = false;
};
} // namespace optiling
