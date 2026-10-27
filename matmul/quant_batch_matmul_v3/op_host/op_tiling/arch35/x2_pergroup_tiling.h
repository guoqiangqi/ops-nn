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
#include "matmul/common/cmct/utils/qbmm_x2_pergroup_load_mode.h"
#include "matmul/quant_batch_matmul_v3/op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"
// Provides the QuantBatchMatmulV3Arch35TilingKey namespace plus TPL_* / GET_TPL_TILING_KEY
#include "matmul/quant_batch_matmul_v3/op_kernel/arch35/quant_batch_matmul_v3_apt_tiling_key.h"

namespace optiling {

// Per-group quantization along K: one integer matmul per group, dequantized on the fly by FixPipe,
// then accumulated in FP32 in the AIV UB. Only 1952 (supportMmadS8S4) takes this strategy.
class X2PerGroupTiling : public QuantBatchMatmulV3TilingBase {
public:
    explicit X2PerGroupTiling(gert::TilingContext* context);
    ~X2PerGroupTiling() override = default;

    // DoTiling(): GetShapeAttrsInfo -> GetPlatformInfo -> IsCapable -> DoOpTiling -> DoLibApiTiling ->
    // GetWorkspaceSize -> PostTiling -> GetTilingKey. First two are swapped vs some headers' numbering.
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
    // False when clearing the raw tiling data fails. The constructor cannot report that, so the
    // result is kept in resetFailed_ and DoOpTiling() fails before it writes into a dirty buffer.
    bool Reset();
    // DoOpTiling() helpers, in call order. CheckCoreNum() comes first because 1952 requires
    // AIC:AIV = 1:1 and the base class offers no hook for that check.
    bool CheckCoreNum() const;
    bool CalcBaseBlock();
    // Rebalance M/N only for multi-group streaming; retain baseK and existing resident modes.
    void OptimizeStreamingBlockShape();
    long double EstimateStreamingLoadBytes(uint64_t baseM, uint64_t baseN) const;
    // baseK must divide groupSizeK so a K chunk never straddles two scales.
    uint64_t CalcBaseK(uint64_t baseKFromCalculator) const;
    void CalcUsedCoreNum();
    bool CalcL1Tiling();
    struct ResidentLayout {
        uint64_t aPanelBytes, bPanelBytes, scaleBytes, slotBytes;
    };
    bool CanUseResidentLayout() const;
    ResidentLayout GetResidentLayout() const;
    // Ordinary full-K A/B double buffering; independent of resident reuse.
    bool CanFullKLoad(uint64_t kL1 = UINT64_MAX) const;
    // One resident A plus two full-K B/all-scale windows, fixed M per core.
    bool CanAFullLoad(uint64_t kL1 = UINT64_MAX) const;
    // B/scale stay resident while A uses two baseM-sized K windows.
    bool CanBFullLoad(uint64_t kBL1 = UINT64_MAX, uint64_t kAL1 = UINT64_MAX) const;
    uint64_t CalcBFullLoadStepK() const;
    bool CanBroadcastReuse(uint64_t kL1 = UINT64_MAX) const;
    // Only this entry owns A -> B -> broadcast -> full-K -> streaming priority.
    void SelectReuseMode(uint64_t kL1 = UINT64_MAX, uint64_t kBL1 = UINT64_MAX,
                         uint64_t kAL1 = UINT64_MAX);
    // Validate emitted K windows and serialize the selected X2 mode; kernel type stays 12.
    void SelectKernelType();

    // Must match the scheduler's byte-cost decision for an unsharded batch span.
    bool HasBroadcastOrder() const;
    // Solve stepK from the L1 budget: whole groups per kL1 tile, or a factor of one group when even
    // a single group does not fit.
    uint64_t CalcL1StepK() const;
    void SetQuantMode();
    uint64_t GetBatchMode() const;
    uint64_t GetKernelType() const;
    uint64_t GetApiLevel() const;

    DequantBmm::QuantBatchMatmulV3BasicAPITilingData tilingDataSelf_;
    DequantBmm::QuantBatchMatmulV3BasicAPITilingData& tilingData_;
    BasicRunInfoTiling basicTiling_;
    uint64_t mCnt_ = 1UL;   // number of base blocks along M
    uint64_t nCnt_ = 1UL;   // number of base blocks along N
    bool resetFailed_ = false;
    bool bFullLoad_ = false;
    bool broadcastReuse_ = false;
    Cmct::Gemm::X2PerGroupLoadMode loadMode_ = Cmct::Gemm::X2PerGroupLoadMode::STREAMING;
};
} // namespace optiling
