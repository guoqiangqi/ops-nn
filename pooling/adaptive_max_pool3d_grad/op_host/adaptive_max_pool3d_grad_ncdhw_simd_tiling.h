/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_max_pool3d_grad_ncdhw_simd_tiling.h
 * \brief Unified SIMD tiling for adaptive_max_pool3d_grad
 */

#ifndef ADAPTIVE_MAX_POOL3D_GRAD_NCDHW_SIMD_TILING_H_
#define ADAPTIVE_MAX_POOL3D_GRAD_NCDHW_SIMD_TILING_H_

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_common/op_host/util/platform_util.h"
#include "adaptive_max_pool3d_grad_tiling_arch35.h"
#include "../op_kernel/arch35/adaptive_max_pool3d_grad_struct.h"

namespace optiling {

constexpr int64_t MAX_POOL3D_GRAD_SIMD_UB_RESERVED = 2048;
constexpr int64_t MAX_POOL3D_GRAD_SIMD_DOUBLE_BUFFER = 2;
constexpr int64_t MAX_POOL3D_GRAD_SIMD_ALIGN_NUM = 32;

struct AdaptiveMaxPool3DGradSimdBaseInfo {
    int64_t vRegSize{0};
    int64_t ubBlockSize{0};
    int64_t inputBytes{0};
    int64_t indexBytes{0};
    int64_t availableUb{0};
    int64_t totalCoreNum{0};
    int64_t coreUsedForBestPerformance{0};
    int64_t inputNCSize{0};
    int64_t maxDataNumInOneBlock{0};
    int64_t proDataNumInOneBeatT2{0};
    int64_t isOverlap{0};
};

struct AdaptiveMaxPool3DGradSimdSplitInfo {
    uint32_t isCheckRange{0};

    int64_t highAxisInner{0};
    int64_t highAxisTail{0};
    int64_t highAxisOuter{0};

    int64_t dOutputInner{0};
    int64_t dOutputTail{0};
    int64_t dOutputOuter{0};

    int64_t hOutputInner{0};
    int64_t hOutputTail{0};
    int64_t hOutputOuter{0};

    int64_t wOutputInner{0};
    int64_t wOutputTail{0};
    int64_t wOutputOuter{0};

    int64_t normalCoreProcessNum{0};
    int64_t tailCoreProcessNum{0};
    int64_t usedCoreNum{0};
    int64_t totalBaseBlockNum{0};

    int64_t gradBufferSize{0};
    int64_t argmaxBufferSize{0};
    int64_t outputBufferSize{0};
    int64_t totalBufferSize{0};

    uint32_t wProBatchSize{1};
    uint32_t hProBatchSize{1};
    uint32_t dProBatchSize{1};
};

class AdaptiveMaxPool3DGradSimdTiling : public AdaptiveMaxPool3dGradTilingBaseV35 {
public:
    explicit AdaptiveMaxPool3DGradSimdTiling(gert::TilingContext* context)
        : AdaptiveMaxPool3dGradTilingBaseV35(context)
    {}

    ~AdaptiveMaxPool3DGradSimdTiling() override
    {}

private:
    void DoUBTiling();
    void InitializationVars();
    bool TrySplitNC();
    void SplitUnalignDHW();
    bool IsMeetTargetCoreNum() const;
    bool IsMeetUBSize();
    void SearchBestTiling();
    void DynamicAdjustmentDWH();
    void DoBlockTiling();
    void DoBufferCalculate();
    void SetTilingData();
    void PrintSimdTilingData();
    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;

    int64_t gradInputN{0};
    int64_t gradInputC{0};
    int64_t gradInputD{0};
    int64_t gradInputH{0};
    int64_t gradInputW{0};

    int64_t gradOutputN{0};
    int64_t gradOutputC{0};
    int64_t gradOutputD{0};
    int64_t gradOutputH{0};
    int64_t gradOutputW{0};

    AdaptiveMaxPool3DGradSimdBaseInfo baseData;
    AdaptiveMaxPool3DGradSimdSplitInfo splitData;
};

} // namespace optiling

#endif // ADAPTIVE_MAX_POOL3D_GRAD_NCDHW_SIMD_TILING_H_
