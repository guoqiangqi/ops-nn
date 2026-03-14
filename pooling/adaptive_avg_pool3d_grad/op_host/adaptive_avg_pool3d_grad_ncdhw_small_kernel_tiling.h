/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.h
 * \brief
 */
#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_TILING_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_TILING_H_

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_common/op_host/util/platform_util.h"
#include "adaptive_avg_pool3d_grad_tiling_arch35.h"
#include "../op_kernel/arch35/adaptive_avg_pool3d_grad_struct.h"

namespace optiling {

constexpr int64_t SK_FLOAT16_SIZE = 2;
constexpr int64_t SK_FLOAT32_SIZE = 4;
constexpr int64_t SK_INT32_SIZE = 4;
constexpr int64_t SK_INT64_SIZE = 8;
constexpr int64_t SK_UB_RESERVED_SIZE = 2048;
constexpr int64_t SK_UB_TEMP_BUFF_SIZE = 256 * 16;
constexpr int64_t SK_DOUBLE_BUFFER = 2;
constexpr int64_t SK_ALIGN_NUM = 32;
constexpr int64_t SK_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr int64_t SK_MAX_INT32 = 2147483647;

struct AdaptiveAvgPool3dGradSmallKernelBaseInfo {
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
    int64_t ncVectorNum{0};   // vReg / sizeof(T)
};

struct AdaptiveAvgPool3dGradSmallKernelSplitInfo {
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
    int64_t outputBufferSize{0};
    int64_t transBufferSize{0};
    int64_t scratchBufferSize{0};
    int64_t totalBufferSize{0};

    int64_t ncInner{0};
    int64_t ncTail{0};
    int64_t ncAligned{0};
    int64_t rowNum{0};
    int64_t rowAligned{0};
    int64_t maxKernelSize{0};
};

class AdaptiveAvgPool3dGradTilingSmallKernel : public AdaptiveAvgPool3dGradTilingBaseV35 {
public:
    explicit AdaptiveAvgPool3dGradTilingSmallKernel(gert::TilingContext* context)
        : AdaptiveAvgPool3dGradTilingBaseV35(context)
    {}

    ~AdaptiveAvgPool3dGradTilingSmallKernel() override = default;

    AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dNCDHWGradSmallKernelTilingDataV35* tilingData =
        context_->GetTilingData<AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dNCDHWGradSmallKernelTilingDataV35>();

protected:
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;

    bool IsCapable() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

    void InitializationVars();
    void SearchBestTiling();
    void TrySplitNCFirst();
    void ShrinkDHWIfNeeded();
    void DoBufferCalculate();
    bool IsMeetUBSize();
    bool IsMeetTargetCoreNum();
    void DoUBTiling();
    void DoBlockTiling();
    void SetTilingData();

    int64_t GetStartFromOutputInputSize(int64_t idx, int64_t sizeA, int64_t sizeB) const;
    int64_t GetEndFromOutputInputSize(int64_t idx, int64_t sizeA, int64_t sizeB) const;
    int64_t EstimateMaxKernelSize() const;

public:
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

    int64_t approxKernelD{0};
    int64_t approxKernelH{0};
    int64_t approxKernelW{0};

    AdaptiveAvgPool3dGradSmallKernelBaseInfo baseData;
    AdaptiveAvgPool3dGradSmallKernelSplitInfo splitData;
};

} // namespace optiling

#endif // ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_TILING_H_