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
 * \file adaptive_avg_pool3d_grad_ncdhw_small_tiling.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_TILING_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_TILING_H_

#include <algorithm>
#include <cstdint>
#include "adaptive_avg_pool3d_grad_tiling_base.h"
#include "adaptive_avg_pool3d_grad_struct.h"

namespace optiling {

class AdaptiveAvgPool3dGradTilingSmallKernel : public AdaptiveAvgPool3dGradTilingBase {
public:
    AdaptiveAvgPool3dGradTilingSmallKernel() = default;
    ~AdaptiveAvgPool3dGradTilingSmallKernel() override = default;

    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus DoLibApiTiling() override;

private:
    struct BaseData {
        int64_t vRegSize = 0;
        int64_t ubBlockSize = 0;
        int64_t inputBytes = 0;
        int64_t indexBytes = 0;
        int64_t availableUb = 0;
        int64_t totalCoreNum = 0;
        int64_t coreUsedForBestPerformance = 0;
        int64_t maxDataNumInOneBlock = 0;
        int64_t proDataNumInOneBeatT = 0;
        int64_t inputNCSize = 0;
    };

    struct SplitData {
        int64_t highAxisInner = 1;
        int64_t highAxisTail = 1;
        int64_t highAxisOuter = 1;
        int64_t highAxisAligned = 1;

        int64_t dOutputInner = 1;
        int64_t dOutputTail = 1;
        int64_t dOutputOuter = 1;

        int64_t hOutputInner = 1;
        int64_t hOutputTail = 1;
        int64_t hOutputOuter = 1;

        int64_t wOutputInner = 1;
        int64_t wOutputTail = 1;
        int64_t wOutputOuter = 1;
        int64_t wOutputAligned = 1;

        int64_t dInputInner = 1;
        int64_t hInputInner = 1;
        int64_t wInputInner = 1;
        int64_t wInputAligned = 1;

        int64_t inputBufferSize = 0;
        int64_t inputTransBufferSize = 0;
        int64_t outputBufferSize = 0;
        int64_t outputTransBufferSize = 0;
        int64_t totalBufferSize = 0;

        int64_t totalBaseBlockNum = 0;
        int64_t normalCoreProcessNum = 1;
        int64_t tailCoreProcessNum = 1;
        int64_t usedCoreNum = 1;
    };

private:
    void InitializationVars();
    uint64_t CalcIndexBytes() const;
    bool IsSmallKernel() const;
    void DoBufferCalculate();
    bool IsMeetUBSize();
    bool IsMeetTargetCoreNum();
    void SearchBestTiling();
    void DoUBTiling();
    void DoBlockTiling();
    void SetTilingData();

private:
    BaseData baseData;
    SplitData splitData;

    int64_t gradInputN = 1;
    int64_t gradInputC = 1;
    int64_t gradInputD = 1;
    int64_t gradInputH = 1;
    int64_t gradInputW = 1;

    int64_t gradOutputN = 1;
    int64_t gradOutputC = 1;
    int64_t gradOutputD = 1;
    int64_t gradOutputH = 1;
    int64_t gradOutputW = 1;
};

} // namespace optiling

#endif // ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_TILING_H_