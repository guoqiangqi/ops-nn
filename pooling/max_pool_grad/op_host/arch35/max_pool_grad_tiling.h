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
 * \file max_pool_grad_tiling.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_TILING_H_
#define MAX_POOL_GRAD_TILING_H_

#include <array>
#include <cstdint>
#include "platform/platform_info.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../../pool_grad_common/op_host/arch35/max_pool_grad_with_argmax_tiling_common.h"
#include "../../op_kernel/arch35/max_pool_grad_struct.h"

namespace optiling {
using namespace MaxPoolGradNHWCNameSpace;

static constexpr int64_t KERNEL_OFFSET = 1;
static constexpr int64_t MAX_THREAD_NUM = 256;

class MaxPoolGradTilingCommon : public MaxPoolGradWithArgmaxTilingCommon {
public:
    explicit MaxPoolGradTilingCommon(gert::TilingContext* context) : MaxPoolGradWithArgmaxTilingCommon(context) {}
    ~MaxPoolGradTilingCommon() override {}
};

class MaxPoolGradTilingBase : public MaxPoolGradTilingCommon {
public:
    explicit MaxPoolGradTilingBase(gert::TilingContext* context) : MaxPoolGradTilingCommon(context) {}
    ~MaxPoolGradTilingBase() override {}

    const std::string nodeName = "MaxPoolGrad";
    MaxPoolGradSimtTilingData* tilingData_ = context_->GetTilingData<MaxPoolGradSimtTilingData>();
    int64_t coreNum_{0};
    int64_t ubSize_{0};

    bool CheckInputShape();
    ge::graphStatus CheckInputDtype();
    ge::graphStatus CheckAttrShape();
    ge::graphStatus CheckAttrVal();
    ge::graphStatus CheckInputValid();
    ge::graphStatus SetInputParams();
    ge::graphStatus SetAttrParams();
    void SetOtherInputParams();

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
};

struct MaxPoolGradNHWCScatterBaseInfo {
    int64_t vRegSize{0};
    int64_t ubBlockSize{0};
    int64_t inputBytes{0};
    int64_t indexBytes{0};
    int64_t availableUb{0};
    int64_t totalCoreNum{0};
    int64_t coreUsedForBestPerformance{0};
    int64_t hProBatchSize{0};
    int64_t wProBatchSize{0};
    int64_t inputNSize{0};
    int64_t maxDataNumInOneBlock{0};
    int64_t proDataNumInOneBeatT2{0};
    int64_t isPad{0};
    int64_t isOverlap{0};
    int64_t moveDataNumCacheLineT2{0};
};

struct MaxPoolGradNHWCScatterSplitInfo {
    int64_t isCheckRange{0};
    int64_t highAxisInner{0};
    int64_t highAxisTail{0};
    int64_t highAxisOuter{0};
    int64_t hOutputInner{0};
    int64_t hOutputTail{0};
    int64_t hOutputOuter{0};
    int64_t wOutputInner{0};
    int64_t wOutputTail{0};
    int64_t wOutputOuter{0};
    int64_t cOutputInner{0};
    int64_t cOutputTail{0};
    int64_t cOutputOuter{0};
    int64_t normalCoreProcessNum{0};
    int64_t tailCoreProcessNum{0};
    int64_t usedCoreNum{0};
    int64_t totalBaseBlockNum{0};
    int64_t inputBufferSize{0};
    int64_t outputBufferSize{0};
    int64_t gradBufferSize{0};
    int64_t argmaxBufferSize{0};
    int64_t totalBufferSize{0};
};

class MaxPoolGradNHWCScatterCommonTiling {
public:
    explicit MaxPoolGradNHWCScatterCommonTiling(MaxPoolGradWithArgmaxInputInfoCommon* input) : inputData(input) {}

    void InitializationVars(gert::TilingContext* context, int64_t ubSize, int64_t coreNum);
    ge::graphStatus DoOpTiling(gert::TilingContext* context);
    ge::graphStatus PostTiling(gert::TilingContext* context, uint64_t key);
    MaxPoolGradNHWCScatterSplitInfo& GetSplitData();
    MaxPoolGradNHWCScatterBaseInfo& GetBaseData();
    void DoBufferCalculate();

private:
    void DoUBTiling();
    bool TrySplitN();
    bool TrySplitAlignH();
    bool TrySplitAlignW();
    bool TrySplitAlignC();
    void SplitUnalignHWC();
    bool IsMeetTargetCoreNum() const;
    bool IsMeetUBSize();
    void SearchBestTiling();
    void DynamicAdjustmentHW();
    void SetTilingData(gert::TilingContext* context);
    void PrintBaseData() const;
    void PrintSplitData() const;
    void DoBlockTiling();

    MaxPoolGradNHWCScatterBaseInfo baseData;
    MaxPoolGradNHWCScatterSplitInfo splitData;
    MaxPoolGradWithArgmaxInputInfoCommon* inputData;
};

class MaxPoolGradNHWCSmallKernelTiling : public MaxPoolGradTilingBase {
public:
    explicit MaxPoolGradNHWCSmallKernelTiling(gert::TilingContext* context)
        : MaxPoolGradTilingBase(context),
          base(new MaxPoolGradNHWCScatterCommonTiling(&inputData))
    {}
    ~MaxPoolGradNHWCSmallKernelTiling() override { delete base; }

private:
    MaxPoolGradNHWCScatterCommonTiling* base;
    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
};

class MaxPoolGradTiling : public MaxPoolGradTilingBase {
public:
    explicit MaxPoolGradTiling(gert::TilingContext* context) : MaxPoolGradTilingBase(context) {}
    ~MaxPoolGradTiling() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;
    ge::graphStatus GetWorkspaceSize() override;

private:
    MaxPoolGradSimtTilingData* tilingData_ = context_->GetTilingData<MaxPoolGradSimtTilingData>();
    int64_t outShapeSize = 0;
    int64_t outputDataCount = 0;
    ge::DataType dtype = ge::DataType::DT_FLOAT;
};

} // namespace optiling
#endif // MAX_POOL_GRAD_TILING_H_