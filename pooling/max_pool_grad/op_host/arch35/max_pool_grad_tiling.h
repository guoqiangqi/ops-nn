/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_grad_tiling.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL_GRAD_WITH_AGRMAX_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_MAX_POOL_GRAD_WITH_AGRMAX_TILING_H_

#include "../../op_kernel/arch35/max_pool_grad_struct.h"
#include "../../../pool_grad_common/op_host/arch35/max_pool_grad_with_argmax_tiling_common.h"
#include "../../../pool_grad_common/op_kernel/arch35/max_pool_grad_with_argmax_struct_common.h"
#include "../../../pool_grad_common/op_host/arch35/max_pool_grad_nchw_tiling_common.h"
#include "../../../pool_grad_common/op_host/arch35/max_pool_grad_with_argmax_nhwc_tiling_common.h"
#include "../../../pool_grad_common/op_host/arch35/util.h"
#include "platform/platform_info.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
using Ops::NN::Optiling::TilingBaseClass;
using namespace MaxPoolGradWithArgmaxNHWCNameSpace;

static constexpr int64_t KERNEL_OFFSET = 1;

// ============================
// big kernel tiling declarations
// ============================
constexpr int64_t BIG_FLOAT16_SIZE = 2;
constexpr int64_t BIG_FLOAT32_SIZE = 4;
constexpr int64_t BIG_INT32_SIZE = 4;
constexpr int64_t BIG_INT64_SIZE = 8;
constexpr int64_t BIG_UB_RESERVED_SIZE = 1024;
constexpr int64_t BIG_DOUBLE_BUFFER = 2;

constexpr int64_t BIG_KERNEL_THRESHOLD = 128;
constexpr int64_t BIG_MAX_KERNEL_COUNT = 512;
constexpr int64_t BIG_MERGE_BUF_ALIGN = 32;

constexpr uint64_t BIG_NO_OVERLAP_TILING_KEY_NCHW_NO_CHECK = 201;
constexpr uint64_t BIG_NO_OVERLAP_TILING_KEY_NCHW_CHECK = 202;

struct MaxPoolGradNCHWBigBaseInfo {
    int64_t vRegSize{0};
    int64_t ubBlockSize{0};
    int64_t inputBytes{0};
    int64_t indexBytes{0};
    int64_t availableUb{0};
    int64_t totalCoreNum{0};
    int64_t coreUsedForBestPerformance{0};
    int64_t maxDataNumInOneBlock{0};
    int64_t proDataNumInOneBeatT2{0};
    int64_t inputNCSize{0};
    int64_t isPad{0};
    int64_t isOverlap{0};
    int64_t hProBatchSize{0};
    int64_t wProBatchSize{0};
};

struct MaxPoolGradNCHWBigSplitInfo {
    // DoUBTiling
    int64_t isCheckRange{0};

    int64_t highAxisInner{1};
    int64_t highAxisTail{1};
    int64_t highAxisOuter{1};

    int64_t hOutputInner{1};
    int64_t hOutputTail{1};
    int64_t hOutputOuter{1};

    int64_t wOutputInner{1};
    int64_t wOutputTail{1};
    int64_t wOutputOuter{1};

    // DoBlockTiling
    int64_t normalCoreProcessNum{1};
    int64_t tailCoreProcessNum{1};
    int64_t usedCoreNum{1};
    int64_t totalBaseBlockNum{1};

    // DoBufferCalculate
    int64_t inputBufferSize{0};
    int64_t outputBufferSize{0};
    int64_t gradBufferSize{0};
    int64_t argmaxBufferSize{0};
    int64_t totalBufferSize{0};
};

class MaxPoolGradNCHWBigTilingCommon : public TilingBaseClass {
public:
    struct InputData {
        ge::Format inputFormat{ge::FORMAT_RESERVED};
        ge::DataType inputDtype{ge::DT_UNDEFINED};
        ge::DataType indexDtype{ge::DT_UNDEFINED};

        int64_t nX{0};
        int64_t cX{0};
        int64_t hX{0};
        int64_t wX{0};

        int64_t hGrad{0};
        int64_t wGrad{0};

        int64_t hKernel{0};
        int64_t wKernel{0};

        int64_t hStride{0};
        int64_t wStride{0};

        int64_t hPad{0};
        int64_t wPad{0};

        int64_t hDilation{1};
        int64_t wDilation{1};
    };

public:
    explicit MaxPoolGradNCHWBigTilingCommon(gert::TilingContext* context = nullptr)
        : TilingBaseClass(context), context_(context)
    {}

    ~MaxPoolGradNCHWBigTilingCommon() override = default;

    bool IsCapable() override;
    void InitializationVars(gert::TilingContext* context_, MaxPoolGradWithArgmaxHardwareInfo* hardwareData);

    // 这里不能加 override，基类签名不一致
    ge::graphStatus DoOpTiling(gert::TilingContext* context, uint64_t key);

    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

    bool CheckUBSize();
    bool IsMeetTargetCoreNum() const;
    void DoBufferCalculate();
    bool IsMeetUBSize();

    bool TrySplitNC();
    bool TrySplitAlignH();
    bool TrySplitAlignW();

    void DynamicAdjustmentWH();
    void SplitUnalignHW();
    void SearchBestTiling();

    uint64_t GetTilingKey() const override
    {
        return splitData.isCheckRange ? BIG_NO_OVERLAP_TILING_KEY_NCHW_CHECK
                                      : BIG_NO_OVERLAP_TILING_KEY_NCHW_NO_CHECK;
    }

    void DoUBTiling();
    void DoBlockTiling();

    void SetTilingData(gert::TilingContext* context_);
    void PrintBaseData() const;
    void PrintSplitData() const;

public:
    gert::TilingContext* context_{nullptr};
    InputData* inputData{nullptr};
    MaxPoolGradWithArgmaxHardwareInfo hardwareData_{};
    MaxPoolGradNCHWBigBaseInfo baseData{};
    MaxPoolGradNCHWBigSplitInfo splitData{};
};

class MaxPoolGradTilingBase : public MaxPoolGradWithArgmaxTilingCommon {
public:
    explicit MaxPoolGradTilingBase(gert::TilingContext* context)
        : MaxPoolGradWithArgmaxTilingCommon(context)
    {}
    ~MaxPoolGradTilingBase() override = default;

    const std::string nodeName = "MaxPoolGrad";
    MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxSimtTilingCommonData* tilingData_ =
        context_->GetTilingData<MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxSimtTilingCommonData>();
    PoolGradInputInfoCommon inputData;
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
};

class MaxPoolGradNCHWTilingHelper : public MaxPoolGradNCHWTilingCommon {
public:
    explicit MaxPoolGradNCHWTilingHelper(PoolGradInputInfoCommon* input)
        : MaxPoolGradNCHWTilingCommon(input)
    {}

protected:
    void DoBufferCalculate() override;
};

class MaxPoolGradNCHWBigTilingHelper : public MaxPoolGradNCHWBigTilingCommon {
public:
    explicit MaxPoolGradNCHWBigTilingHelper(MaxPoolGradNCHWBigTilingCommon::InputData* input)
        : MaxPoolGradNCHWBigTilingCommon(nullptr)
    {
        inputData = input;
    }

    ~MaxPoolGradNCHWBigTilingHelper() override = default;
};

} // namespace optiling

#endif