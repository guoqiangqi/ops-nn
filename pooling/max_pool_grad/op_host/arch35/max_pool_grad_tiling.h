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
#include "log/log.h"
#include "error_util.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_util.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "platform/platform_infos_def.h"
#include "platform/platform_info_def.h"
#include "platform/platform_info.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/op_host/util/platform_util.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "kernel_tiling/kernel_tiling.h"
#include "ascendc/host_api/tiling/template_argument.h"

#ifndef TPL_INT32
#define TPL_INT32 1
#define TPL_INT64 2
#endif

ASCENDC_TPL_ARGS_DECL(
    MaxPoolGrad, ASCENDC_TPL_DTYPE_DECL(INDEX_DTYPE, TPL_INT32, TPL_INT64), ASCENDC_TPL_BOOL_DECL(IS_SIMT, 0, 1),
    ASCENDC_TPL_BOOL_DECL(IS_CHANNEL_LAST, 0, 1), ASCENDC_TPL_BOOL_DECL(IS_BIGGER_THAN_INT32, 0, 1),
    ASCENDC_TPL_BOOL_DECL(IS_BIG_KERNEL, 0, 1));

namespace MaxPoolGradNHWCNameSpace {

class MaxPoolGradNHWCTilingData {
public:
    int64_t hArgmax = 0;
    int64_t wArgmax = 0;
    int64_t cOutput = 0;
    int64_t hOutput = 0;
    int64_t wOutput = 0;
    int64_t hKernel = 0;
    int64_t wKernel = 0;
    int64_t hStride = 0;
    int64_t wStride = 0;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    int64_t nOutputInner = 0;
    int64_t nOutputTail = 0;
    int64_t nOutputOuter = 0;
    int64_t hOutputInner = 0;
    int64_t hOutputTail = 0;
    int64_t hOutputOuter = 0;
    int64_t wOutputInner = 0;
    int64_t wOutputTail = 0;
    int64_t wOutputOuter = 0;
    int64_t cOutputInner = 0;
    int64_t cOutputTail = 0;
    int64_t cOutputOuter = 0;
    int64_t normalCoreProcessNum = 0;
    int64_t tailCoreProcessNum = 0;
    int64_t usedCoreNum = 0;
    int64_t outputBufferSize = 0;
    int64_t gradBufferSize = 0;
    int64_t argmaxBufferSize = 0;
    int64_t hProBatchSize = 0;
    int64_t wProBatchSize = 0;
    int64_t tilingKey = 0;
};

class MaxPoolGradSimtTilingData {
public:
    int64_t nDim = 0;
    int64_t cDim = 0;
    int64_t hInDim = 0;
    int64_t wInDim = 0;
    int64_t hOutDim = 0;
    int64_t wOutDim = 0;
    int64_t kSizeH = 0;
    int64_t kSizeW = 0;
    int64_t stridesH = 0;
    int64_t stridesW = 0;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    int64_t ceilMode = 0;
};

struct MaxPoolGradNHWCSmallKernelTilingData {
    MaxPoolGradNHWCTilingData common;
    int64_t hInput = 0;
    int64_t wInput = 0;
    int64_t cInput = 0;
    int64_t inputBufferSize = 0;
    int64_t isPad = 0;
};

} // namespace MaxPoolGradNHWCNameSpace

namespace optiling {
using Ops::NN::Optiling::TilingBaseClass;
using namespace MaxPoolGradNHWCNameSpace;

static const gert::Shape g_vec_1_shape = {1};
static constexpr int64_t MAX_INT32 = 2147483647;
static constexpr int64_t DIGIT_TWO = 2;
static constexpr size_t WS_SYS_SIZE = static_cast<size_t>(16 * 1024 * 1024);
static constexpr int64_t KERNEL_OFFSET = 1;
static constexpr int64_t MAX_THREAD_NUM = 256;

static inline bool IsInvalidPaddingModeWithCalculated(std::string padMode)
{
    const std::set<std::string> supportedPadModeList = {"SAME", "VALID", "CALCULATED"};
    return supportedPadModeList.count(padMode) == 0;
}

struct MaxPoolGradInputInfo {
    int64_t hPad{0};
    int64_t wPad{0};
    int64_t hStride{1};
    int64_t wStride{1};
    int64_t hKernel{1};
    int64_t wKernel{1};
    int64_t hDilation{1};
    int64_t wDilation{1};
    int64_t nX{1};
    int64_t cX{1};
    int64_t hX{1};
    int64_t wX{1};
    int64_t nGrad{1};
    int64_t cGrad{1};
    int64_t hGrad{1};
    int64_t wGrad{1};
    bool ceilMode{false};
    int64_t gradShapeSize{0};
    ge::DataType inputDtype{ge::DataType::DT_FLOAT};
    ge::DataType indexDtype{ge::DataType::DT_INT32};
    int64_t isInt32Meet{1};
    ge::Format inputFormat{ge::Format::FORMAT_NHWC};
};

struct MaxPoolGradHardwareInfo {
    int64_t coreNum{0};
    int64_t ubSize{0};
};

struct MaxPoolGradCompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

class MaxPoolGradTilingCommon : public TilingBaseClass {
public:
    explicit MaxPoolGradTilingCommon(gert::TilingContext* context) : TilingBaseClass(context)
    {}
    ~MaxPoolGradTilingCommon() override
    {}

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
    void PrintInputData() const;

public:
    MaxPoolGradInputInfo inputData;
    MaxPoolGradHardwareInfo hardwareData;
};

static inline bool CheckGradShape(const MaxPoolGradInputInfo& inputData, const std::string padModeStr)
{
    int64_t tmpHGrad, tmpWGrad;
    if (padModeStr == "VALID") {
        tmpHGrad = (inputData.hX - inputData.hKernel + inputData.hStride) / inputData.hStride;
        tmpWGrad = (inputData.wX - inputData.wKernel + inputData.wStride) / inputData.wStride;
    } else if (padModeStr == "SAME") {
        tmpHGrad = (inputData.hX + inputData.hStride - 1) / inputData.hStride;
        tmpWGrad = (inputData.wX + inputData.wStride - 1) / inputData.wStride;
    }
    if (tmpHGrad != inputData.hGrad || tmpWGrad != inputData.wGrad || inputData.nX != inputData.nGrad ||
        inputData.cX != inputData.cGrad) {
        std::string s = "MaxPoolGrad";
        OP_LOGE(
            s, "grad shape expected n:[%ld], c:[%ld], h:[%ld], w:[%ld], but got n:[%ld], c:[%ld], h:[%ld], w:[%ld]",
            inputData.nX, inputData.cX, tmpHGrad, tmpWGrad, inputData.nGrad, inputData.cGrad, inputData.hGrad,
            inputData.wGrad);
        return false;
    }
    return true;
}

static inline bool IsGreaterThanInt32MaxNHWC(const MaxPoolGradInputInfo& inputData)
{
    int64_t planeSize = inputData.hX * inputData.wX * inputData.cX;
    return planeSize > static_cast<int64_t>(INT32_MAX);
}

class MaxPoolGradTilingBase : public MaxPoolGradTilingCommon {
public:
    explicit MaxPoolGradTilingBase(gert::TilingContext* context) : MaxPoolGradTilingCommon(context)
    {}
    ~MaxPoolGradTilingBase() override
    {}

    const std::string nodeName = "MaxPoolGrad";
    MaxPoolGradSimtTilingData* tilingData_ = context_->GetTilingData<MaxPoolGradSimtTilingData>();
    MaxPoolGradInputInfo inputData;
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

struct MaxPoolGradNHWCScatterInputInfo {
    int64_t hPad{0};
    int64_t wPad{0};
    int64_t hStride{1};
    int64_t wStride{1};
    int64_t hKernel{1};
    int64_t wKernel{1};
    int64_t hDilation{1};
    int64_t wDilation{1};
    int64_t nX{1};
    int64_t cX{1};
    int64_t hX{1};
    int64_t wX{1};
    int64_t nGrad{1};
    int64_t cGrad{1};
    int64_t hGrad{1};
    int64_t wGrad{1};
    bool ceilMode{false};
    int64_t gradShapeSize{0};
    ge::DataType inputDtype{ge::DataType::DT_FLOAT};
    ge::Format inputFormat{ge::Format::FORMAT_NHWC};
    int64_t isInt32Meet{1};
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
    explicit MaxPoolGradNHWCScatterCommonTiling(MaxPoolGradNHWCScatterInputInfo* input) : inputData(input)
    {}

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
    MaxPoolGradNHWCScatterInputInfo* inputData;
};

class MaxPoolGradNHWCSmallKernelTiling : public MaxPoolGradTilingBase {
public:
    explicit MaxPoolGradNHWCSmallKernelTiling(gert::TilingContext* context)
        : MaxPoolGradTilingBase(context), base(new MaxPoolGradNHWCScatterCommonTiling(&scatterInputData_))
    {}
    ~MaxPoolGradNHWCSmallKernelTiling() override
    {
        delete base;
    }

private:
    MaxPoolGradNHWCScatterInputInfo scatterInputData_;
    MaxPoolGradNHWCScatterCommonTiling* base;
    uint64_t GetTilingKey() const override;
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
};

class MaxPoolGradTiling : public MaxPoolGradTilingBase {
public:
    explicit MaxPoolGradTiling(gert::TilingContext* context) : MaxPoolGradTilingBase(context)
    {}
    ~MaxPoolGradTiling() override
    {}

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