/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_v3_grad_tiling.h
 * \brief MaxPoolV3Grad tiling 声明: 公共校验基类 + SIMT 模板 + NHWC 快速通道模板
 */

#ifndef MAX_POOL_V3_GRAD_TILING_H_
#define MAX_POOL_V3_GRAD_TILING_H_

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

#include "exe_graph/runtime/tiling_parse_context.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "platform/platform_ascendc.h"
#include "util/math_util.h"
#include "utils/extern_math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../../pool_grad_common/op_kernel/arch35/max_pool_grad_struct.h"
#include "../../../pool_grad_common/op_kernel/arch35/max_pool_grad_with_argmax_struct_common.h"
#include "../../../pool_grad_common/op_host/arch35/util.h"

namespace optiling {

using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxSimtTilingCommonData;
using MaxPoolV3GradNHWCNameSpace::MaxPoolV3GradNHWCTilingData;
using Ops::NN::Optiling::TilingBaseClass;
using namespace PoolGradNameSpace;

constexpr uint64_t DCACHE_SIZE = 128UL * 1024UL;
constexpr int64_t PER_CORE_MIN_ELEMENTS = 1024;
constexpr int64_t INT32_SIZE = 4;
constexpr int64_t INT64_SIZE = 8;
constexpr uint32_t BATCH_MODE = 1;
constexpr size_t WS_SYS_SIZE = 16 * 1024 * 1024;

constexpr int32_t ATTR_INDEX_KSIZE = 0;
constexpr int32_t ATTR_INDEX_STRIDES = 1;
constexpr int32_t ATTR_INDEX_PADDING_MODE = 2;
constexpr int32_t ATTR_INDEX_PADS = 3;
constexpr int32_t ATTR_INDEX_DATA_FORMAT = 4;
constexpr int32_t ATTR_INDEX_GLOBAL_POOLING = 5;
constexpr int32_t ATTR_INDEX_CEIL_MODE = 6;

constexpr size_t ATTR_LIST_SIZE = 4;
constexpr size_t ORIG_INPUT_INDEX = 0;
constexpr size_t ORIG_OUTPUT_INDEX = 1;
constexpr size_t GRAD_INDEX = 2;
constexpr size_t OUT_GRAD_INDEX = 0;

struct MaxPoolV3GradCompileInfo {};

// 已按格式语义解析的池化反向输入信息
struct MaxPoolV3GradNHWCInputInfo {
    int64_t nX{1};
    int64_t cX{1};
    int64_t hX{1};
    int64_t wX{1};
    int64_t nGrad{1};
    int64_t cGrad{1};
    int64_t hGrad{1};
    int64_t wGrad{1};
    int64_t hKernel{1};
    int64_t wKernel{1};
    int64_t hStride{1};
    int64_t wStride{1};
    int64_t padH{0};
    int64_t padW{0};
    int64_t padHBack{0};
    int64_t padWBack{0};
    bool ceilMode{false};
    int64_t gradShapeSize{0};
    int64_t inputDataCount{0};
    ge::DataType inputDtype{ge::DataType::DT_FLOAT};
    ge::Format inputFormat{ge::Format::FORMAT_NCHW};
};

class MaxPoolV3GradTilingBase : public TilingBaseClass {
public:
    explicit MaxPoolV3GradTilingBase(gert::TilingContext* context) : TilingBaseClass(context) {}
    ~MaxPoolV3GradTilingBase() override = default;

    MaxPoolV3GradNHWCInputInfo inputData;
    int64_t coreNum_{0};
    uint64_t ubSize_{0};

protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    bool IsCapable() override { return false; }
    ge::graphStatus DoOpTiling() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override { return ge::GRAPH_SUCCESS; }
    uint64_t GetTilingKey() const override { return 0; }
};

class MaxPoolV3GradSimtTiling : public MaxPoolV3GradTilingBase {
public:
    explicit MaxPoolV3GradSimtTiling(gert::TilingContext* context) : MaxPoolV3GradTilingBase(context) {}
    ~MaxPoolV3GradSimtTiling() override = default;

private:
    MaxPoolGradWithArgmaxSimtTilingCommonData*
        tilingData_ = context_->GetTilingData<MaxPoolGradWithArgmaxSimtTilingCommonData>();
    int64_t needCoreNum_ = 1;
    bool needInt64Indices_ = false;

    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
};

// ==================== NHWC 快速通道 ====================

struct MaxPoolV3GradNHWCBaseInfo {
    int64_t vRegSize{0};
    int64_t ubBlockSize{0};
    int64_t inputBytes{0};
    int64_t indexBytes{0};
    int64_t availableUb{0};
    int64_t totalCoreNum{0};
    int64_t coreUsedForBestPerformance{0};
    int64_t maxDataNumInOneBlock{0};
    int64_t proDataNumInOneBeat{0};
    int64_t moveDataNumCacheLine{0};
    int64_t hProBatchSize{0};
    int64_t wProBatchSize{0};
    int64_t isPad{0};
    int64_t isOverlap{0};
};

struct MaxPoolV3GradNHWCSplitInfo {
    int64_t isCheckRange{0};

    int64_t nOutputInner{1};
    int64_t nOutputTail{1};
    int64_t nOutputOuter{1};

    int64_t hOutputInner{1};
    int64_t hOutputTail{1};
    int64_t hOutputOuter{1};

    int64_t wOutputInner{1};
    int64_t wOutputTail{1};
    int64_t wOutputOuter{1};

    int64_t cOutputInner{1};
    int64_t cOutputTail{1};
    int64_t cOutputOuter{1};

    int64_t normalCoreProcessNum{0};
    int64_t tailCoreProcessNum{0};
    int64_t usedCoreNum{0};
    int64_t totalBaseBlockNum{0};

    int64_t inputBufferSize{0};
    int64_t outputBufferSize{0};
    int64_t gradBufferSize{0};
    int64_t argmaxBufferSize{0};
    int64_t totalBufferSize{0};
    int64_t isBigKernel{0};
};

// NHWC 轴搜索公共实现 (参考 Pool3DGradNDHWCSmallKernelCommonTiling, 去除 D 轴)
class MaxPoolV3GradNHWCTilingImpl {
public:
    explicit MaxPoolV3GradNHWCTilingImpl(MaxPoolV3GradNHWCInputInfo* input) : inputData(input) {}
    ~MaxPoolV3GradNHWCTilingImpl() = default;

    void InitializationVars(gert::TilingContext* context, int64_t ubSize, int64_t coreNum);
    ge::graphStatus DoOpTiling(gert::TilingContext* context);
    ge::graphStatus PostTiling(gert::TilingContext* context, uint64_t key);
    MaxPoolV3GradNHWCSplitInfo& GetSplitData() { return splitData; }
    MaxPoolV3GradNHWCBaseInfo& GetBaseData() { return baseData; }
    void DoBufferCalculate();
    void SetTilingData(gert::TilingContext* context);

private:
    void SearchBestTiling();
    void DoUBTiling();
    void DoBlockTiling();
    bool TrySplitN();
    bool TrySplitAlignH();
    bool TrySplitAlignW();
    bool TrySplitAlignC();
    void SplitUnalignHWC();
    void DynamicAdjustmentHW();
    bool IsMeetUBSize();
    bool IsMeetTargetCoreNum() const;
    // 单轴贪心搜索: 逐步缩减 inner 增大 outer, normalCoreProcessNum 跳升时回退(负载不均加剧)
    void SearchOuterSingle(int64_t& inner, int64_t step);
    // stride 网格对齐版: kernel=1 时窗口为单点可用 step=1; 否则整轴先向下对齐到 stride 网格,
    // 再按 stride 步长缩减, 保证 isCheckRange=0 路径 tile 边界不切割 pooling 窗口
    void SearchOuterSingleAligned(int64_t& inner, int64_t stride, int64_t kernelSize);
    // 多核利用率调整: usedCoreNum < totalCoreNum 时按 N -> H -> W 优先级缩减 inner;
    // C 轴为连续向量轴, 切分损失向量化效率, 不参与调整
    void AdjustInnerSplitForMultiCore();

    MaxPoolV3GradNHWCBaseInfo baseData;
    MaxPoolV3GradNHWCSplitInfo splitData;
    MaxPoolV3GradNHWCInputInfo* inputData;
};

class MaxPoolV3GradNHWCSmallKernelTiling : public MaxPoolV3GradTilingBase {
public:
    explicit MaxPoolV3GradNHWCSmallKernelTiling(gert::TilingContext* context)
        : MaxPoolV3GradTilingBase(context), nhwcBase(&inputData)
    {}

    ~MaxPoolV3GradNHWCSmallKernelTiling() override = default;

private:
    MaxPoolV3GradNHWCTilingImpl nhwcBase;
    MaxPoolV3GradNHWCTilingData* tilingData_ = context_->GetTilingData<MaxPoolV3GradNHWCTilingData>();
    int64_t isCheckRange_ = 0;

    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
    uint64_t GetTilingKey() const override;
};

} // namespace optiling

#endif // MAX_POOL_V3_GRAD_TILING_H_
