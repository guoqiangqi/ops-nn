/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file masked_softmax_with_rel_pos_bias_tiling.cpp
 * \brief
 */
#include <map>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <limits>
#include <sstream>
#include <algorithm>
#include <numeric>
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "register/tilingdata_base.h"
#include "exe_graph/runtime/shape.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"

#include "exe_graph/runtime/tiling_context.h"
#include "graph/utils/type_utils.h"
#include "tiling/tiling_api.h"
#include "masked_softmax_with_rel_pos_bias_tiling.h"

namespace optiling {
static const uint32_t BYTE_BLOCK = 32;
static const int32_t DIM_0 = 0;
static const int32_t DIM_1 = 1;
static const int32_t DIM_2 = 2;
static const int32_t DIM_3 = 3;
static const int32_t DIM_4 = 4;
static const int32_t DIM_5 = 5;
static const int32_t MIN_WORKSPACE_SIZE = 16 * 1024 * 1024;
static const int32_t BUFF_NUM = 2;

static const int32_t X_INPUT_INDEX = 0;
static const int32_t ATTEN_INPUT_INDEX = 1;
static const int32_t BIAS_INPUT_INDEX = 2;
static const int32_t Y_OUTPUT_INDEX = 0;
static constexpr int32_t MASKED_SOFTMAX_INVALED_KEY = 0;
static constexpr int32_t BWN_FLOAT_ATTEN_MULS = 301;
static constexpr int32_t BWN_FLOAT_ATTEN = 302;
static constexpr int32_t BWN_FLOAT_MULS = 303;
static constexpr int32_t BWN_FLOAT_NULL = 304;
static constexpr int32_t BWN_FLOAT16_ATTEN_MULS = 311;
static constexpr int32_t BWN_FLOATA16_ATTEN = 312;
static constexpr int32_t BWN_FLOAT16_MULS = 313;
static constexpr int32_t BWN_FLOAT16_NULL = 314;
static constexpr int32_t BWN_BF16_ATTEN_MULS = 321;
static constexpr int32_t BWN_BF16_ATTEN = 322;
static constexpr int32_t BWN_BF16_MULS = 323;
static constexpr int32_t BWN_BF16_NULL = 324;

static constexpr int32_t BWNS1_FLOAT_ATTEN_MULS = 201;
static constexpr int32_t BWNS1_FLOAT_ATTEN = 202;
static constexpr int32_t BWNS1_FLOAT_MULS = 203;
static constexpr int32_t BWNS1_FLOAT_NULL = 204;
static constexpr int32_t BWNS1_FLOAT16_ATTEN_MULS = 211;
static constexpr int32_t BWNS1_FLOATA16_ATTEN = 212;
static constexpr int32_t BWNS1_FLOAT16_MULS = 213;
static constexpr int32_t BWNS1_FLOAT16_NULL = 214;
static constexpr int32_t BWNS1_BF16_ATTEN_MULS = 221;
static constexpr int32_t BWNS1_BF16_ATTEN = 222;
static constexpr int32_t BWNS1_BF16_MULS = 223;
static constexpr int32_t BWNS1_BF16_NULL = 224;

static constexpr int32_t BWNS1_FLOAT_MULS_NOT_ALIGEND = 2103;
static constexpr int32_t BWNS1_FLOAT_NULL_NOT_ALIGEND = 2104;
static constexpr int32_t BWNS1_FLOAT16_MULS_NOT_ALIGEND = 2113;
static constexpr int32_t BWNS1_FLOAT16_NULL_NOT_ALIGEND = 2114;
static constexpr int32_t BWNS1_BF16_MULS_NOT_ALIGEND = 2123;
static constexpr int32_t BWNS1_BF16_NULL_NOT_ALIGEND = 2124;

static constexpr int32_t BW_FLOAT_ATTEN_MULS = 401;
static constexpr int32_t BW_FLOAT_ATTEN = 402;
static constexpr int32_t BW_FLOAT_MULS = 403;
static constexpr int32_t BW_FLOAT_NULL = 404;
static constexpr int32_t BW_FLOAT16_ATTEN_MULS = 411;
static constexpr int32_t BW_FLOATA16_ATTEN = 412;
static constexpr int32_t BW_FLOAT16_MULS = 413;
static constexpr int32_t BW_FLOAT16_NULL = 414;
static constexpr int32_t BW_BF16_ATTEN_MULS = 421;
static constexpr int32_t BW_BF16_ATTEN = 422;
static constexpr int32_t BW_BF16_MULS = 423;
static constexpr int32_t BW_BF16_NULL = 424;

static constexpr int32_t B_FLOAT_ATTEN_MULS = 5001;
static constexpr int32_t B_FLOAT_ATTEN = 5002;
static constexpr int32_t B_FLOAT_MULS = 5003;
static constexpr int32_t B_FLOAT_NULL = 5004;
static constexpr int32_t B_FLOAT_ATTEN_MULS_NOT_ALIGEND = 5101;
static constexpr int32_t B_FLOAT_ATTEN_NOT_ALIGEND = 5102;
static constexpr int32_t B_FLOAT_MULS_NOT_ALIGEND = 5103;
static constexpr int32_t B_FLOAT_NULL_NOT_ALIGEND = 5104;
static constexpr int32_t B_FLOAT16_ATTEN_MULS = 5011;
static constexpr int32_t B_FLOATA16_ATTEN = 5012;
static constexpr int32_t B_FLOAT16_MULS = 5013;
static constexpr int32_t B_FLOAT16_NULL = 5014;
static constexpr int32_t B_FLOAT16_ATTEN_MULS_NOT_ALIGEND = 5111;
static constexpr int32_t B_FLOATA16_ATTEN_NOT_ALIGEND = 5112;
static constexpr int32_t B_FLOAT16_MULS_NOT_ALIGEND = 5113;
static constexpr int32_t B_FLOAT16_NULL_NOT_ALIGEND = 5114;
static constexpr int32_t B_BF16_ATTEN_MULS = 5021;
static constexpr int32_t B_BF16_ATTEN = 5022;
static constexpr int32_t B_BF16_MULS = 5023;
static constexpr int32_t B_BF16_NULL = 5024;
static constexpr int32_t B_BF16_ATTEN_MULS_NOT_ALIGEND = 5121;
static constexpr int32_t B_BF16_ATTEN_NOT_ALIGEND = 5122;
static constexpr int32_t B_BF16_MULS_NOT_ALIGEND = 5123;
static constexpr int32_t B_BF16_NULL_NOT_ALIGEND = 5124;

static constexpr int32_t DOUBLE_NUM = 2;

// arch35 SoftMax ND fast path 以 64/srcK 行为最小装载粒度；M 小于该粒度时
// fast path 会整组装载相邻 UB。这里统一把每次调用的 M 对齐到该粒度。
static uint32_t SoftMaxMMinRows(uint32_t alignedK)
{
    switch (alignedK) {
        case 8:
            return 8;
        case 16:
            return 4;
        case 32:
            return 2;
        case 64:
            return 1;
        default:
            return 1;
    }
}

static uint32_t RoundUpRows(uint32_t rows, uint32_t align)
{
    if (align <= 1) {
        return rows;
    }
    return ((rows + align - 1) / align) * align;
}

using Ops::NN::Optiling::TilingBaseClass;

class MaskedSoftmaxWithRelPosBiasBaseTiling : public TilingBaseClass {
public:
    explicit MaskedSoftmaxWithRelPosBiasBaseTiling(gert::TilingContext* context) : TilingBaseClass(context) {}
    virtual ~MaskedSoftmaxWithRelPosBiasBaseTiling() override = default;

protected:
    // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
    ge::graphStatus GetPlatformInfo() override;
    // 2、获取INPUT/OUTPUT/ATTR信息
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; };
    // 4、计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;

private:
    ge::graphStatus CheckOutShape();
    ge::graphStatus CheckDtypeConsistency();
    ge::graphStatus GetXTensorDims(const gert::StorageShape* x_shape);
    ge::graphStatus GetAttenMaskTensorDims(const gert::StorageShape* attention_shape);
    ge::graphStatus GetTensorDims();
    ge::graphStatus GetBiasTensorDims();

protected:
    uint32_t aivNum{0};
    ge::DataType dataType{ge::DT_FLOAT};
    int64_t b_{0};
    int64_t w_{0};
    int64_t n_{0};
    int64_t s1_{0};
    int64_t s2_{0};
    int64_t att_b_{0};
    int64_t att_w_{0};
    int64_t att_n_{0};
    int64_t att_s1_{0};
    int64_t att_s2_{0};
    int64_t bias_b_{0};
    int64_t bias_w_{0};
    int64_t bias_n_{0};
    int64_t bias_s1_{0};
    int64_t bias_s2_{0};
    uint32_t dtypeSize{0};
    int32_t alignNum{0};
    bool isAligned{false};
    uint32_t s2AlignedSize{0};
    uint32_t wns1s2{0};
    uint32_t totalSizeAligned{0};
    bool existAtten{false};
    bool existMuls{false};
    float scaleValue{1.0f};
    uint32_t softMaskMinTmpSize{0};
    uint64_t bf16AttenAndBiasCastTempSize{0};
    uint64_t bf16XCastTempSize{0};
    platform_ascendc::SocVersion socVersion{platform_ascendc::SocVersion::RESERVED_VERSION};
    MaskedSoftmaxWithRelPosBiasTilingData tilingData;
};

ge::graphStatus MaskedSoftmaxWithRelPosBiasBaseTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context_, "fail to get platform info"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    // 因为只是vector算子，所以只获取vector的核数
    aivNum = ascendcPlatform.GetCoreNumAiv();
    // 取全部核数设置blockDim是否合适，因为是纯vector算子
    aicoreParams_.numBlocks = ascendcPlatform.GetCoreNum();
    // 因为是vector算子，所以无需获取L1, L0的size
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    aicoreParams_.ubSize = ubSizePlatForm;
    // 平台信息异常时 aivNum/ubSize 可能为 0；后续多处按 aivNum 取模/除法、
    // 按 ubSize 做容量核算，必须先拦截并给出可定位的诊断。
    if (aivNum == 0) {
        OP_LOGE(context_, "Do tiling failed, platform vector core num is 0, platform info is invalid.");
        return ge::GRAPH_FAILED;
    }
    if (aicoreParams_.ubSize == 0) {
        OP_LOGE(context_, "Do tiling failed, platform UB size is 0, platform info is invalid.");
        return ge::GRAPH_FAILED;
    }
    socVersion = ascendcPlatform.GetSocVersion();
    if ((!isAligned) && (socVersion == platform_ascendc::SocVersion::ASCEND310P)) {
        OP_LOGE(context_, "Do tiling failed, s2 is not aligned.");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBaseTiling::CheckOutShape()
{
    auto y_shape = context_->GetOutputShape(Y_OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, y_shape);
    if (y_shape->GetStorageShape().GetDimNum() == 5) { // 5 is for 5 dim
        if (y_shape->GetStorageShape().GetDim(DIM_0) != b_ || y_shape->GetStorageShape().GetDim(DIM_1) != w_ ||
            y_shape->GetStorageShape().GetDim(DIM_2) != n_ || y_shape->GetStorageShape().GetDim(DIM_3) != s1_ ||
            y_shape->GetStorageShape().GetDim(DIM_4) != s2_) {
            OP_LOGE(context_, "Do tiling failed, output shape is not legal, please check it.");
            return ge::GRAPH_FAILED;
        }
    } else if (y_shape->GetStorageShape().GetDimNum() == 4) { // 4 is for 4 dim
        if (y_shape->GetStorageShape().GetDim(DIM_0) != b_ * w_ || y_shape->GetStorageShape().GetDim(DIM_1) != n_ ||
            y_shape->GetStorageShape().GetDim(DIM_2) != s1_ || y_shape->GetStorageShape().GetDim(DIM_3) != s2_) {
            OP_LOGE(context_, "Do tiling failed, output shape is not legal, please check it.");
            return ge::GRAPH_FAILED;
        }
    } else {
        OP_LOGE(context_, "Do tiling failed, output shape is not legal, please check it.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBaseTiling::GetXTensorDims(const gert::StorageShape* x_shape)
{
    if (x_shape->GetStorageShape().GetDimNum() == 5) { // 5 is for 5 dim
        b_ = x_shape->GetStorageShape().GetDim(DIM_0);
        w_ = x_shape->GetStorageShape().GetDim(DIM_1);
        n_ = x_shape->GetStorageShape().GetDim(DIM_2);
        s1_ = x_shape->GetStorageShape().GetDim(DIM_3);
        s2_ = x_shape->GetStorageShape().GetDim(DIM_4);
    } else if (x_shape->GetStorageShape().GetDimNum() == 4) { // 4 is for 4 dim
        b_ = x_shape->GetStorageShape().GetDim(DIM_0);
        w_ = 1;
        n_ = x_shape->GetStorageShape().GetDim(DIM_1);
        s1_ = x_shape->GetStorageShape().GetDim(DIM_2);
        s2_ = x_shape->GetStorageShape().GetDim(DIM_3);
    } else {
        OP_LOGE(context_, "Do tiling failed, x dim num only support 4 or 5, but got dim num is %zu",
                x_shape->GetStorageShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }
    if (b_ == 0 || w_ == 0 || n_ == 0 || s1_ == 0 || s2_ == 0) {
        OP_LOGE(context_, "Do tiling failed, b_[%ld]), w_[%ld], n_[%ld], s1[%ld], s2_[%ld]", static_cast<long>(b_),
                static_cast<long>(w_), static_cast<long>(n_), static_cast<long>(s1_), static_cast<long>(s2_));
        return ge::GRAPH_FAILED;
    }
    if (b_ > static_cast<int64_t>(UINT32_MAX) || w_ > static_cast<int64_t>(UINT32_MAX) ||
        n_ > static_cast<int64_t>(UINT32_MAX) || s1_ > static_cast<int64_t>(UINT32_MAX) ||
        s2_ > static_cast<int64_t>(UINT32_MAX)) {
        OP_LOGE(context_, "Do tiling failed, x dims exceed uint32 limit: b[%ld] w[%ld] n[%ld] s1[%ld] s2[%ld]",
                static_cast<long>(b_), static_cast<long>(w_), static_cast<long>(n_), static_cast<long>(s1_),
                static_cast<long>(s2_));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBaseTiling::GetAttenMaskTensorDims(const gert::StorageShape* attention_shape)
{
    auto attenDimNum = attention_shape->GetStorageShape().GetDimNum();
    if (attenDimNum == DIM_3) {
        // atten是三维，空shape校验，x和s1和s2对应
        att_b_ = 1;
        att_w_ = attention_shape->GetStorageShape().GetDim(DIM_0);
        att_n_ = 1;
        att_s1_ = attention_shape->GetStorageShape().GetDim(DIM_1);
        att_s2_ = attention_shape->GetStorageShape().GetDim(DIM_2);
    } else if (attenDimNum == DIM_4) {
        // atten是四维，空shape校验，x和s1和s2对应
        att_b_ = 1;
        att_w_ = attention_shape->GetStorageShape().GetDim(DIM_0);
        att_n_ = attention_shape->GetStorageShape().GetDim(DIM_1);
        att_s1_ = attention_shape->GetStorageShape().GetDim(DIM_2);
        att_s2_ = attention_shape->GetStorageShape().GetDim(DIM_3);
    } else if (attenDimNum == DIM_5) {
        // atten是五维，空shape校验，x和s1和s2对应
        att_b_ = attention_shape->GetStorageShape().GetDim(DIM_0);
        att_w_ = attention_shape->GetStorageShape().GetDim(DIM_1);
        att_n_ = attention_shape->GetStorageShape().GetDim(DIM_2);
        att_s1_ = attention_shape->GetStorageShape().GetDim(DIM_3);
        att_s2_ = attention_shape->GetStorageShape().GetDim(DIM_4);
    } else {
        OP_LOGE(context_, "Do tiling failed, atten_mask rank only supports 3/4/5, but got %zu.", attenDimNum);
        return ge::GRAPH_FAILED;
    }

    if (att_b_ != 1 || att_n_ != 1) {
        OP_LOGE(context_, "Do tiling failed, att_b_[%ld]), att_n_[%ld]", static_cast<long>(att_b_),
                static_cast<long>(att_n_));
        return ge::GRAPH_FAILED;
    }
    if (att_b_ == 0 || att_w_ == 0 || att_n_ == 0 || att_s1_ == 0 || att_s2_ == 0) {
        OP_LOGE(context_, "Do tiling failed,  att_b_[%ld],  att_w_[%ld], att_n_[%ld], att_s1_[%ld], att_s2_[%ld]",
                static_cast<long>(att_b_), static_cast<long>(att_w_), static_cast<long>(att_n_),
                static_cast<long>(att_s1_), static_cast<long>(att_s2_));
        return ge::GRAPH_FAILED;
    }
    if (att_b_ > static_cast<int64_t>(UINT32_MAX) || att_w_ > static_cast<int64_t>(UINT32_MAX) ||
        att_n_ > static_cast<int64_t>(UINT32_MAX) || att_s1_ > static_cast<int64_t>(UINT32_MAX) ||
        att_s2_ > static_cast<int64_t>(UINT32_MAX)) {
        OP_LOGE(context_, "Do tiling failed, atten_mask dims exceed uint32 limit: b[%ld] w[%ld] n[%ld] s1[%ld] s2[%ld]",
                static_cast<long>(att_b_), static_cast<long>(att_w_), static_cast<long>(att_n_),
                static_cast<long>(att_s1_), static_cast<long>(att_s2_));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBaseTiling::GetBiasTensorDims()
{
    auto bias_shape = context_->GetRequiredInputShape(BIAS_INPUT_INDEX);
    if (bias_shape == nullptr) {
        bias_shape = context_->GetInputShape(ATTEN_INPUT_INDEX);
        existAtten = false;
        OP_LOGD(context_, "Do tiling, the bias shape is null");
    }
    OP_CHECK_NULL_WITH_CONTEXT(context_, bias_shape);
    auto biasDimNum = bias_shape->GetStorageShape().GetDimNum();
    if (biasDimNum == DIM_3) {
        // bias是三维，空shape校验，x和s1和s2对应
        bias_b_ = 1;
        bias_w_ = 1;
        bias_n_ = bias_shape->GetStorageShape().GetDim(DIM_0);
        bias_s1_ = bias_shape->GetStorageShape().GetDim(DIM_1);
        bias_s2_ = bias_shape->GetStorageShape().GetDim(DIM_2);
    } else if (biasDimNum == DIM_4) {
        bias_b_ = 1;
        bias_w_ = bias_shape->GetStorageShape().GetDim(DIM_0);
        bias_n_ = bias_shape->GetStorageShape().GetDim(DIM_1);
        bias_s1_ = bias_shape->GetStorageShape().GetDim(DIM_2);
        bias_s2_ = bias_shape->GetStorageShape().GetDim(DIM_3);
    } else if (biasDimNum == DIM_5) {
        // bias是五维，空shape校验，x和s1和s2对应
        bias_b_ = bias_shape->GetStorageShape().GetDim(DIM_0);
        bias_w_ = bias_shape->GetStorageShape().GetDim(DIM_1);
        bias_n_ = bias_shape->GetStorageShape().GetDim(DIM_2);
        bias_s1_ = bias_shape->GetStorageShape().GetDim(DIM_3);
        bias_s2_ = bias_shape->GetStorageShape().GetDim(DIM_4);
    } else {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "relative_pos_bias",
                                              Ops::Base::ToString(bias_shape->GetStorageShape()).c_str(),
                                              "relative_pos_bias rank only supports 3/4/5");
        return ge::GRAPH_FAILED;
    }
    if (bias_b_ != 1 || bias_w_ != 1) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "relative_pos_bias",
                                              Ops::Base::ToString(bias_shape->GetStorageShape()).c_str(),
                                              "the B and W dims of relative_pos_bias must be 1");
        return ge::GRAPH_FAILED;
    }
    if (bias_b_ == 0 || bias_w_ == 0 || bias_n_ == 0 || bias_s1_ == 0 || bias_s2_ == 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "relative_pos_bias",
                                              Ops::Base::ToString(bias_shape->GetStorageShape()).c_str(),
                                              "all dims of relative_pos_bias must be greater than 0");
        return ge::GRAPH_FAILED;
    }
    if (!(n_ == bias_n_ && s1_ == bias_s1_ && s2_ == bias_s2_)) {
        auto xShape = context_->GetRequiredInputShape(X_INPUT_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
        std::string incorrectShapes = Ops::Base::ToString(xShape->GetStorageShape()) + " and " +
                                      Ops::Base::ToString(bias_shape->GetStorageShape());
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "x and relative_pos_bias",
                                               incorrectShapes.c_str(),
                                               "the N, S1 and S2 dims of relative_pos_bias must match x");
        return ge::GRAPH_FAILED;
    }
    if (bias_b_ > static_cast<int64_t>(UINT32_MAX) || bias_w_ > static_cast<int64_t>(UINT32_MAX) ||
        bias_n_ > static_cast<int64_t>(UINT32_MAX) || bias_s1_ > static_cast<int64_t>(UINT32_MAX) ||
        bias_s2_ > static_cast<int64_t>(UINT32_MAX)) {
        OP_LOGE(context_,
                "Do tiling failed, relative_pos_bias dims exceed uint32 limit: b[%ld] w[%ld] n[%ld] s1[%ld] s2[%ld]",
                static_cast<long>(bias_b_), static_cast<long>(bias_w_), static_cast<long>(bias_n_),
                static_cast<long>(bias_s1_), static_cast<long>(bias_s2_));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBaseTiling::GetTensorDims()
{
    auto x_shape = context_->GetInputShape(X_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, x_shape);
    if (GetXTensorDims(x_shape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto xDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    dataType = xDesc->GetDataType();
    // 先做 dtype 白名单，再派生 dtypeSize/alignNum：DT_INT4/DT_UNDEFINED 等
    // 尺寸编码会让 alignNum 为 0，若先做 (s2_+alignNum-1)/alignNum 会整数除零。
    if (dataType != ge::DT_FLOAT16 && dataType != ge::DT_BF16 && dataType != ge::DT_FLOAT) {
        OP_LOGE(context_, "Do tiling failed, x dtype not support, x dtype is %d.", static_cast<int32_t>(dataType));
        return ge::GRAPH_FAILED;
    }
    const int32_t elementSize = static_cast<int32_t>(ge::GetSizeByDataType(dataType));
    if (elementSize <= 0) {
        OP_LOGE(context_, "Do tiling failed, x dtype size is invalid, x dtype is %d.", static_cast<int32_t>(dataType));
        return ge::GRAPH_FAILED;
    }
    dtypeSize = static_cast<uint32_t>(elementSize);
    alignNum = BYTE_BLOCK / elementSize;
    if (alignNum <= 0) {
        OP_LOGE(context_, "Do tiling failed, alignNum is invalid, elementSize is %d.", elementSize);
        return ge::GRAPH_FAILED;
    }
    s2AlignedSize = (static_cast<uint32_t>(s2_) + static_cast<uint32_t>(alignNum) - 1) /
                    static_cast<uint32_t>(alignNum) * static_cast<uint32_t>(alignNum);
    if (s2AlignedSize == s2_) {
        isAligned = true;
    }
    // tilingData 中所有形状派生量均为 uint32；任一中间量越界都必须拒绝，
    // 否则 kernel 的偏移/对齐尺寸会静默回绕。
    const uint64_t wns1s2_64 = static_cast<uint64_t>(w_) * n_ * s1_ * s2_;
    const uint64_t wns1_64 = static_cast<uint64_t>(w_) * n_ * s1_;
    const uint64_t ws1s2_64 = static_cast<uint64_t>(w_) * s1_ * s2_;
    const uint64_t ns1s2_64 = static_cast<uint64_t>(n_) * s1_ * s2_;
    const uint64_t ws1_64 = static_cast<uint64_t>(w_) * s1_;
    const uint64_t ns1_64 = static_cast<uint64_t>(n_) * s1_;
    const uint64_t s1s2_64 = static_cast<uint64_t>(s1_) * s2_;
    const uint64_t wns1s2Aligned_64 = static_cast<uint64_t>(w_) * n_ * s1_ * s2AlignedSize;
    const uint64_t s1s2Aligned_64 = static_cast<uint64_t>(s1_) * s2AlignedSize;
    const uint64_t ns1s2Aligned_64 = static_cast<uint64_t>(n_) * s1_ * s2AlignedSize;
    const uint64_t s2DtypeSize_64 = static_cast<uint64_t>(s2_) * dtypeSize;
    const uint64_t maxUint32 = static_cast<uint64_t>(UINT32_MAX);
    if (wns1s2_64 > maxUint32 || wns1_64 > maxUint32 || ws1s2_64 > maxUint32 || ns1s2_64 > maxUint32 ||
        ws1_64 > maxUint32 || ns1_64 > maxUint32 || s1s2_64 > maxUint32 || wns1s2Aligned_64 > maxUint32 ||
        s1s2Aligned_64 > maxUint32 || ns1s2Aligned_64 > maxUint32 || s2DtypeSize_64 > maxUint32) {
        OP_LOGE(context_,
                "Do tiling failed, shape products exceed uint32 limit: b[%ld] w[%ld] n[%ld] s1[%ld] s2[%ld] "
                "s2Aligned[%u], total elements[%llu].",
                static_cast<long>(b_), static_cast<long>(w_), static_cast<long>(n_), static_cast<long>(s1_),
                static_cast<long>(s2_), s2AlignedSize, static_cast<unsigned long long>(wns1s2_64));
        return ge::GRAPH_FAILED;
    }
    wns1s2 = static_cast<uint32_t>(wns1s2_64);
    // 非对齐路径使用 DataCopyPad，DataCopyParams 的 blockCount/blockLen 为
    // uint16_t：s2 字节数、mask/bias 行数在此处提前拦截，避免静默截断。
    if (!isAligned) {
        const uint16_t maxCopyValue = std::numeric_limits<uint16_t>::max();
        if (s2DtypeSize_64 > maxCopyValue || ws1_64 > maxCopyValue || ns1_64 > maxCopyValue) {
            OP_LOGE(context_,
                    "Do tiling failed, non-aligned DataCopyPad params exceed uint16 limit: s2DtypeSize[%llu] "
                    "ws1[%llu] ns1[%llu].",
                    static_cast<unsigned long long>(s2DtypeSize_64), static_cast<unsigned long long>(ws1_64),
                    static_cast<unsigned long long>(ns1_64));
            return ge::GRAPH_FAILED;
        }
    }
    auto attenMaskTensor = context_->GetOptionalInputTensor(1);
    existAtten = false;
    if (attenMaskTensor != nullptr) {
        existAtten = true;
        // 对atten的shape的校验
        auto attention_shape = context_->GetOptionalInputShape(ATTEN_INPUT_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context_, attention_shape);
        if (GetAttenMaskTensorDims(attention_shape) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (x_shape->GetStorageShape().GetDimNum() == 4) { // 4 is for 4 dim
            if (att_w_ == 0 || (b_ % att_w_) != 0) {
                OP_LOGE(context_,
                        "Do tiling failed,  x shape %s and attenMask shape %s is not compatible, please check it.",
                        Ops::Base::ToString(x_shape->GetStorageShape()).c_str(),
                        Ops::Base::ToString(attention_shape->GetStorageShape()).c_str());
                return ge::GRAPH_FAILED;
            } else {
                b_ = b_ / att_w_;
            }
            w_ = att_w_;
        }

        if (!(w_ == att_w_ && s1_ == att_s1_ && s2_ == att_s2_)) {
            OP_LOGE(context_, "Do tiling failed, w_[%ld], att_w_[%ld], s1_[%ld], att_s1_[%ld], s2_[%ld], att_s2_[%ld]",
                    static_cast<long>(w_), static_cast<long>(att_w_), static_cast<long>(s1_),
                    static_cast<long>(att_s1_), static_cast<long>(s2_), static_cast<long>(att_s2_));
            return ge::GRAPH_FAILED;
        }
    }

    // 对bias的shape的校验
    if (GetBiasTensorDims() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 输入/输出 dtype 合法性与一致性校验：
// x 仅支持 float16/bfloat16/float32；atten_mask（存在时）/relative_pos_bias/y 的 dtype 须与 x 一致。
// 不校验 format：4D 连续张量在 PyTorch GEIR 图模式下默认按 NCHW 下发，与 ND 内存布局一致，
// 按格式元数据拦截会误伤合法输入（ACL_ID2451），布局连续性由算子 AutoContiguous 兜底。
// desc 取值按 IR 索引（GetRequiredInputDesc/GetOptionalInputDesc），
// GetInputDesc 按实例化位置索引，atten_mask 缺省时 bias 落在位置 1。
ge::graphStatus MaskedSoftmaxWithRelPosBiasBaseTiling::CheckDtypeConsistency()
{
    if (dataType != ge::DT_FLOAT16 && dataType != ge::DT_BF16 && dataType != ge::DT_FLOAT) {
        OP_LOGE(context_, "Do tiling failed, x dtype not support, x dtype is %d.", static_cast<int32_t>(dataType));
        return ge::GRAPH_FAILED;
    }
    if (existAtten) {
        auto attDesc = context_->GetOptionalInputDesc(ATTEN_INPUT_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context_, attDesc);
        if (attDesc->GetDataType() != dataType) {
            OP_LOGE(context_,
                    "Do tiling failed, atten_mask dtype must be same as x dtype, atten dtype is %d, x dtype "
                    "is %d.",
                    static_cast<int32_t>(attDesc->GetDataType()), static_cast<int32_t>(dataType));
            return ge::GRAPH_FAILED;
        }
    }
    auto biasDesc = context_->GetRequiredInputDesc(BIAS_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, biasDesc);
    if (biasDesc->GetDataType() != dataType) {
        OP_LOGE(context_,
                "Do tiling failed, relative_pos_bias dtype must be same as x dtype, bias dtype is %d, x dtype is %d.",
                static_cast<int32_t>(biasDesc->GetDataType()), static_cast<int32_t>(dataType));
        return ge::GRAPH_FAILED;
    }
    auto yDesc = context_->GetOutputDesc(Y_OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    if (yDesc->GetDataType() != dataType) {
        OP_LOGE(context_, "Do tiling failed, y dtype must be same as x dtype, y dtype is %d, x dtype is %d.",
                static_cast<int32_t>(yDesc->GetDataType()), static_cast<int32_t>(dataType));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBaseTiling::GetShapeAttrsInfo()
{
    if (GetTensorDims() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 对输入/输出dtype的合法性及一致性校验
    if (CheckDtypeConsistency() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 对outputshape的校验
    if (CheckOutShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const float* scaleValueAttr = attrs->GetAttrPointer<float>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scaleValueAttr);
    OP_LOGD(context_, "scaleValue %f.", *scaleValueAttr);
    // 属性值域校验：scale_value 仅支持有限值，NaN/Inf 会污染 softmax 结果
    if (!std::isfinite(*scaleValueAttr)) {
        OP_LOGE(context_, "Do tiling failed, scale_value must be a finite float, but got %f.", *scaleValueAttr);
        return ge::GRAPH_FAILED;
    }
    if (std::fabs(*scaleValueAttr - 1) > FLT_EPSILON) {
        existMuls = true;
        scaleValue = *scaleValueAttr;
    } else {
        existMuls = false;
    }
    // 属性值域校验：inner_precision_mode 为保留字段，当前仅支持 0
    const int64_t* innerPrecisionModeAttr = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, innerPrecisionModeAttr);
    if (*innerPrecisionModeAttr != 0) {
        OP_LOGE(context_, "Do tiling failed, inner_precision_mode only support 0 now, but got %ld.",
                static_cast<long>(*innerPrecisionModeAttr));
        return ge::GRAPH_FAILED;
    }
    tilingData.set_w(w_);
    tilingData.set_n(n_);
    tilingData.set_s1(s1_);
    tilingData.set_s2(s2_);
    tilingData.set_wns1s2(w_ * n_ * s1_ * s2_);
    tilingData.set_wns1(w_ * n_ * s1_);
    tilingData.set_ws1s2(w_ * s1_ * s2_);
    tilingData.set_ns1s2(n_ * s1_ * s2_);
    tilingData.set_ws1(w_ * s1_);
    tilingData.set_ns1(n_ * s1_);
    tilingData.set_s1s2(s1_ * s2_);
    tilingData.set_wns1s2Aligned(w_ * n_ * s1_ * s2AlignedSize);
    tilingData.set_s1s2Aligned(s1_ * s2AlignedSize);
    tilingData.set_ns1s2Aligned(n_ * s1_ * s2AlignedSize);
    tilingData.set_s2Aligned(s2AlignedSize);
    tilingData.set_s2DtypeSize(s2_ * dtypeSize);
    tilingData.set_scaleValue(scaleValue);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBaseTiling::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    if (socVersion == platform_ascendc::SocVersion::ASCEND910B) {
        workspaces[0] = MIN_WORKSPACE_SIZE; // 设置系统需要的最小值16M
    } else {
        workspaces[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

class MaskedSoftmaxWithRelPosBiasBTiling : public MaskedSoftmaxWithRelPosBiasBaseTiling {
public:
    explicit MaskedSoftmaxWithRelPosBiasBTiling(gert::TilingContext* context)
        : MaskedSoftmaxWithRelPosBiasBaseTiling(context)
    {}
    ~MaskedSoftmaxWithRelPosBiasBTiling() override = default;

protected:
    bool IsCapable() override;
    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoSoftMaxFlashV2Tiling(uint32_t loopTailNum, uint32_t stackNum, uint32_t loopNum);

    uint64_t GetAlignedTilingKey() const;
    uint64_t GetUnAlignedTilingKey() const;
    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    uint64_t xSize{0};
    uint64_t attenBiasAndTempSize{0};
};

// 需要根据切分规则判断Ub能否用满
bool MaskedSoftmaxWithRelPosBiasBTiling::IsCapable()
{
    if (b_ < aivNum) {
        OP_LOGD(context_, "Do B tiling failed, b should greater than aivNum, but b is %u, aivNum is %u.", b_, aivNum);
        return false;
    }
    // initBuf 需要32B对齐
    xSize = static_cast<uint64_t>(w_) * n_ * s1_ * s2AlignedSize * dtypeSize;
    uint64_t xySize = BUFF_NUM * xSize;
    if (existAtten) {
        if (dataType != ge::DT_FLOAT) {
            attenBiasAndTempSize = static_cast<uint64_t>(w_ + n_) * s1_ * s2AlignedSize * dtypeSize;
            // 只需要针对x，atten， bias申请cast temp buffer， y不需要
            bf16AttenAndBiasCastTempSize = static_cast<uint64_t>(w_) * n_ * s1_ * s2AlignedSize * BUFF_NUM * dtypeSize *
                                           BUFF_NUM;
            bf16XCastTempSize = static_cast<uint64_t>(w_) * n_ * s1_ * s2AlignedSize * dtypeSize * BUFF_NUM;
        } else {
            // atten需要从[w, s1, s2] -> [w, n,s1, s2], 所以需要预留一块temp buffer存储atten
            attenBiasAndTempSize = (static_cast<uint64_t>(BUFF_NUM) * w_ * n_ * s1_ * s2AlignedSize +
                                    static_cast<uint64_t>(w_) * s1_ * s2AlignedSize) *
                                   dtypeSize;
        }
    } else {
        if (dataType != ge::DT_FLOAT) {
            attenBiasAndTempSize = static_cast<uint64_t>(w_ + n_) * s1_ * s2AlignedSize * dtypeSize;
            bf16AttenAndBiasCastTempSize = static_cast<uint64_t>(w_) * n_ * s1_ * s2AlignedSize * dtypeSize * BUFF_NUM;
            bf16XCastTempSize = static_cast<uint64_t>(w_) * n_ * s1_ * s2AlignedSize * dtypeSize * BUFF_NUM;
        } else {
            attenBiasAndTempSize = static_cast<uint64_t>(w_) * n_ * s1_ * s2AlignedSize * dtypeSize;
        }
    }
    ge::Shape softMaxSrcShape({1, s2AlignedSize});
    // 这个是针对每一行, 先使用min
    if (dataType != ge::DT_FLOAT) {
        softMaskMinTmpSize = AscendC::GetSoftMaxFlashV2MinTmpSize(softMaxSrcShape, dtypeSize * 2, dtypeSize * 2, false,
                                                                  false) *
                             w_ * n_ * // 2 is for bf16 and half
                             s1_;
    } else {
        softMaskMinTmpSize = AscendC::GetSoftMaxFlashV2MinTmpSize(softMaxSrcShape, dtypeSize, dtypeSize, false, false) *
                             w_ * n_ * s1_;
    }
    auto totalSize = xySize * 2 + attenBiasAndTempSize + softMaskMinTmpSize + bf16AttenAndBiasCastTempSize +
                     bf16XCastTempSize; // 2 is for double buffer
    // 需要进一步考虑double buffer
    if (totalSize <= aicoreParams_.ubSize) {
        OP_LOGD(context_, "Do B tiling success, totalSize is %lu, dtypeSize is %u.", totalSize, dtypeSize);
        return true;
    } else {
        OP_LOGD(context_, "Do B tiling failed, totalSize is %lu, dtypeSize is %u.", totalSize, dtypeSize);
        return false;
    }
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBTiling::DoSoftMaxFlashV2Tiling(uint32_t loopTailNum, uint32_t stackNum,
                                                                           uint32_t loopNum)
{
    uint32_t localWorkSpaceSize = loopTailNum * softMaskMinTmpSize;
    if (stackNum != 0) {
        localWorkSpaceSize = stackNum * softMaskMinTmpSize;
        auto srcShape = ge::Shape({stackNum * w_ * n_ * s1_, s2AlignedSize});
        // 不考虑使能基本块，因为目前基本块在调用这个softmax接口并没有使能，且即使使能，性能也不会有明显的提升
        if (dataType != ge::DT_FLOAT) {
            AscendC::SoftMaxFlashV2TilingFunc(srcShape, dtypeSize * 2, dtypeSize * 2,
                                              localWorkSpaceSize, // 2 if for bf16 and half
                                              tilingData.softmaxTilingData, false, false);
        } else {
            AscendC::SoftMaxFlashV2TilingFunc(srcShape, dtypeSize, dtypeSize, localWorkSpaceSize,
                                              tilingData.softmaxTilingData, false, false);
        }
    }

    if (loopTailNum != 0) {
        auto srcShape = ge::Shape({loopTailNum * w_ * n_ * s1_, s2AlignedSize});
        if (dataType != ge::DT_FLOAT) {
            AscendC::SoftMaxFlashV2TilingFunc(srcShape, dtypeSize * 2, dtypeSize * 2,
                                              localWorkSpaceSize, // 2 if for bf16 and half
                                              tilingData.tailSoftmaxTilingData, false, false);
        } else {
            AscendC::SoftMaxFlashV2TilingFunc(srcShape, dtypeSize, dtypeSize, localWorkSpaceSize,
                                              tilingData.tailSoftmaxTilingData, false, false);
        }
    }
    OP_LOGD(context_, "MaskedSoftmaxWithRelPosBiasBTiling stackNum=%u, loopNum=%u, loopTailNum=%u.", stackNum, loopNum,
            loopTailNum);
    if (stackNum == 0 && loopTailNum == 0) {
        OP_LOGD(context_, "stackNum and LoopTailNum both all are zero.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBTiling::DoOpTiling()
{
    // 这里一定是batchSize >= aivNum
    uint32_t singleCoreSize = b_ / aivNum;
    int64_t tailSize = b_ - singleCoreSize * aivNum;
    int64_t tailStartCoreIdx = aivNum;
    if (tailSize != 0) {
        tailStartCoreIdx = tailSize;
        singleCoreSize += 1;
    }

    tilingData.set_tailStartCoreIdx(tailStartCoreIdx);
    tilingData.set_singleCoreSize(singleCoreSize);

    auto xYUbSize = BUFF_NUM * xSize; // 包括x和y
    uint64_t attenBiasNetSize;
    if (attenBiasAndTempSize >= bf16AttenAndBiasCastTempSize) {
        attenBiasNetSize = attenBiasAndTempSize - bf16AttenAndBiasCastTempSize;
    } else {
        attenBiasNetSize = 0;
    }
    uint32_t stackNum = (aicoreParams_.ubSize - static_cast<uint32_t>(attenBiasNetSize)) /
                        (xYUbSize * 2 + static_cast<uint32_t>(bf16XCastTempSize) +
                         softMaskMinTmpSize); // 2 is for double buffer
    stackNum = std::min(stackNum, singleCoreSize / BUFF_NUM);
    // 这个loopNum并没有在device侧使用
    uint32_t loopNum = 0;
    if ((tailSize != 0) && (stackNum != 0)) {
        loopNum = (singleCoreSize - 1) / stackNum;
    } else if (stackNum != 0) {
        loopNum = singleCoreSize / stackNum;
    }

    auto loopTailNum = singleCoreSize - stackNum * loopNum;
    // 有可能剩余的ub size已经不够算softmax了
    if (stackNum != 0) {
        auto inQueueLen = stackNum * xSize;
        tilingData.set_inQueueLen(inQueueLen);
        auto xCastTempSize = stackNum * static_cast<uint32_t>(bf16XCastTempSize);
        tilingData.set_castTempSize(xCastTempSize + static_cast<uint32_t>(bf16AttenAndBiasCastTempSize));
    } else {
        // 如果是这种情况，就应该针对loopTailNum开启double buffer，而不是stackNum
        // 这种情况，应该也设置模板参数因为就不需要开启double buffer，或者针对tail
        // 开启double buffer
        auto inQueueLen = loopTailNum * xSize;
        tilingData.set_inQueueLen(inQueueLen);
        auto xCastTempSize = loopTailNum * static_cast<uint32_t>(bf16XCastTempSize);
        tilingData.set_castTempSize(xCastTempSize + static_cast<uint32_t>(bf16AttenAndBiasCastTempSize));
    }

    tilingData.set_maskQueueLen(static_cast<uint32_t>(attenBiasAndTempSize));

    if (existAtten) {
        auto attenBiasNum = w_ * n_ * s1_ * s2AlignedSize * BUFF_NUM;
        tilingData.set_attenBiasNum(attenBiasNum);
    }

    tilingData.set_stackNum(stackNum);
    tilingData.set_loopNum(loopNum);
    tilingData.set_loopTailNum(loopTailNum);

    auto xCopyEleNum = stackNum * w_ * n_ * s1_ * s2AlignedSize;
    tilingData.set_xCopyEleNum(xCopyEleNum);
    auto tailXCopyEleNum = loopTailNum * w_ * n_ * s1_ * s2AlignedSize;
    tilingData.set_tailXCopyEleNum(tailXCopyEleNum);

    tilingData.set_tmpXubSize(0);
    tilingData.set_tmpMaskUbSize(0);

    return DoSoftMaxFlashV2Tiling(loopTailNum, stackNum, loopNum);
}

uint64_t MaskedSoftmaxWithRelPosBiasBTiling::GetAlignedTilingKey() const
{
    if (dataType == ge::DT_FLOAT) {
        if (existAtten && existMuls) {
            return B_FLOAT_ATTEN_MULS;
        }
        if (existAtten) {
            return B_FLOAT_ATTEN;
        }

        if (existMuls) {
            return B_FLOAT_MULS;
        }

        return B_FLOAT_NULL;
    }

    if (dataType == ge::DT_FLOAT16) {
        if (existAtten && existMuls) {
            return B_FLOAT16_ATTEN_MULS;
        }
        if (existAtten) {
            return B_FLOATA16_ATTEN;
        }

        if (existMuls) {
            return B_FLOAT16_MULS;
        }
        return B_FLOAT16_NULL;
    }

    if (dataType == ge::DT_BF16) {
        if (existAtten && existMuls) {
            return B_BF16_ATTEN_MULS;
        }
        if (existAtten) {
            return B_BF16_ATTEN;
        }

        if (existMuls) {
            return B_BF16_MULS;
        }
        return B_BF16_NULL;
    }
    return MASKED_SOFTMAX_INVALED_KEY;
}

uint64_t MaskedSoftmaxWithRelPosBiasBTiling::GetUnAlignedTilingKey() const
{
    if (dataType == ge::DT_FLOAT) {
        if (existAtten && existMuls) {
            return B_FLOAT_ATTEN_MULS_NOT_ALIGEND;
        }
        if (existAtten) {
            return B_FLOAT_ATTEN_NOT_ALIGEND;
        }

        if (existMuls) {
            return B_FLOAT_MULS_NOT_ALIGEND;
        }

        return B_FLOAT_NULL_NOT_ALIGEND;
    }

    if (dataType == ge::DT_FLOAT16) {
        if (existAtten && existMuls) {
            return B_FLOAT16_ATTEN_MULS_NOT_ALIGEND;
        }
        if (existAtten) {
            return B_FLOATA16_ATTEN_NOT_ALIGEND;
        }

        if (existMuls) {
            return B_FLOAT16_MULS_NOT_ALIGEND;
        }
        return B_FLOAT16_NULL_NOT_ALIGEND;
    }

    if (dataType == ge::DT_BF16) {
        if (existAtten && existMuls) {
            return B_BF16_ATTEN_MULS_NOT_ALIGEND;
        }
        if (existAtten) {
            return B_BF16_ATTEN_NOT_ALIGEND;
        }

        if (existMuls) {
            return B_BF16_MULS_NOT_ALIGEND;
        }
        return B_BF16_NULL_NOT_ALIGEND;
    }
    return MASKED_SOFTMAX_INVALED_KEY;
}

uint64_t MaskedSoftmaxWithRelPosBiasBTiling::GetTilingKey() const
{
    if (isAligned) {
        return GetAlignedTilingKey();
    } else {
        return GetUnAlignedTilingKey();
    }
    return MASKED_SOFTMAX_INVALED_KEY;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBTiling::PostTiling()
{
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize()); // already check capcity in CheckContext
    context_->SetBlockDim(aivNum);
    return ge::GRAPH_SUCCESS;
}

class MaskedSoftmaxWithRelPosBiasBWTiling : public MaskedSoftmaxWithRelPosBiasBaseTiling {
public:
    explicit MaskedSoftmaxWithRelPosBiasBWTiling(gert::TilingContext* context)
        : MaskedSoftmaxWithRelPosBiasBaseTiling(context)
    {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;
    uint64_t totalSize{0};
};

// 需要根据切分规则判断Ub能否用满
bool MaskedSoftmaxWithRelPosBiasBWTiling::IsCapable()
{
    if (static_cast<uint64_t>(b_) * w_ < aivNum) {
        OP_LOGD(context_,
                "Do BW tiling failed, b * w should greater than aivNum, "
                "but b * w is %u, aivNum is %u.",
                b_ * w_, aivNum);
        return false;
    }

    // softmax last dim需要32B对齐
    uint64_t totalAlignedSize = static_cast<uint64_t>(n_) * s1_ * s2AlignedSize * dtypeSize;
    totalSize += totalAlignedSize * 3 * BUFF_NUM; // 3代表x,y,和bias
    if (existAtten) {
        totalSize += totalAlignedSize * BUFF_NUM;
    }
    if (dataType != ge::DT_FLOAT) {
        totalSize += static_cast<uint64_t>(3) * n_ * s1_ * s2AlignedSize * dtypeSize *
                     BUFF_NUM; // 对于BF16和f16，需要多3个BUFF
    }

    ge::Shape softMaxSrcShape({n_ * s1_, s2AlignedSize});
    uint32_t softMaxMinTmpSize = 0;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        softMaxMinTmpSize = AscendC::GetSoftMaxFlashV2MinTmpSize(softMaxSrcShape, dtypeSize * BUFF_NUM,
                                                                 dtypeSize * BUFF_NUM, false, false);
    } else if (dataType == ge::DT_FLOAT) {
        softMaxMinTmpSize = AscendC::GetSoftMaxFlashV2MinTmpSize(softMaxSrcShape, dtypeSize, dtypeSize, false, false);
    } else {
        OP_LOGE(context_, " dataType not Support.");
        return false;
    }
    OP_LOGD(context_, "softMaxMinTmpSize[%u], totalSize[%u].", softMaxMinTmpSize, totalSize);
    totalSize += static_cast<uint64_t>(softMaxMinTmpSize);

    if (totalSize <= aicoreParams_.ubSize) {
        OP_LOGD(context_, "Do BW tiling success, totalSize is %lu, dtypeSize is %u.", totalSize, dtypeSize);
        return true;
    } else {
        OP_LOGD(context_, "Do BW tiling failed, totalSize is %lu, dtypeSize is %u.", totalSize, dtypeSize);
        return false;
    }
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBWTiling::DoOpTiling()
{
    const int64_t bTimesW = static_cast<int64_t>(b_) * static_cast<int64_t>(w_);
    int64_t singleCoreSize = bTimesW / aivNum;
    OP_LOGD(context_, "b_[%ld], w_[%ld], aivNum[%u], singleCoreSize[%ld].", static_cast<long>(b_),
            static_cast<long>(w_), aivNum, static_cast<long>(singleCoreSize));
    int64_t tailSize = bTimesW - singleCoreSize * aivNum;
    int64_t tailStartCoreIdx = aivNum;
    if (tailSize != 0) {
        tailStartCoreIdx = tailSize;
        singleCoreSize += 1;
    }

    OP_LOGD(context_, "tailSize[%ld], tailStartCoreIdx[%ld], singleCoreSize[%ld].", tailSize, tailStartCoreIdx,
            singleCoreSize);

    tilingData.set_tailStartCoreIdx(tailStartCoreIdx);
    tilingData.set_singleCoreSize(singleCoreSize);

    ge::Shape softMaxShape({n_ * s1_, s2AlignedSize});
    uint32_t localWorkSpaceSize = aicoreParams_.ubSize - totalSize;
    if (dataType != ge::DT_FLOAT) {
        AscendC::SoftMaxFlashV2TilingFunc(softMaxShape, dtypeSize * BUFF_NUM, dtypeSize * BUFF_NUM, localWorkSpaceSize,
                                          tilingData.softmaxTilingData, false, false);
    } else {
        AscendC::SoftMaxFlashV2TilingFunc(softMaxShape, dtypeSize, dtypeSize, localWorkSpaceSize,
                                          tilingData.softmaxTilingData, false, false);
    }

    return ge::GRAPH_SUCCESS;
}

uint64_t MaskedSoftmaxWithRelPosBiasBWTiling::GetTilingKey() const
{
    if (dataType == ge::DT_FLOAT) {
        if (existAtten && existMuls) {
            return BW_FLOAT_ATTEN_MULS;
        }
        if (existAtten) {
            return BW_FLOAT_ATTEN;
        }

        if (existMuls) {
            return BW_FLOAT_MULS;
        }

        return BW_FLOAT_NULL;
    }

    if (dataType == ge::DT_FLOAT16) {
        if (existAtten && existMuls) {
            return BW_FLOAT16_ATTEN_MULS;
        }
        if (existAtten) {
            return BW_FLOATA16_ATTEN;
        }

        if (existMuls) {
            return BW_FLOAT16_MULS;
        }
        return BW_FLOAT16_NULL;
    }

    if (dataType == ge::DT_BF16) {
        if (existAtten && existMuls) {
            return BW_BF16_ATTEN_MULS;
        }
        if (existAtten) {
            return BW_BF16_ATTEN;
        }

        if (existMuls) {
            return BW_BF16_MULS;
        }
        return BW_BF16_NULL;
    }
    return BW_FLOAT_NULL;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBWTiling::PostTiling()
{
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize()); // already check capcity in CheckContext
    context_->SetBlockDim(aivNum);
    return ge::GRAPH_SUCCESS;
}

class MaskedSoftmaxWithRelPosBiasS1BiasTiling : public MaskedSoftmaxWithRelPosBiasBaseTiling {
public:
    explicit MaskedSoftmaxWithRelPosBiasS1BiasTiling(gert::TilingContext* context)
        : MaskedSoftmaxWithRelPosBiasBaseTiling(context)
    {}
    ~MaskedSoftmaxWithRelPosBiasS1BiasTiling() override = default;

protected:
    bool IsCapable() override;
    // 3、计算数据切分TilingData
    ge::graphStatus DoSoftMaxFlashV2Tiling(uint32_t loopTailNum, uint32_t stackNum, uint32_t loopNum);
    ge::graphStatus DoOpTiling() override;

    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    uint64_t xSize{0};
    uint64_t biasSize{0};
    uint64_t bf16ABiasCastTempSize{0};
    uint64_t bf16YCastTempSize{0};
};

// 需要根据切分规则判断Ub能否用满
bool MaskedSoftmaxWithRelPosBiasS1BiasTiling::IsCapable()
{
    if (existAtten) {
        OP_LOGD(context_, "Do tiling failed, existAtten is false.");
        return false;
    }
    // initBuf 需要32B对齐
    xSize = static_cast<uint64_t>(s2AlignedSize) * dtypeSize;
    uint64_t xySize = 2 * xSize;
    biasSize = static_cast<uint64_t>(s2AlignedSize) * dtypeSize;
    ge::Shape softMaxSrcShape({1, s2AlignedSize});
    // 这个是针对每一行, 先使用min
    if (dataType != ge::DT_FLOAT) {
        softMaskMinTmpSize = AscendC::GetSoftMaxFlashV2MinTmpSize(softMaxSrcShape, dtypeSize * 2, dtypeSize * 2, false,
                                                                  false); // 2 is for bf16 and half
        bf16XCastTempSize = xSize * 2;                                    // 2 is for bf16 and half
        bf16ABiasCastTempSize = biasSize * 2;                             // 2 is for bf16 and half
        bf16YCastTempSize = xSize * 2;                                    // 2 is for bf16 and half
    } else {
        softMaskMinTmpSize = AscendC::GetSoftMaxFlashV2MinTmpSize(softMaxSrcShape, dtypeSize, dtypeSize, false, false);
    }
    auto totalSize = (xySize + biasSize) * 2 + softMaskMinTmpSize + bf16XCastTempSize + bf16ABiasCastTempSize +
                     bf16YCastTempSize; // 2 is for double buffer
    if (totalSize <= aicoreParams_.ubSize) {
        OP_LOGD(context_, "Do BWNS1 tiling success with no atten, totalSize is %lu, dtypeSize is %u.", totalSize,
                dtypeSize);
        return true;
    } else {
        OP_LOGE(
            context_,
            "Do BWNS1 tiling failed with no atten, min used size is %lu which has execeed UB space %lu, dtypeSize is "
            "%u, please check your shape size.",
            totalSize, aicoreParams_.ubSize, dtypeSize);
        return false;
    }
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasS1BiasTiling::DoSoftMaxFlashV2Tiling(uint32_t loopTailNum, uint32_t stackNum,
                                                                                uint32_t loopNum)
{
    uint32_t localWorkSpaceSize = loopTailNum * softMaskMinTmpSize;
    if (stackNum != 0) {
        localWorkSpaceSize = stackNum * softMaskMinTmpSize;
        auto srcShape = ge::Shape({stackNum, s2AlignedSize});
        // 不考虑使能基本块，因为目前基本块在调用这个softmax接口并没有使能，且即使使能，性能也不会有明显的提升
        if (dataType != ge::DT_FLOAT) {
            AscendC::SoftMaxFlashV2TilingFunc(srcShape, dtypeSize * 2, dtypeSize * 2,
                                              localWorkSpaceSize, // 2 if for bf16 and half
                                              tilingData.softmaxTilingData, false, false);
        } else {
            AscendC::SoftMaxFlashV2TilingFunc(srcShape, dtypeSize, dtypeSize, localWorkSpaceSize,
                                              tilingData.softmaxTilingData, false, false);
        }
    }

    if (loopTailNum != 0) {
        auto srcShape = ge::Shape({loopTailNum, s2AlignedSize});
        if (dataType != ge::DT_FLOAT) {
            AscendC::SoftMaxFlashV2TilingFunc(srcShape, dtypeSize * 2, dtypeSize * 2,
                                              localWorkSpaceSize, // 2 if for bf16 and half
                                              tilingData.tailSoftmaxTilingData, false, false);
        } else {
            AscendC::SoftMaxFlashV2TilingFunc(srcShape, dtypeSize, dtypeSize, localWorkSpaceSize,
                                              tilingData.tailSoftmaxTilingData, false, false);
        }
    }
    tilingData.set_tmpXubSize(localWorkSpaceSize);
    tilingData.set_tmpMaskUbSize(0);
    OP_LOGD(context_, "MaskedSoftmaxWithRelPosBiasS1BiasTiling stackNum=%u, loopNum=%u, loopTailNum=%u.", stackNum,
            loopNum, loopTailNum);
    if (stackNum == 0 && loopTailNum == 0) {
        OP_LOGD(context_, "stackNum and LoopTailNum both all are zero.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasS1BiasTiling::DoOpTiling()
{
    int64_t totalSize = static_cast<int64_t>(b_) * w_ * n_ * s1_;
    int64_t singleCoreSize = totalSize / aivNum;
    int64_t tailSize = totalSize - singleCoreSize * aivNum;
    int64_t tailStartCoreIdx = aivNum;
    if (tailSize != 0) {
        tailStartCoreIdx = tailSize;
        singleCoreSize += 1;
    }
    tilingData.set_tailStartCoreIdx(tailStartCoreIdx);
    tilingData.set_singleCoreSize(singleCoreSize);

    auto xYUbSize = 2 * xSize; // 2 is for x and y
    uint32_t stackNum = aicoreParams_.ubSize /
                        ((xYUbSize + static_cast<uint32_t>(biasSize)) * 2 + softMaskMinTmpSize +
                         static_cast<uint32_t>(bf16XCastTempSize + bf16ABiasCastTempSize + bf16YCastTempSize));
    uint32_t loopNum = 0;
    if (tailSize != 0) {
        stackNum = std::min(stackNum, static_cast<uint32_t>((singleCoreSize - 1) / BUFF_NUM));
        if (stackNum != 0) {
            loopNum = static_cast<uint32_t>((singleCoreSize - 1) / stackNum);
        }
    } else {
        stackNum = std::min(stackNum, static_cast<uint32_t>(singleCoreSize / BUFF_NUM));
        if (stackNum != 0) {
            loopNum = static_cast<uint32_t>(singleCoreSize / stackNum);
        }
    }
    auto loopTailNum = singleCoreSize - stackNum * loopNum;
    // 按 SoftMax fast path 的最小 M 粒度补齐工作缓冲，避免 fast path 读到相邻 UB。
    const uint32_t mAlign = SoftMaxMMinRows(s2AlignedSize);
    const uint32_t padStackNum = (stackNum == 0) ? mAlign : RoundUpRows(stackNum, mAlign);
    const uint32_t padTailNum = (loopTailNum == 0) ? 0 : RoundUpRows(loopTailNum, mAlign);
    const uint32_t padRowUnit = (stackNum != 0) ? padStackNum : mAlign;
    // 有可能剩余的ub size已经不够算softmax了
    auto inQueueLen = padRowUnit * xSize;
    tilingData.set_inQueueLen(inQueueLen);
    tilingData.set_maskQueueLen(padRowUnit * static_cast<uint32_t>(biasSize));
    tilingData.set_castTempSize(padRowUnit *
                                (static_cast<uint32_t>(bf16XCastTempSize + bf16ABiasCastTempSize + bf16YCastTempSize)));

    tilingData.set_stackNum(stackNum);
    tilingData.set_loopNum(loopNum);
    tilingData.set_loopTailNum(loopTailNum);

    auto xCopyEleNum = stackNum * s2AlignedSize;
    tilingData.set_xCopyEleNum(xCopyEleNum);
    auto tailXCopyEleNum = loopTailNum * s2AlignedSize;
    tilingData.set_tailXCopyEleNum(tailXCopyEleNum);

    return DoSoftMaxFlashV2Tiling(stackNum == 0 ? mAlign : padTailNum, stackNum == 0 ? 0 : padStackNum, loopNum);
}

uint64_t MaskedSoftmaxWithRelPosBiasS1BiasTiling::GetTilingKey() const
{
    if (isAligned) {
        if (dataType == ge::DT_FLOAT) {
            if (existMuls) {
                return BWNS1_FLOAT_MULS;
            }

            return BWNS1_FLOAT_NULL;
        }

        if (dataType == ge::DT_FLOAT16) {
            if (existMuls) {
                return BWNS1_FLOAT16_MULS;
            }
            return BWNS1_FLOAT16_NULL;
        }

        if (dataType == ge::DT_BF16) {
            if (existMuls) {
                return BWNS1_BF16_MULS;
            }
            return BWNS1_BF16_NULL;
        }
        return MASKED_SOFTMAX_INVALED_KEY;
    } else {
        if (dataType == ge::DT_FLOAT) {
            if (existMuls) {
                return BWNS1_FLOAT_MULS_NOT_ALIGEND;
            }

            return BWNS1_FLOAT_NULL_NOT_ALIGEND;
        }

        if (dataType == ge::DT_FLOAT16) {
            if (existMuls) {
                return BWNS1_FLOAT16_MULS_NOT_ALIGEND;
            }
            return BWNS1_FLOAT16_NULL_NOT_ALIGEND;
        }

        if (dataType == ge::DT_BF16) {
            if (existMuls) {
                return BWNS1_BF16_MULS_NOT_ALIGEND;
            }
            return BWNS1_BF16_NULL_NOT_ALIGEND;
        }
        return MASKED_SOFTMAX_INVALED_KEY;
    }
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasS1BiasTiling::PostTiling()
{
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize()); // already check capcity in CheckContext
    const uint64_t totalRows64 = static_cast<uint64_t>(b_) * static_cast<uint64_t>(w_) * static_cast<uint64_t>(n_) *
                                 static_cast<uint64_t>(s1_);
    context_->SetBlockDim(static_cast<uint32_t>(std::min<uint64_t>(aivNum, totalRows64)));
    return ge::GRAPH_SUCCESS;
}
class MaskedSoftmaxWithRelPosBiasBWNTiling : public MaskedSoftmaxWithRelPosBiasBaseTiling {
public:
    explicit MaskedSoftmaxWithRelPosBiasBWNTiling(gert::TilingContext* context)
        : MaskedSoftmaxWithRelPosBiasBaseTiling(context)
    {}
    ~MaskedSoftmaxWithRelPosBiasBWNTiling() override = default;

    void Reset(gert::TilingContext* context) override
    {
        MaskedSoftmaxWithRelPosBiasBaseTiling::Reset(context);
        SetDate();
    }

protected:
    bool IsCapable() override;
    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 4、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; };
    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override;

    void SetDate();
    uint64_t minUsedSize{0};
};

// 需要根据切分规则判断Ub能否用满
bool MaskedSoftmaxWithRelPosBiasBWNTiling::IsCapable()
{
    if (static_cast<uint64_t>(b_) * w_ * n_ < aivNum) {
        OP_LOGD(context_,
                "Do BWN tiling failed, b * w * n should greater than aivNum, "
                "but b * w * n is %u, aivNum is %u.",
                b_, aivNum);
        return false;
    }
    minUsedSize = 0;
    if (dataType != ge::DT_FLOAT) {
        minUsedSize += static_cast<uint64_t>(s1_) * s2AlignedSize * sizeof(float) * 3; // 3 is for x and bias and y
        if (existAtten) {
            minUsedSize += static_cast<uint64_t>(s1_) * s2AlignedSize * sizeof(float); // for atten
        }
    }
    minUsedSize += static_cast<uint64_t>(s1_) * s2AlignedSize * dtypeSize * 3 * BUFF_NUM; // 3 代表x,y和bias
    if (existAtten) {
        minUsedSize += static_cast<uint64_t>(s1_) * s2AlignedSize * dtypeSize * BUFF_NUM; // for atten
    }
    ge::Shape softMaxSrcShape({1, s2AlignedSize});
    if (dataType != ge::DT_FLOAT) {
        softMaskMinTmpSize = s1_ * AscendC::GetSoftMaxFlashV2MinTmpSize(softMaxSrcShape, dtypeSize * 2,
                                                                        dtypeSize * 2, // 2 is for bf16 and half
                                                                        false, false);
    } else {
        softMaskMinTmpSize = s1_ *
                             AscendC::GetSoftMaxFlashV2MinTmpSize(softMaxSrcShape, dtypeSize, dtypeSize, false, false);
    }
    OP_LOGD(context_, "softMaskMinTmpSize[%u], minUsedSize[%lu].", softMaskMinTmpSize, minUsedSize);
    minUsedSize += static_cast<uint64_t>(softMaskMinTmpSize);
    if (minUsedSize <= aicoreParams_.ubSize) {
        OP_LOGD(context_, "Do BWN tiling success, minUsedSize is %lu, dtypeSize is %u.", minUsedSize, dtypeSize);
        return true;
    } else {
        OP_LOGD(context_, "Do BWN tiling failed, minUsedSize is %lu, dtypeSize is %u.", minUsedSize, dtypeSize);
        return false;
    }
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBWNTiling::DoOpTiling()
{
    // 这里一定是batchSize >= aivNum
    int64_t singleCoreSize = static_cast<int64_t>(b_) * w_ * n_ / aivNum;
    int64_t tailSize = static_cast<int64_t>(b_) * w_ * n_ - singleCoreSize * aivNum;
    int64_t tailStartCoreIdx = aivNum;
    if (tailSize != 0) {
        tailStartCoreIdx = tailSize;
        singleCoreSize += 1;
    }
    uint32_t stackNum = aicoreParams_.ubSize / static_cast<uint32_t>(minUsedSize); // 此值代表一次处理的batch个数
    if (stackNum > n_) {
        OP_LOGW(context_, "stackNum > n_, stackNum[%u], n_[%u].", stackNum, n_);
        stackNum = n_;
    }
    // 把一次处理的行数补齐到 SoftMax fast path 的最小 M 粒度；对齐后按行数
    // 等比例放大 UB 预算，必要时缩小 stackNum，避免核内分配超出 UB。
    const uint32_t mAlign = SoftMaxMMinRows(s2AlignedSize);
    uint64_t baseRows = static_cast<uint64_t>(stackNum) * s1_;
    uint32_t padRows = RoundUpRows(static_cast<uint32_t>(baseRows), mAlign);
    while (stackNum > 0 &&
           static_cast<uint64_t>(minUsedSize) * padRows > static_cast<uint64_t>(aicoreParams_.ubSize) * baseRows) {
        --stackNum;
        baseRows = static_cast<uint64_t>(stackNum) * s1_;
        padRows = (baseRows == 0) ? 0 : RoundUpRows(static_cast<uint32_t>(baseRows), mAlign);
    }
    if (stackNum == 0) {
        OP_LOGE(context_, "Do tiling failed, no room for aligned SoftMax M rows in UB.");
        return ge::GRAPH_FAILED;
    }
    tilingData.set_stackNum(stackNum); // 需要用UB的空间/(s1*s2*3)
    tilingData.set_tailStartCoreIdx(tailStartCoreIdx);
    tilingData.set_singleCoreSize(singleCoreSize);

    tilingData.set_w(w_);
    tilingData.set_n(n_);
    tilingData.set_s1(s1_);
    tilingData.set_s2(s2_);

    // 主 tiling 直接按补齐后的行数生成；kernel 尾块也复用该 tiling（行数已补齐）。
    auto softMaxShape = ge::Shape({padRows, s2AlignedSize});
    uint32_t localWorkSpaceSize = softMaskMinTmpSize * ((padRows + s1_ - 1) / s1_);
    AscendC::SoftMaxFlashV2TilingFunc(softMaxShape, sizeof(float), sizeof(float), localWorkSpaceSize,
                                      tilingData.softmaxTilingData, false, false);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBWNTiling::PostTiling()
{
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize()); // already check capcity in CheckContext
    const uint64_t totalBatches64 = static_cast<uint64_t>(b_) * static_cast<uint64_t>(w_) * static_cast<uint64_t>(n_);
    context_->SetBlockDim(static_cast<uint32_t>(std::min<uint64_t>(totalBatches64, aivNum)));
    OP_LOGD(context_, "tiling data size: %zu.", tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

uint64_t MaskedSoftmaxWithRelPosBiasBWNTiling::GetTilingKey() const
{
    if (dataType == ge::DT_FLOAT) {
        if (existAtten && existMuls) {
            return BWN_FLOAT_ATTEN_MULS;
        }
        if (existAtten) {
            return BWN_FLOAT_ATTEN;
        }

        if (existMuls) {
            return BWN_FLOAT_MULS;
        }

        return BWN_FLOAT_NULL;
    }

    if (dataType == ge::DT_FLOAT16) {
        if (existAtten && existMuls) {
            return BWN_FLOAT16_ATTEN_MULS;
        }
        if (existAtten) {
            return BWN_FLOATA16_ATTEN;
        }

        if (existMuls) {
            return BWN_FLOAT16_MULS;
        }
        return BWN_FLOAT16_NULL;
    }

    if (dataType == ge::DT_BF16) {
        if (existAtten && existMuls) {
            return BWN_BF16_ATTEN_MULS;
        }
        if (existAtten) {
            return BWN_BF16_ATTEN;
        }

        if (existMuls) {
            return BWN_BF16_MULS;
        }
        return BWN_BF16_NULL;
    }
    return BWN_FLOAT_NULL;
}

void MaskedSoftmaxWithRelPosBiasBWNTiling::SetDate() { tilingData.SetDataPtr(context_->GetRawTilingData()->GetData()); }

class MaskedSoftmaxWithRelPosBiasBWNS1Tiling : public MaskedSoftmaxWithRelPosBiasBaseTiling {
public:
    explicit MaskedSoftmaxWithRelPosBiasBWNS1Tiling(gert::TilingContext* context)
        : MaskedSoftmaxWithRelPosBiasBaseTiling(context)
    {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

    void SetDate();

private:
    uint64_t xSize{0};
    uint64_t biasSize{0};
    uint64_t attenMaskSize{0};
    uint64_t bf16ABiasCastTempSize{0};
    uint64_t bf16AttenMaskCastTempSize{0};
    uint64_t bf16YCastTempSize{0};
    uint64_t minUsedSize{0};
    uint64_t minComputeSize{0};
};

// 需要根据切分规则判断Ub能否用满
bool MaskedSoftmaxWithRelPosBiasBWNS1Tiling::IsCapable()
{
    xSize = static_cast<uint64_t>(s2AlignedSize) * dtypeSize;
    uint64_t xySize = 2 * xSize;
    biasSize = static_cast<uint64_t>(s2AlignedSize) * dtypeSize;
    attenMaskSize = static_cast<uint64_t>(s2AlignedSize) * dtypeSize;
    ge::Shape softMaxSrcShape({1, s2AlignedSize});

    if (dataType != ge::DT_FLOAT) {
        softMaskMinTmpSize = AscendC::GetSoftMaxFlashV2MinTmpSize(softMaxSrcShape, dtypeSize * 2, dtypeSize * 2,
                                                                  false, // 2 is for bf16
                                                                  false);
        bf16XCastTempSize = xSize * 2; // 2 is for cast
        bf16YCastTempSize = xSize * 2;
        bf16ABiasCastTempSize = biasSize * 2;          // 2 is for cast
        bf16AttenMaskCastTempSize = attenMaskSize * 2; // 2 is for cast
    } else {
        softMaskMinTmpSize = AscendC::GetSoftMaxFlashV2MinTmpSize(softMaxSrcShape, dtypeSize, dtypeSize, false, false);
    }

    minComputeSize = (xySize + biasSize + attenMaskSize) * 2 + // 2 is for cast
                     bf16XCastTempSize + bf16ABiasCastTempSize + bf16AttenMaskCastTempSize + bf16YCastTempSize;
    minUsedSize = minComputeSize + static_cast<uint64_t>(softMaskMinTmpSize);
    // 需要进一步考虑double buffer
    if (minUsedSize <= aicoreParams_.ubSize) {
        OP_LOGD(context_, "Do tiling BWNS1 success, minUsedSize is %lu, dtypeSize is %u.", minUsedSize, dtypeSize);
        return true;
    } else {
        OP_LOGE(
            context_,
            "Do tiling BWNS1 failed, minUsedSize is %lu which has exceed UB space %lu, dtypeSize is %u, Please check "
            "your shape size.",
            minUsedSize, aicoreParams_.ubSize, dtypeSize);
        return false;
    }
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBWNS1Tiling::DoOpTiling()
{
    int64_t totalSize = static_cast<int64_t>(b_) * w_ * n_ * s1_;
    int64_t singleCoreSize = totalSize / aivNum;
    int64_t tailSize = totalSize - singleCoreSize * aivNum;
    int64_t tailStartCoreIdx = aivNum;
    if (tailSize != 0) {
        tailStartCoreIdx = tailSize;
        singleCoreSize += 1;
    }

    tilingData.set_tailStartCoreIdx(tailStartCoreIdx);
    tilingData.set_singleCoreSize(singleCoreSize);

    tilingData.set_w(w_);
    tilingData.set_n(n_);
    tilingData.set_s1(s1_);
    tilingData.set_s2(s2_);
    tilingData.set_s2DtypeSize(s2_ * dtypeSize);
    tilingData.set_s2Aligned(s2AlignedSize);

    uint32_t stackNum = aicoreParams_.ubSize / static_cast<uint32_t>(minUsedSize);
    stackNum = std::min(stackNum, static_cast<uint32_t>((singleCoreSize + 1) / DOUBLE_NUM));
    // 把每次 SoftMax 调用的 M 对齐到 fast path 粒度；对齐后必须重新校验 UB
    // 预算（半精度 CastBuff 随行数线性增长），必要时缩小 stackNum。
    const uint32_t mAlign = SoftMaxMMinRows(s2AlignedSize);
    uint32_t padStackNum = RoundUpRows(stackNum, mAlign);
    while (stackNum > 0 && static_cast<uint64_t>(padStackNum) * minUsedSize > aicoreParams_.ubSize) {
        --stackNum;
        padStackNum = (stackNum == 0) ? 0 : RoundUpRows(stackNum, mAlign);
    }
    if (padStackNum == 0) {
        OP_LOGE(context_, "Do tiling failed, no room for aligned SoftMax M rows in UB.");
        return ge::GRAPH_FAILED;
    }
    tilingData.set_stackNum(stackNum);

    if (dataType != ge::DT_FLOAT) {
        tilingData.set_tmpXubSize(stackNum * s2_ * sizeof(float) * DOUBLE_NUM);
        tilingData.set_tmpMaskUbSize(stackNum * s2_ * sizeof(float) * DOUBLE_NUM);
    } else {
        tilingData.set_tmpXubSize(0);
        tilingData.set_tmpMaskUbSize(0);
    }

    auto softMaxShape = ge::Shape({stackNum, s2AlignedSize});
    uint32_t localWorkSpaceSize = aicoreParams_.ubSize - stackNum * static_cast<uint32_t>(minComputeSize);
    AscendC::SoftMaxFlashV2TilingFunc(softMaxShape, sizeof(float), sizeof(float), localWorkSpaceSize,
                                      tilingData.softmaxTilingData, false, false);

    if (stackNum > 0) {
        auto loopTailSize = singleCoreSize - singleCoreSize / stackNum;
        if (loopTailSize > 0) {
            auto softMaxTailShape = ge::Shape({loopTailSize, s2AlignedSize});
            AscendC::SoftMaxFlashV2TilingFunc(softMaxTailShape, sizeof(float), sizeof(float), localWorkSpaceSize,
                                              tilingData.tailSoftmaxTilingData, false, false);
        }
    }

    return ge::GRAPH_SUCCESS;
}

uint64_t MaskedSoftmaxWithRelPosBiasBWNS1Tiling::GetTilingKey() const
{
    if (dataType == ge::DT_FLOAT) {
        if (existAtten && existMuls) {
            return BWNS1_FLOAT_ATTEN_MULS;
        }
        if (existAtten) {
            return BWNS1_FLOAT_ATTEN;
        }

        if (existMuls) {
            return BWNS1_FLOAT_MULS;
        }

        return BWNS1_FLOAT_NULL;
    }

    if (dataType == ge::DT_FLOAT16) {
        if (existAtten && existMuls) {
            return BWNS1_FLOAT16_ATTEN_MULS;
        }
        if (existAtten) {
            return BWNS1_FLOATA16_ATTEN;
        }

        if (existMuls) {
            return BWNS1_FLOAT16_MULS;
        }
        return BWNS1_FLOAT16_NULL;
    }

    if (dataType == ge::DT_BF16) {
        if (existAtten && existMuls) {
            return BWNS1_BF16_ATTEN_MULS;
        }
        if (existAtten) {
            return BWNS1_BF16_ATTEN;
        }

        if (existMuls) {
            return BWNS1_BF16_MULS;
        }
        return BWNS1_BF16_NULL;
    }
    return BWNS1_FLOAT_NULL;
}

ge::graphStatus MaskedSoftmaxWithRelPosBiasBWNS1Tiling::PostTiling()
{
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize()); // already check capcity in CheckContext
    const uint64_t totalRows64 = static_cast<uint64_t>(b_) * static_cast<uint64_t>(w_) * static_cast<uint64_t>(n_) *
                                 static_cast<uint64_t>(s1_);
    context_->SetBlockDim(static_cast<uint32_t>(std::min<uint64_t>(aivNum, totalRows64)));
    return ge::GRAPH_SUCCESS;
}

void MaskedSoftmaxWithRelPosBiasBWNS1Tiling::SetDate()
{
    tilingData.SetDataPtr(context_->GetRawTilingData()->GetData());
}

REGISTER_TILING_TEMPLATE("MaskedSoftmaxWithRelPosBias", MaskedSoftmaxWithRelPosBiasBTiling, 100);
REGISTER_TILING_TEMPLATE("MaskedSoftmaxWithRelPosBias", MaskedSoftmaxWithRelPosBiasBWTiling, 101);
REGISTER_TILING_TEMPLATE("MaskedSoftmaxWithRelPosBias", MaskedSoftmaxWithRelPosBiasS1BiasTiling, 103);
REGISTER_TILING_TEMPLATE("MaskedSoftmaxWithRelPosBias", MaskedSoftmaxWithRelPosBiasBWNTiling, 102);
REGISTER_TILING_TEMPLATE("MaskedSoftmaxWithRelPosBias", MaskedSoftmaxWithRelPosBiasBWNS1Tiling, 104);

// arch35（DAV_3510，覆盖 Ascend950/350）使用独立的 tiling 注册表；旧架构继续
// 使用上面的默认注册表。两套注册各自完整，入口按实际 NpuArch 选择。
static const int32_t MASKED_SOFTMAX_ARCH35 = static_cast<int32_t>(NpuArch::DAV_3510);
REGISTER_TILING_TEMPLATE_WITH_ARCH(MaskedSoftmaxWithRelPosBias, MaskedSoftmaxWithRelPosBiasBTiling,
                                   MASKED_SOFTMAX_ARCH35, 100);
REGISTER_TILING_TEMPLATE_WITH_ARCH(MaskedSoftmaxWithRelPosBias, MaskedSoftmaxWithRelPosBiasBWTiling,
                                   MASKED_SOFTMAX_ARCH35, 101);
REGISTER_TILING_TEMPLATE_WITH_ARCH(MaskedSoftmaxWithRelPosBias, MaskedSoftmaxWithRelPosBiasS1BiasTiling,
                                   MASKED_SOFTMAX_ARCH35, 103);
REGISTER_TILING_TEMPLATE_WITH_ARCH(MaskedSoftmaxWithRelPosBias, MaskedSoftmaxWithRelPosBiasBWNTiling,
                                   MASKED_SOFTMAX_ARCH35, 102);
REGISTER_TILING_TEMPLATE_WITH_ARCH(MaskedSoftmaxWithRelPosBias, MaskedSoftmaxWithRelPosBiasBWNS1Tiling,
                                   MASKED_SOFTMAX_ARCH35, 104);

static ge::graphStatus TilingMaskedSoftmaxWithRelPosBias(gert::TilingContext* context)
{
    // arch35 走独立注册表；arch 已注册但 tiling 失败时直接返回失败，不回退旧表，
    // 避免静默使用错误分支。其他架构保持原有默认注册表行为。
    int32_t arch = static_cast<int32_t>(NpuArch::DAV_RESV);
    auto platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr != nullptr) {
        arch = static_cast<int32_t>(platform_ascendc::PlatformAscendC(platformInfoPtr).GetCurNpuArch());
    }
    if (arch == MASKED_SOFTMAX_ARCH35) {
        return Ops::NN::Optiling::TilingRegistryArch::GetInstance().DoTilingImpl(context);
    }
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingPrepareForMaskedSoftmaxWithRelPosBias(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

struct MaskedSoftmaxWithRelPosBiasCompileInfo {};

IMPL_OP_OPTILING(MaskedSoftmaxWithRelPosBias)
    .Tiling(TilingMaskedSoftmaxWithRelPosBias)
    .TilingParse<MaskedSoftmaxWithRelPosBiasCompileInfo>(
        TilingPrepareForMaskedSoftmaxWithRelPosBias); // 向框架注册入口函数
} // namespace optiling
