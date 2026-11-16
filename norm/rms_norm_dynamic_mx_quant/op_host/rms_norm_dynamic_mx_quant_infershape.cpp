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
 * \file rms_norm_dynamic_mx_quant_infershape.cpp
 * \brief RmsNormDynamicMxQuant InferShape
 */

#include <sstream>
#include "graph/utils/type_utils.h"
#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "util/math_util.h"
#include "platform/platform_info.h"
#include "platform/platform_ascendc.h"
#include "platform/soc_spec.h"
#include "op_host/tiling_util.h"

using namespace ge;
namespace ops {

template <typename T>
std::string Shape2String(const T& shape)
{
    std::ostringstream oss;
    oss << "[";
    size_t dim_num = shape.GetDimNum();
    if (dim_num > 0) {
        for (size_t i = 0; i < dim_num - 1; ++i) {
            oss << shape.GetDim(i) << ", ";
        }
        oss << shape.GetDim(dim_num - 1);
    }
    oss << "]";
    return oss.str();
}

constexpr int64_t UNKNOWN_DIM_VALUE = -1;
constexpr int64_t ALIGN_TWO = 2;
constexpr int64_t MX_BLOCK_SIZE = 32;
constexpr int64_t DIM_VALUE_ONE = 1;
constexpr size_t INPUT_MAX_DIM_NUM = 7;
constexpr size_t INPUT_X_INDEX = 0;
constexpr size_t INPUT_GAMMA_INDEX = 1;
constexpr size_t INPUT_BETA_INDEX = 2;
constexpr size_t OUTPUT_Y_INDEX = 0;
constexpr size_t OUTPUT_SCALE_INDEX = 1;
constexpr size_t OUTPUT_RSTD_INDEX = 2;
constexpr size_t ATTR_DST_DTYPE_INDEX = 3;
constexpr size_t ATTR_RSTD_INDEX = 4;

static const std::initializer_list<ge::DataType> Y_SUPPORT_DTYPE_SET = {ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2,
                                                                        ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};

// GE编译目标的regbase平台判定：查询GE侧编译平台信息而非当前运行设备。
// A2/A3/未知平台/查询失败均按非regbase处理，保持原有推导行为。
static bool IsRegbaseForInfer()
{
    fe::PlatFormInfos platformInfo;
    fe::OptionalInfos optionalInfo;
    if (fe::PlatformInfoManager::GeInstance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) !=
        ge::GRAPH_SUCCESS) {
        return false;
    }
    auto platform = platform_ascendc::PlatformAscendC(&platformInfo);
    return Ops::NN::OpTiling::IsRegbaseNpuArch(platform.GetCurNpuArch());
}

// gamma/beta已知形状校验（独立函数，供InferShape在regbase编译目标且x非未知rank时调用，
// 亦供UT直接调用做确定性断言）：
// 推导全空输出前拦截非法长度，防止GE折叠全空输出节点后tiling校验被绕过。
// -1为unknown dim标记时跳过与x尾轴的长度比较，保留未知维语义；
// gamma与beta两侧长度均已知时互相比对：同一约束不允许gamma=32、beta=64的已知冲突。
graphStatus CheckGammaBetaKnownShape(const char* nodeName, const gert::Shape* xShape,
                                     const gert::Shape* gammaShape, const gert::Shape* betaShape)
{
    if (xShape == nullptr || gammaShape == nullptr) {
        OP_LOGE(nodeName, "x or gamma shape is nullptr.");
        return ge::GRAPH_FAILED;
    }
    int64_t xLastDim = xShape->GetDim(xShape->GetDimNum() - 1);
    if (gammaShape->GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(nodeName, "gamma", std::to_string(gammaShape->GetDimNum()).c_str(), "1");
        return ge::GRAPH_FAILED;
    }
    int64_t gammaDim = gammaShape->GetDim(0);
    if (xLastDim >= 0 && gammaDim >= 0 && gammaDim != xLastDim) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "gamma", std::to_string(gammaDim).c_str(),
                                              "gamma dim should be equal to x's last dim " +
                                                  std::to_string(xLastDim) + ".");
        return ge::GRAPH_FAILED;
    }
    if (betaShape != nullptr) {
        if (betaShape->GetDimNum() != 1) {
            OP_LOGE_FOR_INVALID_SHAPEDIM(nodeName, "beta", std::to_string(betaShape->GetDimNum()).c_str(), "1");
            return ge::GRAPH_FAILED;
        }
        int64_t betaDim = betaShape->GetDim(0);
        // 与x尾轴比较（两侧均已知时）；x尾轴未知时与gamma已知长度比对（同为已知约束不得冲突）
        int64_t expectDim = (xLastDim >= 0) ? xLastDim : gammaDim;
        if (expectDim >= 0 && betaDim >= 0 && betaDim != expectDim) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "beta", std::to_string(betaDim).c_str(),
                                                  "beta dim should be equal to x's last dim " +
                                                      std::to_string(expectDim) + ".");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

graphStatus InferShapeForRmsNormDynamicMxQuant(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForRmsNormDynamicMxQuant");

    auto attrsPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrsPtr);
    const bool* outputRstdPtr = attrsPtr->GetAttrPointer<bool>(ATTR_RSTD_INDEX);
    bool hasOutputRstd = (outputRstdPtr != nullptr) ? *outputRstdPtr : false;

    const gert::Shape* xShape = context->GetInputShape(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_IF(xShape->GetDimNum() < 1 || xShape->GetDimNum() > INPUT_MAX_DIM_NUM,
                OP_LOGE(context->GetNodeName(), "Input x rank[%lu] should be in [1, 7].", xShape->GetDimNum()),
                return ge::GRAPH_FAILED);

    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    gert::Shape* mxScaleShape = context->GetOutputShape(OUTPUT_SCALE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, mxScaleShape);

    gert::Shape* rstdShape = context->GetOutputShape(OUTPUT_RSTD_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, rstdShape);

    // gamma/beta已知形状校验：仅regbase编译目标且x非未知rank时执行（未知rank先跳过，
    // 由后续推导分支按unknown rank语义处理，避免对未知维数的shape取尾轴下标越界）
    const bool xIsUnknownRank = Ops::Base::IsUnknownRank(*xShape);
    if (IsRegbaseForInfer() && !xIsUnknownRank) {
        const gert::Shape* gammaShape = context->GetInputShape(INPUT_GAMMA_INDEX);
        const gert::Shape* betaShape = context->GetInputShape(INPUT_BETA_INDEX);
        OP_CHECK_IF(CheckGammaBetaKnownShape(context->GetNodeName(), xShape, gammaShape, betaShape) !=
                        ge::GRAPH_SUCCESS,
                    OP_LOGE(context->GetNodeName(), "CheckGammaBetaKnownShape failed."),
                    return ge::GRAPH_FAILED);
    }

    if (xIsUnknownRank) {
        OP_LOGD(context->GetNodeName(), "x shape is UnknownRank, set y, mxScale, rstd shape to (-2, )");
        Ops::Base::SetUnknownRank(*yShape);
        Ops::Base::SetUnknownRank(*mxScaleShape);
        if (hasOutputRstd) {
            Ops::Base::SetUnknownRank(*rstdShape);
        }
        return ge::GRAPH_SUCCESS;
    }

    *yShape = *xShape;
    size_t lastDim = xShape->GetDimNum() - 1;
    int64_t dimSize = 0;
    if (xShape->GetDim(lastDim) == UNKNOWN_DIM_VALUE) {
        dimSize = UNKNOWN_DIM_VALUE;
    } else {
        dimSize = Ops::Base::CeilDiv(xShape->GetDim(lastDim), MX_BLOCK_SIZE);
        dimSize = (dimSize + ALIGN_TWO - 1) / ALIGN_TWO;
    }

    *mxScaleShape = *xShape;
    mxScaleShape->SetDim(lastDim, dimSize);
    mxScaleShape->AppendDim(ALIGN_TWO);

    if (hasOutputRstd) {
        *rstdShape = *xShape;
        rstdShape->SetDim(lastDim, DIM_VALUE_ONE);
    } else {
        // output_rstd=false时rstd为无效输出，显式置空形状，保证GE侧空进空出时所有输出均为空
        *rstdShape = *xShape;
        rstdShape->SetDim(lastDim, 0);
    }

    OP_LOGD(context->GetNodeName(), "x shape is : %s, y shape is %s, mxscale shape is %s.",
            Shape2String(*xShape).c_str(), Shape2String(*yShape).c_str(), Shape2String(*mxScaleShape).c_str());
    OP_LOGD(context->GetNodeName(), "End to do InferShapeForRmsNormDynamicMxQuant");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeForRmsNormDynamicMxQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeForRmsNormDynamicMxQuant");

    auto attrsPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrsPtr);

    const int64_t* dstDtype = attrsPtr->GetAttrPointer<int64_t>(ATTR_DST_DTYPE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dstDtype);
    ge::DataType outDtype = static_cast<ge::DataType>(*dstDtype);
    OP_CHECK_IF(
        std::find(Y_SUPPORT_DTYPE_SET.begin(), Y_SUPPORT_DTYPE_SET.end(), outDtype) == Y_SUPPORT_DTYPE_SET.end(),
        OP_LOGE(context->GetNodeName(),
                "dst_type is illegal, only supports 40(FLOAT4_E2M1), 41(FLOAT4_E1M2), "
                "36(FLOAT8_E4M3FN) or 35(FLOAT8_E5M2). but got %ld(%s)please check.",
                *dstDtype, ge::TypeUtils::DataTypeToAscendString(outDtype).GetString()),
        return ge::GRAPH_FAILED);

    context->SetOutputDataType(OUTPUT_Y_INDEX, outDtype);
    context->SetOutputDataType(OUTPUT_SCALE_INDEX, ge::DT_FLOAT8_E8M0);
    context->SetOutputDataType(OUTPUT_RSTD_INDEX, ge::DT_FLOAT);
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeForRmsNormDynamicMxQuant");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RmsNormDynamicMxQuant)
    .InferShape(InferShapeForRmsNormDynamicMxQuant)
    .InferDataType(InferDataTypeForRmsNormDynamicMxQuant);
} // namespace ops
