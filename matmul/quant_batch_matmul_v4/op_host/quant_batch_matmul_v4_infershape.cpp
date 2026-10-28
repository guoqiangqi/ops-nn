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
 * \file quant_batch_matmul_v4_infershape.cpp
 * \brief
 */
#include "common/op_host/matmul_common_infershape.h"
#include "log/log.h"
#include "runtime/infer_datatype_context.h"
#include "runtime/rt_external_base.h"

namespace {
constexpr size_t QUANT_BATCH_MATMUL_V4_MAX_SHAPE_SIZE = 6;
constexpr size_t QUANT_BATCH_MATMUL_V4_MIN_SHAPE_SIZE = 2;
constexpr int64_t B_FRAC_K = 64;
constexpr int64_t B_FRAC_N = 16;
constexpr int64_t B4_NUMS_IN_B32 = 8;
constexpr size_t FRACTAL_Z_DIM_NUM = 4U;
static constexpr uint32_t QBMV4_VERSION_SIZE = 64;


static bool IsKirinPlatform(const std::string &nodeName)
{
    char versionVal[QBMV4_VERSION_SIZE] = {0};
    if (rtGetSocSpec("version", "Short_Soc_version", versionVal, QBMV4_VERSION_SIZE) != RT_ERROR_NONE) {
        OP_LOGW(nodeName, "Cannot get Short_Soc_version in infershape, assuming non-Kirin.");
        return false;
    }
    std::string socVersion(versionVal);
    return (socVersion == "KirinX90" || socVersion == "Kirin9030");
}
static ge::graphStatus InferShapeFracZ(gert::InferShapeContext* context,
                                       const gert::Shape* shape_x1, const gert::Shape* shape_x2)
{
    const char* opName = context->GetNodeName();
    const auto& x1Dims = *shape_x1;
    const auto& x2Dims = *shape_x2;
    int64_t m = 0;
    int64_t kFromX1 = 0;
    const size_t x1DimNum = x1Dims.GetDimNum();
    if (x1DimNum == 3U && x1Dims.GetDim(0) == 1) {
        m = x1Dims.GetDim(1);
        kFromX1 = x1Dims.GetDim(2);
    } else if (x1DimNum == 2U) {
        m = x1Dims.GetDim(0);
        kFromX1 = x1Dims.GetDim(1);
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(opName, "x1",
                                                  std::to_string(x1DimNum).c_str(),
                                                  "FRACTAL_Z infershape requires x1 shape (1,M,K) or (M,K)");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(x2Dims.GetDimNum() != FRACTAL_Z_DIM_NUM,
                OP_LOGE(opName, "FRACTAL_Z infershape requires x2 4D shape [K/64, N/16, 16, 8], got dim num %zu",
                        x2Dims.GetDimNum()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(x2Dims.GetDim(2) != B_FRAC_N || x2Dims.GetDim(3) != B4_NUMS_IN_B32,
                OP_LOGE(opName, "FRACTAL_Z infershape requires x2 shape [K/64, N/16, 16, 8], got dim2=%ld dim3=%ld",
                        x2Dims.GetDim(2), x2Dims.GetDim(3)),
                return ge::GRAPH_FAILED);

    const int64_t kFromX2 = x2Dims.GetDim(0) * B_FRAC_K;
    const int64_t n = x2Dims.GetDim(1) * B_FRAC_N;
    OP_CHECK_IF(kFromX1 != kFromX2,
                OP_LOGE(opName, "FRACTAL_Z infershape K mismatch: x1 K=%ld, x2 K=%ld (dim0=%ld * 64)",
                        kFromX1, kFromX2, x2Dims.GetDim(0)),
                return ge::GRAPH_FAILED);

    auto* shape_out = context->GetOutputShape(0);
    OP_CHECK_IF(shape_out == nullptr,
                OP_LOGE(opName, "FRACTAL_Z infershape output shape is null"),
                return ge::GRAPH_FAILED);
    if(x1DimNum == 3U) {
        shape_out->SetDimNum(3U);
        shape_out->SetDim(0, 1);
        shape_out->SetDim(1, m);
        shape_out->SetDim(2, n);
    } else {
        shape_out->SetDimNum(2U);
        shape_out->SetDim(0, m);
        shape_out->SetDim(1, n);
    }
    OP_LOGD(opName, "FRACTAL_Z infershape: x1(%ld,%ld) x2[%ld,%ld,16,8] -> y(%ld,%ld)",
            m, kFromX1, x2Dims.GetDim(0), x2Dims.GetDim(1), m, n);
    return ge::GRAPH_SUCCESS;
} 

static ge::graphStatus InferShapeForQuantBatchMatmulV4(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QuantBatchMatmulV4", "InferShapeContext is null.");
        return ge::GRAPH_FAILED;
    }
    auto shape_x1 = context->GetInputShape(0);
    auto shape_x2 = context->GetInputShape(1);
    if (shape_x1 == nullptr || shape_x2 == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "x1, x2", "null", "x1 and x2 cannot be null");
        return ge::GRAPH_FAILED;
    }
    auto dim_a = shape_x1->GetDimNum();
    auto dim_b = shape_x2->GetDimNum();
    bool any_unknow_rank = Ops::NN::CheckIsUnknownDimNum(*shape_x1) || Ops::NN::CheckIsUnknownDimNum(*shape_x2);
    if (!any_unknow_rank &&
        (dim_a < QUANT_BATCH_MATMUL_V4_MIN_SHAPE_SIZE || dim_a > QUANT_BATCH_MATMUL_V4_MAX_SHAPE_SIZE ||
         dim_b < QUANT_BATCH_MATMUL_V4_MIN_SHAPE_SIZE || dim_b > QUANT_BATCH_MATMUL_V4_MAX_SHAPE_SIZE)) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "x1, x2",
                                                  (std::to_string(dim_a) + ", " + std::to_string(dim_b)).c_str(),
                                                  "The shape dims of x1, x2 must be in [2D, 6D]");
        return ge::GRAPH_FAILED;
    }

    const auto* x2Desc = context->GetInputDesc(1);
    if (x2Desc == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "x2", "null", "x2 desc is null");
        return ge::GRAPH_FAILED;
    }
    const auto x2Format = static_cast<ge::Format>(ge::GetPrimaryFormat(x2Desc->GetStorageFormat()));
    const bool isFractalZ = (x2Format == ge::FORMAT_FRACTAL_Z);
    if(isFractalZ && dim_b == FRACTAL_Z_DIM_NUM) {
        return InferShapeFracZ(context, shape_x1, shape_x2);
    }
    // first transpose attr is transpose_x1, its index is 2 and bias input tensor index is 2, is_x2_packed is true
    return Ops::NN::InferShapeForBatchMatMul(context, 2, 2, true);
}

// 由于编译期InferShapeRange在InferShape之后，因此该函数无需重复InferShape的dtype校验
static ge::graphStatus InferShapeRangeForQuantBatchMatmulV4(gert::InferShapeRangeContext* context)
{
    // first transpose attr is transpose_x1, its index is 2 and bias input tensor index is 2
    return Ops::NN::InferShapeRangeForBatchMatMul(context, 2, 2);
}

static ge::graphStatus InferFormatForQuantBatchMatmulV4(gert::InferFormatContext* context)
{
    const char* opName = context->GetNodeName();
    auto* x1Fmt = context->GetRequiredInputFormat(0);
    if (x1Fmt != nullptr) {
        x1Fmt->SetOriginFormat(ge::FORMAT_ND);
        x1Fmt->SetStorageFormat(ge::FORMAT_ND);
    }
    const auto* x2Desc = context->GetInputDesc(1);
    const bool isFractalZ = (x2Desc != nullptr) &&
        (x2Desc->GetOriginFormat() == ge::FORMAT_FRACTAL_Z ||
         x2Desc->GetStorageFormat() == ge::FORMAT_FRACTAL_Z);
    auto* x2Fmt = context->GetRequiredInputFormat(1);
    if (isFractalZ && IsKirinPlatform(context->GetNodeName())) {
        if (x2Fmt != nullptr) {
            x2Fmt->SetOriginFormat(ge::FORMAT_FRACTAL_Z);
            x2Fmt->SetStorageFormat(ge::FORMAT_FRACTAL_Z);
        }
    } else {
        if (x2Fmt != nullptr) {
            x2Fmt->SetOriginFormat(ge::FORMAT_ND);
            x2Fmt->SetStorageFormat(ge::FORMAT_ND);
        }
    }
    auto* yFmt = context->GetRequiredOutputFormat(0);
    if (yFmt != nullptr) {
        yFmt->SetOriginFormat(ge::FORMAT_ND);
        yFmt->SetStorageFormat(ge::FORMAT_ND);
    }

    OP_LOGD(opName, "QuantBatchMatmulV4 InferFormat: x1=ND, x2=%s, y=ND",
            isFractalZ ? "FRACTAL_Z" : "ND");
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(QuantBatchMatmulV4)
    .InferShape(InferShapeForQuantBatchMatmulV4)
    .InferShapeRange(InferShapeRangeForQuantBatchMatmulV4)
    .InferFormat(InferFormatForQuantBatchMatmulV4);
}
