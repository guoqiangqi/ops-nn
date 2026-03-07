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
 * \file add_rms_norm_dynamic_mx_quant_infershape.cpp
 * \brief InferShape and InferDataType for add_rms_norm_dynamic_mx_quant.
 *
 * y shape = x1 shape (dtype differs)
 * x shape = x1 shape (residual output)
 * mxscale shape:
 *   - FP8 output: [batch..., ceil_align(ceil(hidden_size/32), 2)]
 *   - FP4 output: [batch..., ceil(ceil(hidden_size/32)/2), 2]
 *     (last dim replaced by two dims: ceil(scaleNum/2), 2)
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

static constexpr int INPUT_X1_IDX = 0;
static constexpr int INPUT_GAMMA_IDX = 2;
static constexpr int OUTPUT_Y_IDX = 0;
static constexpr int OUTPUT_MXSCALE_IDX = 1;
static constexpr int OUTPUT_X_IDX = 2;
static constexpr int OUTPUT_RSTD_IDX = 3;
static constexpr int ATTR_INDEX_OF_DST_TYPE = 1;
static constexpr int64_t MX_BLOCK_SIZE = 32;

// dst_type enum values
static constexpr int64_t DT_FP4_E2M1 = 40;
static constexpr int64_t DT_FP4_E1M2 = 41;
static constexpr int64_t DT_FP8_E4M3FN = 36;
static constexpr int64_t DT_FP8_E5M2 = 35;

using namespace ge;

namespace ops {

static const std::initializer_list<ge::DataType> OUT_TYPE_LIST = {
    DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2,
    static_cast<ge::DataType>(DT_FP4_E2M1),
    static_cast<ge::DataType>(DT_FP4_E1M2)};

static int64_t CeilDiv64(int64_t x, int64_t y)
{
    return (x + y - 1) / y;
}

static int64_t CeilAlign64(int64_t x, int64_t y)
{
    return CeilDiv64(x, y) * y;
}

static ge::graphStatus InferShape4AddRmsNormDynamicMxQuant(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4AddRmsNormDynamicMxQuant");

    const gert::Shape* x1Shape = context->GetInputShape(INPUT_X1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);

    const gert::Shape* gammaShape = context->GetInputShape(INPUT_GAMMA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaShape);

    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_IDX);
    gert::Shape* mxscaleShape = context->GetOutputShape(OUTPUT_MXSCALE_IDX);
    gert::Shape* xShape = context->GetOutputShape(OUTPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, mxscaleShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // y shape = x1 shape (but dtype is fp4/fp8)
    *yShape = *x1Shape;
    // x shape = x1 shape (residual output)
    *xShape = *x1Shape;

    // Get dst_type to determine FP4 vs FP8 scale shape
    int64_t dstType = DT_FP4_E2M1; // default
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int32_t* pDstType = attrs->GetAttrPointer<int32_t>(ATTR_INDEX_OF_DST_TYPE);
        if (pDstType != nullptr) {
            dstType = static_cast<int64_t>(*pDstType);
        }
    }

    bool isFp4 = (dstType == DT_FP4_E2M1 || dstType == DT_FP4_E1M2);

    // mxscale shape
    size_t x1DimNum = x1Shape->GetDimNum();
    int64_t hiddenSize = gammaShape->GetShapeSize();
    int64_t scaleNum = CeilDiv64(hiddenSize, MX_BLOCK_SIZE);

    if (isFp4) {
        // FP4 output: mxscale shape = [batch..., ceil(scaleNum/2), 2]
        // The last dim of x1 is replaced with two new dims
        int64_t scaleGroupDim = CeilDiv64(scaleNum, 2);

        // Build new shape: x1 leading dims (excluding last) + scaleGroupDim + 2
        *mxscaleShape = *x1Shape;
        if (x1DimNum > 0) {
            mxscaleShape->SetDim(x1DimNum - 1, scaleGroupDim);
        }
        // Append dimension 2
        mxscaleShape->AppendDim(2);
    } else {
        // FP8 output: mxscale shape = [batch..., ceil_align(scaleNum, 2)]
        int64_t scaleDim = CeilAlign64(scaleNum, 2);
        *mxscaleShape = *x1Shape;
        if (x1DimNum > 0) {
            mxscaleShape->SetDim(x1DimNum - 1, scaleDim);
        }
    }

    // rstd shape (OPTIONAL): [batch_dims...] = x1 leading dims excluding last gammaDimNum dims
    gert::Shape* rstdShape = context->GetOutputShape(OUTPUT_RSTD_IDX);
    if (rstdShape != nullptr) {
        size_t gammaDimNum = gammaShape->GetDimNum();
        size_t rstdDimNum = (x1DimNum > gammaDimNum) ? (x1DimNum - gammaDimNum) : 1;
        rstdShape->SetDimNum(rstdDimNum);
        if (x1DimNum > gammaDimNum) {
            for (size_t i = 0; i < rstdDimNum; i++) {
                rstdShape->SetDim(i, x1Shape->GetDim(i));
            }
        } else {
            rstdShape->SetDim(0, 1);
        }
    }

    OP_LOGD(context, "End to do InferShape4AddRmsNormDynamicMxQuant");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AddRmsNormDynamicMxQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4AddRmsNormDynamicMxQuant");

    ge::DataType yDtype = static_cast<ge::DataType>(DT_FP4_E2M1);
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int32_t* pDstDtype = attrs->GetAttrPointer<int32_t>(ATTR_INDEX_OF_DST_TYPE);
        if (pDstDtype != nullptr) {
            int32_t dstDtype = *pDstDtype;
            yDtype = static_cast<ge::DataType>(dstDtype);
            OP_CHECK_IF(
                std::find(OUT_TYPE_LIST.begin(), OUT_TYPE_LIST.end(), yDtype) == OUT_TYPE_LIST.end(),
                OP_LOGE(context, "attr dst_type only support float4_e2m1(40), float4_e1m2(41), "
                    "float8_e4m3fn(36), float8_e5m2(35), got %d", dstDtype),
                return ge::GRAPH_FAILED);
        }
    }

    context->SetOutputDataType(OUTPUT_Y_IDX, yDtype);
    context->SetOutputDataType(OUTPUT_MXSCALE_IDX, ge::DT_FLOAT8_E8M0);
    context->SetOutputDataType(OUTPUT_X_IDX, context->GetInputDataType(INPUT_X1_IDX));
    context->SetOutputDataType(OUTPUT_RSTD_IDX, ge::DT_FLOAT);

    OP_LOGD(context, "End to do InferDataType4AddRmsNormDynamicMxQuant");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddRmsNormDynamicMxQuant)
    .InferShape(InferShape4AddRmsNormDynamicMxQuant)
    .InferDataType(InferDataType4AddRmsNormDynamicMxQuant);
} // namespace ops
