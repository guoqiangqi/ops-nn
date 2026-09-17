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
 * \file transpose_quant_batch_mat_mul_infershape.cpp
 * \brief
 */
#include <string>
#include <algorithm>

#include "error_util.h"
#include "common/op_host/matmul_common_infershape.h"
using namespace gert;
namespace {
#define CHECK(cond, log_func, return_expr) \
    do {                                   \
        if (cond) {                        \
            log_func;                      \
            return_expr;                   \
        }                                  \
    } while (0)
const size_t kX1ScaleIdx = 3;
const size_t kX2ScaleIdx = 4;
const int64_t kSupportedInnerAxis = 65536;
const size_t kBlockSize = 128;
const size_t DIM_2 = 2;
const size_t DIM_1 = 1;
const size_t DIM_0 = 0;
const int32_t VALID_BATCH_SPLIT_FACTOR = 1;
constexpr static int64_t UNKNOWN_DIM_NUM = static_cast<int64_t>(-2);
constexpr static int64_t N_DIM_NUM = 2;
constexpr static size_t PERM_DIM_NUM = 3;
// 图模式输出dtype白名单：图通路不开放HIFLOAT8输出（仅aclnn两段式链路支持），InferDataType据此拦截
const std::initializer_list<ge::DataType> OUT_TYPE_LIST = {ge::DT_FLOAT16, ge::DT_BF16};
constexpr size_t ATTR_INDEX_DST_TYPE = 0;
constexpr size_t X1_IDX = 0;
constexpr size_t X2_IDX = 1;
constexpr size_t PERM_X1_IDX = 2;
constexpr size_t PERM_X2_IDX = 3;
constexpr size_t PERM_Y_IDX = 4;
constexpr size_t BATCH_SPLIT_FACTOR_IDX = 5;
constexpr int64_t Y_INDEX = 0;

static inline bool IsMicroScaling(const ge::DataType& dtypeX1Scale, const ge::DataType& dtypeX2Scale)
{
    return dtypeX1Scale == ge::DT_FLOAT8_E8M0 && dtypeX2Scale == ge::DT_FLOAT8_E8M0;
}

static inline bool IsHIFP8(const ge::DataType& dtypeX1, const ge::DataType& dtypeX2)
{
    return dtypeX1 == ge::DT_HIFLOAT8 && dtypeX2 == ge::DT_HIFLOAT8;
}

static bool CheckDtypeValid(const ge::DataType& dtypeX1, const ge::DataType& dtypeX2, const ge::DataType& dtypeX1Scale,
                            const ge::DataType& dtypeX2Scale)
{
    // MXFP8 / MXFP4
    if (IsMicroScaling(dtypeX1Scale, dtypeX2Scale)) {
        bool isMxFp4 = (dtypeX1 == ge::DT_FLOAT4_E2M1 && dtypeX2 == ge::DT_FLOAT4_E2M1);
        bool isMxFp8 = (dtypeX1 == ge::DT_FLOAT8_E4M3FN && dtypeX2 == ge::DT_FLOAT8_E4M3FN);
        CHECK(!isMxFp4 && !isMxFp8,
              CUBE_INNER_ERR_REPORT("TQBMM", "only FLOAT8_E4M3FN or FLOAT4_E2M1 are supported in MX mode."),
              return false);
        // FP8
    } else if (!IsHIFP8(dtypeX1, dtypeX2)) {
        CHECK((dtypeX1 != ge::DT_FLOAT8_E4M3FN && dtypeX1 != ge::DT_FLOAT8_E5M2) ||
                  (dtypeX2 != ge::DT_FLOAT8_E4M3FN && dtypeX2 != ge::DT_FLOAT8_E5M2),
              CUBE_INNER_ERR_REPORT("TQBMM", "the dtype of input only supports FLOAT8_E4M3FN or FLOAT8_E5M2."),
              return false);
    }
    // MXFP8/FP8 scale dtype check
    if (!IsHIFP8(dtypeX1, dtypeX2)) {
        CHECK((dtypeX1Scale != ge::DT_FLOAT && dtypeX1Scale != ge::DT_FLOAT8_E8M0) ||
                  (dtypeX2Scale != ge::DT_FLOAT && dtypeX2Scale != ge::DT_FLOAT8_E8M0),
              CUBE_INNER_ERR_REPORT("TQBMM", "the dtype of scale only supports FLOAT or FLOAT8_E8M0."), return false);
    } else {
        // x1Scale为空时上游以UINT64占位；T-C场景两个scale均须为UINT64（二进制仅发布UINT64组合，INT64仅aclnn链路经转换支持）
        CHECK(dtypeX1Scale != ge::DT_UINT64 || dtypeX2Scale != ge::DT_UINT64,
              CUBE_INNER_ERR_REPORT("TQBMM", "the dtype of scale only supports UINT64."), return false);
    }
    return true;
}

static bool CheckPerm(const TypedContinuousVector<int64_t>* permX1, const TypedContinuousVector<int64_t>* permX2,
                      const TypedContinuousVector<int64_t>* permY, bool isMxFp, bool isHIFP8)
{
    CHECK(permX1 == nullptr || permX2 == nullptr || permY == nullptr,
          CUBE_INNER_ERR_REPORT("TQBMM", "[InferShape] attr is null."), return false);

    CHECK(permX1->GetSize() != PERM_DIM_NUM || permX2->GetSize() != PERM_DIM_NUM || permY->GetSize() != PERM_DIM_NUM,
          CUBE_INNER_ERR_REPORT("TQBMM", "[InferShape] The dims of the perm intArray should be 3"), return false);
    const auto permX1Attr = permX1->GetData();
    auto checkPermX1 = (*permX1Attr == 1 && *(permX1Attr + 1) == 0 && *(permX1Attr + 2) == 2);
    CHECK(!checkPermX1, CUBE_INNER_ERR_REPORT("TQBMM", "[InferShape] perm_x1 should be {1, 0, 2}"), return false);

    const auto permX2Attr = permX2->GetData();
    auto checkPermX2 = (*permX2Attr == 0 && *(permX2Attr + 1) == 1 && *(permX2Attr + 2) == 2);
    if (isMxFp || isHIFP8) {
        // MX、T-C量化场景额外支持[0, 2, 1]
        checkPermX2 = checkPermX2 || (*permX2Attr == 0 && *(permX2Attr + 1) == 2 && *(permX2Attr + 2) == 1);
    }
    CHECK(!checkPermX2,
          CUBE_INNER_ERR_REPORT("TQBMM", "[InferShape] perm_x2 should be %s",
                                isMxFp || isHIFP8 ? "{0, 1, 2} or {0, 2, 1}" : "{0, 1, 2}"),
          return false);

    const auto permYAttr = permY->GetData();
    auto checkPermY = *permYAttr == 1 && *(permYAttr + 1) == 0 && *(permYAttr + 2) == 2;
    CHECK(!checkPermY, CUBE_INNER_ERR_REPORT("TQBMM", "[InferShape] perm_y should be {1, 0, 2}"), return false);
    return true;
}

static bool TransposeShape(const Shape& src, const TypedContinuousVector<int64_t>& perm, Shape& dst)
{
    if (perm.GetSize() == 0) {
        dst = src;
        return true;
    }

    if (src.GetDimNum() != perm.GetSize() || dst.GetDimNum() != 0) {
        return false;
    }

    for (size_t idx_dst = 0; idx_dst < perm.GetSize(); ++idx_dst) {
        dst.AppendDim(src.GetDim(*(perm.GetData() + idx_dst)));
    }

    return true;
}

static ge::graphStatus SetShapeY(Shape& shapeY, const Shape& shapeX1Transposed, const Shape& shapeX2Transposed,
                                 const int32_t batchSplitFactor)
{
    constexpr int EXPECTED_DIM = 3; // the dim of y should be 3
    shapeY.SetDimNum(EXPECTED_DIM);
    auto mDim = shapeX1Transposed.GetDim(DIM_1);
    auto batchDim = shapeX1Transposed.GetDim(DIM_0);
    auto nDim = shapeX2Transposed.GetDim(DIM_2);
    // m b n
    shapeY.SetDim(DIM_0, mDim);
    shapeY.SetDim(DIM_1, batchDim);
    shapeY.SetDim(N_DIM_NUM, nDim);

    // bs, m , bn/bs
    // 预留分支：当前上游强制batchSplitFactor==1，此分支暂不可达，预留batchSplitFactor>1的输出拆分能力
    if (batchSplitFactor > 1) {
        int64_t m = shapeY.GetDim(DIM_0);
        int64_t batch_n = shapeY.GetDim(DIM_1) * shapeY.GetDim(DIM_2);
        shapeY.SetDim(DIM_0, batchSplitFactor);
        shapeY.SetDim(DIM_1, m);
        shapeY.SetDim(DIM_2, batch_n / batchSplitFactor);
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeForTransposeQuantBatchMatMul(InferShapeContext* context)
{
    CHECK(context == nullptr, CUBE_INNER_ERR_REPORT("TransposeQuantBatchMatMul", "context is null"),
          return ge::GRAPH_FAILED);

    auto shapeX1 = context->GetInputShape(X1_IDX);
    auto shapeX2 = context->GetInputShape(X2_IDX);
    auto shapeY = context->GetOutputShape(Y_INDEX);
    auto attrs = context->GetAttrs();
    auto nameOp = context->GetNodeName();
    CHECK(nameOp == nullptr, CUBE_INNER_ERR_REPORT("TransposeQuantBatchMatMul", "get op name invalid"),
          return ge::GRAPH_FAILED);
    CHECK(shapeX1 == nullptr || shapeX2 == nullptr || shapeY == nullptr || attrs == nullptr,
          CUBE_INNER_ERR_REPORT(nameOp, "[InferShape] shape or attrs is null."), return ge::GRAPH_FAILED);

    const auto dtype = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_DST_TYPE);
    CHECK(dtype == nullptr, CUBE_INNER_ERR_REPORT(nameOp, "[InferShape] attr dtype is null."), return ge::GRAPH_FAILED);
    auto tensorX1 = context->GetInputDesc(X1_IDX);
    auto tensorX2 = context->GetInputDesc(X2_IDX);
    CHECK(tensorX1 == nullptr || tensorX2 == nullptr, CUBE_INNER_ERR_REPORT(nameOp, "x1 or x2 is null."),
          return ge::GRAPH_FAILED);
    ge::DataType dtypeX1 = tensorX1->GetDataType();
    ge::DataType dtypeX2 = tensorX2->GetDataType();
    bool isHIFP8 = IsHIFP8(dtypeX1, dtypeX2);
    // T-C场景x1Scale允许为空，其余场景x1Scale与x2Scale不允许为空
    auto tensorX1Scale = context->GetOptionalInputDesc(kX1ScaleIdx);
    auto tensorX2Scale = context->GetOptionalInputDesc(kX2ScaleIdx);
    CHECK((!isHIFP8 && tensorX1Scale == nullptr) || tensorX2Scale == nullptr,
          CUBE_INNER_ERR_REPORT(nameOp, "x1Scale or x2Scale is null."), return ge::GRAPH_FAILED);

    // 统一取scale dtype：T-C场景x1Scale为空时以UINT64占位，非空取真实类型，由CheckDtypeValid集中校验
    ge::DataType dtypeX1Scale = (isHIFP8 && tensorX1Scale == nullptr) ? ge::DT_UINT64 : tensorX1Scale->GetDataType();
    ge::DataType dtypeX2Scale = tensorX2Scale->GetDataType();
    CHECK(!CheckDtypeValid(dtypeX1, dtypeX2, dtypeX1Scale, dtypeX2Scale),
          CUBE_INNER_ERR_REPORT(nameOp, "[InferShape] Failed to check dtype"), return ge::GRAPH_FAILED);

    const auto permX1 = attrs->GetListInt(PERM_X1_IDX);
    const auto permX2 = attrs->GetListInt(PERM_X2_IDX);
    const auto permY = attrs->GetListInt(PERM_Y_IDX);
    const auto batchSplitFactorPtr = attrs->GetAttrPointer<int64_t>(BATCH_SPLIT_FACTOR_IDX);
    bool isMxFp = IsMicroScaling(dtypeX1Scale, dtypeX2Scale);
    CHECK(!CheckPerm(permX1, permX2, permY, isMxFp, isHIFP8),
          CUBE_INNER_ERR_REPORT(nameOp, "[InferShape] Failed to check perm"), return ge::GRAPH_FAILED);
    Shape shapeX1Transposed;
    Shape shapeX2Transposed;
    CHECK(!TransposeShape(*shapeX1, *permX1, shapeX1Transposed),
          CUBE_INNER_ERR_REPORT(nameOp, "[InferShape] Failed to transpose shape of x1"), return ge::GRAPH_FAILED);
    CHECK(!TransposeShape(*shapeX2, *permX2, shapeX2Transposed),
          CUBE_INNER_ERR_REPORT(nameOp, "[InferShape] Failed to transpose shape of x2"), return ge::GRAPH_FAILED);

    // Check x1 and x2 shape
    CHECK((shapeX1Transposed.GetDimNum() != PERM_DIM_NUM) || (shapeX2Transposed.GetDimNum() != PERM_DIM_NUM),
          CUBE_INNER_ERR_REPORT(nameOp, "The dims of the two inputs should be 3, now x1 dims: %zu and x2 dims: %zu.",
                                shapeX1Transposed.GetDimNum(), shapeX2Transposed.GetDimNum()),
          return ge::GRAPH_FAILED);
    // check x1 and x2 k-axis
    CHECK(shapeX1Transposed.GetDim(DIM_2) != shapeX2Transposed.GetDim(DIM_1),
          CUBE_INNER_ERR_REPORT(nameOp, "The k-axis of the two inputs are different."), return ge::GRAPH_FAILED);
    // check x1 and x2 batch-axis
    CHECK(shapeX1Transposed.GetDim(DIM_0) != shapeX2Transposed.GetDim(DIM_0),
          CUBE_INNER_ERR_REPORT(nameOp, "The batch-axis must be equal, transposed shape of x1 and x2 is %s, %s.",
                                Ops::Base::ToString(shapeX1Transposed).c_str(),
                                Ops::Base::ToString(shapeX2Transposed).c_str()),
          return ge::GRAPH_FAILED);

    // batchSplitFactor should not be null
    CHECK(batchSplitFactorPtr == nullptr, CUBE_INNER_ERR_REPORT(nameOp, "[InferShape] batchSplitFactor is null."),
          return ge::GRAPH_FAILED);
    // int64存储，显式窄化为int32与aclnn接口签名一致
    const int32_t batchSplitFactor = static_cast<int32_t>(*batchSplitFactorPtr);
    // batchSplitFactor only support 1
    CHECK(batchSplitFactor != VALID_BATCH_SPLIT_FACTOR, CUBE_INNER_ERR_REPORT(nameOp, "batchSplitFactor should be 1."),
          return ge::GRAPH_FAILED);

    // Set shapeY
    ge::graphStatus ret = SetShapeY(*shapeY, shapeX1Transposed, shapeX2Transposed, batchSplitFactor);
    OP_LOGD(nameOp, "y_shape: %s", Ops::Base::ToString(*shapeY).c_str());
    CHECK(ret != ge::GRAPH_SUCCESS, CUBE_INNER_ERR_REPORT(nameOp, "[InferShape] set shapeY failed."),
          return ge::GRAPH_FAILED);
    // no need to SetDataType in runtime
    return ge::GRAPH_SUCCESS;
}

} // namespace

static ge::graphStatus TransposeQuantBatchMatMulInferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context, "TransposeQuantBatchMatMulInferDataType begin");
    auto nameOp = context->GetNodeName();
    CHECK(nameOp == nullptr, CUBE_INNER_ERR_REPORT("TransposeQuantBatchMatMul", "get op name invalid"),
          return ge::GRAPH_FAILED);
    auto* attrs = context->GetAttrs();
    CHECK(attrs == nullptr, CUBE_INNER_ERR_REPORT(nameOp, "[InferShape] attr is nullptr."), return ge::GRAPH_FAILED);
    const int64_t* dtype = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_DST_TYPE);
    CHECK(dtype == nullptr, CUBE_INNER_ERR_REPORT(nameOp, "[InferShape] dtype is nullptr."), return ge::GRAPH_FAILED);
    auto yDtype = static_cast<ge::DataType>(*dtype);

    OP_CHECK_IF(std::find(OUT_TYPE_LIST.begin(), OUT_TYPE_LIST.end(), yDtype) == OUT_TYPE_LIST.end(),
                OP_LOGE(nameOp, "attr dtype only supports float16, bfloat16"), return ge::GRAPH_FAILED);

    context->SetOutputDataType(Y_INDEX, yDtype);

    OP_LOGD(context, "TransposeQuantBatchMatMulInferDataType end");
    return ge::GRAPH_SUCCESS;
}

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(TransposeQuantBatchMatMul)
    .InferShape(InferShapeForTransposeQuantBatchMatMul)
    .InferDataType(TransposeQuantBatchMatMulInferDataType);
}
