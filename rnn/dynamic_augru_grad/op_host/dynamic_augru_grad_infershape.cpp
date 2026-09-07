/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file dynamic_augru_grad_infershape.cpp
 * \brief DynamicAUGRUGrad shape/DataType推导
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;
static constexpr int64_t IDX_3 = 3;
static constexpr int64_t IDX_4 = 4;   // y（前向输出占位输入）
static constexpr int64_t IDX_5 = 5;   // init_h
static constexpr int64_t IDX_6 = 6;   // h
static constexpr int64_t IDX_7 = 7;   // dy
static constexpr int64_t IDX_8 = 8;   // dh
static constexpr int64_t IDX_9 = 9;   // update
static constexpr int64_t IDX_10 = 10; // update_att
static constexpr int64_t IDX_11 = 11; // reset
static constexpr int64_t IDX_12 = 12; // new
static constexpr int64_t IDX_13 = 13; // hidden_new
static constexpr int64_t IDX_14 = 14; // seq_length（可选）
static constexpr int64_t IDX_15 = 15; // mask（可选，占位）
static constexpr size_t DIM_TBH = 3; // h/dy/update/update_att/reset/new/hidden_new/weight_att维度数
static constexpr size_t DIM_BH = 2;  // init_h/dh维度数

static ge::graphStatus CheckTbhShape(gert::InferShapeContext* context, int64_t idx, const char* name, int64_t t,
                                     int64_t b, int64_t h)
{
    const gert::Shape* shape = context->GetInputShape(idx);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    OP_CHECK_IF(shape->GetDimNum() != DIM_TBH,
                OP_LOGE(context, "The dim num of %s should be 3, but %zu was obtained.", name, shape->GetDimNum()),
                return GRAPH_FAILED);
    OP_CHECK_IF(shape->GetDim(IDX_0) != t || shape->GetDim(IDX_1) != b || shape->GetDim(IDX_2) != h,
                OP_LOGE(context, "The shape of %s should be [%lld, %lld, %lld], but [%lld, %lld, %lld] was obtained.",
                        name, t, b, h, shape->GetDim(IDX_0), shape->GetDim(IDX_1), shape->GetDim(IDX_2)),
                return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeDynamicAUGRUGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeDynamicAUGRUGrad");

    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* wInputShape = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, wInputShape);
    const gert::Shape* wHiddenShape = context->GetInputShape(IDX_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, wHiddenShape);
    const gert::Shape* attShape = context->GetInputShape(IDX_3);
    OP_CHECK_NULL_WITH_CONTEXT(context, attShape);
    const gert::Shape* yShape = context->GetInputShape(IDX_4);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    const gert::Shape* hShape = context->GetInputShape(IDX_6);
    OP_CHECK_NULL_WITH_CONTEXT(context, hShape);

    OP_CHECK_IF(xShape->GetDimNum() != DIM_TBH,
                OP_LOGE(context, "The dim num of x should be 3, but %zu was obtained.", xShape->GetDimNum()),
                return GRAPH_FAILED);
    OP_CHECK_IF(wInputShape->GetDimNum() != DIM_BH || wHiddenShape->GetDimNum() != DIM_BH,
                OP_LOGE(context, "The dim num of weight_input/weight_hidden should be 2."), return GRAPH_FAILED);
    OP_CHECK_IF(hShape->GetDimNum() != DIM_TBH,
                OP_LOGE(context, "The dim num of h should be 3, but %zu was obtained.", hShape->GetDimNum()),
                return GRAPH_FAILED);

    int64_t t = xShape->GetDim(IDX_0);
    int64_t b = xShape->GetDim(IDX_1);
    int64_t inSize = xShape->GetDim(IDX_2);
    int64_t hSize = hShape->GetDim(IDX_2);

    OP_CHECK_IF(wHiddenShape->GetDim(IDX_0) != hSize || wHiddenShape->GetDim(IDX_1) != 3 * hSize,
                OP_LOGE(context, "The shape of weight_hidden should be [%lld, %lld].", hSize, 3 * hSize),
                return GRAPH_FAILED);
    OP_CHECK_IF(wInputShape->GetDim(IDX_1) != 3 * hSize,
                OP_LOGE(context, "The dim1 of weight_input should be %lld.", 3 * hSize), return GRAPH_FAILED);

    // init_h/dh: [B, H]
    const gert::Shape* initHShape = context->GetInputShape(IDX_5);
    OP_CHECK_NULL_WITH_CONTEXT(context, initHShape);
    const gert::Shape* dhShape = context->GetInputShape(IDX_8);
    OP_CHECK_NULL_WITH_CONTEXT(context, dhShape);
    OP_CHECK_IF(initHShape->GetDimNum() != DIM_BH || initHShape->GetDim(IDX_0) != b ||
                    initHShape->GetDim(IDX_1) != hSize,
                OP_LOGE(context, "The shape of init_h should be [%lld, %lld].", b, hSize), return GRAPH_FAILED);
    OP_CHECK_IF(dhShape->GetDimNum() != DIM_BH || dhShape->GetDim(IDX_0) != b || dhShape->GetDim(IDX_1) != hSize,
                OP_LOGE(context, "The shape of dh should be [%lld, %lld].", b, hSize), return GRAPH_FAILED);

    // [T, B, H]门控输入与weight_att/y检查
    for (size_t idx : {IDX_3, IDX_4, IDX_6, IDX_7, IDX_9, IDX_10, IDX_11, IDX_12, IDX_13}) {
        const char* name = (idx == IDX_3) ? "weight_att" : ((idx == IDX_4) ? "y" : ((idx == IDX_6) ? "h" : (
            (idx == IDX_7) ? "dy" : ((idx == IDX_9) ? "update" : ((idx == IDX_10) ? "update_att" : (
                (idx == IDX_11) ? "reset" : ((idx == IDX_12) ? "new" : "hidden_new")))))));
        OP_CHECK_IF(CheckTbhShape(context, static_cast<int64_t>(idx), name, t, b, hSize) != GRAPH_SUCCESS,
                    OP_LOGE(context, "The shape of %s is invalid.", name), return GRAPH_FAILED);
    }

    // seq_length可选：[B]；mask可选：占位不校验shape。
    // 可选输入shape必须用GetOptionalInputShape读取：未实例化（未连接）时返回
    // nullptr；用GetInputShape在动态图运行时推理中会得到未初始化的垃圾shape
    // 指针（dimNum为乱值），导致无seq用例被误判shape违例
    const gert::Shape* seqLenShape = context->GetOptionalInputShape(IDX_14);
    if (seqLenShape != nullptr && !seqLenShape->IsScalar()) {
        OP_CHECK_IF(seqLenShape->GetDimNum() != 1 || seqLenShape->GetDim(IDX_0) != b,
                    OP_LOGE(context, "The shape of seq_length should be [%lld].", b), return GRAPH_FAILED);
    }

    gert::Shape* dwInputShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dwInputShape);
    dwInputShape->SetDimNum(2);
    dwInputShape->SetDim(IDX_0, inSize);
    dwInputShape->SetDim(IDX_1, 3 * hSize);

    gert::Shape* dwHiddenShape = context->GetOutputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, dwHiddenShape);
    dwHiddenShape->SetDimNum(2);
    dwHiddenShape->SetDim(IDX_0, hSize);
    dwHiddenShape->SetDim(IDX_1, 3 * hSize);

    gert::Shape* dbInputShape = context->GetOutputShape(IDX_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, dbInputShape);
    dbInputShape->SetDimNum(1);
    dbInputShape->SetDim(IDX_0, 3 * hSize);

    gert::Shape* dbHiddenShape = context->GetOutputShape(IDX_3);
    OP_CHECK_NULL_WITH_CONTEXT(context, dbHiddenShape);
    dbHiddenShape->SetDimNum(1);
    dbHiddenShape->SetDim(IDX_0, 3 * hSize);

    gert::Shape* dxShape = context->GetOutputShape(IDX_4);
    OP_CHECK_NULL_WITH_CONTEXT(context, dxShape);
    dxShape->SetDimNum(3);
    dxShape->SetDim(IDX_0, t);
    dxShape->SetDim(IDX_1, b);
    dxShape->SetDim(IDX_2, inSize);

    gert::Shape* dhPrevShape = context->GetOutputShape(IDX_5);
    OP_CHECK_NULL_WITH_CONTEXT(context, dhPrevShape);
    dhPrevShape->SetDimNum(2);
    dhPrevShape->SetDim(IDX_0, b);
    dhPrevShape->SetDim(IDX_1, hSize);

    gert::Shape* dwAttShape = context->GetOutputShape(IDX_6);
    OP_CHECK_NULL_WITH_CONTEXT(context, dwAttShape);
    dwAttShape->SetDimNum(2);
    dwAttShape->SetDim(IDX_0, t);
    dwAttShape->SetDim(IDX_1, b);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeDynamicAUGRUGrad");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeDynamicAUGRUGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeDynamicAUGRUGrad");
    // 全部浮点输出与x保持一致（seq_length为INT32不参与）
    for (size_t i = 0; i < 7; i++) {
        context->SetOutputDataType(i, context->GetInputDataType(IDX_0));
    }
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeDynamicAUGRUGrad");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DynamicAUGRUGrad).InferShape(InferShapeDynamicAUGRUGrad).InferDataType(InferDataTypeDynamicAUGRUGrad);
} // namespace ops
