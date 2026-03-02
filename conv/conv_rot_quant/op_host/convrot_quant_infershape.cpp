/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file convrot_quant_infershape.cpp
 * \brief ConvRotQuant算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "error_util.h"
#include "log/log.h"
#include "util/math_util.h"

using namespace gert;
using namespace ge;

namespace ops {

/*=====================================================================
 * 常量定义
 *=====================================================================*/

// 输入输出索引常量
const constexpr int64_t X_INDEX = 0;           // 输入x的索引
const constexpr int64_t ROT_INDEX = 1;         // 输入rot的索引
const constexpr int64_t Y_INDEX = 0;           // 输出y的索引
const constexpr int64_t SCALE_INDEX = 1;       // 输出scale的索引

// 属性索引常量
const constexpr size_t ATTR_INDEX_DST_TYPE = 0;// dst_type属性的索引

// 算子参数常量
const constexpr uint32_t OUTPUT_NUM_CONVROT_QUANT = 2; // 输出数量
const constexpr uint32_t INPUT_NUM_CONVROT_QUANT = 2;  // 输入数量

// 支持的输出数据类型列表
const std::initializer_list<ge::DataType> OUT_TYPE_LIST = {DT_INT4, DT_INT8};

// 支持的K值列表（用于矩阵乘法优化）
static const std::vector<int64_t> SUPPORTED_K_VALUES = {16, 64, 256, 1024, 4096};

/*=====================================================================
 * 形状检查函数
 *=====================================================================*/

/**
 * \brief 检查输入输出数量是否正确
 * \param context 形状推导上下文
 * \return GRAPH_SUCCESS - 检查通过
 *         GRAPH_FAILED - 检查失败
 */
static ge::graphStatus CheckComputeNodeNum(gert::InferShapeContext* context)
{
    // 检查输入数量
    if (context->GetComputeNodeInputNum() != INPUT_NUM_CONVROT_QUANT) {
        OP_LOGE(context, "Input num must be %u, but got %zu",
            INPUT_NUM_CONVROT_QUANT, context->GetComputeNodeInputNum());
        return GRAPH_FAILED;
    }

    // 检查输出数量
    if (context->GetComputeNodeOutputNum() != OUTPUT_NUM_CONVROT_QUANT) {
        OP_LOGE(context, "Output num must be %u, but got %zu",
            OUTPUT_NUM_CONVROT_QUANT, context->GetComputeNodeOutputNum());
        return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
}

/**
 * \brief 基础形状推导检查，包括输入输出数量和输出shape有效性
 * \param context 形状推导上下文
 * \return GRAPH_SUCCESS - 检查通过
 *         GRAPH_FAILED - 检查失败
 */
static ge::graphStatus InferShapeCheck(gert::InferShapeContext* context)
{
    // 检查context和输入输出数量
    if (context == nullptr || CheckComputeNodeNum(context) == GRAPH_FAILED) {
        return GRAPH_FAILED;
    }

    // 检查所有输出的shape是否有效
    for (uint32_t i = 0; i < OUTPUT_NUM_CONVROT_QUANT; ++i) {
        if (context->GetOutputShape(i) == nullptr) {
            OP_LOGE(context, "Output shape %u is nullptr", i);
            return GRAPH_FAILED;
        }
    }

    return GRAPH_SUCCESS;
}

/**
 * \brief 检查输入tensor的形状是否符合要求
 *        - x必须为2维，形状为[M, K]
 *        - rot必须为2维，形状为[K, N]
 *        - x的K维度必须等于rot的K维度
 *        - rot的K维度必须等于rot的N维度（即rot为方阵）
 *        - K值必须在支持列表中（16, 64, 256, 1024, 4096）
 * \param context 形状推导上下文
 * \return GRAPH_SUCCESS - 检查通过
 *         GRAPH_FAILED - 检查失败
 */
static ge::graphStatus CheckInputShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(X_INDEX);
    const gert::Shape* rotShape = context->GetInputShape(ROT_INDEX);

    // 检查输入shape有效性
    if (xShape == nullptr || rotShape == nullptr) {
        OP_LOGE(context, "Input shape is nullptr");
        return GRAPH_FAILED;
    }

    // 检查x维度是否为2
    size_t xDimNum = xShape->GetDimNum();
    if (xDimNum != 2) {
        OP_LOGE(context, "x shape dimension must be 2, but got %zu", xDimNum);
        return GRAPH_FAILED;
    }

    // 检查rot维度是否为2
    size_t rotDimNum = rotShape->GetDimNum();
    if (rotDimNum != 2) {
        OP_LOGE(context, "rot shape dimension must be 2, but got %zu", rotDimNum);
        return GRAPH_FAILED;
    }

    // 获取各维度值
    int64_t xM = xShape->GetDim(0);      // x的第0维度，即M
    int64_t xK = xShape->GetDim(1);      // x的第1维度，即K
    int64_t rotK = rotShape->GetDim(0);  // rot的第0维度，即K
    int64_t rotN = rotShape->GetDim(1);  // rot的第1维度，即N

    // 检查K值是否相等（x的K必须等于rot的K）
    if (xK != rotK) {
        OP_LOGE(context, "x K dimension (%ld) must equal rot K dimension (%ld)", xK, rotK);
        return GRAPH_FAILED;
    }

    // 检查K和N是否相等（rot必须是方阵）
    if (rotK != rotN) {
        OP_LOGE(context, "rot K dimension (%ld) must equal rot N dimension (%ld)", rotK, rotN);
        return GRAPH_FAILED;
    }

    // 检查K值是否在支持列表中
    bool kSupported = false;
    for (auto supportedK : SUPPORTED_K_VALUES) {
        if (xK == supportedK) {
            kSupported = true;
            break;
        }
    }
    if (!kSupported) {
        OP_LOGE(context, "K dimension (%ld) is not supported. Supported values are: 16, 64, 256, 1024, 4096", xK);
        return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
}

/*=====================================================================
 * 形状推导函数
 *=====================================================================*/

/**
 * \brief ConvRotQuant算子的形状推导函数
 *        输入:
 *          - x: [M, K]
 *          - rot: [K, N] (K == N)
 *        输出:
 *          - y: [M, N]
 *          - scale: [M]
 * \param context 形状推导上下文
 * \return GRAPH_SUCCESS - 推导成功
 *         GRAPH_FAILED - 推导失败
 */
static ge::graphStatus ConvRotQuantInferShape(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape ConvRotQuant");

    // 基础检查
    if (InferShapeCheck(context) == GRAPH_FAILED) {
        return GRAPH_FAILED;
    }

    // 输入形状检查
    if (CheckInputShape(context) == GRAPH_FAILED) {
        return GRAPH_FAILED;
    }

    // 获取输入形状
    const gert::Shape* xShape = context->GetInputShape(X_INDEX);
    const gert::Shape* rotShape = context->GetInputShape(ROT_INDEX);
    gert::Shape* yShape = context->GetOutputShape(Y_INDEX);
    gert::Shape* scaleShape = context->GetOutputShape(SCALE_INDEX);

    // 推导输出y的形状: [M, N]
    // M来自输入x的第0维度，N来自rot的第1维度
    yShape->SetDimNum(2);
    yShape->SetDim(0, xShape->GetDim(0));  // M维度
    yShape->SetDim(1, rotShape->GetDim(1)); // N维度

    // 推导输出scale的形状: [M]
    // scale需要为每一行计算一个量化因子，因此维度为M
    scaleShape->SetDimNum(1);
    scaleShape->SetDim(0, xShape->GetDim(0)); // M维度

    OP_LOGD(context->GetNodeName(), "End to do InferShape ConvRotQuant");
    return GRAPH_SUCCESS;
}

/*=====================================================================
 * 数据类型推导函数
 *=====================================================================*/

/**
 * \brief ConvRotQuant算子的数据类型推导函数
 *        - 输出y的数据类型由dst_type属性决定（INT4或INT8）
 *        - 输出scale的数据类型固定为DT_FLOAT
 * \param context 数据类型推导上下文
 * \return GRAPH_SUCCESS - 推导成功
 *         GRAPH_FAILED - 推导失败
 */
static ge::graphStatus ConvRotQuantInferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }

    OP_LOGD(context, "ConvRotQuantInferDataType begin");

    // 默认输出数据类型为INT8
    ge::DataType yDtype = ge::DT_INT8;

    // 检查是否指定了dst_type属性
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int32_t* pDstDtype = attrs->GetAttrPointer<int32_t>(ATTR_INDEX_DST_TYPE);
        if (pDstDtype != nullptr) {
            // 使用属性指定的类型
            int32_t dstDtype = *pDstDtype;
            yDtype = static_cast<ge::DataType>(dstDtype);

            // 验证类型是否合法（仅支持INT4和INT8）
            OP_CHECK_IF(
                std::find(OUT_TYPE_LIST.begin(), OUT_TYPE_LIST.end(), yDtype) == OUT_TYPE_LIST.end(),
                OP_LOGE(context, "attr dst_type only support 29(int4), 2(int8)"),
                return ge::GRAPH_FAILED);
        }
    }

    // 设置输出y的数据类型
    context->SetOutputDataType(Y_INDEX, yDtype);

    // 设置输出scale的数据类型（固定为FLOAT，用于存储量化缩放因子）
    context->SetOutputDataType(SCALE_INDEX, ge::DT_FLOAT);

    OP_LOGD(context, "ConvRotQuantInferDataType end");
    return GRAPH_SUCCESS;
}

/*=====================================================================
 * 算子形状推导注册
 *=====================================================================*/

IMPL_OP_INFERSHAPE(ConvRotQuant)
    .InferShape(ConvRotQuantInferShape)
    .InferDataType(ConvRotQuantInferDataType);

} // namespace ops