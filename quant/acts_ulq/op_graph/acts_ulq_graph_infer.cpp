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
 * \file acts_ulq_graph_infer.cpp
 * \brief ActsULQ graph InferDataType implementation + Verify 等价校验
 *
 * 与 A2（canndev op_proto/acts_ulq.cc）及兄弟 acts_ulq_input_grad 对齐的两部分内容：
 *   1. Verify 等价校验（兄弟 input_grad 同构，其对齐 A2 IMPLEMT_VERIFIER 注册形态）：
 *      「clamp_min_mask 与 clamp_max_mask 的 dtype 必须一致」。兄弟的 mask 为输入侧
 *      （GetInputDataType 对比），本算子 mask 为输出，故对比声明侧（GetOutputDataType）
 *      ——两 mask 声明不一致时无法推导。新框架无独立 Verify 注册位（ops-nn 全仓亦无
 *      算子使用 CheckSupport），故落在 InferDataType —— 同为图编译期执行，且早于 GE 的
 *      类型转换（Cast）插入，拦截时机与兄弟一致。
 *   2. 输出 dtype 推导（A2 OneInOneOutDynamicInfer 纯推导惯例，推导不做校验）：
 *      y / x_clamped_loss = dtype(x)；mask 未声明（UNDEFINED）→ dtype(x)（规范形态），
 *      已声明（一致）→ 声明值直传（不判域；两 mask 同形态，mask 域 {BOOL, FLOAT16,
 *      FLOAT} 约束在 Tiling 段3）。
 * 注意：此处**不**校验 x / clamp / mask 的 dtype 组合（x 白名单与 clamp == x 在
 * Tiling 段1），以便 GE 对交叉类型（如 x=fp16 + mask=fp32 声明）自动插入 Cast
 * 归一到合法组合后执行。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "op_common/log/log.h"

#include <string>

using namespace ge;

namespace ops {
namespace {
constexpr size_t kInputX = 0;
constexpr size_t kInputClampMin = 1;
constexpr size_t kInputClampMax = 2;
constexpr size_t kOutputY = 0;
constexpr size_t kOutputClampMinMask = 1;
constexpr size_t kOutputClampMaxMask = 2;
constexpr size_t kOutputLoss = 3;
} // namespace

// Verify 等价校验（兄弟 input_grad 同构，其对齐 A2 IMPLEMT_VERIFIER 注册形态）：两掩码
// 声明侧 dtype 必须一致（兄弟为输入侧，本算子 mask 为输出侧——声明不一致时无法推导）。
// 错误信息带实际 dtype 值（两 mask）与支持列表，便于定位非法组合。
static ge::graphStatus Verify4ActsULQ(gert::InferDataTypeContext* context)
{
    const ge::DataType clampMinMaskType = context->GetOutputDataType(kOutputClampMinMask);
    const ge::DataType clampMaxMaskType = context->GetOutputDataType(kOutputClampMaxMask);
    OP_CHECK_IF(clampMinMaskType != clampMaxMaskType,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context->GetNodeName(), "clamp_min_mask and clamp_max_mask",
                    (Ops::Base::ToString(clampMinMaskType) + " and " + Ops::Base::ToString(clampMaxMaskType)).c_str(),
                    "the mask dtypes must be equal; each mask must be BOOL, FLOAT16 or FLOAT"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// y / x_clamped_loss = dtype(x)；mask 未声明（UNDEFINED）→ dtype(x)（规范形态），
// 已声明（两 mask 一致，Verify 已保证）→ 声明值直传（不判域，mask 域防线在 Tiling 段3）。
static ge::graphStatus InferDataType4ActsULQ(gert::InferDataTypeContext* context)
{
    if (Verify4ActsULQ(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xDtype = context->GetInputDataType(kInputX);
    context->SetOutputDataType(kOutputY, xDtype);
    context->SetOutputDataType(kOutputLoss, xDtype);

    // 两 mask 同形态：未声明（UNDEFINED）按规范形态 x.dtype 推导，已声明直传
    const ge::DataType maskDeclared = context->GetOutputDataType(kOutputClampMinMask);
    const ge::DataType maskDtype = (maskDeclared == ge::DT_UNDEFINED) ? xDtype : maskDeclared;
    context->SetOutputDataType(kOutputClampMinMask, maskDtype);
    context->SetOutputDataType(kOutputClampMaxMask, maskDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(ActsULQ).InferDataType(InferDataType4ActsULQ);

} // namespace ops
