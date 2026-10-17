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
 * \file lp_norm_reduce_v2_infershape.cpp
 * \brief LpNormReduceV2算子的shape推理和数据类型推理实现
 *
 * 推导规则与家族共用 InferShape4LpNorm 语义同构：
 * - axes 为空 -> 全部维度视为归约轴；负轴按 +rank 折算；
 * - keepdim=true 时归约维以 size=1 保留，false 时删除，非归约维原样保留；
 * - 推导层不做 axes 去重与连续段校验（由 tiling 层统一承担，两级口径一致：
 *   越界/负轴在推导层拒绝，去重/连续段在 tiling 层拒绝）。
 */
#include <set>
#include <vector>

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

// 常量索引定义（与 op_host/lp_norm_reduce_v2_def.cpp 属性声明序一致）
static constexpr int64_t IDX_0 = 0;
static constexpr size_t ATTR_P_IDX = 0;
static constexpr size_t ATTR_AXES_IDX = 1;
static constexpr size_t ATTR_KEEP_DIM_IDX = 2;
static constexpr size_t ATTR_MAX_RANK = 8;

/*!
 * \brief 推理LpNormReduceV2算子的输出shape
 */
static ge::graphStatus InferShapeLpNormReduceV2(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeLpNormReduceV2");

    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const int64_t rank = static_cast<int64_t>(xShape->GetDimNum());
    OP_CHECK_IF(rank > static_cast<int64_t>(ATTR_MAX_RANK),
                OP_LOGE(context->GetNodeName(), "rank of x is %ld, must be in [0, 8]", static_cast<long>(rank)),
                return ge::GRAPH_FAILED);

    const bool* attrKeepDim = attrs->GetAttrPointer<bool>(ATTR_KEEP_DIM_IDX);
    const bool keepDim = (attrKeepDim == nullptr) ? false : (*attrKeepDim);

    // axes 归一化：空 -> 全轴；负轴 +rank；越界拒绝（去重与连续段校验在 tiling 层）
    std::set<int64_t> reduceSet;
    const auto* axesVec = attrs->GetListInt(ATTR_AXES_IDX);
    const int64_t axesNum = (axesVec == nullptr) ? 0 : static_cast<int64_t>(axesVec->GetSize());
    if (axesNum == 0) {
        for (int64_t i = 0; i < rank; ++i) {
            reduceSet.insert(i);
        }
    } else {
        const int64_t* data = axesVec->GetData();
        OP_CHECK_IF(data == nullptr, OP_LOGE(context->GetNodeName(), "axes ListInt attr data ptr is null"),
                    return ge::GRAPH_FAILED);
        for (int64_t i = 0; i < axesNum; ++i) {
            const int64_t v = data[i];
            OP_CHECK_IF(
                v < -rank || v >= rank,
                OP_LOGE(context->GetNodeName(), "axes[%ld] = %ld is out of range [-%ld, %ld)", static_cast<long>(i),
                        static_cast<long>(v), static_cast<long>(rank), static_cast<long>(rank)),
                return ge::GRAPH_FAILED);
            (void)reduceSet.insert(v < 0 ? v + rank : v);
        }
    }

    // 输出 shape：keepdim=true 归约维保留为 1；false 删除；非归约维原样保留
    yShape->SetDimNum(0);
    for (int64_t i = 0; i < rank; ++i) {
        if (reduceSet.count(i) > 0) {
            if (keepDim) {
                yShape->AppendDim(1);
            }
        } else {
            yShape->AppendDim(xShape->GetDim(static_cast<size_t>(i)));
        }
    }
    // 全归约 keepdim=false 的标量物化约定：接受 []（GE 侧可物化为 [1]）

    OP_LOGD(context->GetNodeName(), "End to do InferShapeLpNormReduceV2");
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 推理LpNormReduceV2算子的输出数据类型，输出dtype与输入dtype相同
 */
static ge::graphStatus InferDataTypeLpNormReduceV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeLpNormReduceV2");

    ge::DataType xDtype = context->GetInputDataType(IDX_0);
    const std::set<ge::DataType> supportedDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
    OP_CHECK_IF(supportedDtypes.count(xDtype) == 0,
                OP_LOGE(context->GetNodeName(),
                        "dtype of x (%d) is not in {DT_FLOAT16, DT_FLOAT, "
                        "DT_BF16}",
                        static_cast<int>(xDtype)),
                return ge::GRAPH_FAILED);
    context->SetOutputDataType(IDX_0, xDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeLpNormReduceV2");
    return ge::GRAPH_SUCCESS;
}

// infershape注册入口
IMPL_OP_INFERSHAPE(LpNormReduceV2).InferShape(InferShapeLpNormReduceV2).InferDataType(InferDataTypeLpNormReduceV2);
} // namespace ops
