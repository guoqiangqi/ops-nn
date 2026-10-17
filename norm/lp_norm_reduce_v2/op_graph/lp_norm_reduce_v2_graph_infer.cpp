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
 * \file lp_norm_reduce_v2_graph_infer.cpp
 * \brief LpNormReduceV2 图模式 shape/dtype 推导实现（GE 图构建期）
 *
 * 注册链 IMPL_OP(LpNormReduceV2).InferShape(...).InferDataType(...)（与
 * in_training_reduce_v2/op_graph 同款 rt2.0 图构建期注册，链接进
 * libops_proto）；与 op_host/lp_norm_reduce_v2_infershape.cpp 的
 * IMPL_OP_INFERSHAPE（执行期推导）两级并存，语义保持一致：
 * - axes 空 -> 全部维度视为归约轴；负轴按 +rank(x) 折算；越界拒绝；
 * - keepdim=true 归约维保留为 1，false 删除，非归约维原样保留；
 * - 推导层不做 axes 去重（重复轴由 tiling 层 std::set 去重）；
 * - y.dtype = x.dtype，输入须为 DT_FLOAT16/DT_FLOAT/DT_BF16。
 */

#include <cstdint>
#include <set>
#include <vector>

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"

using namespace ge;

namespace ops {

// 常量索引与属性下标（与 lp_norm_reduce_v2_def.cpp 属性声明序一致）
static constexpr int64_t IDX_0 = 0;
static constexpr size_t ATTR_AXES_IDX = 1;
static constexpr size_t ATTR_KEEP_DIM_IDX = 2;
static constexpr size_t ATTR_MAX_RANK = 8;

/*!
 * \brief 图构建期输出 shape 推导：axes 空 -> 全轴；负轴 +rank 折算；
 *        keepdim 决定归约维保留为 1 还是删除
 */
static ge::graphStatus InferShapeForLpNormReduceV2(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForLpNormReduceV2");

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

    // axes 归一化：空 -> 全轴；负轴 +rank；越界拒绝（去重与连续段校验由 tiling 层承担）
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

    OP_LOGD(context->GetNodeName(), "End to do InferShapeForLpNormReduceV2");
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 图构建期输出 dtype 推导：y.dtype = x.dtype（白名单校验）
 */
static ge::graphStatus InferDataTypeForLpNormReduceV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeForLpNormReduceV2");

    ge::DataType xDtype = context->GetInputDataType(IDX_0);
    const std::set<ge::DataType> supportedDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
    OP_CHECK_IF(supportedDtypes.count(xDtype) == 0,
                OP_LOGE(context->GetNodeName(), "dtype of x (%d) is not in {DT_FLOAT16, DT_FLOAT, DT_BF16}",
                        static_cast<int>(xDtype)),
                return ge::GRAPH_FAILED);
    context->SetOutputDataType(IDX_0, xDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeForLpNormReduceV2");
    return ge::GRAPH_SUCCESS;
}

// 图构建期注册入口（GE 原型推导；执行期推导见 op_host/lp_norm_reduce_v2_infershape.cpp）
IMPL_OP(LpNormReduceV2).InferShape(InferShapeForLpNormReduceV2).InferDataType(InferDataTypeForLpNormReduceV2);
} // namespace ops
