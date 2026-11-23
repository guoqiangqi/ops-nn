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
 * \file quantize_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "infershape_elewise_util.h"

using namespace ge;
namespace ops {
namespace {
static const size_t ATTR_INDEX_OF_DST_TYPE = 0;

static const std::map<std::string, ge::DataType> QUANTIZE_SUPPORT_MAP = {
    {"torch.quint8", ge::DataType::DT_UINT8},
    {"torch.qint8", ge::DataType::DT_INT8},
    {"torch.qint32", ge::DataType::DT_INT32},
    {"torch.hifloat8", ge::DataType::DT_HIFLOAT8},
    {"torch.float8_e4m3fn", ge::DataType::DT_FLOAT8_E4M3FN},
    {"torch.float8_e5m2", ge::DataType::DT_FLOAT8_E5M2}};

// QUANTIZE_SUPPORT_MAP 的键列表，新增 dtype 时需同步更新
static const char* QUANTIZE_SUPPORTED_DTYPE_LIST = "torch.quint8, torch.qint8, torch.qint32, torch.hifloat8, "
                                                   "torch.float8_e4m3fn, torch.float8_e5m2";

static ge::graphStatus QuantizeInferDataType(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "QuantizeInferDataType begin");
    const auto& attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    // 对齐 rt1.0(canndev quantize_ops.cc)：attr 缺失时默认 torch.qint8；nullptr 防护避免
    // 从空指针构造 std::string 的未定义行为
    const auto dtype = attrs->GetAttrPointer<char>(ATTR_INDEX_OF_DST_TYPE);
    const std::string dstDtypeStr = (dtype == nullptr) ? "torch.qint8" : std::string(dtype);

    // 对齐 rt1.0：未知 dtype 值报错拒绝(GRAPH_FAILED)，不做 operator[] 的静默零值插入
    const auto iter = QUANTIZE_SUPPORT_MAP.find(dstDtypeStr);
    OP_CHECK_IF(
        iter == QUANTIZE_SUPPORT_MAP.end(),
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "dtype", dstDtypeStr.c_str(), QUANTIZE_SUPPORTED_DTYPE_LIST),
        return ge::GRAPH_FAILED);
    context->SetOutputDataType(0, iter->second);
    OP_LOGD(context->GetNodeName(), "QuantizeInferDataType end");
    return GRAPH_SUCCESS;
};

static ge::graphStatus InferShapeForQuantize(gert::InferShapeContext* context)
{
    OP_LOGD("Begin InferShapeForQuantize");
    return Ops::Base::InferShape4Elewise(context);
}
}; // namespace

IMPL_OP_INFERSHAPE(Quantize).InferShape(InferShapeForQuantize).InferDataType(QuantizeInferDataType);
} // namespace ops
