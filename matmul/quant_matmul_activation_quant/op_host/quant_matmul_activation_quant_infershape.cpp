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
 * \file quant_matmul_activation_quant_infershape.cpp
 * \brief
 */
#include <string>

#include "common/op_host/matmul_common_infershape.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "runtime/infer_datatype_context.h"


namespace {
constexpr uint32_t X1_INDEX = 0;
constexpr uint32_t X2_INDEX = 1;
constexpr uint32_t X1_SCALE_INDEX = 2;
constexpr uint32_t YREF_INDEX = 3;
constexpr uint32_t X2_SCALE_INDEX = 4;
constexpr size_t QUANT_BATCH_MATMUL_V3_MIN_SHAPE_SIZE = 2;
constexpr const char *OP_NAME = "QuantMatmulActivationQuant";

const char *GetValidOpName(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return OP_NAME;
    }
    const char *nodeName = context->GetNodeName();
    if (nodeName != nullptr && nodeName[0] != '\0') {
        return nodeName;
    }
    return OP_NAME;
}

static ge::graphStatus IsInputTensorNull(gert::InferShapeContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// 暂时不做
static ge::graphStatus InferShape4QuantMatmulActivationQuant(gert::InferShapeContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// 暂时不做
static ge::graphStatus InferDataType4QuantMatmulActivationQuant(gert::InferDataTypeContext *context) 
{
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(QuantMatmulActivationQuant)
    .InferShape(InferShape4QuantMatmulActivationQuant)
    .InferDataType(InferDataType4QuantMatmulActivationQuant);
}
