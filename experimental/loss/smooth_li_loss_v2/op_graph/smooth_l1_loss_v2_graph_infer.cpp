/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace ge;

static constexpr int64_t IDX_PRED = 0;
static constexpr int64_t IDX_TGT  = 1;

static ge::graphStatus InferDataTypeSmoothL1LossV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeSmoothL1LossV2");

    // 获取输入 dtype
    ge::DataType pred_dtype = context->GetInputDataType(IDX_PRED);
    ge::DataType tgt_dtype  = context->GetInputDataType(IDX_TGT);

    // 一般要求 prediction 和 target dtype 相同
    if (pred_dtype != tgt_dtype) {
        OP_LOGE(context->GetNodeName(),
                "Prediction dtype[%d] is not equal to target dtype[%d]",
                pred_dtype, tgt_dtype);
        return GRAPH_FAILED;
    }

    // 输出 dtype 与输入保持一致
    context->SetOutputDataType(0, pred_dtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeSmoothL1LossV2");
    return GRAPH_SUCCESS;
}

IMPL_OP(SmoothL1LossV2).InferDataType(InferDataTypeSmoothL1LossV2);

} // namespace ops
