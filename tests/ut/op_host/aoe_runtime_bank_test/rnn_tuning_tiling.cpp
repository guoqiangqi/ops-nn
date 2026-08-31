/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rnn_tuning_tiling.h"
#include "kb_common.h"
#include "kb_log.h"
namespace tuningtiling {
static bool TilingForDynRNNWithAscendC(const gert::TilingContext* context, std::shared_ptr<void>& input_args,
                                       size_t& size)
{
    RTKB_CHECK(context == nullptr, CANNKB_LOGE("Input is nullptr."), return false);
    std::shared_ptr<DynamicRnnInputArgsV2> rnn_input = RuntimeKb::MakeShared<DynamicRnnInputArgsV2>();
    RTKB_CHECK(rnn_input == nullptr, CANNKB_LOGE("rnn_input is nullptr."), return false);
    auto x_tensor = context->GetInputDesc(0);
    RTKB_CHECK(x_tensor == nullptr, CANNKB_LOGE("Tensor is nullptr."), return false);
    auto x_shape = context->GetInputShape(0)->GetStorageShape();
    auto x_data_type = x_tensor->GetDataType();
    auto x_format = x_tensor->GetFormat();
    auto weight_tensor = context->GetInputDesc(1);
    RTKB_CHECK(weight_tensor == nullptr, CANNKB_LOGE("Tensor is nullptr."), return false);
    auto weight_shape = context->GetInputShape(1)->GetStorageShape();
    auto w_data_type = weight_tensor->GetDataType();
    auto w_format = weight_tensor->GetFormat();
    auto bias_tensor = context->GetInputDesc(2);
    RTKB_CHECK(bias_tensor == nullptr, CANNKB_LOGE("Tensor is nullptr."), return false);
    auto b_data_type = bias_tensor->GetDataType();
    auto b_format = bias_tensor->GetFormat();
    bool bias_flag = bias_tensor != nullptr;
    int64_t time_step = x_shape.GetDim(0);
    int64_t batch_size = x_shape.GetDim(1);
    int64_t input_size = x_shape.GetDim(2);
    int64_t hidden_size = weight_shape.GetDim(0) - input_size;
    rnn_input->timeStep = time_step;
    rnn_input->batchSize = batch_size;
    rnn_input->inputSize = input_size;
    rnn_input->hiddenSize = hidden_size;
    rnn_input->biasFlag = bias_flag;
    rnn_input->xType = x_data_type;
    rnn_input->wType = w_data_type;
    rnn_input->bType = b_data_type;
    rnn_input->xformat = x_format.GetOriginFormat();
    rnn_input->wformat = (w_format.GetOriginFormat());
    rnn_input->bformat = (b_format.GetOriginFormat());
    input_args = rnn_input;
    size = sizeof(DynamicRnnInputArgsV2);
    return true;
}
REGISTER_OP_BANK_KEY_CONVERT_FUN_V2(DynamicRNN, TilingForDynRNNWithAscendC);
DECLARE_STRUCT_RELATE_WITH_OP_V2(DynamicRNN, DynamicRnnInputArgsV2, timeStep, batchSize, inputSize, hiddenSize,
                                 biasFlag, xType, wType, bType, xformat, wformat, bformat);

REGISTER_TUNING_TILING_CLASS(DynamicRNN, DynamicRnnTunnerTiling);
REGISTER_TUNING_TILING_CLASS(MatMulTunnerTiling, MatMulTunnerTiling);
} // namespace tuningtiling
