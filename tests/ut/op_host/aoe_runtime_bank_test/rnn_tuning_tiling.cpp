/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "rnn_tuning_tiling.h"
#include "kb_common.h"
#include "kb_log.h"
namespace tuningtiling {
static bool TilingForDynRNNWithAscendC(const gert::TilingContext* context, std::shared_ptr<void>& input_args, size_t& size) {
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
DECLARE_STRUCT_RELATE_WITH_OP_V2(DynamicRNN, DynamicRnnInputArgsV2, timeStep, batchSize, inputSize, hiddenSize, biasFlag,
                              xType, wType, bType, xformat, wformat, bformat);

REGISTER_TUNING_TILING_CLASS(DynamicRNN, DynamicRnnTunnerTiling);
REGISTER_TUNING_TILING_CLASS(MatMulTunnerTiling, MatMulTunnerTiling);
} // namespace tuningtiling
