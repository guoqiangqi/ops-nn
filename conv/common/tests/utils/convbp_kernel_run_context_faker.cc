/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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
#include <utils/op_desc_utils.h>
#include <utils/graph_utils.h>
#include "convbp_kernel_run_context_faker.h"
#include "compute_graph.h"
#include "lowering/bg_kernel_context_extend.h"
#include "runtime/tiling_context.h"

namespace testConvBp {
KernelRunContextHolder BuildKernelRunContext(size_t input_num, size_t output_num) {
  return KernelRunContextFaker().KernelIONum(input_num, output_num).Build();
}

KernelRunContextFaker &KernelRunContextFaker::SetOpType(const std::string op_type) {
  optype_ = op_type;
  return *this;
}

KernelRunContextFaker &KernelRunContextFaker::KernelIONum(size_t input_num, size_t output_num) {
  kernel_input_num_ = input_num;
  kernel_output_num_ = output_num;
  return *this;
}
KernelRunContextFaker &KernelRunContextFaker::NodeIoNum(size_t input_num, size_t output_num) {
  node_input_num_ = input_num;
  node_output_num_ = output_num;
  node_input_tds_.resize(input_num);
  node_output_tds_.resize(output_num);
  return *this;
}
KernelRunContextFaker &KernelRunContextFaker::IrInputNum(size_t input_num) {
  ir_instance_num_ = std::vector<uint32_t>(input_num, 1);
  return *this;
}
KernelRunContextFaker &KernelRunContextFaker::IrInstanceNum(std::vector<uint32_t> instance_num) {
  ir_instance_num_ = std::move(instance_num);
  return *this;
}
ge::NodePtr KernelRunContextFaker::FakeNode() {
  auto op_desc = std::make_shared<ge::OpDesc>(optype_.c_str(), optype_.c_str());
  size_t input_index = 0;
  for (size_t ir_index = 0; ir_index < ir_instance_num_.size(); ++ir_index) {
    auto ir_ins_num = ir_instance_num_[ir_index];
    auto prefix = "x_" + std::to_string(ir_index) + "_";
    op_desc->AppendIrInput(prefix, ge::kIrInputDynamic);
    for (size_t i = 0; i < ir_ins_num; ++i, ++input_index) {
      auto td = ge::GeTensorDesc();
      if (node_input_tds_.size() > input_index) {
        td.SetOriginFormat(node_input_tds_[input_index].GetOriginFormat());
        td.SetFormat(node_input_tds_[input_index].GetStorageFormat());
        td.SetDataType(node_input_tds_[input_index].GetDataType());
        td.SetOriginDataType(node_input_tds_[input_index].GetDataType());
      }
      op_desc->AddInputDesc(prefix + std::to_string(i), td);
    }
  }
  for (size_t i = 0; i < node_output_num_; ++i) {
    auto td = ge::GeTensorDesc();
    if (node_output_tds_.size() > i) {
      td.SetOriginFormat(node_output_tds_[i].GetOriginFormat());
      td.SetFormat(node_output_tds_[i].GetStorageFormat());
      td.SetDataType(node_output_tds_[i].GetDataType());
      td.SetOriginDataType(node_output_tds_[i].GetDataType());
    }
    op_desc->AddOutputDesc("y" + std::to_string(i), td);
  }
  for (const auto &attr : attrs_) {
    op_desc->AppendIrAttrName(attr.first);
    op_desc->SetAttr(attr.first, attr.second);
  }
  graph_ = std::make_shared<ge::ComputeGraph>("tmp");
  auto fake_node = graph_->AddNode(op_desc);
  for (size_t i = 0UL; i < op_desc->GetAllInputsSize(); ++i) {
    auto op_data = ge::OpDescBuilder(std::to_string(i), "Data").AddInput("x").AddOutput("y").Build();
    auto data_node = graph_->AddNode(op_data);
    ge::GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), fake_node->GetInDataAnchor(i));
  }
  return fake_node;
}
KernelRunContextHolder KernelRunContextFaker::Build() {
  KernelRunContextHolder holder;
  holder.kernel_input_num = kernel_input_num_;
  holder.kernel_output_num = kernel_output_num_;
  size_t size = sizeof(KernelRunContext) + sizeof(AsyncAnyValue *) * (kernel_input_num_ + kernel_output_num_);
  holder.context_holder = std::unique_ptr<uint8_t[]>(new uint8_t[size]);
  memset(holder.context_holder.get(), 0xff, size);
  holder.value_holder.resize(kernel_input_num_ + kernel_output_num_);

  holder.compute_node_extend_holder = gert::bg::CreateComputeNodeInfo(FakeNode(), holder.buffer_pool);
  if (holder.compute_node_extend_holder) {
    auto compute_node_info = reinterpret_cast<gert::ComputeNodeInfo *>(holder.compute_node_extend_holder.get());
    compute_node_info->SetNodeName(
        holder.buffer_pool.GetBufById(reinterpret_cast<size_t>(compute_node_info->GetNodeName())));
    compute_node_info->SetNodeType(
        holder.buffer_pool.GetBufById(reinterpret_cast<size_t>(compute_node_info->GetNodeType())));
  }

  holder.context = reinterpret_cast<KernelRunContext *>(holder.context_holder.get());
  holder.context->input_size = kernel_input_num_;
  holder.context->output_size = kernel_output_num_;
  holder.context->compute_node_info = holder.compute_node_extend_holder ? holder.compute_node_extend_holder.get() : nullptr;
  holder.context->output_start = &(holder.context->values[holder.context->input_size]);

  for (size_t i = 0; i < kernel_input_num_ + kernel_output_num_; ++i) {
    holder.context->values[i] = &holder.value_holder[i];
  }

  if (inputs_.size() == kernel_input_num_) {
    for (size_t i = 0; i < inputs_.size(); ++i) {
      holder.value_holder[i].data.pointer = inputs_[i];
    }
  }
  if (outputs_.size() == kernel_output_num_) {
    for (size_t i = 0; i < outputs_.size(); ++i) {
      holder.value_holder[i + kernel_input_num_].data.pointer = outputs_[i];
    }
  }
  return holder;
}
KernelRunContextFaker &KernelRunContextFaker::NodeInputTd(int32_t index, ge::DataType dt, ge::Format origin_format,
                                                          ge::Format storage_format) {
  node_input_tds_[index].SetDataType(dt);
  node_input_tds_[index].SetOriginFormat(origin_format);
  node_input_tds_[index].SetStorageFormat(storage_format);
  return *this;
}
KernelRunContextFaker &KernelRunContextFaker::NodeOutputTd(int32_t index, ge::DataType dt, ge::Format origin_format,
                                                           ge::Format storage_format) {
  node_output_tds_[index].SetDataType(dt);
  node_output_tds_[index].SetOriginFormat(origin_format);
  node_output_tds_[index].SetStorageFormat(storage_format);
  return *this;
}
KernelRunContextFaker &KernelRunContextFaker::Inputs(std::vector<void *> inputs) {
  inputs_ = std::move(inputs);
  return *this;
}
KernelRunContextFaker &KernelRunContextFaker::Outputs(std::vector<void *> outputs) {
  outputs_ = std::move(outputs);
  return *this;
}
KernelRunContextFaker &
KernelRunContextFaker::NodeAttrs(std::vector<std::pair<std::string, ge::AnyValue>> keys_to_value) {
  attrs_ = std::move(keys_to_value);
  return *this;
}
InferShapeContextFaker &InferShapeContextFaker::NodeIoNum(size_t input_num, size_t output_num) {
  base_faker_.KernelIONum(input_num + kInputsAppendEnd, output_num);
  base_faker_.NodeIoNum(input_num, output_num);
  return *this;
}
InferShapeContextFaker &InferShapeContextFaker::InputShapes(std::vector<void *> input_shapes) {
  std::vector<void *> inputs(std::move(input_shapes));
  inputs.push_back(nullptr);  // infershape func
  base_faker_.Inputs(std::move(inputs));
  return *this;
}
InferShapeContextFaker &InferShapeContextFaker::OutputShapes(std::vector<void *> output_shapes) {
  base_faker_.Outputs(std::move(output_shapes));
  return *this;
}
KernelRunContextHolder InferShapeContextFaker::Build() {
  return base_faker_.Build();
}

ExeResGenerationContextFaker &ExeResGenerationContextFaker::NodeIoNum(size_t input_num, size_t output_num) {
  base_faker_.KernelIONum(input_num + kInputsAppendEnd, output_num);
  base_faker_.NodeIoNum(input_num, output_num);
  return *this;
}
ExeResGenerationContextFaker &ExeResGenerationContextFaker::InputShapes(std::vector<void *> input_shapes) {
  std::vector<void *> inputs(std::move(input_shapes));
  inputs_ = inputs;
  base_faker_.Inputs(std::move(inputs));
  return *this;
}
ExeResGenerationContextFaker &ExeResGenerationContextFaker::OutputShapes(std::vector<void *> output_shapes) {
  outputs_ = output_shapes;
  base_faker_.Outputs(std::move(output_shapes));
  return *this;
}
KernelRunContextHolder ExeResGenerationContextFaker::Build() {
  auto context_holder = base_faker_.Build();
  return context_holder;
}

InferShapeRangeContextFaker &InferShapeRangeContextFaker::NodeIoNum(size_t input_num, size_t output_num) {
  base_faker_.KernelIONum(input_num + kInputsAppendEnd, output_num);
  base_faker_.NodeIoNum(input_num, output_num);
  return *this;
}
InferShapeRangeContextFaker &InferShapeRangeContextFaker::InputShapeRanges(std::vector<void *> input_shape_ranges) {
  std::vector<void *> inputs(std::move(input_shape_ranges));
  inputs.push_back(nullptr);  // infershaperange func
  base_faker_.Inputs(std::move(inputs));
  return *this;
}
InferShapeRangeContextFaker &InferShapeRangeContextFaker::OutputShapeRanges(std::vector<void *> output_shape_ranges) {
  base_faker_.Outputs(std::move(output_shape_ranges));
  return *this;
}
KernelRunContextHolder InferShapeRangeContextFaker::Build() {
    return base_faker_.Build();
}
InferDataTypeContextFaker &InferDataTypeContextFaker::NodeIoNum(size_t input_num, size_t output_num) {
  base_faker_.KernelIONum(input_num + kInputsAppendEnd, output_num);
  base_faker_.NodeIoNum(input_num, output_num);
  return *this;
}
InferDataTypeContextFaker &InferDataTypeContextFaker::InputDataTypes(std::vector<void *> input_datatypes) {
  std::vector<void *> inputs(std::move(input_datatypes));
  inputs_ = inputs;
  base_faker_.Inputs(std::move(inputs));
  return *this;
}
InferDataTypeContextFaker &InferDataTypeContextFaker::OutputDataTypes(std::vector<void *> output_datatypes) {
  outputs_ = output_datatypes;
  base_faker_.Outputs(std::move(output_datatypes));
  return *this;
}
KernelRunContextHolder InferDataTypeContextFaker::Build() {
  auto context_holder =  base_faker_.Build();
  auto origin_context = context_holder.GetContext<gert::KernelContext>();
  for (size_t i = 0U; i < inputs_.size(); ++i) {
    memcpy_s(origin_context->MutableInputPointer<void *>(i), sizeof(void *), inputs_[i], sizeof(ge::DataType));
  }
  for (size_t i = 0U; i < outputs_.size(); ++i) {
    memcpy_s(origin_context->GetOutputPointer<void *>(i), sizeof(void *), outputs_[i], sizeof(ge::DataType));
  }
  return context_holder;
}
TilingContextFaker &TilingContextFaker::NodeIoNum(size_t input_num, size_t output_num) {
  base_faker_.KernelIONum(input_num + output_num + kInputsAppendEnd, gert::TilingContext::kOutputNum);
  base_faker_.NodeIoNum(input_num, output_num);
  return *this;
}
TilingContextFaker &TilingContextFaker::InputShapes(std::vector<void *> input_shapes) {
  input_shapes_ = std::move(input_shapes);
  UpdateInputs();
  return *this;
}
TilingContextFaker &TilingContextFaker::OutputShapes(std::vector<void *> output_shapes) {
  output_shapes_ = std::move(output_shapes);
  UpdateInputs();
  return *this;
}
TilingContextFaker &TilingContextFaker::CompileInfo(void *compile_info) {
  compile_info_ = compile_info;
  UpdateInputs();
  return *this;
}
TilingContextFaker &TilingContextFaker::PlatformInfo(void *platform_info) {
  platform_info_ = platform_info;
  UpdateInputs();
  return *this;
}
TilingContextFaker &TilingContextFaker::DeterministicInfo(void *deterministic_info) {
  deterministic_info_ = deterministic_info;
  UpdateInputs();
  return *this;
}
TilingContextFaker &TilingContextFaker::TilingData(void *tiling_data) {
  outputs_[gert::TilingContext::kOutputTilingData] = tiling_data;
  base_faker_.Outputs(outputs_);
  return *this;
}
TilingContextFaker &TilingContextFaker::Workspace(gert::ContinuousVector *workspace) {
  outputs_[gert::TilingContext::kOutputWorkspace] = workspace;
  base_faker_.Outputs(outputs_);
  return *this;
}
TilingContextFaker &TilingContextFaker::ConstInput(std::vector<std::pair<size_t,
                                                   std::unique_ptr<uint8_t[]>>>& const_tensors) {
  std::vector<void *> inputs;
  for (const auto input_shape : input_shapes_) {
    inputs.push_back(input_shape);
  }
  for (size_t i = 0; i < const_tensors.size(); i++) {
    inputs[const_tensors[i].first] = const_tensors[i].second.get();
  }
  for (const auto output_shape : output_shapes_) {
    inputs.push_back(output_shape);
  }
  inputs.push_back(compile_info_);  // kInputsCompileInfo
  inputs.push_back(platform_info_);
  inputs.push_back(nullptr);        // kInputsTilingFunc
  inputs.push_back(deterministic_info_); // kInputsDeterministic
  base_faker_.Inputs(std::move(inputs));
  return *this;
}
KernelRunContextHolder TilingContextFaker::Build() {
  return base_faker_.Build();
}
void TilingContextFaker::UpdateInputs() {
  std::vector<void *> inputs;
  for (const auto input_shape : input_shapes_) {
    inputs.push_back(input_shape);
  }
  for (const auto output_shape : output_shapes_) {
    inputs.push_back(output_shape);
  }
  inputs.push_back(compile_info_);  // kInputsCompileInfo
  inputs.push_back(platform_info_);
  inputs.push_back(nullptr);        // kInputsTilingFunc
  inputs.push_back(deterministic_info_);  // kInputsDeterministic
  base_faker_.Inputs(std::move(inputs));
}
}  // namespace gert
