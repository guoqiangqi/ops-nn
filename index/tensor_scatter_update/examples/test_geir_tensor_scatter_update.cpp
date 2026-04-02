/**
 * Copyright (c) 2020-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <ctime>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

#include "../op_graph/tensor_scatter_update_proto.h"

#define FAILED -1
#define SUCCESS 0

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
} // namespace ge

using ge::AscendString;
using ge::DataType;
using ge::FORMAT_ND;
using ge::Graph;
using ge::Operator;
using ge::Session;
using ge::Shape;
using ge::Status;
using ge::Tensor;
using ge::TensorDesc;
using std::map;
using std::string;
using std::vector;

namespace {
string GetTime() {
  time_t timep;
  time(&timep);
  char tmp[64];
  strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
  return tmp;
}

template <typename T>
Tensor MakeTensor(const vector<int64_t> &shape, DataType dtype, const vector<T> &values) {
  TensorDesc desc(Shape(shape), FORMAT_ND, dtype);
  desc.SetPlacement(ge::kPlacementHost);
  desc.SetFormat(FORMAT_ND);
  const auto *data = reinterpret_cast<const uint8_t *>(values.data());
  return Tensor(desc, data, values.size() * sizeof(T));
}

template <typename T>
void AddDataInput(Graph &graph, vector<Tensor> &inputs, vector<Operator> &input_ops, const string &name, int64_t index,
                  const vector<int64_t> &shape, DataType dtype, const vector<T> &values) {
  auto data = ge::op::Data(name).set_attr_index(index);
  TensorDesc desc(Shape(shape), FORMAT_ND, dtype);
  desc.SetPlacement(ge::kPlacementHost);
  desc.SetFormat(FORMAT_ND);
  data.update_input_desc_x(desc);
  data.update_output_desc_y(desc);
  inputs.emplace_back(MakeTensor(shape, dtype, values));
  graph.AddOp(data);
  input_ops.push_back(data);
}

int BuildGraph(Graph &graph, vector<Tensor> &inputs) {
  vector<Operator> input_ops;
  vector<Operator> output_ops;

  auto op = ge::op::TensorScatterUpdate("tensor_scatter_update");
  const vector<int64_t> x_shape = {3, 5};
  const vector<int64_t> indices_shape = {2, 1};
  const vector<int64_t> updates_shape = {2, 5};

  AddDataInput(graph, inputs, input_ops, "x", 0, x_shape, ge::DT_FLOAT,
               vector<float>{0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f, 13.f, 14.f});
  AddDataInput(graph, inputs, input_ops, "indices", 1, indices_shape, ge::DT_INT64, vector<int64_t>{0, 2});
  AddDataInput(graph, inputs, input_ops, "updates", 2, updates_shape, ge::DT_FLOAT,
               vector<float>{100.f, 101.f, 102.f, 103.f, 104.f, 200.f, 201.f, 202.f, 203.f, 204.f});

  op.set_input_x(input_ops[0]);
  op.set_input_indices(input_ops[1]);
  op.set_input_updates(input_ops[2]);

  TensorDesc y_desc(Shape(x_shape), FORMAT_ND, ge::DT_FLOAT);
  y_desc.SetPlacement(ge::kPlacementHost);
  y_desc.SetFormat(FORMAT_ND);
  op.update_output_desc_y(y_desc);

  output_ops.push_back(op);
  graph.SetInputs(input_ops).SetOutputs(output_ops);
  return SUCCESS;
}
} // namespace

int main() {
  const char *graph_name = "tensor_scatter_update_ge_irrun_test";
  Graph graph(graph_name);
  vector<Tensor> inputs;
  vector<Tensor> outputs;

  std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
  Status ret = ge::GEInitialize(global_options);
  if (ret != ge::GRAPH_SUCCESS) {
    std::cout << GetTime() << " - ERROR - initialize ge failed, ret = " << ret << std::endl;
    return FAILED;
  }

  if (BuildGraph(graph, inputs) != SUCCESS) {
    std::cout << GetTime() << " - ERROR - build graph failed" << std::endl;
    ge::GEFinalize();
    return FAILED;
  }

  std::map<AscendString, AscendString> build_options;
  Session session(build_options);
  const uint32_t graph_id = 0;
  ret = session.AddGraph(graph_id, graph, build_options);
  if (ret != ge::GRAPH_SUCCESS) {
    std::cout << GetTime() << " - ERROR - add graph failed, ret = " << ret << std::endl;
    ge::GEFinalize();
    return FAILED;
  }

  ret = session.RunGraph(graph_id, inputs, outputs);
  if (ret != ge::GRAPH_SUCCESS) {
    std::cout << GetTime() << " - ERROR - run graph failed, ret = " << ret << std::endl;
    ge::GEFinalize();
    return FAILED;
  }

  std::cout << GetTime() << " - INFO - TensorScatterUpdate graph run success, outputs: " << outputs.size()
            << std::endl;
  ge::GEFinalize();
  return SUCCESS;
}
