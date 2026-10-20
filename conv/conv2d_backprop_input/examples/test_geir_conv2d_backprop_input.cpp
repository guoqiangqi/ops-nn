/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_geir_conv2d_backprop_input.cpp
 * @brief Conv2DBackpropInput GE IR example using an int64 input_size tensor.
 */

#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <cstdint>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

#include "../op_graph/conv2d_backprop_input_proto.h"

namespace {

constexpr int32_t kFailed = -1;
constexpr int32_t kSuccess = 0;

ge::TensorDesc MakeHostTensorDesc(const std::vector<int64_t>& shape, ge::Format format, ge::DataType dtype)
{
    ge::TensorDesc desc(ge::Shape(shape), format, dtype);
    desc.SetRealDimCnt(shape.size());
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(format);
    desc.SetOriginFormat(format);
    return desc;
}

template <typename T>
ge::Tensor MakeHostTensor(const std::vector<int64_t>& shape, ge::Format format, ge::DataType dtype,
                          std::vector<T>& values)
{
    const auto desc = MakeHostTensorDesc(shape, format, dtype);
    return ge::Tensor(desc, reinterpret_cast<std::uint8_t*>(values.data()), values.size() * sizeof(T));
}

int RunGraph(ge::Graph& graph, const std::vector<ge::Tensor>& inputTensors,
             const std::vector<int64_t>& expectedOutputShape)
{
    const std::map<ge::AscendString, ge::AscendString> buildOptions = {};
    ge::Session session(buildOptions);
    const std::map<ge::AscendString, ge::AscendString> graphOptions = {};
    auto ret = session.AddGraph(0, graph, graphOptions);
    if (ret != ge::SUCCESS) {
        std::cerr << "Session::AddGraph failed: " << ret << std::endl;
        return kFailed;
    }

    std::vector<ge::Tensor> outputs;
    ret = session.RunGraph(0, inputTensors, outputs);
    if (ret != ge::SUCCESS || outputs.size() != 1) {
        std::cerr << "Session::RunGraph failed or returned an unexpected output count: " << ret << std::endl;
        return kFailed;
    }

    const auto outputShape = outputs[0].GetTensorDesc().GetShape();
    if (outputShape.GetDimNum() != expectedOutputShape.size()) {
        std::cerr << "Unexpected output rank: " << outputShape.GetDimNum() << std::endl;
        return kFailed;
    }
    for (size_t i = 0; i < expectedOutputShape.size(); ++i) {
        if (outputShape.GetDim(i) != expectedOutputShape[i]) {
            std::cerr << "Unexpected output dimension " << i << ": " << outputShape.GetDim(i) << std::endl;
            return kFailed;
        }
    }

    std::cout << "Conv2DBackpropInput accepted int64 input_size; output shape is [1, 32, 16, 16]." << std::endl;
    return kSuccess;
}

} // namespace

int main()
{
    const std::vector<int64_t> expectedOutputShape = {1, 32, 16, 16};
    const std::vector<int64_t> filterShape = {64, 32, 3, 3};
    const std::vector<int64_t> outBackpropShape = {1, 64, 16, 16};
    std::vector<int64_t> inputSizeValues = expectedOutputShape;
    std::vector<float> filterValues(64 * 32 * 3 * 3, 1.0F);
    std::vector<float> outBackpropValues(1 * 64 * 16 * 16, 1.0F);

    ge::Graph graph("test_geir_conv2d_backprop_input_int64");
    std::vector<ge::Operator> graphInputs;
    std::vector<ge::Tensor> inputTensors;

    auto inputSizeData = ge::op::Data("input_size").set_attr_index(0);
    const std::vector<int64_t> inputSizeTensorShape = {static_cast<int64_t>(inputSizeValues.size())};
    const auto inputSizeDesc = MakeHostTensorDesc(inputSizeTensorShape, ge::FORMAT_ND, ge::DT_INT64);
    inputTensors.emplace_back(inputSizeDesc, reinterpret_cast<std::uint8_t*>(inputSizeValues.data()),
                              inputSizeValues.size() * sizeof(int64_t));
    graph.AddOp(inputSizeData);
    graphInputs.push_back(inputSizeData);

    auto filterData = ge::op::Data("filter").set_attr_index(1);
    const auto filterDesc = MakeHostTensorDesc(filterShape, ge::FORMAT_NCHW, ge::DT_FLOAT);
    inputTensors.push_back(MakeHostTensor(filterShape, ge::FORMAT_NCHW, ge::DT_FLOAT, filterValues));
    graph.AddOp(filterData);
    graphInputs.push_back(filterData);

    auto outBackpropData = ge::op::Data("out_backprop").set_attr_index(2);
    const auto outBackpropDesc = MakeHostTensorDesc(outBackpropShape, ge::FORMAT_NCHW, ge::DT_FLOAT);
    inputTensors.push_back(MakeHostTensor(outBackpropShape, ge::FORMAT_NCHW, ge::DT_FLOAT, outBackpropValues));
    graph.AddOp(outBackpropData);
    graphInputs.push_back(outBackpropData);

    auto conv2dBackpropInput = ge::op::Conv2DBackpropInput("conv2d_backprop_input");
    conv2dBackpropInput.set_input_input_size(inputSizeData);
    conv2dBackpropInput.update_input_desc_input_size(inputSizeDesc);
    conv2dBackpropInput.set_input_filter(filterData);
    conv2dBackpropInput.update_input_desc_filter(filterDesc);
    conv2dBackpropInput.set_input_out_backprop(outBackpropData);
    conv2dBackpropInput.update_input_desc_out_backprop(outBackpropDesc);
    conv2dBackpropInput.set_attr_strides({1, 1, 1, 1});
    conv2dBackpropInput.set_attr_pads({1, 1, 1, 1});
    conv2dBackpropInput.set_attr_dilations({1, 1, 1, 1});
    conv2dBackpropInput.set_attr_groups(1);
    conv2dBackpropInput.set_attr_data_format("NCHW");
    graph.AddOp(conv2dBackpropInput);

    std::vector<ge::Operator> graphOutputs = {conv2dBackpropInput};
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    const std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"},
                                                                        {"ge.graphRunMode", "1"}};
    auto ret = ge::GEInitialize(globalOptions);
    if (ret != ge::SUCCESS) {
        std::cerr << "GEInitialize failed: " << ret << std::endl;
        return kFailed;
    }

    const auto runStatus = RunGraph(graph, inputTensors, expectedOutputShape);
    ret = ge::GEFinalize();
    return runStatus == kSuccess && ret == ge::SUCCESS ? kSuccess : kFailed;
}
