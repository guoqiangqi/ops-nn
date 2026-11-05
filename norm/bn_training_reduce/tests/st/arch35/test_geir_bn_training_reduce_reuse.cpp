/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ge_api.h"
#include "graph.h"
#include "ops_proto_nn.h"
#include "tensor.h"

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
}

namespace {
void Check(uint32_t status, const char* operation)
{
    if (status != ge::SUCCESS) {
        std::printf("%s failed: %u\n", operation, status);
        throw std::runtime_error(operation);
    }
}

ge::Tensor MakeInput(const std::vector<int64_t>& shape, ge::Format format)
{
    const size_t channelAxis = format == ge::FORMAT_NHWC ? shape.size() - 1 : 1;
    int64_t size = 1;
    int64_t channelStride = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        size *= shape[i];
        if (i > channelAxis) {
            channelStride *= shape[i];
        }
    }
    // Integer channel constants make both expected reductions exact.
    std::vector<float> values(size);
    for (int64_t i = 0; i < size; ++i) {
        values[i] = static_cast<float>((i / channelStride) % shape[channelAxis] + 1);
    }
    ge::TensorDesc desc(ge::Shape(shape), format, ge::DT_FLOAT);
    desc.SetOriginFormat(format);
    desc.SetOriginShape(ge::Shape(shape));
    desc.SetRealDimCnt(shape.size());
    desc.SetPlacement(ge::kPlacementHost);
    ge::Tensor tensor;
    Check(tensor.SetTensorDesc(desc), "SetTensorDesc");
    Check(tensor.SetData(reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float)), "SetData");
    return tensor;
}

void CheckOutputs(const std::vector<ge::Tensor>& outputs, const std::vector<int64_t>& shape, ge::Format format)
{
    const size_t channelAxis = format == ge::FORMAT_NHWC ? shape.size() - 1 : 1;
    const int64_t channels = shape[channelAxis];
    int64_t reduceSize = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != channelAxis) {
            reduceSize *= shape[i];
        }
    }
    if (outputs.size() != 2) {
        throw std::runtime_error("output count");
    }
    for (size_t output = 0; output < 2; ++output) {
        const auto desc = outputs[output].GetTensorDesc();
        if (desc.GetShape().GetDims() != std::vector<int64_t>{channels} || desc.GetDataType() != ge::DT_FLOAT ||
            outputs[output].GetSize() != static_cast<size_t>(channels) * sizeof(float)) {
            throw std::runtime_error("output descriptor");
        }
        for (int64_t c = 0; c < channels; ++c) {
            float actual = 0;
            std::memcpy(&actual, outputs[output].GetData() + c * sizeof(float), sizeof(float));
            const float expected = static_cast<float>(reduceSize * (c + 1) * (output == 0 ? 1 : c + 1));
            if (actual != expected) {
                std::printf("output %zu channel %ld: actual=%g expected=%g\n", output, c, actual, expected);
                throw std::runtime_error("output value");
            }
        }
    }
}

void RunSequence(uint32_t graphId, const char* name, ge::Format format, const std::vector<int64_t>& symbolicShape,
                 const std::vector<std::vector<int64_t>>& shapes)
{
    const std::map<ge::AscendString, ge::AscendString> options;
    ge::Session session(options);
    ge::Graph graph(name);
    auto data = ge::op::Data("x").set_attr_index(0);
    auto reduce = ge::op::BNTrainingReduce("reduce");
    reduce.set_input_x(data);
    ge::TensorDesc inputDesc(ge::Shape(symbolicShape), format, ge::DT_FLOAT);
    inputDesc.SetOriginFormat(format);
    inputDesc.SetOriginShape(ge::Shape(symbolicShape));
    const ge::TensorDesc outputDesc(ge::Shape(std::vector<int64_t>{-1}), format, ge::DT_FLOAT);
    Check(data.update_input_desc_x(inputDesc), "Data input descriptor");
    Check(data.update_output_desc_y(inputDesc), "Data output descriptor");
    Check(reduce.update_input_desc_x(inputDesc), "Reduce input descriptor");
    Check(reduce.update_output_desc_sum(outputDesc), "sum descriptor");
    Check(reduce.update_output_desc_square_sum(outputDesc), "square_sum descriptor");
    Check(graph.AddOp(data), "AddOp Data");
    Check(graph.AddOp(reduce), "AddOp Reduce");
    graph.SetInputs(std::vector<ge::Operator>{data});
    graph.SetOutputs(std::vector<std::pair<ge::Operator, std::vector<size_t>>>{{reduce, {0U, 1U}}});
    Check(session.AddGraph(graphId, graph, options), "AddGraph");
    // AddGraph once: every shape below reuses the same Session and graph ID.
    for (size_t i = 0; i < shapes.size(); ++i) {
        std::vector<ge::Tensor> outputs;
        Check(session.RunGraph(graphId, {MakeInput(shapes[i], format)}, outputs), "RunGraph");
        CheckOutputs(outputs, shapes[i], format);
        std::printf("PASS %s iteration=%zu channels=%ld\n", name, i,
                    shapes[i][format == ge::FORMAT_NHWC ? shapes[i].size() - 1 : 1]);
    }
    Check(session.RemoveGraph(graphId), "RemoveGraph");
}
} // namespace

int main()
{
    const std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        return 1;
    }
    int result = 0;
    try {
        RunSequence(0, "nchw_dynamic_shape", ge::FORMAT_NCHW, {-1, -1, -1, -1},
                    {{1, 3, 4, 4}, {2, 5, 7, 5}, {0, 5, 3, 4}, {2, 0, 3, 4}, {1, 3, 4, 4}});
        RunSequence(1, "nhwc_dynamic_shape", ge::FORMAT_NHWC, {-1, -1, -1, -1},
                    {{1, 3, 8, 5}, {0, 0, 0, 64}, {1, 3, 8, 5}});
        RunSequence(2, "ncdhw_dynamic_shape", ge::FORMAT_NCDHW, {-1, -1, -1, -1, -1},
                    {{1, 3, 2, 3, 4}, {2, 5, 1, 2, 3}, {1, 3, 2, 3, 4}});
        RunSequence(3, "nchw_dynamic_rank", ge::FORMAT_NCHW, {-2}, {{2, 3}, {2, 4, 5}, {1, 5, 2, 3}, {2, 3}});
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        result = 1;
    }
    if (ge::GEFinalize() != ge::SUCCESS) {
        result = 1;
    }
    return result;
}
