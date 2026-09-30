/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// test_geir for LinearIndexV2 (GEIR verify; dynamic input list + stride/value_size + output index).
#include <ctime>
#include <iostream>
#include <map>
#include <new>
#include <string>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

#include "../op_graph/linear_index_v2_proto.h"

using namespace ge;
using std::map;
using std::string;
using std::vector;

static string GetTime()
{
    time_t t;
    time(&t);
    char b[64];
    strftime(b, sizeof(b), "%Y-%m-%d %H:%M:%S,000", localtime(&t));
    return b;
}

static Operator MkData(const string& name, int idx, vector<int64_t> shape, vector<int32_t> hostData,
                       vector<Tensor>& input)
{
    auto d = op::Data(name.c_str()).set_attr_index(idx);
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, DT_INT32);
    Tensor t(desc, reinterpret_cast<uint8_t*>(hostData.data()), hostData.size() * sizeof(int32_t));
    input.push_back(t);
    d.update_input_desc_x(desc);
    d.update_output_desc_y(desc);
    return d;
}

static int CreateGraph(vector<Tensor>& input, vector<Operator>& inputs, vector<Operator>& outputs, Graph& graph)
{
    auto op1 = op::LinearIndexV2("linearIndexV2");
    const int N = 2;
    vector<int64_t> tShape = {4};
    int idx = 0;
    // 动态输入indices_list
    op1.create_dynamic_input_indices_list(N);
    vector<vector<int32_t>> indicesData = {{1, 12, 5, 25}, {0, 3, 10, 7}};
    for (int i = 0; i < N; ++i) {
        auto d = MkData("indices_" + std::to_string(i), idx++, tShape, indicesData[i], input);
        graph.AddOp(d);
        inputs.push_back(d);
        op1.set_dynamic_input_indices_list(i, d);
    }
    // stride: 每个tensor一个元素
    auto dStride = MkData("stride", idx++, {N}, {1, 1}, input);
    graph.AddOp(dStride);
    inputs.push_back(dStride);
    op1.set_input_stride(dStride);
    // value_size: 每个tensor一个元素
    auto dValueSize = MkData("value_size", idx++, {N}, {10, 10}, input);
    graph.AddOp(dValueSize);
    inputs.push_back(dValueSize);
    op1.set_input_value_size(dValueSize);
    // 输出
    TensorDesc outDesc(ge::Shape(tShape), FORMAT_ND, DT_INT32);
    op1.update_output_desc_index(outDesc);
    outputs.push_back(op1);
    return SUCCESS;
}

int main()
{
    Graph graph("tc_ge_irrun_linear_index_v2");
    vector<ge::Tensor> input;
    map<AscendString, AscendString> go = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(go) != SUCCESS) {
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());
    vector<Operator> inputs{}, outputs{};
    if (CreateGraph(input, inputs, outputs, graph) != SUCCESS) {
        GEFinalize();
        return FAILED;
    }
    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }
    map<AscendString, AscendString> opts = {};
    Session* session = new (std::nothrow) Session(opts);
    if (session == nullptr) {
        GEFinalize();
        return FAILED;
    }
    uint32_t gid = 0;
    session->AddGraph(gid, graph, opts);
    vector<ge::Tensor> output;
    if (session->RunGraph(gid, input, output) != SUCCESS) {
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());
    delete session;
    ge::GEFinalize();
    return SUCCESS;
}
