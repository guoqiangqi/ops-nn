/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <string>
#include <map>
#include <cmath>
#include <ctime>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "nonlinear_fuc_ops.h"
#include "ge_ir_build.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

static string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

static Tensor MakeFloatTensor(const vector<int64_t>& shape, TensorDesc& desc, float fillValue)
{
    desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    size_t n = 1;
    for (auto d : shape)
        n *= static_cast<size_t>(d);
    uint32_t dataLen = n * sizeof(float);
    float* pData = new (std::nothrow) float[n];
    for (size_t i = 0; i < n; ++i)
        pData[i] = fillValue;
    Tensor tensor(desc, reinterpret_cast<uint8_t*>(pData), dataLen);
    delete[] pData;
    return tensor;
}

static bool VerifyOutput(const ge::Tensor& tensor, const vector<int64_t>& expectedShape, float inputValue,
                         float tolerance)
{
    auto outShape = tensor.GetTensorDesc().GetShape();
    if (outShape.GetDimNum() != expectedShape.size())
        return false;
    for (size_t i = 0; i < expectedShape.size(); ++i) {
        if (outShape.GetDim(i) != expectedShape[i])
            return false;
    }
    if (tensor.GetTensorDesc().GetDataType() != DT_FLOAT)
        return false;
    if (tensor.GetData() == nullptr)
        return false;
    const float* data = reinterpret_cast<const float*>(tensor.GetData());
    int64_t n = outShape.GetShapeSize();
    float alpha1 = 1.0f, alpha2 = 1.0f, alpha3 = 1.0f;
    float bound = 87.0f;
    float ratio = inputValue / alpha2;
    if (ratio > bound)
        ratio = bound;
    float expected;
    if (inputValue >= 0.0f) {
        expected = alpha3 * inputValue;
    } else {
        expected = alpha1 * (expf(ratio) - 1.0f);
    }
    for (int64_t i = 0; i < n; ++i) {
        if (std::abs(data[i] - expected) > tolerance)
            return false;
    }
    return true;
}

static int RunScenario(Session* session, uint32_t graphId, const vector<vector<int64_t>>& shapes,
                       const string& scenarioName)
{
    float inputValue = -0.5f;
    float tolerance = 1e-5f;
    int passed = 0;

    printf("Scenario %s, declared shape [-1,-1]\n", scenarioName.c_str());
    for (const auto& s : shapes) {
        printf("Run concrete shape [%ld,%ld]\n", s[0], s[1]);
        TensorDesc desc;
        Tensor tensor = MakeFloatTensor(s, desc, inputValue);
        vector<ge::Tensor> feeds{tensor};
        vector<ge::Tensor> output;
        Status ret = session->RunGraph(graphId, feeds, output);
        if (ret != SUCCESS || output.empty()) {
            printf("Shape, dtype and values FAILED for [%ld,%ld]\n", s[0], s[1]);
            continue;
        }
        if (VerifyOutput(output[0], s, inputValue, tolerance)) {
            printf("Shape, dtype and values PASSED for [%ld,%ld]\n", s[0], s[1]);
            passed++;
        } else {
            printf("Shape, dtype and values FAILED for [%ld,%ld]\n", s[0], s[1]);
        }
    }
    printf("Scenario %s summary: %d/%d passed\n", scenarioName.c_str(), passed, static_cast<int>(shapes.size()));
    return passed == static_cast<int>(shapes.size()) ? SUCCESS : FAILED;
}

static int RunRankScenario(Session* session, uint32_t graphId, const vector<vector<int64_t>>& shapes)
{
    float inputValue = 0.3f;
    float tolerance = 1e-5f;
    int passed = 0;

    printf("Scenario unknown_rank_minus_2, declared shape [-2]\n");
    for (const auto& s : shapes) {
        printf("Run concrete shape [");
        for (size_t i = 0; i < s.size(); ++i) {
            printf("%ld%s", s[i], i + 1 < s.size() ? "," : "");
        }
        printf("]\n");
        TensorDesc desc;
        Tensor tensor = MakeFloatTensor(s, desc, inputValue);
        vector<ge::Tensor> feeds{tensor};
        vector<ge::Tensor> output;
        Status ret = session->RunGraph(graphId, feeds, output);
        if (ret != SUCCESS || output.empty()) {
            printf("Shape, dtype and values FAILED for [");
            for (size_t i = 0; i < s.size(); ++i)
                printf("%ld%s", s[i], i + 1 < s.size() ? "," : "");
            printf("]\n");
            continue;
        }
        if (VerifyOutput(output[0], s, inputValue, tolerance)) {
            printf("Shape, dtype and values PASSED for [");
            for (size_t i = 0; i < s.size(); ++i)
                printf("%ld%s", s[i], i + 1 < s.size() ? "," : "");
            printf("]\n");
            passed++;
        } else {
            printf("Shape, dtype and values FAILED for [");
            for (size_t i = 0; i < s.size(); ++i)
                printf("%ld%s", s[i], i + 1 < s.size() ? "," : "");
            printf("]\n");
        }
    }
    printf("Scenario unknown_rank_minus_2 summary: %d/%d passed\n", passed, static_cast<int>(shapes.size()));
    return passed == static_cast<int>(shapes.size()) ? SUCCESS : FAILED;
}

static Graph BuildDynamicGraph(const string& name, const vector<int64_t>& dynShape)
{
    Graph graph(name.c_str());
    TensorDesc dynDesc(ge::Shape(dynShape), FORMAT_ND, DT_FLOAT);
    dynDesc.SetFormat(FORMAT_ND);
    dynDesc.SetRealDimCnt(dynShape.size());

    auto data_op = op::Data("placeholder_x").set_attr_index(0);
    data_op.update_input_desc_x(dynDesc);
    data_op.update_output_desc_y(dynDesc);

    auto celu_op = op::Celu("celu");
    celu_op.set_input_x(data_op);
    celu_op.set_attr_alpha1(1.0f);
    celu_op.set_attr_alpha2(1.0f);
    celu_op.set_attr_alpha3(1.0f);
    TensorDesc outDesc(ge::Shape(dynShape), FORMAT_ND, DT_FLOAT);
    celu_op.update_output_desc_y(outDesc);

    graph.AddOp(data_op);
    graph.AddOp(celu_op);
    vector<Operator> inputs{data_op};
    vector<Operator> outputs{celu_op};
    graph.SetInputs(inputs).SetOutputs(outputs);
    return graph;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;

    printf("%s - INFO - [XIR]: Start to initialize ge\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "1"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("Initialize ge failed\n");
        return FAILED;
    }

    ge::Session* session = new Session(std::map<AscendString, AscendString>{});
    if (session == nullptr) {
        printf("Create session failed\n");
        GEFinalize();
        return FAILED;
    }

    Graph dimGraph = BuildDynamicGraph("celu_dyn_dim", {-1, -1});
    uint32_t graph_id1 = 0;
    ret = session->AddGraph(graph_id1, dimGraph, std::map<AscendString, AscendString>{});
    if (ret != SUCCESS) {
        printf("AddGraph failed\n");
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("AddGraph success (dynamic shape [-1,-1])\n");

    int dimResult = RunScenario(session, graph_id1, {{4, 2}, {1, 8}, {3, 5}}, "unknown_dim_minus_1");

    Graph rankGraph = BuildDynamicGraph("celu_dyn_rank", {-2});
    uint32_t graph_id2 = 1;
    ret = session->AddGraph(graph_id2, rankGraph, std::map<AscendString, AscendString>{});
    if (ret != SUCCESS) {
        printf("AddGraph2 failed\n");
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("AddGraph2 success (dynamic rank [-2])\n");

    int rankResult = RunRankScenario(session, graph_id2, {{8}, {4, 2}, {2, 3, 4}});

    delete session;
    GEFinalize();

    if (dimResult == SUCCESS && rankResult == SUCCESS) {
        printf("Celu dynamic GEIR verification PASSED (-1 and -2)\n");
        return SUCCESS;
    }
    printf("Celu dynamic GEIR verification FAILED (-1 and -2)\n");
    return FAILED;
}
