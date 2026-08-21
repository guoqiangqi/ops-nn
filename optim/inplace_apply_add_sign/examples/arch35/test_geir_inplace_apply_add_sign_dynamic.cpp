/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_geir_inplace_apply_add_sign_dynamic.cpp
 * \brief Dynamic GEIR test for InplaceApplyAddSign: -1 (unknown dim) and -2 (unknown rank)
 */
#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include "assert.h"
#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"
#include "../../op_graph/inplace_apply_add_sign_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return string(tmp);
}

uint32_t GetDataTypeSize(DataType dt)
{
    if (dt == ge::DT_FLOAT) return 4;
    if (dt == ge::DT_FLOAT16) return 2;
    if (dt == ge::DT_BF16) return 2;
    return 4;
}

int32_t GenDataF32(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& desc, float value)
{
    desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); i++) {
        if (shapes[i] <= 0) { size = 0; break; }
        size *= shapes[i];
    }
    if (size == 0) size = 1;
    uint32_t data_len = size * 4;
    float* pData = new (std::nothrow) float[size];
    for (size_t i = 0; i < size; ++i) pData[i] = value;
    input_tensor = Tensor(desc, (uint8_t*)pData, data_len);
    return SUCCESS;
}

bool ValidateOutput(const vector<ge::Tensor>& output, const vector<int64_t>& expectedShape,
                    DataType expectedDtype, float expectedVarOut, float expectedMOut)
{
    if (output.size() < 2) {
        printf("ERROR: output count < 2\n");
        return false;
    }
    for (int i = 0; i < 2; i++) {
        DataType dt = output[i].GetTensorDesc().GetDataType();
        if (dt != expectedDtype) {
            printf("ERROR: output[%d] dtype %d != expected %d\n", i, dt, expectedDtype);
            return false;
        }
        auto shape = output[i].GetTensorDesc().GetShape();
        auto dims = shape.GetDims();
        if (dims.size() != expectedShape.size()) {
            printf("ERROR: output[%d] rank %zu != expected %zu\n", i, dims.size(), expectedShape.size());
            return false;
        }
        for (size_t j = 0; j < dims.size(); j++) {
            if (dims[j] != expectedShape[j]) {
                printf("ERROR: output[%d] dim[%zu] %ld != expected %ld\n", i, j, dims[j], expectedShape[j]);
                return false;
            }
        }
    }
    int64_t elemCount = output[0].GetTensorDesc().GetShape().GetShapeSize();
    float* varData = (float*)output[0].GetData();
    float* mData = (float*)output[1].GetData();
    for (int64_t j = 0; j < elemCount; j++) {
        if (varData[j] != expectedVarOut) {
            printf("ERROR: var_out[%ld]=%f != expected %f\n", j, varData[j], expectedVarOut);
            return false;
        }
        if (mData[j] != expectedMOut) {
            printf("ERROR: m_out[%ld]=%f != expected %f\n", j, mData[j], expectedMOut);
            return false;
        }
    }
    return true;
}

vector<ge::Tensor> BuildInputTensors(DataType dtype, const vector<int64_t>& tensorShape)
{
    vector<ge::Tensor> inputs;
    vector<int64_t> scalarShape = {1};
    float tensorVal = 2.0f;
    float scalarVal = 2.0f;
    const char* names[] = {"var", "m", "lr", "alpha", "sign_decay", "beta", "grad"};
    const vector<int64_t>* shapes[] = {&tensorShape, &tensorShape, &scalarShape, &scalarShape,
                                        &scalarShape, &scalarShape, &tensorShape};
    float vals[] = {tensorVal, tensorVal, scalarVal, scalarVal, scalarVal, scalarVal, tensorVal};

    for (int i = 0; i < 7; i++) {
        TensorDesc desc = TensorDesc(ge::Shape(*shapes[i]), FORMAT_ND, dtype);
        desc.SetPlacement(ge::kPlacementHost);
        desc.SetFormat(FORMAT_ND);
        Tensor t;
        GenDataF32(*shapes[i], t, desc, vals[i]);
        inputs.push_back(t);
    }
    return inputs;
}

int CreateDynamicGraph(DataType dtype, const vector<int64_t>& declaredShape, Graph& graph,
                       vector<Operator>& graphInputs, vector<Operator>& graphOutputs)
{
    auto applyAddSign1 = op::InplaceApplyAddSign("applyAddSign1");

    for (int i = 0; i < 7; i++) {
        const char* names[] = {"var", "m", "lr", "alpha", "sign_decay", "beta", "grad"};
        vector<int64_t> shape;
        if (i == 2 || i == 3 || i == 4 || i == 5) {
            shape = {1};
        } else {
            shape = declaredShape;
        }
        auto data = op::Data("placeholder" + std::to_string(i)).set_attr_index(0);
        TensorDesc desc = TensorDesc(ge::Shape(shape), FORMAT_ND, dtype);
        desc.SetPlacement(ge::kPlacementHost);
        desc.SetFormat(FORMAT_ND);
        data.update_input_desc_x(desc);
        data.update_output_desc_y(desc);
        graph.AddOp(data);
        if (i == 0) applyAddSign1.set_input_var(data);
        else if (i == 1) applyAddSign1.set_input_m(data);
        else if (i == 2) applyAddSign1.set_input_lr(data);
        else if (i == 3) applyAddSign1.set_input_alpha(data);
        else if (i == 4) applyAddSign1.set_input_sign_decay(data);
        else if (i == 5) applyAddSign1.set_input_beta(data);
        else if (i == 6) applyAddSign1.set_input_grad(data);
        graphInputs.push_back(data);
    }
    applyAddSign1.set_attr_use_locking(false);
    graphOutputs.push_back(applyAddSign1);
    return SUCCESS;
}

int RunScenario(Session* session, uint32_t graphId, DataType dtype,
                const vector<int64_t>& declaredShape,
                const vector<vector<int64_t>>& concreteShapes,
                const string& scenarioName)
{
    int passed = 0;
    int total = static_cast<int>(concreteShapes.size());
    printf("Scenario %s, declared shape [", scenarioName.c_str());
    for (size_t i = 0; i < declaredShape.size(); i++) {
        printf("%ld%s", declaredShape[i], (i < declaredShape.size() - 1) ? "," : "");
    }
    printf("]\n");

    for (int s = 0; s < total; s++) {
        const auto& shape = concreteShapes[s];
        printf("Run concrete shape [");
        for (size_t i = 0; i < shape.size(); i++) {
            printf("%ld%s", shape[i], (i < shape.size() - 1) ? "," : "");
        }
        printf("]\n");

        auto inputs = BuildInputTensors(dtype, shape);
        vector<ge::Tensor> output;
        Status ret = session->RunGraph(graphId, inputs, output);
        if (ret != SUCCESS) {
            printf("ERROR: RunGraph failed for shape index %d\n", s);
            continue;
        }

        float expectedVarOut = -14.0f;
        float expectedMOut = 2.0f;
        if (ValidateOutput(output, shape, dtype, expectedVarOut, expectedMOut)) {
            printf("Shape, dtype and values PASSED for [");
            for (size_t i = 0; i < shape.size(); i++) {
                printf("%ld%s", shape[i], (i < shape.size() - 1) ? "," : "");
            }
            printf("]\n");
            passed++;
        } else {
            printf("Shape, dtype and values FAILED for [");
            for (size_t i = 0; i < shape.size(); i++) {
                printf("%ld%s", shape[i], (i < shape.size() - 1) ? "," : "");
            }
            printf("]\n");
        }
    }
    printf("Scenario %s summary: %d/%d passed\n", scenarioName.c_str(), passed, total);
    return (passed == total) ? SUCCESS : FAILED;
}

int main()
{
    printf("%s - INFO - [XIR]: Start dynamic GEIR test for InplaceApplyAddSign\n", GetTime().c_str());

    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: GEInitialize failed\n", GetTime().c_str());
        return FAILED;
    }

    DataType dtype = DT_FLOAT;
    std::map<AscendString, AscendString> build_options;
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create session failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }

    int overallResult = SUCCESS;

    // --- Scenario 1: unknown_dim_minus_1 ---
    {
        const char* graphName = "dynamic_minus_1";
        Graph graph(graphName);
        vector<Operator> graphInputs, graphOutputs;
        vector<int64_t> declaredShape = {-1, -1};

        ret = CreateDynamicGraph(dtype, declaredShape, graph, graphInputs, graphOutputs);
        if (ret != SUCCESS) {
            printf("%s - ERROR - [XIR]: Create dynamic graph -1 failed\n", GetTime().c_str());
            overallResult = FAILED;
        } else {
            graph.SetInputs(graphInputs).SetOutputs(graphOutputs);
            std::map<AscendString, AscendString> graphOptions;
            uint32_t graphId = 1;
            ret = session->AddGraph(graphId, graph, graphOptions);
            if (ret != SUCCESS) {
                printf("%s - ERROR - [XIR]: AddGraph -1 failed\n", GetTime().c_str());
                overallResult = FAILED;
            } else {
                vector<vector<int64_t>> concreteShapes = {{4, 2}, {1, 8}, {3, 5}};
                if (RunScenario(session, graphId, dtype, declaredShape, concreteShapes, "unknown_dim_minus_1") != SUCCESS) {
                    overallResult = FAILED;
                }
            }
        }
    }

    // --- Scenario 2: unknown_rank_minus_2 ---
    {
        const char* graphName = "dynamic_minus_2";
        Graph graph(graphName);
        vector<Operator> graphInputs, graphOutputs;
        vector<int64_t> declaredShape = {-2};

        ret = CreateDynamicGraph(dtype, declaredShape, graph, graphInputs, graphOutputs);
        if (ret != SUCCESS) {
            printf("%s - ERROR - [XIR]: Create dynamic graph -2 failed\n", GetTime().c_str());
            overallResult = FAILED;
        } else {
            graph.SetInputs(graphInputs).SetOutputs(graphOutputs);
            std::map<AscendString, AscendString> graphOptions;
            uint32_t graphId = 2;
            ret = session->AddGraph(graphId, graph, graphOptions);
            if (ret != SUCCESS) {
                printf("%s - ERROR - [XIR]: AddGraph -2 failed\n", GetTime().c_str());
                overallResult = FAILED;
            } else {
                vector<vector<int64_t>> concreteShapes = {{8}, {4, 2}, {2, 3, 4}};
                if (RunScenario(session, graphId, dtype, declaredShape, concreteShapes, "unknown_rank_minus_2") != SUCCESS) {
                    overallResult = FAILED;
                }
            }
        }
    }

    delete session;
    ge::GEFinalize();

    if (overallResult == SUCCESS) {
        printf("%s - INFO - [XIR]: InplaceApplyAddSign dynamic GEIR verification PASSED (-1 and -2)\n", GetTime().c_str());
    } else {
        printf("%s - ERROR - [XIR]: InplaceApplyAddSign dynamic GEIR verification FAILED\n", GetTime().c_str());
    }
    return overallResult;
}
