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

#include "modulate_grad_proto.h"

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
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    if (dt == ge::DT_FLOAT)
        return 4;
    if (dt == ge::DT_FLOAT16)
        return 2;
    if (dt == ge::DT_BF16)
        return 2;
    if (dt == ge::DT_INT32)
        return 4;
    if (dt == ge::DT_INT64)
        return 8;
    return 4;
}

int32_t GenDataFloat32(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, float value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * 4;
    float* pData = new (std::nothrow) float[size];
    for (size_t i = 0; i < size; ++i) {
        *(pData + i) = value;
    }
    input_tensor = Tensor(input_tensor_desc, (uint8_t*)pData, data_len);
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp = fopen(bin_file.c_str(), "w");
    fwrite(inputData, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs,
                     std::vector<Operator>& outputs, Graph& graph)
{
    Status ret = SUCCESS;
    auto op1 = op::ModulateGrad("modulate_grad_1");

    // grad_Output: [2, 4, 8], float32, value=2.0
    vector<int64_t> gradOutputShape = {2, 4, 8};
    auto placeholderGradOutput = op::Data("placeholder_grad_output").set_attr_index(0);
    TensorDesc gradOutputDesc = TensorDesc(ge::Shape(gradOutputShape), FORMAT_ND, inDtype);
    gradOutputDesc.SetPlacement(ge::kPlacementHost);
    gradOutputDesc.SetFormat(FORMAT_ND);
    Tensor tensorGradOutput;
    GenDataFloat32(gradOutputShape, tensorGradOutput, gradOutputDesc, 2.0f);
    placeholderGradOutput.update_input_desc_x(gradOutputDesc);
    input.push_back(tensorGradOutput);
    graph.AddOp(placeholderGradOutput);
    op1.set_input_grad_Output(placeholderGradOutput);
    inputs.push_back(placeholderGradOutput);

    // Input: [2, 4, 8], float32, value=2.0
    vector<int64_t> inputShape = {2, 4, 8};
    auto placeholderInput = op::Data("placeholder_input").set_attr_index(1);
    TensorDesc inputDesc = TensorDesc(ge::Shape(inputShape), FORMAT_ND, inDtype);
    inputDesc.SetPlacement(ge::kPlacementHost);
    inputDesc.SetFormat(FORMAT_ND);
    Tensor tensorInput;
    GenDataFloat32(inputShape, tensorInput, inputDesc, 2.0f);
    placeholderInput.update_input_desc_x(inputDesc);
    input.push_back(tensorInput);
    graph.AddOp(placeholderInput);
    op1.set_input_Input(placeholderInput);
    inputs.push_back(placeholderInput);

    // Scale: [2, 8], float32, value=2.0
    vector<int64_t> scaleShape = {2, 8};
    auto placeholderScale = op::Data("placeholder_scale").set_attr_index(2);
    TensorDesc scaleDesc = TensorDesc(ge::Shape(scaleShape), FORMAT_ND, inDtype);
    scaleDesc.SetPlacement(ge::kPlacementHost);
    scaleDesc.SetFormat(FORMAT_ND);
    Tensor tensorScale;
    GenDataFloat32(scaleShape, tensorScale, scaleDesc, 2.0f);
    placeholderScale.update_input_desc_x(scaleDesc);
    input.push_back(tensorScale);
    graph.AddOp(placeholderScale);
    op1.set_input_Scale(placeholderScale);
    inputs.push_back(placeholderScale);

    // Shift: [2, 8], float32, value=2.0
    vector<int64_t> shiftShape = {2, 8};
    auto placeholderShift = op::Data("placeholder_shift").set_attr_index(3);
    TensorDesc shiftDesc = TensorDesc(ge::Shape(shiftShape), FORMAT_ND, inDtype);
    shiftDesc.SetPlacement(ge::kPlacementHost);
    shiftDesc.SetFormat(FORMAT_ND);
    Tensor tensorShift;
    GenDataFloat32(shiftShape, tensorShift, shiftDesc, 2.0f);
    placeholderShift.update_input_desc_x(shiftDesc);
    input.push_back(tensorShift);
    graph.AddOp(placeholderShift);
    op1.set_input_Shift(placeholderShift);
    inputs.push_back(placeholderShift);

    // grad_input: [2, 4, 8]
    TensorDesc gradInputDesc = TensorDesc(ge::Shape(gradOutputShape), FORMAT_ND, inDtype);
    op1.update_output_desc_grad_input(gradInputDesc);

    // grad_scale: [2, 8]
    TensorDesc gradScaleDesc = TensorDesc(ge::Shape(scaleShape), FORMAT_ND, inDtype);
    op1.update_output_desc_grad_scale(gradScaleDesc);

    // grad_shift: [2, 8]
    TensorDesc gradShiftDesc = TensorDesc(ge::Shape(shiftShape), FORMAT_ND, inDtype);
    op1.update_output_desc_grad_shift(gradShiftDesc);

    outputs.push_back(op1);
    graph.AddOp(op1);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "tc_ge_irrun_test";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    DataType inDtype = DT_FLOAT;
    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {};
    printf("%s - INFO - [XIR]: Start to create session\n", GetTime().c_str());
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create session success\n", GetTime().c_str());

    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, build_options);
    printf("%s - INFO - [XIR]: Add graph success\n", GetTime().c_str());

    printf("%s - INFO - [XIR]: Start to run graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed, ret=%d\n", GetTime().c_str(), ret);
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Run graph success\n", GetTime().c_str());

    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        int64_t output_shape_size = output[i].GetTensorDesc().GetShape().GetShapeSize();
        uint32_t data_size = output_shape_size * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        float* output_data = (float*)output[i].GetData();
        printf("Output %d (size=%ld): first element = %f\n", i, output_shape_size, output_data[0]);
    }

    printf("%s - INFO - [XIR]: Finalize\n", GetTime().c_str());
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize success\n", GetTime().c_str());
    return SUCCESS;
}
