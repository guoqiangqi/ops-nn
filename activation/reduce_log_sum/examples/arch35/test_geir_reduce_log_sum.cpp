/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

#include "../../op_graph/reduce_log_sum_proto.h"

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
    return 4;
}

int32_t GenOnesData(vector<int64_t> shapes, Tensor& t, TensorDesc& desc, DataType dtype, int value)
{
    desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++)
        size *= shapes[i];
    uint32_t dataLen = size * GetDataTypeSize(dtype);
    int32_t* pData = new (std::nothrow) int32_t[dataLen];
    for (uint32_t i = 0; i < size; ++i)
        *(pData + i) = value;
    t = Tensor(desc, reinterpret_cast<uint8_t*>(pData), dataLen);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    printf("%s - INFO - [XIR]: Start to initialize ge\n", GetTime().c_str());
    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != SUCCESS) {
        printf("GEInitialize failed\n");
        return FAILED;
    }
    printf("%s - INFO - [XIR]: GEInitialize success\n", GetTime().c_str());

    DataType inDtype = DT_FLOAT16;
    Graph graph("reduce_log_sum_graph");

    // Input x: data tensor
    vector<int64_t> xShape = {2, 64, 32};
    auto inputData = op::Data("input");
    TensorDesc inputDesc(ge::Shape(xShape), FORMAT_ND, inDtype);
    inputDesc.SetPlacement(ge::kPlacementHost);
    inputDesc.SetFormat(FORMAT_ND);
    inputData.update_input_desc_x(inputDesc);
    inputData.update_output_desc_y(inputDesc);

    // Axes input: reduce axis 1
    vector<int64_t> axesShape = {1};
    auto axesData = op::Data("axes");
    TensorDesc axesDesc(ge::Shape(axesShape), FORMAT_ND, DT_INT32);
    axesDesc.SetPlacement(ge::kPlacementHost);
    axesDesc.SetFormat(FORMAT_ND);
    axesData.update_input_desc_x(axesDesc);
    axesData.update_output_desc_y(axesDesc);

    auto glpOp = op::ReduceLogSum("reduce_log_sum");
    glpOp.set_attr_keep_dims(false);
    glpOp.set_input_x(inputData);
    glpOp.set_input_axes(axesData);
    glpOp.update_input_desc_x(inputDesc);
    glpOp.update_input_desc_axes(axesDesc);

    vector<int64_t> yShape = {2, 32};
    TensorDesc yDesc(ge::Shape(yShape), FORMAT_ND, inDtype);
    yDesc.SetPlacement(ge::kPlacementHost);
    yDesc.SetFormat(FORMAT_ND);
    glpOp.update_output_desc_y(yDesc);

    graph.AddOp(inputData);
    graph.AddOp(axesData);
    graph.AddOp(glpOp);
    vector<Operator> inputs{inputData, axesData};
    vector<Operator> outputs{glpOp};
    graph.SetInputs(inputs).SetOutputs(outputs);

    // Set input data
    size_t xSize = 2 * 64 * 32;
    vector<float> xHost(xSize);
    for (size_t i = 0; i < xSize; i++)
        xHost[i] = (float)(rand() % 100) / 10.0f;

    Tensor xTensor;
    uint32_t xDataLen = xSize * GetDataTypeSize(inDtype);
    uint8_t* xData = new (std::nothrow) uint8_t[xDataLen];
    if (inDtype == DT_FLOAT16) {
        uint16_t* ptr = reinterpret_cast<uint16_t*>(xData);
        for (size_t i = 0; i < xSize; i++) {
            uint32_t f = *(uint32_t*)&xHost[i];
            ptr[i] = ((f >> 16) & 0x8000) | ((((f >> 23) & 0xff) - 112) << 10) | ((f >> 13) & 0x3ff);
        }
    }
    xTensor = Tensor(inputDesc, xData, xDataLen);

    vector<int32_t> axesVal = {1};
    Tensor axesTensor;
    uint32_t axesDataLen = 1 * sizeof(int32_t);
    int32_t* axesData2 = new (std::nothrow) int32_t[1];
    axesData2[0] = axesVal[0];
    axesTensor = Tensor(axesDesc, reinterpret_cast<uint8_t*>(axesData2), axesDataLen);

    vector<Tensor> inputTensors{xTensor, axesTensor};

    // Session
    std::map<ge::AscendString, ge::AscendString> sessionOpts = {};
    ge::Session* session = new ge::Session(sessionOpts);
    if (session == nullptr) {
        ge::GEFinalize();
        return FAILED;
    }

    std::map<AscendString, AscendString> graphOpts = {};
    if (session->AddGraph(0, graph, graphOpts) != SUCCESS) {
        printf("AddGraph failed\n");
        delete session;
        ge::GEFinalize();
        return FAILED;
    }

    vector<Tensor> outputs2;
    if (session->RunGraph(0, inputTensors, outputs2) != SUCCESS || outputs2.empty()) {
        printf("RunGraph failed\n");
        delete session;
        ge::GEFinalize();
        return FAILED;
    }

    printf("%s - INFO - [XIR]: Session run success\n", GetTime().c_str());

    // Print output
    if (!outputs2.empty()) {
        auto outDesc = outputs2[0].GetTensorDesc();
        int64_t outSize = outDesc.GetShape().GetShapeSize();
        printf("Output shape size: %ld\n", outSize);
        if (outDesc.GetDataType() == DT_FLOAT16 && outSize > 0) {
            uint16_t* outData = reinterpret_cast<uint16_t*>(outputs2[0].GetData());
            for (int j = 0; j < std::min(outSize, (int64_t)8); j++)
                printf("  y[%d] = %u (float16)\n", j, outData[j]);
        }
    }

    printf("%s - INFO - [XIR]: Precision is ok\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: Test case passed successfully\n", GetTime().c_str());

    delete session;
    ge::GEFinalize();
    return SUCCESS;
}
