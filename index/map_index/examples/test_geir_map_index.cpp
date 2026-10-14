/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <chrono>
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
#include "../op_graph/map_index_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

static string GetTime()
{
    auto tt = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    struct tm tmPt;
    localtime_r(&tt, &tmPt);
    char buf[64] = {0};
    (void)snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d", tmPt.tm_year + 1900, tmPt.tm_mon + 1,
                   tmPt.tm_mday, tmPt.tm_hour, tmPt.tm_min, tmPt.tm_sec);
    return string(buf);
}

static int32_t GenDataInt32(vector<int64_t> shapes, Tensor& inputTensor, TensorDesc& inputTensorDesc)
{
    inputTensorDesc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    int32_t* pData = new (std::nothrow) int32_t[size];
    if (pData == nullptr) {
        return FAILED;
    }
    for (size_t i = 0; i < size; ++i) {
        *(pData + i) = static_cast<int32_t>(i);
    }
    uint32_t dataLen = size * sizeof(int32_t);
    inputTensor = Tensor(inputTensorDesc, (uint8_t*)pData, dataLen);
    delete[] pData;
    return SUCCESS;
}

static int32_t WriteDataToFile(string binFile, uint64_t dataSize, uint8_t* inputData)
{
    FILE* fp = fopen(binFile.c_str(), "w");
    if (fp == nullptr) {
        return FAILED;
    }
    fwrite(inputData, sizeof(uint8_t), dataSize, fp);
    fclose(fp);
    return SUCCESS;
}

static int CreateOppInGraph(vector<ge::Tensor>& input, vector<Operator>& inputs, vector<Operator>& outputs,
                            Graph& graph)
{
    Status ret = SUCCESS;
    auto mapIndexOp = op::MapIndex("map_index");
    mapIndexOp.set_attr_transpose(false);

    vector<int64_t> xShape = {4};
    vector<int64_t> dataSeqShape = {8};

    auto placeholderX = op::Data("placeholderX").set_attr_index(0);
    TensorDesc xDesc = TensorDesc(ge::Shape(xShape), FORMAT_ND, DT_INT32);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetFormat(FORMAT_ND);
    Tensor tensorX;
    ret = GenDataInt32(xShape, tensorX, xDesc);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [GEIR]: Generate x data failed\n", GetTime().c_str());
        return FAILED;
    }
    input.push_back(tensorX);
    placeholderX.update_input_desc_x(xDesc);
    mapIndexOp.set_input_x(placeholderX);

    auto placeholderDataSeq = op::Data("placeholderDataSeq").set_attr_index(1);
    TensorDesc dataSeqDesc = TensorDesc(ge::Shape(dataSeqShape), FORMAT_ND, DT_INT32);
    dataSeqDesc.SetPlacement(ge::kPlacementHost);
    dataSeqDesc.SetFormat(FORMAT_ND);
    Tensor tensorDataSeq;
    ret = GenDataInt32(dataSeqShape, tensorDataSeq, dataSeqDesc);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [GEIR]: Generate data_seq data failed\n", GetTime().c_str());
        return FAILED;
    }
    input.push_back(tensorDataSeq);
    placeholderDataSeq.update_input_desc_x(dataSeqDesc);
    mapIndexOp.set_input_data_seq(placeholderDataSeq);

    inputs.push_back(placeholderX);
    inputs.push_back(placeholderDataSeq);
    outputs.push_back(mapIndexOp);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graphName = "tc_ge_irrun_test";
    Graph graph(graphName);
    vector<ge::Tensor> input;

    printf("%s - INFO - [GEIR]: Start to initialize ge\n", GetTime().c_str());
    map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [GEIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }

    vector<Operator> inputs{};
    vector<Operator> outputs{};

    ret = CreateOppInGraph(input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [GEIR]: Create op in graph failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    map<AscendString, AscendString> buildOptions = {};
    ge::Session* session = new Session(buildOptions);
    if (session == nullptr) {
        printf("%s - ERROR - [GEIR]: Create session failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }

    uint32_t graphId = 0;
    ret = session->AddGraph(graphId, graph, buildOptions);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [GEIR]: Add graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }

    printf("%s - INFO - [GEIR]: Start to run graph\n", GetTime().c_str());
    vector<ge::Tensor> output;
    ret = session->RunGraph(graphId, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [GEIR]: Run graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [GEIR]: Run graph success\n", GetTime().c_str());

    for (size_t i = 0; i < output.size(); i++) {
        int64_t outputShape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        printf("%s - INFO - [GEIR]: output[%zu] shape size = %ld\n", GetTime().c_str(), i, outputShape);
        uint32_t dataSize = outputShape * sizeof(int32_t);
        string outputFile = "./tc_ge_irrun_test_npu_output_" + std::to_string(i) + ".bin";
        WriteDataToFile(outputFile, dataSize, output[i].GetData());
        int32_t* resultData = (int32_t*)output[i].GetData();
        for (int64_t j = 0; j < outputShape; j++) {
            printf("result[%ld] = %d\n", j, resultData[j]);
        }
    }

    delete session;
    GEFinalize();
    printf("%s - INFO - [GEIR]: Done\n", GetTime().c_str());
    return SUCCESS;
}
