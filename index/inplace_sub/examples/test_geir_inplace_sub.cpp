/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_geir_inplace_sub.cpp
 * \brief GE IR example for InplaceSub.
 */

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

#include "../op_graph/inplace_sub_proto.h"

using namespace ge;
using std::map;
using std::string;
using std::vector;

namespace {
constexpr int32_t RET_FAILED = -1;
constexpr int32_t RET_SUCCESS = 0;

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
    if (dt == ge::DT_FLOAT) {
        return sizeof(float);
    }
    if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16) {
        return sizeof(uint16_t);
    }
    if (dt == ge::DT_INT32) {
        return sizeof(int32_t);
    }
    if (dt == ge::DT_INT8 || dt == ge::DT_UINT8) {
        return sizeof(uint8_t);
    }
    return 1;
}

size_t GetShapeSize(const vector<int64_t>& shape)
{
    size_t size = 1;
    for (auto dim : shape) {
        size *= static_cast<size_t>(dim);
    }
    return size;
}

int32_t GenFloatData(const vector<int64_t>& shape, Tensor& tensor, TensorDesc& desc, float value)
{
    desc.SetRealDimCnt(shape.size());
    size_t size = GetShapeSize(shape);
    float* data = new (std::nothrow) float[size];
    if (data == nullptr) {
        return RET_FAILED;
    }
    for (size_t i = 0; i < size; ++i) {
        data[i] = value;
    }
    tensor = Tensor(desc, reinterpret_cast<uint8_t*>(data), size * sizeof(float));
    delete[] data;
    return RET_SUCCESS;
}

int32_t GenInt32Indices(const vector<int64_t>& shape, Tensor& tensor, TensorDesc& desc)
{
    desc.SetRealDimCnt(shape.size());
    size_t size = GetShapeSize(shape);
    int32_t* data = new (std::nothrow) int32_t[size];
    if (data == nullptr) {
        return RET_FAILED;
    }
    for (size_t i = 0; i < size; ++i) {
        data[i] = static_cast<int32_t>(i);
    }
    tensor = Tensor(desc, reinterpret_cast<uint8_t*>(data), size * sizeof(int32_t));
    delete[] data;
    return RET_SUCCESS;
}

int32_t WriteDataToFile(const string& binFile, uint64_t dataSize, uint8_t* inputData)
{
    FILE* fp = fopen(binFile.c_str(), "w");
    if (fp == nullptr) {
        return RET_FAILED;
    }
    fwrite(inputData, sizeof(uint8_t), dataSize, fp);
    fclose(fp);
    return RET_SUCCESS;
}

template <typename DataOp>
int32_t AddDataInput(Graph& graph, vector<Tensor>& input, vector<Operator>& inputs, const string& name,
                     uint32_t index, DataType dtype, const vector<int64_t>& shape, Tensor& tensor, DataOp& dataOp)
{
    dataOp = op::Data(name.c_str()).set_attr_index(index);
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, dtype);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);

    int32_t ret = RET_SUCCESS;
    if (dtype == ge::DT_INT32) {
        ret = GenInt32Indices(shape, tensor, desc);
    } else {
        ret = GenFloatData(shape, tensor, desc, 2.0f);
    }
    if (ret != RET_SUCCESS) {
        return ret;
    }

    dataOp.update_input_desc_x(desc);
    dataOp.update_output_desc_y(desc);
    input.push_back(tensor);
    graph.AddOp(dataOp);
    inputs.push_back(dataOp);
    return RET_SUCCESS;
}

int32_t CreateOppInGraph(vector<Tensor>& input, vector<Operator>& inputs, vector<Operator>& outputs, Graph& graph)
{
    auto inplaceSub = op::InplaceSub("inplaceSub1");
    DataType xDtype = DT_FLOAT;
    vector<int64_t> xShape = {4, 6};
    vector<int64_t> indicesShape = {2};
    vector<int64_t> vShape = {2, 6};

    Tensor xTensor;
    Tensor indicesTensor;
    Tensor vTensor;
    op::Data xData = op::Data("data_x");
    op::Data indicesData = op::Data("data_indices");
    op::Data vData = op::Data("data_v");

    if (AddDataInput(graph, input, inputs, "data_x", 0, xDtype, xShape, xTensor, xData) != RET_SUCCESS) {
        return RET_FAILED;
    }
    if (AddDataInput(graph, input, inputs, "data_indices", 1, DT_INT32, indicesShape, indicesTensor, indicesData) !=
        RET_SUCCESS) {
        return RET_FAILED;
    }
    if (AddDataInput(graph, input, inputs, "data_v", 2, xDtype, vShape, vTensor, vData) != RET_SUCCESS) {
        return RET_FAILED;
    }

    inplaceSub.set_input_x(xData);
    inplaceSub.set_input_indices(indicesData);
    inplaceSub.set_input_v(vData);
    TensorDesc yDesc(ge::Shape(xShape), FORMAT_ND, xDtype);
    inplaceSub.update_output_desc_y(yDesc);
    outputs.push_back(inplaceSub);
    return RET_SUCCESS;
}
} // namespace

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    Graph graph("tc_ge_irrun_test");
    vector<Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge\n", GetTime().c_str());
    map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return RET_FAILED;
    }

    vector<Operator> inputs;
    vector<Operator> outputs;
    if (CreateOppInGraph(input, inputs, outputs, graph) != RET_SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        GEFinalize();
        return RET_FAILED;
    }
    graph.SetInputs(inputs).SetOutputs(outputs);

    map<AscendString, AscendString> buildOptions;
    Session* session = new (std::nothrow) Session(buildOptions);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create session failed\n", GetTime().c_str());
        GEFinalize();
        return RET_FAILED;
    }

    uint32_t graphId = 0;
    map<AscendString, AscendString> graphOptions;
    if (session->AddGraph(graphId, graph, graphOptions) != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: Add graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return RET_FAILED;
    }

    vector<Tensor> output;
    if (session->RunGraph(graphId, input, output) != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return RET_FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    for (size_t i = 0; i < output.size(); ++i) {
        string outputFile = "./tc_ge_irrun_test_0008_npu_output_" + std::to_string(i) + ".bin";
        int64_t outputShapeSize = output[i].GetTensorDesc().GetShape().GetShapeSize();
        uint32_t dataSize = static_cast<uint32_t>(outputShapeSize) * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        WriteDataToFile(outputFile, dataSize, output[i].GetData());
    }

    delete session;
    ge::GEFinalize();
    return RET_SUCCESS;
}
