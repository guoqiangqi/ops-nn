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
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file test_geir_dequantize.cpp
 * \brief Graph-mode (GE IR) sample for Dequantize.
 *
 * Dequantize converts a quantized integer tensor to float32 using
 * min_range / max_range with 3 modes: MIN_COMBINED, MIN_FIRST, SCALED.
 *
 * Proto definition (op_graph/dequantize_proto.h):
 *   REG_OP(Dequantize)
 *     .INPUT(x, TensorType(DT_QINT8, DT_QUINT8, DT_QINT32, DT_QINT16, DT_QUINT16))
 *     .INPUT(min_range, TensorType{DT_FLOAT})
 *     .INPUT(max_range, TensorType{DT_FLOAT})
 *     .OUTPUT(y, TensorType({DT_FLOAT}))
 *     .ATTR(mode, String, "MIN_COMBINED")
 *     .OP_END_FACTORY_REG(Dequantize)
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
#include "ge_ir_build.h"

#include "../op_graph/dequantize_proto.h"

#define FAILED -1
#define SUCCESS 0

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
}

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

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
    if (dt == ge::DT_FLOAT) return 4;
    if (dt == ge::DT_FLOAT16) return 2;
    if (dt == ge::DT_BF16) return 2;
    if (dt == ge::DT_INT8 || dt == ge::DT_QINT8) return 1;
    if (dt == ge::DT_UINT8 || dt == ge::DT_QUINT8) return 1;
    if (dt == ge::DT_INT32 || dt == ge::DT_QINT32) return 4;
    return 1;
}

int32_t GenInt8Data(vector<int64_t> shapes, Tensor& input_tensor,
                    TensorDesc& input_tensor_desc, int8_t start_val)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    int8_t* pData = new (std::nothrow) int8_t[size];
    for (size_t i = 0; i < size; ++i) {
        pData[i] = static_cast<int8_t>((start_val + i) % 127);
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), size);
    return SUCCESS;
}

int32_t GenFloat32Data(vector<int64_t> shapes, Tensor& input_tensor,
                       TensorDesc& input_tensor_desc, float value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * sizeof(float);
    float* pData = new (std::nothrow) float[size];
    for (size_t i = 0; i < size; ++i) {
        pData[i] = value;
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp = fopen(bin_file.c_str(), "w");
    if (fp == nullptr) {
        LOG_PRINT("%s - ERROR - [XIR]: Open file %s failed\n", GetTime().c_str(), bin_file.c_str());
        return FAILED;
    }
    fwrite(inputData, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    return SUCCESS;
}

int CreateOppInGraph(
    DataType xDtype, const string& mode,
    std::vector<ge::Tensor>& input, std::vector<Operator>& inputs,
    std::vector<Operator>& outputs, Graph& graph)
{
    Status ret = SUCCESS;
    auto dequantOp = op::Dequantize("dequantize1");

    // --- input x (quantized int8, shape {4, 8}) ---
    std::vector<int64_t> xShape = {4, 8};
    auto placeholder_x = op::Data("placeholder_x").set_attr_index(0);
    TensorDesc x_desc = TensorDesc(ge::Shape(xShape), FORMAT_ND, xDtype);
    x_desc.SetPlacement(ge::kPlacementHost);
    x_desc.SetFormat(FORMAT_ND);

    Tensor tensor_x;
    ret = GenInt8Data(xShape, tensor_x, x_desc, -64);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Generate x data failed\n", GetTime().c_str());
        return FAILED;
    }
    placeholder_x.update_input_desc_x(x_desc);
    placeholder_x.update_output_desc_y(x_desc);
    input.push_back(tensor_x);
    graph.AddOp(placeholder_x);

    // --- input min_range (float32, shape {1}) ---
    std::vector<int64_t> rangeShape = {1};
    auto placeholder_min = op::Data("placeholder_min").set_attr_index(1);
    TensorDesc min_desc = TensorDesc(ge::Shape(rangeShape), FORMAT_ND, DT_FLOAT);
    min_desc.SetPlacement(ge::kPlacementHost);
    min_desc.SetFormat(FORMAT_ND);

    Tensor tensor_min;
    ret = GenFloat32Data(rangeShape, tensor_min, min_desc, -1.0f);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Generate min_range data failed\n", GetTime().c_str());
        return FAILED;
    }
    placeholder_min.update_input_desc_x(min_desc);
    placeholder_min.update_output_desc_y(min_desc);
    input.push_back(tensor_min);
    graph.AddOp(placeholder_min);

    // --- input max_range (float32, shape {1}) ---
    auto placeholder_max = op::Data("placeholder_max").set_attr_index(2);
    TensorDesc max_desc = TensorDesc(ge::Shape(rangeShape), FORMAT_ND, DT_FLOAT);
    max_desc.SetPlacement(ge::kPlacementHost);
    max_desc.SetFormat(FORMAT_ND);

    Tensor tensor_max;
    ret = GenFloat32Data(rangeShape, tensor_max, max_desc, 1.0f);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Generate max_range data failed\n", GetTime().c_str());
        return FAILED;
    }
    placeholder_max.update_input_desc_x(max_desc);
    placeholder_max.update_output_desc_y(max_desc);
    input.push_back(tensor_max);
    graph.AddOp(placeholder_max);

    // --- connect inputs to Dequantize op ---
    dequantOp.set_input_x(placeholder_x);
    dequantOp.set_input_min_range(placeholder_min);
    dequantOp.set_input_max_range(placeholder_max);

    // --- set mode attribute ---
    dequantOp.set_attr_mode(mode.c_str());

    // --- output y (float32, same shape as x) ---
    TensorDesc yDesc = TensorDesc(ge::Shape(xShape), FORMAT_ND, DT_FLOAT);
    dequantOp.update_output_desc_y(yDesc);

    inputs.push_back(placeholder_x);
    inputs.push_back(placeholder_min);
    inputs.push_back(placeholder_max);
    outputs.push_back(dequantOp);
    return SUCCESS;
}

int RunTestCase(const string& mode, DataType xDtype)
{
    const char* graph_name = "tc_ge_irrun_test_dequantize";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;
    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    LOG_PRINT("%s - INFO - [XIR]: === Test mode=%s ===\n", GetTime().c_str(), mode.c_str());

    Status ret = CreateOppInGraph(xDtype, mode, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Create graph for mode=%s failed\n",
                  GetTime().c_str(), mode.c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {};
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        LOG_PRINT("%s - ERROR - [XIR]: Create session failed\n", GetTime().c_str());
        return FAILED;
    }

    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: AddGraph failed for mode=%s\n",
                  GetTime().c_str(), mode.c_str());
        delete session;
        return FAILED;
    }

    std::string file_path = "./dump_" + mode;
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());

    LOG_PRINT("%s - INFO - [XIR]: Start to run graph (mode=%s)\n",
              GetTime().c_str(), mode.c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: RunGraph failed for mode=%s, ret=%d\n",
                  GetTime().c_str(), mode.c_str(), ret);
        ge::AscendString error_msg = ge::GEGetErrorMsgV2();
        LOG_PRINT("%s - ERROR - [XIR]: GE error: %s\n",
                  GetTime().c_str(), error_msg.GetString());
        ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
        LOG_PRINT("%s - WARNING - [XIR]: GE warning: %s\n",
                  GetTime().c_str(), warning_msg.GetString());
        delete session;
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: RunGraph success (mode=%s)\n",
              GetTime().c_str(), mode.c_str());

    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        string output_file = "./tc_ge_irrun_dequantize_" + mode + "_output_" +
                             std::to_string(i) + ".bin";
        uint8_t* output_data_i = output[i].GetData();
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        uint32_t data_size = output_shape *
                             GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        WriteDataToFile(output_file.c_str(), data_size, output_data_i);

        float* resultData = reinterpret_cast<float*>(output_data_i);
        LOG_PRINT("\n========== Dequantize result (mode=%s) ==========\n", mode.c_str());
        LOG_PRINT("index  output\n");
        int64_t printCount = (output_shape > 8) ? 8 : output_shape;
        for (int64_t j = 0; j < printCount; j++) {
            LOG_PRINT("%-6ld %.6f\n", j, resultData[j]);
        }
        if (output_shape > 8) {
            LOG_PRINT("... (%ld elements total)\n", output_shape);
        }
        LOG_PRINT("==================================================\n");
    }

    delete session;
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    LOG_PRINT("%s - INFO - [XIR]: Start to initialize ge\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {
        {"ge.exec.deviceId", "0"},
        {"ge.graphRunMode", "1"}
    };
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());

    // Test all 3 modes with INT8 input (standard integer type, not quantized type)
    DataType xDtype = DT_INT8;

    ret = RunTestCase("MIN_COMBINED", xDtype);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: MIN_COMBINED test failed\n", GetTime().c_str());
        ge::GEFinalize();
        return FAILED;
    }

    ret = RunTestCase("MIN_FIRST", xDtype);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: MIN_FIRST test failed\n", GetTime().c_str());
        ge::GEFinalize();
        return FAILED;
    }

    ret = RunTestCase("SCALED", xDtype);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: SCALED test failed\n", GetTime().c_str());
        ge::GEFinalize();
        return FAILED;
    }

    LOG_PRINT("\n%s - INFO - [XIR]: All dequantize GEIR tests passed.\n", GetTime().c_str());

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::cout << "Error message: " << error_msg.GetString() << std::endl;
    ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
    std::cout << "Warning message: " << warning_msg.GetString() << std::endl;

    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: GEFinalize failed\n", GetTime().c_str());
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: Finalize success\n", GetTime().c_str());
    return SUCCESS;
}
