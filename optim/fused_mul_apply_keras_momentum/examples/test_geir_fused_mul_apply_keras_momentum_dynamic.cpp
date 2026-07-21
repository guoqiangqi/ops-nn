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
 * @file test_geir_fused_mul_apply_keras_momentum_dynamic.cpp
 * @brief GE IR (graph mode) dynamic shape test for FusedMulApplyKerasMomentum
 *
 * Builds a single-node GE graph with dynamic shape [-2,-2] for tensor inputs,
 * then tests multiple actual shapes to verify DynamicShapeSupportFlag(true) and
 * custom InferShape (out_var.shape = var.shape, out_accum.shape = accum.shape).
 *
 * Test shapes (2D):
 *   [4,4], [2,3], [8,16], [1,1], [16,32]
 *
 * Inputs:
 *   var/accum/x1: fp32, dynamic shape [-2,-2]
 *   lr/momentum/x2: fp32, fixed shape [1]
 * Outputs:
 *   var: fp32, dynamic shape [-2,-2] (infershape = var.shape)
 *   accum: fp32, dynamic shape [-2,-2] (infershape = accum.shape)
 */

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <ctime>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../op_graph/fused_mul_apply_keras_momentum_proto.h"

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

static Tensor MakeFp32Tensor(const vector<int64_t>& shape, TensorDesc& desc, float fill_value)
{
    desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    size_t n = 1;
    for (auto d : shape)
        n *= static_cast<size_t>(d);
    std::vector<float> buf(n, fill_value);
    return Tensor(desc, reinterpret_cast<uint8_t*>(buf.data()), n * sizeof(float));
}

static int CreateOppInGraph(std::vector<Operator>& inputs, std::vector<Operator>& outputs, Graph& graph)
{
    auto fmakm_op = op::FusedMulApplyKerasMomentum("FusedMulApplyKerasMomentum");
    fmakm_op.set_attr_use_locking(false);
    fmakm_op.set_attr_use_nesterov(false);

    vector<int64_t> dynShape = {-2, -2};
    vector<int64_t> scalarShape = {1};

    TensorDesc dynDesc = TensorDesc(ge::Shape(dynShape), FORMAT_ND, DT_FLOAT);
    dynDesc.SetFormat(FORMAT_ND);
    dynDesc.SetRealDimCnt(dynShape.size());

    TensorDesc scalarDesc = TensorDesc(ge::Shape(scalarShape), FORMAT_ND, DT_FLOAT);
    scalarDesc.SetFormat(FORMAT_ND);
    scalarDesc.SetRealDimCnt(scalarShape.size());

    auto dataVar = op::Data("var").set_attr_index(0);
    dataVar.update_input_desc_x(dynDesc);
    dataVar.update_output_desc_y(dynDesc);
    graph.AddOp(dataVar);
    fmakm_op.set_input_var(dataVar);
    fmakm_op.update_input_desc_var(dynDesc);
    inputs.push_back(dataVar);

    auto dataAccum = op::Data("accum").set_attr_index(1);
    dataAccum.update_input_desc_x(dynDesc);
    dataAccum.update_output_desc_y(dynDesc);
    graph.AddOp(dataAccum);
    fmakm_op.set_input_accum(dataAccum);
    fmakm_op.update_input_desc_accum(dynDesc);
    inputs.push_back(dataAccum);

    auto dataLr = op::Data("lr").set_attr_index(2);
    dataLr.update_input_desc_x(scalarDesc);
    dataLr.update_output_desc_y(scalarDesc);
    graph.AddOp(dataLr);
    fmakm_op.set_input_lr(dataLr);
    fmakm_op.update_input_desc_lr(scalarDesc);
    inputs.push_back(dataLr);

    auto dataX1 = op::Data("x1").set_attr_index(3);
    dataX1.update_input_desc_x(dynDesc);
    dataX1.update_output_desc_y(dynDesc);
    graph.AddOp(dataX1);
    fmakm_op.set_input_x1(dataX1);
    fmakm_op.update_input_desc_x1(dynDesc);
    inputs.push_back(dataX1);

    auto dataMomentum = op::Data("momentum").set_attr_index(4);
    dataMomentum.update_input_desc_x(scalarDesc);
    dataMomentum.update_output_desc_y(scalarDesc);
    graph.AddOp(dataMomentum);
    fmakm_op.set_input_momentum(dataMomentum);
    fmakm_op.update_input_desc_momentum(scalarDesc);
    inputs.push_back(dataMomentum);

    auto dataX2 = op::Data("x2").set_attr_index(5);
    dataX2.update_input_desc_x(scalarDesc);
    dataX2.update_output_desc_y(scalarDesc);
    graph.AddOp(dataX2);
    fmakm_op.set_input_x2(dataX2);
    fmakm_op.update_input_desc_x2(scalarDesc);
    inputs.push_back(dataX2);

    TensorDesc outDynDesc = TensorDesc(ge::Shape(dynShape), FORMAT_ND, DT_FLOAT);
    fmakm_op.update_output_desc_var(outDynDesc);
    fmakm_op.update_output_desc_accum(outDynDesc);

    outputs.push_back(fmakm_op);
    return SUCCESS;
}

static bool VerifyShape(const vector<int64_t>& expected, const ge::Shape& actual)
{
    if (expected.size() != actual.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != actual.GetDim(i)) {
            return false;
        }
    }
    return true;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    const char* graph_name = "fmakm_geir_dynamic";

    printf("%s - INFO - [XIR]: Start to initialize ge\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());

    Graph graph(graph_name);
    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};
    ret = static_cast<Status>(CreateOppInGraph(inputs, outputs, graph));
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }
    graph.SetInputs(inputs).SetOutputs(outputs);

    std::map<AscendString, AscendString> build_options = {};
    printf("%s - INFO - [XIR]: Start to create session\n", GetTime().c_str());
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create session failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create session success\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Add graph failed\n", GetTime().c_str());
        ge::AscendString error_msg = ge::GEGetErrorMsgV2();
        std::cout << "Error message: " << error_msg.GetString() << std::endl;
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Add graph success (dynamic shape [-2,-2])\n", GetTime().c_str());

    vector<vector<int64_t>> test_shapes = {{4, 4}, {2, 3}, {8, 16}, {1, 1}, {16, 32}};

    int pass_count = 0;
    int fail_count = 0;

    for (size_t t = 0; t < test_shapes.size(); ++t) {
        const auto& shape = test_shapes[t];
        printf("\n%s - INFO - [XIR]: Testing shape [%ld,%ld]\n", GetTime().c_str(), shape[0], shape[1]);

        std::vector<ge::Tensor> feeds{};

        TensorDesc varDesc;
        Tensor varTensor = MakeFp32Tensor(shape, varDesc, 1.0f);
        feeds.push_back(varTensor);

        TensorDesc accumDesc;
        Tensor accumTensor = MakeFp32Tensor(shape, accumDesc, 1.0f);
        feeds.push_back(accumTensor);

        TensorDesc lrDesc;
        Tensor lrTensor = MakeFp32Tensor({1}, lrDesc, 0.01f);
        feeds.push_back(lrTensor);

        TensorDesc x1Desc;
        Tensor x1Tensor = MakeFp32Tensor(shape, x1Desc, 0.5f);
        feeds.push_back(x1Tensor);

        TensorDesc momentumDesc;
        Tensor momentumTensor = MakeFp32Tensor({1}, momentumDesc, 0.9f);
        feeds.push_back(momentumTensor);

        TensorDesc x2Desc;
        Tensor x2Tensor = MakeFp32Tensor({1}, x2Desc, 2.0f);
        feeds.push_back(x2Tensor);

        std::vector<ge::Tensor> output;
        ret = session->RunGraph(graph_id, feeds, output);
        if (ret != SUCCESS) {
            printf("%s - ERROR - [XIR]: Run graph failed for shape [%ld,%ld]\n", GetTime().c_str(), shape[0], shape[1]);
            ge::AscendString error_msg = ge::GEGetErrorMsgV2();
            std::cout << "Error message: " << error_msg.GetString() << std::endl;
            fail_count++;
            continue;
        }

        if (output.size() != 2) {
            printf("%s - ERROR - [XIR]: Expected 2 outputs, got %d\n", GetTime().c_str(),
                   static_cast<int>(output.size()));
            fail_count++;
            continue;
        }

        bool shape_ok = true;
        for (int oi = 0; oi < 2; ++oi) {
            auto out_shape = output[oi].GetTensorDesc().GetShape();
            std::cout << "  output[" << oi << "] shape = [";
            for (size_t k = 0; k < out_shape.GetDimNum(); ++k) {
                std::cout << out_shape.GetDim(k) << (k + 1 < out_shape.GetDimNum() ? "," : "");
            }
            std::cout << "], dtype = " << output[oi].GetTensorDesc().GetDataType() << std::endl;

            if (!VerifyShape(shape, out_shape)) {
                printf("%s - ERROR - [XIR]: output[%d] shape mismatch for input [%ld,%ld]\n", GetTime().c_str(), oi,
                       shape[0], shape[1]);
                shape_ok = false;
            }
        }

        if (shape_ok) {
            printf("%s - INFO - [XIR]: Shape [%ld,%ld] PASSED (infershape verified)\n", GetTime().c_str(), shape[0],
                   shape[1]);
            pass_count++;
        } else {
            fail_count++;
        }
    }

    printf("\n%s - INFO - [XIR]: Dynamic shape test summary: %d/%d passed\n", GetTime().c_str(), pass_count,
           static_cast<int>(test_shapes.size()));

    delete session;
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize success\n", GetTime().c_str());

    if (fail_count > 0) {
        printf("\n%s - ERROR - [XIR]: Dynamic shape verification FAILED (%d failures)\n", GetTime().c_str(),
               fail_count);
        return FAILED;
    }

    printf("\n%s - INFO - [XIR]: Dynamic shape verification PASSED (all %d shapes)\n", GetTime().c_str(), pass_count);
    return SUCCESS;
}
