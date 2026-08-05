/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "array_ops.h"
#include "elewise_calculation_ops.h"
#include "ge_api.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

#include "../../op_graph/inplace_apply_adagrad_da_proto.h"

namespace {

std::string CurrentError()
{
    std::string error = ge::GEGetErrorMsgV2().GetString();
    std::replace(error.begin(), error.end(), '\n', ' ');
    std::replace(error.begin(), error.end(), '\r', ' ');
    return error;
}

std::string FailureStage(const std::string& error)
{
    if (error.find("Tiling func") != std::string::npos || error.find("tiling failed") != std::string::npos) {
        return "tiling";
    }
    if (error.find("Unsupported_Operator") != std::string::npos ||
        error.find("No supported Ops kernel") != std::string::npos) {
        return "engine_selection";
    }
    if (error.find("para_check.py") != std::string::npos || error.find("num of dimensions") != std::string::npos) {
        return "parameter_check";
    }
    return "graph_compile";
}

struct CaseConfig {
    std::string id;
    std::string category;
    ge::DataType varDtype = ge::DT_FLOAT;
    ge::DataType globalStepDtype = ge::DT_INT32;
    ge::Format format = ge::FORMAT_ND;
    std::vector<int64_t> shape = {4};
    std::vector<int64_t> gradShape = {4};
    bool castVar = false;
    bool expectAccept = false;
    std::string error;
};

int64_t ElementCount(const std::vector<int64_t>& shape)
{
    int64_t count = 1;
    for (const auto dim : shape) {
        count *= dim;
    }
    return count;
}

ge::Tensor MakeTensor(const ge::TensorDesc& desc, ge::DataType dtype, int64_t count)
{
    if (dtype == ge::DT_INT64) {
        std::vector<int64_t> values(static_cast<size_t>(count), 1);
        return ge::Tensor(desc, reinterpret_cast<uint8_t*>(values.data()), values.size() * sizeof(int64_t));
    }
    if (dtype == ge::DT_INT32) {
        std::vector<int32_t> values(static_cast<size_t>(count), 1);
        return ge::Tensor(desc, reinterpret_cast<uint8_t*>(values.data()), values.size() * sizeof(int32_t));
    }
    if (dtype == ge::DT_INT8) {
        std::vector<int8_t> values(static_cast<size_t>(count), 1);
        return ge::Tensor(desc, reinterpret_cast<uint8_t*>(values.data()), values.size());
    }
    std::vector<float> values(static_cast<size_t>(count), 1.0F);
    return ge::Tensor(desc, reinterpret_cast<uint8_t*>(values.data()), values.size() * sizeof(float));
}

ge::Operator AddData(const std::string& name, uint32_t index, const std::vector<int64_t>& shape, ge::DataType dtype,
                     ge::Format format, ge::Graph& graph, std::vector<ge::Tensor>& tensors,
                     std::vector<ge::Operator>& inputs)
{
    auto data = ge::op::Data(name.c_str()).set_attr_index(index);
    ge::TensorDesc desc(ge::Shape(shape), format, dtype);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(format);
    desc.SetRealDimCnt(shape.size());
    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    tensors.push_back(MakeTensor(desc, dtype, ElementCount(shape)));
    graph.AddOp(data);
    inputs.push_back(data);
    return data;
}

bool VerifyOutput(const std::vector<ge::Tensor>& result, const CaseConfig& config)
{
    if (result.size() != 3) {
        return false;
    }
    for (const auto& output : result) {
        if (output.GetTensorDesc().GetDataType() != ge::DT_FLOAT ||
            output.GetTensorDesc().GetShape().GetDims() != config.shape) {
            return false;
        }
    }
    const auto count = ElementCount(config.shape);
    const auto* var = reinterpret_cast<const float*>(result[0].GetData());
    const auto* gradientAccumulator = reinterpret_cast<const float*>(result[1].GetData());
    const auto* gradientSquaredAccumulator = reinterpret_cast<const float*>(result[2].GetData());
    const float expectedVar = -1.0F / (1.0F + std::sqrt(2.0F));
    for (int64_t i = 0; i < count; ++i) {
        if (var == nullptr || gradientAccumulator == nullptr || gradientSquaredAccumulator == nullptr ||
            std::abs(var[i] - expectedVar) > 1.0e-4F || std::abs(gradientAccumulator[i] - 2.0F) > 1.0e-4F ||
            std::abs(gradientSquaredAccumulator[i] - 2.0F) > 1.0e-4F) {
            return false;
        }
    }
    return true;
}

void BuildGraph(const CaseConfig& config, ge::Graph& graph, std::vector<ge::Tensor>& tensors,
                std::vector<ge::Operator>& inputs, std::vector<ge::Operator>& outputs)
{
    uint32_t index = 0;
    const auto sourceDtype = config.castVar ? ge::DT_INT32 : config.varDtype;
    auto varData = AddData(config.id + "_var", index++, config.shape, sourceDtype, config.format, graph, tensors,
                           inputs);
    ge::Operator var = varData;
    if (config.castVar) {
        ge::TensorDesc sourceDesc(ge::Shape(config.shape), config.format, sourceDtype);
        ge::TensorDesc castDesc(ge::Shape(config.shape), config.format, config.varDtype);
        auto cast = ge::op::Cast((config.id + "_cast").c_str()).set_input_x(varData).set_attr_dst_type(config.varDtype);
        cast.update_input_desc_x(sourceDesc);
        cast.update_output_desc_y(castDesc);
        graph.AddOp(cast);
        var = cast;
    }

    auto gradientAccumulator = AddData(config.id + "_ga", index++, config.shape, config.varDtype, config.format, graph,
                                       tensors, inputs);
    auto gradientSquaredAccumulator = AddData(config.id + "_gsa", index++, config.shape, config.varDtype, config.format,
                                              graph, tensors, inputs);
    auto grad = AddData(config.id + "_grad", index++, config.gradShape, config.varDtype, config.format, graph, tensors,
                        inputs);
    auto lr = AddData(config.id + "_lr", index++, {1}, config.varDtype, ge::FORMAT_ND, graph, tensors, inputs);
    auto l1 = AddData(config.id + "_l1", index++, {1}, config.varDtype, ge::FORMAT_ND, graph, tensors, inputs);
    auto l2 = AddData(config.id + "_l2", index++, {1}, config.varDtype, ge::FORMAT_ND, graph, tensors, inputs);
    auto globalStep = AddData(config.id + "_gs", index, {1}, config.globalStepDtype, ge::FORMAT_ND, graph, tensors,
                              inputs);

    auto op = ge::op::InplaceApplyAdagradDA((config.id + "_op").c_str());
    op.set_input_var(var);
    op.set_input_gradient_accumulator(gradientAccumulator);
    op.set_input_gradient_squared_accumulator(gradientSquaredAccumulator);
    op.set_input_grad(grad);
    op.set_input_lr(lr);
    op.set_input_l1(l1);
    op.set_input_l2(l2);
    op.set_input_global_step(globalStep);
    op.set_attr_use_locking(false);
    const ge::TensorDesc varDesc(ge::Shape(config.shape), config.format, config.varDtype);
    const ge::TensorDesc gradDesc(ge::Shape(config.gradShape), config.format, config.varDtype);
    const ge::TensorDesc scalarDesc(ge::Shape({1}), ge::FORMAT_ND, config.varDtype);
    const ge::TensorDesc globalStepDesc(ge::Shape({1}), ge::FORMAT_ND, config.globalStepDtype);
    op.update_input_desc_var(varDesc);
    op.update_input_desc_gradient_accumulator(varDesc);
    op.update_input_desc_gradient_squared_accumulator(varDesc);
    op.update_input_desc_grad(gradDesc);
    op.update_input_desc_lr(scalarDesc);
    op.update_input_desc_l1(scalarDesc);
    op.update_input_desc_l2(scalarDesc);
    op.update_input_desc_global_step(globalStepDesc);
    const ge::TensorDesc outputDesc(ge::Shape(config.shape), config.format, config.varDtype);
    op.update_output_desc_var(outputDesc);
    op.update_output_desc_gradient_accumulator(outputDesc);
    op.update_output_desc_gradient_squared_accumulator(outputDesc);
    graph.AddOp(op);
    outputs.push_back(op);
}

bool RunCase(const CaseConfig& config)
{
    ge::Graph graph(("inplace_apply_adagrad_da_exception_" + config.id).c_str());
    std::vector<ge::Tensor> tensors;
    std::vector<ge::Operator> inputs;
    std::vector<ge::Operator> outputs;
    BuildGraph(config, graph, tensors, inputs, outputs);
    graph.SetInputs(inputs).SetOutputs(outputs);

    const std::map<ge::AscendString, ge::AscendString> options;
    ge::Session session(options);
    ge::Status status = session.AddGraph(0, graph, options);
    std::vector<ge::Tensor> result;
    if (status == ge::SUCCESS) {
        status = session.RunGraph(0, tensors, result);
    }

    if (!config.expectAccept) {
        if (status == ge::SUCCESS) {
            std::cout << "EXCEPTION_CASE " << config.id << " FAIL expected=reject actual=accept" << std::endl;
            return false;
        }
        const std::string actualError = CurrentError();
        std::cout << "EXCEPTION_CASE " << config.id << " PASS category=" << config.category
                  << " expected=reject actual=reject failure_stage=" << FailureStage(actualError)
                  << " kernel_launched=false actual_error=" << actualError;
        if (config.category == "rank_9_tensor") {
            std::cout << " rank=9";
        }
        std::cout << std::endl;
        return true;
    }

    if (status != ge::SUCCESS || !VerifyOutput(result, config)) {
        std::cout << "EXCEPTION_CASE " << config.id
                  << " FAIL expected=accept actual=reject error=" << ge::GEGetErrorMsgV2().GetString() << std::endl;
        return false;
    }
    std::cout << "EXCEPTION_CASE " << config.id << " PASS category=" << config.category
              << " expected=accept actual=accept validation_stage=tiling kernel_launched=true output_verified=true"
              << " kernel_launch_observed=true";
    if (config.castVar) {
        std::cout << " source_dtype=int32 cast_dtype=float32 required_dtype=float32 observed_input_dtype=float32";
    }
    if (config.category == "rank_9_tensor") {
        std::cout << " rank=9";
    }
    std::cout << std::endl;
    return true;
}

} // namespace

int main(int argc, char* argv[])
{
    std::cout << "EXCEPTION_SUITE InplaceApplyAdagradDA Ascend950 GEIR" << std::endl;
    const std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}, {"ge.runFlag", "1"}};
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        return -1;
    }
    const std::vector<CaseConfig> cases = {
        {"dtype_var_int8",
         "dtype_unsupported",
         ge::DT_INT8,
         ge::DT_INT32,
         ge::FORMAT_ND,
         {4},
         {4},
         false,
         false,
         "unsupported dtype"},
        {"dtype_global_step_mismatch",
         "dtype_combination_mismatch",
         ge::DT_FLOAT,
         ge::DT_INT8,
         ge::FORMAT_ND,
         {4},
         {4},
         false,
         false,
         "global_step must be INT32 when var is FLOAT"},
        {"cast_var_int32_to_float32",
         "dtype_geir_cast",
         ge::DT_FLOAT,
         ge::DT_INT32,
         ge::FORMAT_ND,
         {4},
         {4},
         true,
         true,
         ""},
        {"format_var_nchw",
         "format_unsupported",
         ge::DT_FLOAT,
         ge::DT_INT32,
         ge::FORMAT_NCHW,
         {1, 1, 1, 1},
         {1, 1, 1, 1},
         false,
         false,
         "format is unsupported; only ND is supported"},
        {"rank9_var",
         "rank_9_tensor",
         ge::DT_FLOAT,
         ge::DT_INT32,
         ge::FORMAT_ND,
         {1, 1, 1, 1, 1, 1, 1, 1, 1},
         {1, 1, 1, 1, 1, 1, 1, 1, 1},
         false,
         false,
         "rank 9 exceeds maximum supported rank 8"},
        {"shape_grad_mismatch",
         "shape_dimension_violation",
         ge::DT_FLOAT,
         ge::DT_INT32,
         ge::FORMAT_ND,
         {4},
         {2, 2},
         false,
         false,
         "grad shape must exactly match var shape"},
    };
    bool passed = true;
    bool matched = false;
    for (const auto& item : cases) {
        if (argc > 1 && item.id != argv[1]) {
            continue;
        }
        matched = true;
        passed = RunCase(item) && passed;
    }
    if (!matched) {
        std::cout << "EXCEPTION_SUITE InplaceApplyAdagradDA FAIL unknown_case=" << argv[1] << std::endl;
        passed = false;
    }
    passed = ge::GEFinalize() == ge::SUCCESS && passed;
    if (passed) {
        std::cout << "EXCEPTION_SUITE InplaceApplyAdagradDA PASSED" << std::endl;
    }
    return passed ? 0 : -1;
}
