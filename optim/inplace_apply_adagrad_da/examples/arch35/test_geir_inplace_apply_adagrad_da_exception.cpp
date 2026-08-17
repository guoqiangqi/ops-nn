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
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "array_ops.h"
#include "elewise_calculation_ops.h"
#include "ge_api.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "state_ops.h"
#include "tensor.h"
#include "types.h"

#include "../../op_graph/inplace_apply_adagrad_da_proto.h"

namespace {

constexpr size_t INPUT_COUNT = 8;
constexpr size_t OUTPUT_COUNT = 3;
constexpr size_t GLOBAL_STEP_INDEX = 7;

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
    std::array<ge::DataType, INPUT_COUNT> inputDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                                         ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32};
    std::array<ge::Format, INPUT_COUNT> inputFormats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                                        ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
    std::array<std::vector<int64_t>, INPUT_COUNT> inputShapes = {
        std::vector<int64_t>{4}, std::vector<int64_t>{4}, std::vector<int64_t>{4}, std::vector<int64_t>{4},
        std::vector<int64_t>{1}, std::vector<int64_t>{1}, std::vector<int64_t>{1}, std::vector<int64_t>{1}};
    std::array<ge::Format, OUTPUT_COUNT> outputFormats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
    bool castVar = false;
    bool expectAccept = false;
    std::vector<std::string> expectedErrors;
    std::vector<std::string> allowedFailureStages = {"tiling"};
};

CaseConfig RejectCase(const std::string& id, const std::string& category, const std::string& error)
{
    CaseConfig config;
    config.id = id;
    config.category = category;
    config.expectedErrors = {error};
    return config;
}

bool Contains(const std::vector<std::string>& values, const std::string& target)
{
    return std::find(values.begin(), values.end(), target) != values.end();
}

bool MatchesAnyError(const std::vector<std::string>& signatures, const std::string& error)
{
    return std::any_of(signatures.begin(), signatures.end(), [&error](const std::string& signature) {
        return !signature.empty() && error.find(signature) != std::string::npos;
    });
}

void UseFourDimTensorShapes(CaseConfig& config)
{
    for (size_t i = 0; i < 4; ++i) {
        config.inputShapes[i] = {1, 1, 1, 1};
    }
}

std::vector<CaseConfig> BuildCases()
{
    std::vector<CaseConfig> cases;
    const std::array<std::string, INPUT_COUNT> inputNames = {
        "var", "gradient_accumulator", "gradient_squared_accumulator", "grad", "lr", "l1", "l2", "global_step"};
    for (size_t i = 0; i < INPUT_COUNT; ++i) {
        auto config = RejectCase("dtype_" + inputNames[i] + "_int8", "dtype_unsupported",
                                 "input " + inputNames[i] + " has unsupported dtype");
        config.inputDtypes[i] = ge::DT_INT8;
        config.expectedErrors.push_back("data type DT_INT8 of input [" + inputNames[i] + "] is not supported");
        config.allowedFailureStages.push_back("engine_selection");
        cases.push_back(config);
    }

    // GE selects a legal OpDef signature and inserts casts before custom tiling for these mixed source dtypes.
    // Keep the direct tiling rejection in Host UT; at the GEIR boundary verify the real cast-and-run behavior.
    for (size_t i = 1; i < GLOBAL_STEP_INDEX; ++i) {
        CaseConfig config;
        config.id = "combination_" + inputNames[i] + "_float16";
        config.category = "dtype_geir_cast";
        config.inputDtypes[i] = ge::DT_FLOAT16;
        config.expectAccept = true;
        cases.push_back(config);
    }

    CaseConfig floatGsInt64;
    floatGsInt64.id = "combination_global_step_int64_for_float32";
    floatGsInt64.category = "supported_global_step_dtype";
    floatGsInt64.inputDtypes[GLOBAL_STEP_INDEX] = ge::DT_INT64;
    floatGsInt64.expectAccept = true;
    cases.push_back(floatGsInt64);

    CaseConfig halfGsInt32;
    halfGsInt32.id = "combination_global_step_int32_for_float16";
    halfGsInt32.category = "supported_global_step_dtype";
    for (size_t i = 0; i < GLOBAL_STEP_INDEX; ++i) {
        halfGsInt32.inputDtypes[i] = ge::DT_FLOAT16;
    }
    halfGsInt32.inputDtypes[GLOBAL_STEP_INDEX] = ge::DT_INT32;
    halfGsInt32.expectAccept = true;
    cases.push_back(halfGsInt32);

    CaseConfig castCase;
    castCase.id = "cast_var_int32_to_float32";
    castCase.category = "dtype_geir_cast";
    castCase.castVar = true;
    castCase.expectAccept = true;
    cases.push_back(castCase);

    for (size_t i = 0; i < INPUT_COUNT; ++i) {
        auto config = RejectCase("format_" + inputNames[i] + "_nchw", "format_unsupported",
                                 "input[" + std::to_string(i) + "] format");
        UseFourDimTensorShapes(config);
        if (i >= 4) {
            config.inputShapes[i] = {1, 1, 1, 1};
        }
        config.inputFormats[i] = ge::FORMAT_NCHW;
        cases.push_back(config);
    }
    const std::array<std::string, OUTPUT_COUNT> outputNames = {"var", "gradient_accumulator",
                                                               "gradient_squared_accumulator"};
    for (size_t i = 0; i < OUTPUT_COUNT; ++i) {
        auto config = RejectCase("format_output_" + outputNames[i] + "_nchw", "format_unsupported",
                                 "output[" + std::to_string(i) + "] format");
        UseFourDimTensorShapes(config);
        config.outputFormats[i] = ge::FORMAT_NCHW;
        cases.push_back(config);
    }

    auto rankCase = RejectCase("rank9_var", "rank_9_tensor", "var rank");
    rankCase.expectedErrors.push_back("num of dimensions of input/output[var_in__] should be in the range of [0, 8]");
    rankCase.allowedFailureStages.push_back("parameter_check");
    for (size_t i = 0; i < 4; ++i) {
        rankCase.inputShapes[i] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    }
    cases.push_back(rankCase);

    for (size_t i = 1; i < 4; ++i) {
        auto config = RejectCase("shape_" + inputNames[i] + "_mismatch", "shape_dimension_violation",
                                 "input[" + std::to_string(i) + "] shape must exactly match var shape");
        config.inputShapes[i] = {2, 2};
        cases.push_back(config);
    }
    for (size_t i = 4; i < INPUT_COUNT; ++i) {
        auto config = RejectCase("shape_" + inputNames[i] + "_not_scalar", "shape_dimension_violation",
                                 "input[" + std::to_string(i) + "] must have scalar shape [1]");
        config.inputShapes[i] = {1, 1};
        cases.push_back(config);
    }
    return cases;
}

float HalfToFloat(uint16_t value)
{
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000U) << 16U;
    int32_t exponent = static_cast<int32_t>((value >> 10U) & 0x1FU);
    uint32_t mantissa = value & 0x03FFU;
    uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 127 - 15 + 1;
            while ((mantissa & 0x0400U) == 0) {
                mantissa <<= 1U;
                --exponent;
            }
            mantissa &= 0x03FFU;
            bits = sign | (static_cast<uint32_t>(exponent) << 23U) | (mantissa << 13U);
        }
    } else if (exponent == 0x1F) {
        bits = sign | 0x7F800000U | (mantissa << 13U);
    } else {
        bits = sign | (static_cast<uint32_t>(exponent + (127 - 15)) << 23U) | (mantissa << 13U);
    }
    float result = 0.0F;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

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
    if (dtype == ge::DT_FLOAT16) {
        std::vector<uint16_t> values(static_cast<size_t>(count), 0x3C00U);
        return ge::Tensor(desc, reinterpret_cast<uint8_t*>(values.data()), values.size() * sizeof(uint16_t));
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

ge::Operator AddVariable(const std::string& name, uint32_t index, ge::Operator& initializer,
                         const std::vector<int64_t>& shape, ge::DataType dtype, ge::Format format, ge::Graph& graph)
{
    ge::TensorDesc desc(ge::Shape(shape), format, dtype);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(format);
    desc.SetRealDimCnt(shape.size());
    auto variable = ge::op::Variable(name.c_str())
                        .set_input_x(initializer)
                        .set_attr_index(index)
                        .set_attr_value(MakeTensor(desc, dtype, ElementCount(shape)))
                        .set_attr_shared_name(name.c_str());
    variable.update_input_desc_x(desc);
    variable.update_output_desc_y(desc);
    graph.AddOp(variable);
    return variable;
}

bool VerifyOutput(const std::vector<ge::Tensor>& result, const CaseConfig& config)
{
    if (result.size() != 3) {
        std::cerr << "OUTPUT_VERIFY FAIL result_count=" << result.size() << " expected=3" << std::endl;
        return false;
    }
    // The OpDef signatures require all floating-point inputs and outputs to use the var dtype.  For the mixed-source
    // cases GE inserts casts before the custom op, so all three observed outputs use inputDtypes[0].
    const std::array<ge::DataType, OUTPUT_COUNT> expectedDtypes = {config.inputDtypes[0], config.inputDtypes[0],
                                                                   config.inputDtypes[0]};
    for (size_t i = 0; i < result.size(); ++i) {
        const auto& output = result[i];
        if (output.GetTensorDesc().GetDataType() != expectedDtypes[i] ||
            output.GetTensorDesc().GetShape().GetDims() != config.inputShapes[0]) {
            std::cerr << "OUTPUT_VERIFY FAIL index=" << i << " dtype=" << output.GetTensorDesc().GetDataType()
                      << " expected_dtype=" << expectedDtypes[i] << " actual_shape=";
            for (const auto dim : output.GetTensorDesc().GetShape().GetDims()) {
                std::cerr << dim << ",";
            }
            std::cerr << " expected_shape=";
            for (const auto dim : config.inputShapes[0]) {
                std::cerr << dim << ",";
            }
            std::cerr << std::endl;
            return false;
        }
    }
    const auto count = ElementCount(config.inputShapes[0]);
    const float expectedVar = -1.0F / (1.0F + std::sqrt(2.0F));
    const std::array<float, OUTPUT_COUNT> expectedValues = {expectedVar, 2.0F, 2.0F};
    for (int64_t i = 0; i < count; ++i) {
        for (size_t outputIndex = 0; outputIndex < OUTPUT_COUNT; ++outputIndex) {
            const auto* data = result[outputIndex].GetData();
            if (data == nullptr) {
                std::cerr << "OUTPUT_VERIFY FAIL output=" << outputIndex << " null_data" << std::endl;
                return false;
            }
            const float actual = expectedDtypes[outputIndex] == ge::DT_FLOAT16 ?
                                     HalfToFloat(reinterpret_cast<const uint16_t*>(data)[i]) :
                                     reinterpret_cast<const float*>(data)[i];
            const float tolerance = expectedDtypes[outputIndex] == ge::DT_FLOAT16 ? 2.0e-3F : 1.0e-4F;
            if (!std::isfinite(actual) || std::abs(actual - expectedValues[outputIndex]) > tolerance) {
                std::cerr << "OUTPUT_VERIFY FAIL output=" << outputIndex << " index=" << i << " actual=" << actual
                          << " expected=" << expectedValues[outputIndex] << " tolerance=" << tolerance << std::endl;
                return false;
            }
        }
    }
    return true;
}

void BuildGraph(const CaseConfig& config, ge::Graph& graph, std::vector<ge::Tensor>& tensors,
                std::vector<ge::Operator>& inputs, std::vector<ge::Operator>& outputs)
{
    uint32_t index = 0;
    const auto sourceDtype = config.castVar ? ge::DT_INT32 : config.inputDtypes[0];
    auto varData = AddData(config.id + "_var", index++, config.inputShapes[0], sourceDtype, config.inputFormats[0],
                           graph, tensors, inputs);
    ge::Operator var = varData;
    if (config.castVar) {
        ge::TensorDesc sourceDesc(ge::Shape(config.inputShapes[0]), config.inputFormats[0], sourceDtype);
        ge::TensorDesc castDesc(ge::Shape(config.inputShapes[0]), config.inputFormats[0], config.inputDtypes[0]);
        auto cast = ge::op::Cast((config.id + "_cast").c_str())
                        .set_input_x(varData)
                        .set_attr_dst_type(config.inputDtypes[0]);
        cast.update_input_desc_x(sourceDesc);
        cast.update_output_desc_y(castDesc);
        graph.AddOp(cast);
        var = cast;
    }

    auto varValue = var;
    var = AddVariable(config.id + "_var_variable", 0, varValue, config.inputShapes[0], config.inputDtypes[0],
                      config.inputFormats[0], graph);

    auto gradientAccumulatorData = AddData(config.id + "_ga", index++, config.inputShapes[1], config.inputDtypes[1],
                                           config.inputFormats[1], graph, tensors, inputs);
    auto gradientAccumulator = AddVariable(config.id + "_ga_variable", 1, gradientAccumulatorData,
                                           config.inputShapes[1], config.inputDtypes[1], config.inputFormats[1], graph);
    auto gradientSquaredAccumulatorData = AddData(config.id + "_gsa", index++, config.inputShapes[2],
                                                  config.inputDtypes[2], config.inputFormats[2], graph, tensors,
                                                  inputs);
    auto gradientSquaredAccumulator = AddVariable(config.id + "_gsa_variable", 2, gradientSquaredAccumulatorData,
                                                  config.inputShapes[2], config.inputDtypes[2], config.inputFormats[2],
                                                  graph);
    auto grad = AddData(config.id + "_grad", index++, config.inputShapes[3], config.inputDtypes[3],
                        config.inputFormats[3], graph, tensors, inputs);
    auto lr = AddData(config.id + "_lr", index++, config.inputShapes[4], config.inputDtypes[4], config.inputFormats[4],
                      graph, tensors, inputs);
    auto l1 = AddData(config.id + "_l1", index++, config.inputShapes[5], config.inputDtypes[5], config.inputFormats[5],
                      graph, tensors, inputs);
    auto l2 = AddData(config.id + "_l2", index++, config.inputShapes[6], config.inputDtypes[6], config.inputFormats[6],
                      graph, tensors, inputs);
    auto globalStep = AddData(config.id + "_gs", index, config.inputShapes[7], config.inputDtypes[7],
                              config.inputFormats[7], graph, tensors, inputs);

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
    const ge::TensorDesc varDesc(ge::Shape(config.inputShapes[0]), config.inputFormats[0], config.inputDtypes[0]);
    const ge::TensorDesc gaDesc(ge::Shape(config.inputShapes[1]), config.inputFormats[1], config.inputDtypes[1]);
    const ge::TensorDesc gsaDesc(ge::Shape(config.inputShapes[2]), config.inputFormats[2], config.inputDtypes[2]);
    const ge::TensorDesc gradDesc(ge::Shape(config.inputShapes[3]), config.inputFormats[3], config.inputDtypes[3]);
    const ge::TensorDesc lrDesc(ge::Shape(config.inputShapes[4]), config.inputFormats[4], config.inputDtypes[4]);
    const ge::TensorDesc l1Desc(ge::Shape(config.inputShapes[5]), config.inputFormats[5], config.inputDtypes[5]);
    const ge::TensorDesc l2Desc(ge::Shape(config.inputShapes[6]), config.inputFormats[6], config.inputDtypes[6]);
    const ge::TensorDesc globalStepDesc(ge::Shape(config.inputShapes[7]), config.inputFormats[7],
                                        config.inputDtypes[7]);
    op.update_input_desc_var(varDesc);
    op.update_input_desc_gradient_accumulator(gaDesc);
    op.update_input_desc_gradient_squared_accumulator(gsaDesc);
    op.update_input_desc_grad(gradDesc);
    op.update_input_desc_lr(lrDesc);
    op.update_input_desc_l1(l1Desc);
    op.update_input_desc_l2(l2Desc);
    op.update_input_desc_global_step(globalStepDesc);
    const ge::TensorDesc outputVarDesc(ge::Shape(config.inputShapes[0]), config.outputFormats[0],
                                       config.inputDtypes[0]);
    const ge::TensorDesc outputGaDesc(ge::Shape(config.inputShapes[1]), config.outputFormats[1], config.inputDtypes[0]);
    const ge::TensorDesc outputGsaDesc(ge::Shape(config.inputShapes[2]), config.outputFormats[2],
                                       config.inputDtypes[0]);
    op.update_output_desc_var(outputVarDesc);
    op.update_output_desc_gradient_accumulator(outputGaDesc);
    op.update_output_desc_gradient_squared_accumulator(outputGsaDesc);
    if (config.expectAccept) {
        auto assignVar = ge::op::Assign((config.id + "_assign_var").c_str())
                             .set_input_ref(var)
                             .set_input_value(varValue)
                             .set_attr_validate_shape(true)
                             .set_attr_use_locking(false);
        assignVar.update_input_desc_ref(varDesc);
        assignVar.update_input_desc_value(varDesc);
        assignVar.update_output_desc_ref(varDesc);
        graph.AddOp(assignVar);
        op.AddControlInput(assignVar);
        auto assignGradientAccumulator = ge::op::Assign((config.id + "_assign_ga").c_str())
                                             .set_input_ref(gradientAccumulator)
                                             .set_input_value(gradientAccumulatorData)
                                             .set_attr_validate_shape(true)
                                             .set_attr_use_locking(false);
        assignGradientAccumulator.update_input_desc_ref(gaDesc);
        assignGradientAccumulator.update_input_desc_value(gaDesc);
        assignGradientAccumulator.update_output_desc_ref(gaDesc);
        graph.AddOp(assignGradientAccumulator);
        op.AddControlInput(assignGradientAccumulator);
        auto assignGradientSquaredAccumulator = ge::op::Assign((config.id + "_assign_gsa").c_str())
                                                    .set_input_ref(gradientSquaredAccumulator)
                                                    .set_input_value(gradientSquaredAccumulatorData)
                                                    .set_attr_validate_shape(true)
                                                    .set_attr_use_locking(false);
        assignGradientSquaredAccumulator.update_input_desc_ref(gsaDesc);
        assignGradientSquaredAccumulator.update_input_desc_value(gsaDesc);
        assignGradientSquaredAccumulator.update_output_desc_ref(gsaDesc);
        graph.AddOp(assignGradientSquaredAccumulator);
        op.AddControlInput(assignGradientSquaredAccumulator);
    }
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
        const std::string failureStage = FailureStage(actualError);
        const bool stageMatched = Contains(config.allowedFailureStages, failureStage);
        const bool errorMatched = MatchesAnyError(config.expectedErrors, actualError);
        if (!stageMatched || !errorMatched) {
            std::cout << "EXCEPTION_CASE " << config.id
                      << " FAIL expected=reject actual=reject failure_stage=" << failureStage
                      << " failure_stage_matched=" << (stageMatched ? "true" : "false")
                      << " error_signature_matched=" << (errorMatched ? "true" : "false")
                      << " actual_error=" << actualError << std::endl;
            return false;
        }
        std::cout << "EXCEPTION_CASE " << config.id << " PASS category=" << config.category
                  << " expected=reject actual=reject failure_stage=" << failureStage
                  << " kernel_launched=false error_signature_matched=true actual_error=" << actualError;
        if (config.category == "rank_9_tensor") {
            std::cout << " rank=9";
        }
        std::cout << std::endl;
        return true;
    }

    if (status != ge::SUCCESS) {
        std::cout << "EXCEPTION_CASE " << config.id
                  << " FAIL expected=accept actual=reject error=" << ge::GEGetErrorMsgV2().GetString() << std::endl;
        return false;
    }
    if (!VerifyOutput(result, config)) {
        std::cout << "EXCEPTION_CASE " << config.id << " FAIL expected=accept actual=accept output_verified=false"
                  << std::endl;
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
    const std::vector<CaseConfig> cases = BuildCases();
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
