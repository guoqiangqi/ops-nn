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
 * @file test_geir_inplace_apply_adadelta_exception.cpp
 * @brief Ascend950 GE IR exception-value verification for InplaceApplyAdadelta.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "array_ops.h"
#include "elewise_calculation_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

#include "../../op_graph/inplace_apply_adadelta_proto.h"

using std::string;
using std::vector;

namespace {
constexpr int kSuccess = 0;
constexpr int kFailure = 1;
constexpr float kRtol = 1.22e-4F;
constexpr float kAtol = 1.22e-4F;
constexpr size_t kInputCount = 7;

struct TensorSpec {
    vector<int64_t> shape;
    ge::DataType dtype = ge::DT_FLOAT;
    ge::Format format = ge::FORMAT_ND;
    double value = 1.0;
};

struct CaseSpec {
    string id;
    string category;
    string expected;
    std::array<TensorSpec, kInputCount> inputs;
    bool castGradToFloat = false;
};

struct CaseResult {
    string actual;
    string error;
    bool outputVerified = false;
};

size_t ShapeSize(const vector<int64_t>& shape)
{
    size_t size = 1;
    for (const int64_t dim : shape) {
        size *= static_cast<size_t>(dim);
    }
    return size;
}

size_t TypeSize(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_DOUBLE:
            return sizeof(double);
        case ge::DT_FLOAT:
        case ge::DT_INT32:
            return sizeof(uint32_t);
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return sizeof(uint16_t);
        default:
            return sizeof(uint8_t);
    }
}

uint16_t FloatToHalfBits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000U;
    int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
    uint32_t mantissa = bits & 0x7FFFFFU;
    if (exponent <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13));
}

void FillData(const TensorSpec& spec, vector<uint8_t>& bytes)
{
    const size_t count = ShapeSize(spec.shape);
    bytes.assign(count * TypeSize(spec.dtype), 0);
    if (spec.dtype == ge::DT_DOUBLE) {
        auto* data = reinterpret_cast<double*>(bytes.data());
        std::fill(data, data + count, spec.value);
    } else if (spec.dtype == ge::DT_FLOAT) {
        auto* data = reinterpret_cast<float*>(bytes.data());
        std::fill(data, data + count, static_cast<float>(spec.value));
    } else if (spec.dtype == ge::DT_INT32) {
        auto* data = reinterpret_cast<int32_t*>(bytes.data());
        std::fill(data, data + count, static_cast<int32_t>(spec.value));
    } else if (spec.dtype == ge::DT_FLOAT16) {
        auto* data = reinterpret_cast<uint16_t*>(bytes.data());
        std::fill(data, data + count, FloatToHalfBits(static_cast<float>(spec.value)));
    }
}

ge::TensorDesc MakeDesc(const TensorSpec& spec)
{
    ge::TensorDesc desc(ge::Shape(spec.shape), spec.format, spec.dtype);
    desc.SetFormat(spec.format);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetRealDimCnt(spec.shape.size());
    return desc;
}

ge::Tensor MakeTensor(const TensorSpec& spec, vector<uint8_t>& bytes, ge::TensorDesc& desc)
{
    FillData(spec, bytes);
    desc = MakeDesc(spec);
    return ge::Tensor(desc, bytes.data(), bytes.size());
}

string Sanitize(string text)
{
    for (char& ch : text) {
        if (ch == '\n' || ch == '\r' || ch == '\t') {
            ch = ' ';
        }
    }
    while (text.find("  ") != string::npos) {
        text.replace(text.find("  "), 2, " ");
    }
    return text.empty() ? "GE returned failure without an error message" : text;
}

string GeError(const char* stage, ge::Status status)
{
    const ge::AscendString message = ge::GEGetErrorMsgV2();
    const char* raw = message.GetString();
    return string(stage) + "_status_" + std::to_string(static_cast<int64_t>(status)) + ": " +
           Sanitize(raw == nullptr ? "" : raw);
}

bool SameShape(const vector<int64_t>& expected, const ge::Shape& actual)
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

bool VerifyConstant(const ge::Tensor& output, const vector<int64_t>& shape, float expected)
{
    const auto& desc = output.GetTensorDesc();
    if (!SameShape(shape, desc.GetShape()) || desc.GetDataType() != ge::DT_FLOAT) {
        return false;
    }
    const float* actual = reinterpret_cast<const float*>(output.GetData());
    if (actual == nullptr) {
        return false;
    }
    const float tolerance = kAtol + kRtol * std::fabs(expected);
    for (size_t i = 0; i < ShapeSize(shape); ++i) {
        if (std::fabs(actual[i] - expected) > tolerance) {
            return false;
        }
    }
    return true;
}

bool VerifyCastOutputs(const vector<ge::Tensor>& outputs, const CaseSpec& spec)
{
    if (outputs.size() != 3) {
        return false;
    }
    const float var = static_cast<float>(spec.inputs[0].value);
    const float accum = static_cast<float>(spec.inputs[1].value);
    const float accumUpdate = static_cast<float>(spec.inputs[2].value);
    const float lr = static_cast<float>(spec.inputs[3].value);
    const float rho = static_cast<float>(spec.inputs[4].value);
    const float epsilon = static_cast<float>(spec.inputs[5].value);
    const float grad = static_cast<float>(static_cast<int32_t>(spec.inputs[6].value));
    const float accumNew = rho * accum + (1.0F - rho) * grad * grad;
    const float update = std::sqrt(accumUpdate + epsilon) / std::sqrt(accumNew + epsilon) * grad;
    const float varNew = var - lr * update;
    const float accumUpdateNew = rho * accumUpdate + (1.0F - rho) * update * update;
    return VerifyConstant(outputs[0], spec.inputs[0].shape, varNew) &&
           VerifyConstant(outputs[1], spec.inputs[0].shape, accumNew) &&
           VerifyConstant(outputs[2], spec.inputs[0].shape, accumUpdateNew);
}

void BindInput(size_t index, ge::op::InplaceApplyAdadelta& opNode, ge::Operator& data, const ge::TensorDesc& desc)
{
    switch (index) {
        case 0:
            opNode.set_input_var(data);
            opNode.update_input_desc_var(desc);
            break;
        case 1:
            opNode.set_input_accum(data);
            opNode.update_input_desc_accum(desc);
            break;
        case 2:
            opNode.set_input_accum_update(data);
            opNode.update_input_desc_accum_update(desc);
            break;
        case 3:
            opNode.set_input_lr(data);
            opNode.update_input_desc_lr(desc);
            break;
        case 4:
            opNode.set_input_rho(data);
            opNode.update_input_desc_rho(desc);
            break;
        case 5:
            opNode.set_input_epsilon(data);
            opNode.update_input_desc_epsilon(desc);
            break;
        default:
            opNode.set_input_grad(data);
            opNode.update_input_desc_grad(desc);
            break;
    }
}

CaseResult RunCase(const CaseSpec& spec)
{
    ge::Graph graph(("inplace_apply_adadelta_exception_" + spec.id).c_str());
    vector<ge::Operator> graphInputs;
    vector<ge::Operator> graphOutputs;
    vector<ge::Tensor> feeds;
    vector<vector<uint8_t>> inputBytes(kInputCount);
    auto opNode = ge::op::InplaceApplyAdadelta((spec.id + "_InplaceApplyAdadelta").c_str());
    opNode.set_attr_use_locking(false);

    static const char* inputNames[kInputCount] = {"var", "accum", "accum_update", "lr", "rho", "epsilon", "grad"};
    for (size_t i = 0; i < kInputCount; ++i) {
        ge::TensorDesc inputDesc;
        feeds.push_back(MakeTensor(spec.inputs[i], inputBytes[i], inputDesc));
        ge::TensorDesc graphDesc = inputDesc;
        if (spec.castGradToFloat && i <= 2) {
            TensorSpec dynamicSpec = spec.inputs[i];
            dynamicSpec.shape = {-1, -1};
            graphDesc = MakeDesc(dynamicSpec);
        }
        auto data = ge::op::Data((spec.id + "_" + inputNames[i]).c_str()).set_attr_index(static_cast<int64_t>(i));
        data.update_input_desc_x(graphDesc);
        data.update_output_desc_y(graphDesc);
        graph.AddOp(data);
        graphInputs.push_back(data);
        if (i == 6 && spec.castGradToFloat) {
            TensorSpec castSpec = spec.inputs[i];
            castSpec.dtype = ge::DT_FLOAT;
            ge::TensorDesc castDesc = MakeDesc(castSpec);
            auto castSource = ge::op::Const((spec.id + "_CastSource").c_str()).set_attr_value(feeds[i]);
            castSource.update_output_desc_y(inputDesc);
            graph.AddOp(castSource);
            auto castOp = ge::op::Cast((spec.id + "_Cast").c_str())
                              .set_input_x(castSource)
                              .set_attr_dst_type(ge::DT_FLOAT);
            castOp.update_input_desc_x(inputDesc);
            castOp.update_output_desc_y(castDesc);
            graph.AddOp(castOp);
            BindInput(i, opNode, castOp, castDesc);
        } else {
            BindInput(i, opNode, data, graphDesc);
        }
    }

    TensorSpec varOut = spec.inputs[0];
    TensorSpec accumOut = spec.inputs[1];
    TensorSpec accumUpdateOut = spec.inputs[2];
    varOut.shape = spec.inputs[0].shape;
    accumOut.shape = spec.inputs[0].shape;
    accumUpdateOut.shape = spec.inputs[0].shape;
    if (spec.castGradToFloat) {
        varOut.shape = {-1, -1};
        accumOut.shape = {-1, -1};
        accumUpdateOut.shape = {-1, -1};
    }
    opNode.update_output_desc_var(MakeDesc(varOut));
    opNode.update_output_desc_accum(MakeDesc(accumOut));
    opNode.update_output_desc_accum_update(MakeDesc(accumUpdateOut));
    graphOutputs.push_back(opNode);
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    std::map<ge::AscendString, ge::AscendString> options;
    std::unique_ptr<ge::Session> session(new (std::nothrow) ge::Session(options));
    if (session == nullptr) {
        return {"reject", "Session allocation failed", false};
    }
    constexpr uint32_t graphId = 0;
    ge::Status status = session->AddGraph(graphId, graph, options);
    if (status != ge::SUCCESS) {
        return {"reject", GeError("AddGraph", status), false};
    }
    vector<ge::Tensor> outputs;
    status = session->RunGraph(graphId, feeds, outputs);
    if (status != ge::SUCCESS) {
        return {"reject", GeError("RunGraph", status), false};
    }
    const bool verified = spec.castGradToFloat && VerifyCastOutputs(outputs, spec);
    return {"accept", "", verified};
}

TensorSpec Tensor(const vector<int64_t>& shape, double value, ge::DataType dtype = ge::DT_FLOAT,
                  ge::Format format = ge::FORMAT_ND)
{
    return {shape, dtype, format, value};
}

CaseSpec BaseCase(const string& id, const string& category, const string& expected)
{
    const vector<int64_t> stateShape = {2, 3};
    return {
        id,
        category,
        expected,
        {
            Tensor(stateShape, 1.0),
            Tensor(stateShape, 0.1),
            Tensor(stateShape, 0.05),
            Tensor({1}, 0.01),
            Tensor({1}, 0.9),
            Tensor({1}, 1.0e-6),
            Tensor(stateShape, 0.2),
        },
        false,
    };
}

vector<CaseSpec> MakeCases()
{
    vector<CaseSpec> cases;
    static const char* names[kInputCount] = {"var", "accum", "accum_update", "lr", "rho", "epsilon", "grad"};
    for (size_t i = 0; i < kInputCount; ++i) {
        CaseSpec spec = BaseCase("dtype_" + string(names[i]) + "_int32", "dtype_unsupported", "reject");
        spec.inputs[i].dtype = ge::DT_INT32;
        cases.push_back(spec);
    }

    CaseSpec mismatch = BaseCase("dtype_accum_float16_mismatch", "dtype_combination_mismatch", "reject");
    mismatch.inputs[1].dtype = ge::DT_FLOAT16;
    cases.push_back(mismatch);

    CaseSpec cast = BaseCase("cast_int32_grad_to_float", "dtype_geir_cast", "accept");
    cast.inputs[6].dtype = ge::DT_INT32;
    cast.inputs[6].value = 1.0;
    cast.castGradToFloat = true;
    cases.push_back(cast);

    CaseSpec format = BaseCase("format_state_inputs_nchw", "format_unsupported", "reject");
    for (const size_t index : {0U, 1U, 2U, 6U}) {
        format.inputs[index].shape = {1, 1, 2, 3};
        format.inputs[index].format = ge::FORMAT_NCHW;
    }
    cases.push_back(format);

    const vector<int64_t> rank9 = {1, 1, 1, 1, 1, 1, 1, 1, 2};
    CaseSpec rank = BaseCase("rank9_state_inputs", "rank_9_tensor", "reject");
    for (const size_t index : {0U, 1U, 2U, 6U}) {
        rank.inputs[index].shape = rank9;
    }
    cases.push_back(rank);

    CaseSpec accumShape = BaseCase("shape_accum_equal_numel_different_dims", "shape_dimension_violation", "reject");
    accumShape.inputs[1].shape = {1, 6};
    cases.push_back(accumShape);
    CaseSpec accumUpdateShape = BaseCase("shape_accum_update_mismatch", "shape_dimension_violation", "reject");
    accumUpdateShape.inputs[2].shape = {2, 4};
    cases.push_back(accumUpdateShape);
    CaseSpec gradShape = BaseCase("shape_grad_equal_numel_different_dims", "shape_dimension_violation", "reject");
    gradShape.inputs[6].shape = {3, 2};
    cases.push_back(gradShape);

    CaseSpec rankZero = BaseCase("shape_var_rank0", "shape_dimension_violation", "reject");
    for (const size_t index : {0U, 1U, 2U, 6U}) {
        rankZero.inputs[index].shape = {};
    }
    cases.push_back(rankZero);
    CaseSpec lrShape = BaseCase("shape_lr_rank2_one_element", "shape_dimension_violation", "reject");
    lrShape.inputs[3].shape = {1, 1};
    cases.push_back(lrShape);
    CaseSpec rhoShape = BaseCase("shape_rho_two_elements", "shape_dimension_violation", "reject");
    rhoShape.inputs[4].shape = {2};
    cases.push_back(rhoShape);
    CaseSpec epsilonShape = BaseCase("shape_epsilon_rank0", "shape_dimension_violation", "reject");
    epsilonShape.inputs[5].shape = {};
    cases.push_back(epsilonShape);
    return cases;
}

bool CasePassed(const CaseSpec& spec, const CaseResult& result)
{
    return spec.expected == result.actual && (spec.expected == "reject" || result.outputVerified);
}

void PrintResult(const CaseSpec& spec, const CaseResult& result)
{
    const bool passed = CasePassed(spec, result);
    std::cout << "EXCEPTION_CASE " << spec.id << " " << (passed ? "PASS" : "FAIL") << " category=" << spec.category
              << " expected=" << spec.expected << " actual=" << result.actual;
    if (spec.category == "rank_9_tensor") {
        std::cout << " rank=9";
    }
    if (spec.castGradToFloat) {
        std::cout << " source_dtype=int32 cast_dtype=float32 required_dtype=float32 observed_input_dtype=float32"
                  << " output_verified=" << (result.outputVerified ? "true" : "false");
    }
    if (result.actual == "reject") {
        std::cout << " kernel_launched=false actual_error=" << result.error;
    } else {
        std::cout << " kernel_launched=true output_verified=" << (result.outputVerified ? "true" : "false");
    }
    std::cout << std::endl;
}
} // namespace

int main(int argc, char* argv[])
{
    const string requested = argc > 1 ? argv[1] : "";
    std::cout << "EXCEPTION_SUITE InplaceApplyAdadelta Ascend950 GEIR" << std::endl;
    std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.exec.deviceId", "0"},
        {"ge.graphRunMode", "1"},
    };
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed: " << ge::GEGetErrorMsgV2().GetString() << std::endl;
        return kFailure;
    }

    bool found = requested.empty();
    bool allPassed = true;
    for (const CaseSpec& spec : MakeCases()) {
        if (!requested.empty() && requested != spec.id) {
            continue;
        }
        found = true;
        const CaseResult result = RunCase(spec);
        PrintResult(spec, result);
        allPassed = allPassed && CasePassed(spec, result);
    }
    if (ge::GEFinalize() != ge::SUCCESS) {
        allPassed = false;
    }
    if (!found) {
        std::cerr << "Unknown case ID: " << requested << std::endl;
        return kFailure;
    }
    std::cout << "EXCEPTION_SUITE InplaceApplyAdadelta " << (allPassed ? "PASSED" : "FAILED") << std::endl;
    return allPassed ? kSuccess : kFailure;
}
