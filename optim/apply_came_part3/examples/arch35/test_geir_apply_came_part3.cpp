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
 * \file test_geir_apply_came_part3.cpp
 * \brief GE IR invocation and result verification for ApplyCamePart3.
 */

#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <new>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "graph/operator_reg.h"
#include "tensor.h"
#include "types.h"
#include "../../op_graph/apply_came_part3_proto.h"

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
} // namespace ge

using namespace ge;

namespace {
constexpr int32_t RETURN_SUCCESS = 0;
constexpr int32_t RETURN_FAILED = -1;
constexpr float RTOL = 1.0e-4F;
constexpr float ATOL = 1.0e-4F;

const std::vector<int64_t> MATRIX_SHAPE = {2, 3};
const std::vector<int64_t> SCALAR_SHAPE = {1};
const std::vector<int64_t> GLOBAL_SHAPE_TENSOR_SHAPE = {2};
const std::vector<int64_t> ROW_OUTPUT_SHAPE = {2};
const std::vector<int64_t> COL_OUTPUT_SHAPE = {3};

struct GoldenOutput {
    std::vector<float> mOut;
    std::vector<float> sumUR;
    std::vector<float> sumUC;
    std::vector<float> sumURc;
};

TensorDesc CreateHostTensorDesc(const std::vector<int64_t>& shape, DataType dataType)
{
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, dataType);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetRealDimCnt(static_cast<int32_t>(shape.size()));
    return desc;
}

template <typename T>
Tensor CreateTensor(const TensorDesc& desc, const std::vector<T>& data)
{
    return Tensor(desc, reinterpret_cast<const uint8_t*>(data.data()), data.size() * sizeof(T));
}

op::Data CreateDataOp(Graph& graph, const char* name, int64_t index, const TensorDesc& desc)
{
    auto dataOp = op::Data(name).set_attr_index(index);
    dataOp.update_input_desc_x(desc);
    dataOp.update_output_desc_y(desc);
    graph.AddOp(dataOp);
    return dataOp;
}

GoldenOutput ComputeGolden(const std::vector<float>& u, const std::vector<float>& mIn, float eps, float beta1,
                           float clipThreshold, float sumSquareU, const std::vector<int64_t>& globalShape,
                           bool useFirstMoment)
{
    const int64_t rowCount = MATRIX_SHAPE[0];
    const int64_t colCount = MATRIX_SHAPE[1];
    const float scale = sumSquareU / static_cast<float>(globalShape[0] * globalShape[1]) / clipThreshold;
    const float inverseClip = scale > 1.0F ? 1.0F / scale : 1.0F;

    GoldenOutput output;
    output.mOut.resize(u.size());
    output.sumUR.assign(static_cast<size_t>(rowCount), 0.0F);
    output.sumUC.assign(static_cast<size_t>(colCount), 0.0F);
    output.sumURc.assign(1, 0.0F);
    for (int64_t row = 0; row < rowCount; ++row) {
        for (int64_t col = 0; col < colCount; ++col) {
            const size_t index = static_cast<size_t>(row * colCount + col);
            const float uHat = u[index] * inverseClip;
            const float updatedM = beta1 * mIn[index] + (1.0F - beta1) * uHat;
            const float diff = uHat - updatedM;
            const float stat = diff * diff + eps;
            output.mOut[index] = useFirstMoment ? updatedM : mIn[index];
            output.sumUR[static_cast<size_t>(row)] += stat;
            output.sumUC[static_cast<size_t>(col)] += stat;
            output.sumURc[0] += stat;
        }
    }
    return output;
}

bool VerifyTensor(const char* name, const Tensor& tensor, const std::vector<int64_t>& expectedShape,
                  const std::vector<float>& expected)
{
    const TensorDesc desc = tensor.GetTensorDesc();
    if (desc.GetDataType() != ge::DT_FLOAT || desc.GetShape().GetDims() != expectedShape ||
        tensor.GetSize() != expected.size() * sizeof(float) || tensor.GetData() == nullptr) {
        std::cout << name << ": invalid output metadata, dtype=" << desc.GetDataType()
                  << ", elements=" << desc.GetShape().GetShapeSize() << ", bytes=" << tensor.GetSize() << std::endl;
        return false;
    }

    const float* actual = reinterpret_cast<const float*>(tensor.GetData());
    float maxError = 0.0F;
    size_t maxErrorIndex = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) {
            std::cout << name << ": non-finite value at " << i << ", actual=" << actual[i]
                      << ", expected=" << expected[i] << std::endl;
            return false;
        }
        const float error = std::abs(actual[i] - expected[i]);
        const float tolerance = ATOL + RTOL * std::abs(expected[i]);
        if (error > maxError) {
            maxError = error;
            maxErrorIndex = i;
        }
        if (error > tolerance) {
            std::cout << name << ": mismatch at " << i << ", actual=" << actual[i] << ", expected=" << expected[i]
                      << ", error=" << error << ", tolerance=" << tolerance << std::endl;
            return false;
        }
    }

    std::cout << "[PASS] " << name << ": max_error=" << maxError << " at index " << maxErrorIndex << std::endl;
    return true;
}

int32_t CreateApplyCamePart3Graph(Graph& graph, std::vector<Tensor>& graphInputs, std::vector<Operator>& inputs,
                                  std::vector<Operator>& outputs)
{
    const std::vector<float> uHostData = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const std::vector<float> mInHostData(6, 0.5F);
    const std::vector<float> epsHostData = {0.01F};
    const std::vector<float> beta1HostData = {0.9F};
    const std::vector<float> clipThresholdHostData = {1.0F};
    const std::vector<float> sumSquareUHostData = {91.0F};
    const std::vector<int64_t> globalShapeHostData = {2, 3};

    auto applyCamePart3 = op::ApplyCamePart3("apply_came_part3");

    const TensorDesc uDesc = CreateHostTensorDesc(MATRIX_SHAPE, ge::DT_FLOAT);
    auto u = CreateDataOp(graph, "u", static_cast<int64_t>(inputs.size()), uDesc);
    applyCamePart3.set_input_u(u);
    applyCamePart3.update_input_desc_u(uDesc);
    graphInputs.push_back(CreateTensor(uDesc, uHostData));
    inputs.push_back(u);

    const TensorDesc mInDesc = CreateHostTensorDesc(MATRIX_SHAPE, ge::DT_FLOAT);
    auto mIn = CreateDataOp(graph, "m_in", static_cast<int64_t>(inputs.size()), mInDesc);
    applyCamePart3.set_input_m(mIn);
    applyCamePart3.update_input_desc_m(mInDesc);
    graphInputs.push_back(CreateTensor(mInDesc, mInHostData));
    inputs.push_back(mIn);

    const TensorDesc epsDesc = CreateHostTensorDesc(SCALAR_SHAPE, ge::DT_FLOAT);
    auto eps = CreateDataOp(graph, "eps", static_cast<int64_t>(inputs.size()), epsDesc);
    applyCamePart3.set_input_eps(eps);
    applyCamePart3.update_input_desc_eps(epsDesc);
    graphInputs.push_back(CreateTensor(epsDesc, epsHostData));
    inputs.push_back(eps);

    const TensorDesc beta1Desc = CreateHostTensorDesc(SCALAR_SHAPE, ge::DT_FLOAT);
    auto beta1 = CreateDataOp(graph, "beta1", static_cast<int64_t>(inputs.size()), beta1Desc);
    applyCamePart3.set_input_beta1(beta1);
    applyCamePart3.update_input_desc_beta1(beta1Desc);
    graphInputs.push_back(CreateTensor(beta1Desc, beta1HostData));
    inputs.push_back(beta1);

    const TensorDesc clipThresholdDesc = CreateHostTensorDesc(SCALAR_SHAPE, ge::DT_FLOAT);
    auto clipThreshold = CreateDataOp(graph, "clip_threshold", static_cast<int64_t>(inputs.size()), clipThresholdDesc);
    applyCamePart3.set_input_clip_threshold(clipThreshold);
    applyCamePart3.update_input_desc_clip_threshold(clipThresholdDesc);
    graphInputs.push_back(CreateTensor(clipThresholdDesc, clipThresholdHostData));
    inputs.push_back(clipThreshold);

    const TensorDesc sumSquareUDesc = CreateHostTensorDesc(SCALAR_SHAPE, ge::DT_FLOAT);
    auto sumSquareU = CreateDataOp(graph, "sum_square_u", static_cast<int64_t>(inputs.size()), sumSquareUDesc);
    applyCamePart3.set_input_sum_square_u(sumSquareU);
    applyCamePart3.update_input_desc_sum_square_u(sumSquareUDesc);
    graphInputs.push_back(CreateTensor(sumSquareUDesc, sumSquareUHostData));
    inputs.push_back(sumSquareU);

    const TensorDesc globalShapeDesc = CreateHostTensorDesc(GLOBAL_SHAPE_TENSOR_SHAPE, ge::DT_INT64);
    auto globalShape = CreateDataOp(graph, "global_shape", static_cast<int64_t>(inputs.size()), globalShapeDesc);
    applyCamePart3.set_input_global_shape(globalShape);
    applyCamePart3.update_input_desc_global_shape(globalShapeDesc);
    graphInputs.push_back(CreateTensor(globalShapeDesc, globalShapeHostData));
    inputs.push_back(globalShape);

    const TensorDesc mOutDesc(ge::Shape(MATRIX_SHAPE), FORMAT_ND, ge::DT_FLOAT);
    const TensorDesc sumURDesc(ge::Shape(ROW_OUTPUT_SHAPE), FORMAT_ND, ge::DT_FLOAT);
    const TensorDesc sumUCDesc(ge::Shape(COL_OUTPUT_SHAPE), FORMAT_ND, ge::DT_FLOAT);
    const TensorDesc sumURcDesc(ge::Shape(SCALAR_SHAPE), FORMAT_ND, ge::DT_FLOAT);
    applyCamePart3.update_output_desc_m(mOutDesc);
    applyCamePart3.update_output_desc_sum_u_r(sumURDesc);
    applyCamePart3.update_output_desc_sum_u_c(sumUCDesc);
    applyCamePart3.update_output_desc_sum_u_rc(sumURcDesc);
    applyCamePart3.set_attr_use_first_moment(true);

    graph.AddOp(applyCamePart3);
    outputs.push_back(applyCamePart3);
    return RETURN_SUCCESS;
}
} // namespace

int main()
{
    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != RETURN_SUCCESS) {
        std::cout << "GEInitialize failed, ret=" << ret << std::endl;
        return RETURN_FAILED;
    }

    Graph graph("apply_came_part3_geir_example");
    std::vector<Tensor> graphInputs;
    std::vector<Operator> inputs;
    std::vector<Operator> outputs;
    if (CreateApplyCamePart3Graph(graph, graphInputs, inputs, outputs) != RETURN_SUCCESS) {
        ge::GEFinalize();
        return RETURN_FAILED;
    }
    graph.SetInputs(inputs).SetOutputs(outputs);

    std::map<AscendString, AscendString> buildOptions;
    Session* session = new (std::nothrow) Session(buildOptions);
    if (session == nullptr) {
        std::cout << "Create session failed" << std::endl;
        ge::GEFinalize();
        return RETURN_FAILED;
    }

    uint32_t graphId = 0;
    std::map<AscendString, AscendString> graphOptions;
    ret = session->AddGraph(graphId, graph, graphOptions);
    if (ret != RETURN_SUCCESS) {
        std::cout << "AddGraph failed, ret=" << ret << ", error=" << ge::GEGetErrorMsgV2().GetString() << std::endl;
        delete session;
        ge::GEFinalize();
        return RETURN_FAILED;
    }

    std::vector<Tensor> graphOutputs;
    ret = session->RunGraph(graphId, graphInputs, graphOutputs);
    if (ret != RETURN_SUCCESS) {
        std::cout << "RunGraph failed, ret=" << ret << ", error=" << ge::GEGetErrorMsgV2().GetString() << std::endl;
        delete session;
        ge::GEFinalize();
        return RETURN_FAILED;
    }

    const std::vector<float> uHostData = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const std::vector<float> mInHostData(6, 0.5F);
    const GoldenOutput golden = ComputeGolden(uHostData, mInHostData, 0.01F, 0.9F, 1.0F, 91.0F, {2, 3}, true);
    bool pass = graphOutputs.size() == 4;
    if (!pass) {
        std::cout << "Expected 4 outputs, got " << graphOutputs.size() << std::endl;
    } else {
        pass = VerifyTensor("m_out", graphOutputs[0], MATRIX_SHAPE, golden.mOut) &&
               VerifyTensor("sum_u_r", graphOutputs[1], ROW_OUTPUT_SHAPE, golden.sumUR) &&
               VerifyTensor("sum_u_c", graphOutputs[2], COL_OUTPUT_SHAPE, golden.sumUC) &&
               VerifyTensor("sum_u_rc", graphOutputs[3], SCALAR_SHAPE, golden.sumURc);
    }

    delete session;
    ret = ge::GEFinalize();
    if (ret != RETURN_SUCCESS) {
        std::cout << "GEFinalize failed, ret=" << ret << std::endl;
        return RETURN_FAILED;
    }
    if (!pass) {
        return RETURN_FAILED;
    }
    std::cout << "Run test_geir_apply_came_part3 success." << std::endl;
    return RETURN_SUCCESS;
}
