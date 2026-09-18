/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_THNN_FUSED_GRU_CELL_EXAMPLES_ARCH35_THNN_FUSED_GRU_CELL_GEIR_TEST_COMMON_H
#define OPS_NN_THNN_FUSED_GRU_CELL_EXAMPLES_ARCH35_THNN_FUSED_GRU_CELL_GEIR_TEST_COMMON_H

#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "graph.h"
#include "tensor.h"
#include "types.h"
#include "array_ops.h"

#include "../../op_graph/thnn_fused_gru_cell_proto.h"

namespace thnn_geir_test {

// 门序 [r, z, n]：rg/zg = sigmoid(gi+gh+b1+b2)，ng = tanh(gi_n+b1_n+rg*(gh_n+b2_n))，
// hy = ng + zg*(hx-ng)，storage = [rg|zg|ng|hx|gh_n+b2_n]（与 kernel/aten 一致）
inline float Sigmoid(float x)
{
    return 1.0F / (1.0F + std::exp(-x));
}

struct GruCaseShape {
    int64_t batch;
    int64_t hidden;
};

inline std::string ShapeToJson(const std::vector<int64_t>& shape)
{
    std::ostringstream stream;
    stream << "[";
    for (size_t index = 0; index < shape.size(); ++index) {
        if (index != 0) {
            stream << ",";
        }
        stream << shape[index];
    }
    stream << "]";
    return stream.str();
}

inline std::vector<int64_t> GateShape(const GruCaseShape& shape)
{
    return {shape.batch, 3 * shape.hidden};
}

inline std::vector<int64_t> HxShape(const GruCaseShape& shape)
{
    return {shape.batch, shape.hidden};
}

inline std::vector<int64_t> BiasShape(const GruCaseShape& shape)
{
    return {3 * shape.hidden};
}

inline size_t NumElements(const std::vector<int64_t>& shape)
{
    size_t numel = 1;
    for (int64_t dim : shape) {
        numel *= static_cast<size_t>(dim);
    }
    return numel;
}

// 确定性输入（|v| < 1，与 aclnn example 同风格）
inline void FillGates(int64_t batch, int64_t threeH, std::vector<float>& gates, int64_t salt)
{
    gates.assign(static_cast<size_t>(batch * threeH), 0.0F);
    for (int64_t row = 0; row < batch; ++row) {
        for (int64_t col = 0; col < threeH; ++col) {
            const size_t index = static_cast<size_t>(row * threeH + col);
            const int64_t k = (index * 7 + salt * 3 + 1) % 13;
            gates[index] = -0.8F + 1.6F * static_cast<float>(k) / 13.0F;
        }
    }
}

inline void FillHx(int64_t batch, int64_t hidden, std::vector<float>& hx)
{
    hx.assign(static_cast<size_t>(batch * hidden), 0.0F);
    for (size_t index = 0; index < hx.size(); ++index) {
        hx[index] = -0.5F + static_cast<float>(index % 7) / 7.0F;
    }
}

inline void FillBias(int64_t threeH, std::vector<float>& bias, int64_t salt)
{
    bias.assign(static_cast<size_t>(threeH), 0.0F);
    for (int64_t index = 0; index < threeH; ++index) {
        bias[static_cast<size_t>(index)] =
            0.01F * static_cast<float>((index + salt) % 5) - 0.02F;
    }
}

// CPU Golden：fp32 参考实现（与 spec 公式一致）
struct GruReference {
    std::vector<float> hy;
    std::vector<float> storage;
};

inline GruReference ComputeReference(const std::vector<float>& inputGates, const std::vector<float>& hiddenGates,
                                     const std::vector<float>& hx, const std::vector<float>& inputBias,
                                     const std::vector<float>& hiddenBias, int64_t batch, int64_t hidden)
{
    GruReference result;
    const int64_t threeH = 3 * hidden;
    result.hy.assign(static_cast<size_t>(batch * hidden), 0.0F);
    result.storage.assign(static_cast<size_t>(batch * 5 * hidden), 0.0F);
    for (int64_t row = 0; row < batch; ++row) {
        for (int64_t col = 0; col < hidden; ++col) {
            const size_t gateBase = static_cast<size_t>(row * threeH + col);
            const size_t hBase = static_cast<size_t>(row * hidden + col);
            const size_t stBase = static_cast<size_t>(row * 5 * hidden + col);
            const float rg = Sigmoid(inputGates[gateBase] + hiddenGates[gateBase] +
                                     inputBias[static_cast<size_t>(col)] +
                                     hiddenBias[static_cast<size_t>(col)]);
            const float zg = Sigmoid(inputGates[gateBase + static_cast<size_t>(hidden)] +
                                     hiddenGates[gateBase + static_cast<size_t>(hidden)] +
                                     inputBias[static_cast<size_t>(hidden + col)] +
                                     hiddenBias[static_cast<size_t>(hidden + col)]);
            const float hnInner = hiddenGates[gateBase + static_cast<size_t>(2 * hidden)] +
                                  hiddenBias[static_cast<size_t>(2 * hidden + col)];
            const float ng = std::tanh(inputGates[gateBase + static_cast<size_t>(2 * hidden)] +
                                       inputBias[static_cast<size_t>(2 * hidden + col)] + rg * hnInner);
            const float hyValue = ng + zg * (hx[hBase] - ng);
            result.hy[hBase] = hyValue;
            result.storage[stBase] = rg;
            result.storage[stBase + static_cast<size_t>(hidden)] = zg;
            result.storage[stBase + static_cast<size_t>(2 * hidden)] = ng;
            result.storage[stBase + static_cast<size_t>(3 * hidden)] = hx[hBase];
            result.storage[stBase + static_cast<size_t>(4 * hidden)] = hnInner;
        }
    }
    return result;
}

inline bool MakeTensor(const std::vector<int64_t>& shape, const std::vector<float>& values, ge::Tensor& tensor)
{
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, ge::DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(ge::FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    if (values.size() != NumElements(shape)) {
        return false;
    }
    tensor = ge::Tensor(desc, reinterpret_cast<uint8_t*>(const_cast<float*>(values.data())),
                        values.size() * sizeof(float));
    return true;
}

inline bool ShapeMatches(const ge::Shape& actual, const std::vector<int64_t>& expected)
{
    if (actual.GetDimNum() != expected.size()) {
        return false;
    }
    for (size_t index = 0; index < expected.size(); ++index) {
        if (actual.GetDim(index) != expected[index]) {
            return false;
        }
    }
    return true;
}

inline bool ValidateGruOutputs(const std::vector<ge::Tensor>& outputs, const GruCaseShape& shape,
                               const GruReference& reference)
{
    if (outputs.size() != 2U) {
        std::printf("ValidateGruOutputs: outputs size %zu != 2\n", outputs.size());
        return false;
    }
    const std::vector<int64_t> hyShape = HxShape(shape);
    const std::vector<int64_t> stShape = {shape.batch, 5 * shape.hidden};
    if (!ShapeMatches(outputs[0].GetTensorDesc().GetShape(), hyShape) ||
        outputs[0].GetTensorDesc().GetDataType() != ge::DT_FLOAT) {
        std::printf("ValidateGruOutputs: hy desc mismatch, actual shape %s dtype %d, expected %s\n",
                    ShapeToJson(std::vector<int64_t>(outputs[0].GetTensorDesc().GetShape().GetDims().begin(),
                                                     outputs[0].GetTensorDesc().GetShape().GetDims().end()))
                        .c_str(),
                    static_cast<int>(outputs[0].GetTensorDesc().GetDataType()), ShapeToJson(hyShape).c_str());
        return false;
    }
    if (!ShapeMatches(outputs[1].GetTensorDesc().GetShape(), stShape) ||
        outputs[1].GetTensorDesc().GetDataType() != ge::DT_FLOAT) {
        std::printf("ValidateGruOutputs: storage desc mismatch, actual shape %s dtype %d, expected %s\n",
                    ShapeToJson(std::vector<int64_t>(outputs[1].GetTensorDesc().GetShape().GetDims().begin(),
                                                     outputs[1].GetTensorDesc().GetShape().GetDims().end()))
                        .c_str(),
                    static_cast<int>(outputs[1].GetTensorDesc().GetDataType()), ShapeToJson(stShape).c_str());
        return false;
    }
    const size_t hyNumel = NumElements(hyShape);
    const size_t stNumel = NumElements(stShape);
    const float* hyData = reinterpret_cast<const float*>(outputs[0].GetData());
    const float* stData = reinterpret_cast<const float*>(outputs[1].GetData());
    if ((hyNumel != 0U && hyData == nullptr) || (stNumel != 0U && stData == nullptr)) {
        return false;
    }
    for (size_t index = 0; index < hyNumel; ++index) {
        if (std::fabs(hyData[index] - reference.hy[index]) > 1.0e-5F) {
            return false;
        }
    }
    for (size_t index = 0; index < stNumel; ++index) {
        if (std::fabs(stData[index] - reference.storage[index]) > 1.0e-5F) {
            return false;
        }
    }
    return true;
}

inline bool BuildGraph(ge::Graph& graph, const std::vector<std::vector<int64_t>>& declaredShapes,
                       const std::string& tag)
{
    auto inputGates = ge::op::Data(("input_gates_" + tag).c_str()).set_attr_index(0);
    ge::TensorDesc gatesDesc(ge::Shape(declaredShapes[0]), ge::FORMAT_ND, ge::DT_FLOAT);
    gatesDesc.SetPlacement(ge::kPlacementHost);
    inputGates.update_input_desc_x(gatesDesc);

    auto hiddenGates = ge::op::Data(("hidden_gates_" + tag).c_str()).set_attr_index(1);
    ge::TensorDesc hiddenGatesDesc(ge::Shape(declaredShapes[1]), ge::FORMAT_ND, ge::DT_FLOAT);
    hiddenGatesDesc.SetPlacement(ge::kPlacementHost);
    hiddenGates.update_input_desc_x(hiddenGatesDesc);

    auto hx = ge::op::Data(("hx_" + tag).c_str()).set_attr_index(2);
    ge::TensorDesc hxDesc(ge::Shape(declaredShapes[2]), ge::FORMAT_ND, ge::DT_FLOAT);
    hxDesc.SetPlacement(ge::kPlacementHost);
    hx.update_input_desc_x(hxDesc);

    auto inputBias = ge::op::Data(("input_bias_" + tag).c_str()).set_attr_index(3);
    ge::TensorDesc inputBiasDesc(ge::Shape(declaredShapes[3]), ge::FORMAT_ND, ge::DT_FLOAT);
    inputBiasDesc.SetPlacement(ge::kPlacementHost);
    inputBias.update_input_desc_x(inputBiasDesc);

    auto hiddenBias = ge::op::Data(("hidden_bias_" + tag).c_str()).set_attr_index(4);
    ge::TensorDesc hiddenBiasDesc(ge::Shape(declaredShapes[4]), ge::FORMAT_ND, ge::DT_FLOAT);
    hiddenBiasDesc.SetPlacement(ge::kPlacementHost);
    hiddenBias.update_input_desc_x(hiddenBiasDesc);

    auto gruCell = ge::op::ThnnFusedGruCell(("thnn_fused_gru_cell_" + tag).c_str());
    gruCell.set_input_input_gates(inputGates);
    gruCell.set_input_hidden_gates(hiddenGates);
    gruCell.set_input_hx(hx);
    gruCell.set_input_input_bias(inputBias);
    gruCell.set_input_hidden_bias(hiddenBias);
    // 输出 desc：静态时给确定 shape（hy=(B,H)、storage=(B,5H)）；
    // 动态时透传声明 shape（-1 维保持 -1；-2（未知 rank）保持 -2，编译期由 InferShape 定版）
    ge::TensorDesc hyDesc(ge::Shape(declaredShapes[2]), ge::FORMAT_ND, ge::DT_FLOAT);
    gruCell.update_output_desc_hy(hyDesc);
    std::vector<int64_t> storageDeclared = declaredShapes[2];
    if (storageDeclared.size() == 2U && storageDeclared[0] >= 0 && storageDeclared[1] >= 0) {
        storageDeclared = {storageDeclared[0], 5 * storageDeclared[1]};
    }
    ge::TensorDesc storageDesc(ge::Shape(storageDeclared), ge::FORMAT_ND, ge::DT_FLOAT);
    gruCell.update_output_desc_storage(storageDesc);

    graph.AddOp(inputGates);
    graph.AddOp(hiddenGates);
    graph.AddOp(hx);
    graph.AddOp(inputBias);
    graph.AddOp(hiddenBias);
    graph.SetInputs({inputGates, hiddenGates, hx, inputBias, hiddenBias}).SetOutputs({gruCell});
    return true;
}

} // namespace thnn_geir_test

#endif // OPS_NN_THNN_FUSED_GRU_CELL_EXAMPLES_ARCH35_THNN_FUSED_GRU_CELL_GEIR_TEST_COMMON_H
