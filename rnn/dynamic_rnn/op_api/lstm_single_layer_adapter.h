/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_LSTM_SINGLE_LAYER_ADAPTER_H
#define OPS_NN_LSTM_SINGLE_LAYER_ADAPTER_H

#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>
#include "../../single_layer_lstm/op_api/single_layer_lstm.h"
#include "level0/add.h"
#include "level0/concat.h"
#include "level0/zero_op.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/slice.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

// Compose dense ACLNN LSTM through SingleLayerLstm nodes in the caller's executor.
namespace lstm_single_layer_adapter {
constexpr size_t PLANE_Y = 0;
constexpr size_t PLANE_H = 1;
constexpr size_t PLANE_C = 2;
constexpr size_t PLANE_I = 3;
constexpr size_t PLANE_J = 4;
constexpr size_t PLANE_F = 5;
constexpr size_t PLANE_O = 6;
constexpr size_t PLANE_TANHC = 7;
constexpr size_t PLANE_COUNT = 8;
constexpr size_t PUBLIC_ORDER_COUNT = 7;
constexpr std::array<size_t, PUBLIC_ORDER_COUNT> PUBLIC_ORDER = {PLANE_I, PLANE_J, PLANE_F,    PLANE_O,
                                                                 PLANE_H, PLANE_C, PLANE_TANHC};
constexpr int64_t WEIGHT_H_AXIS = 2;
constexpr int64_t INPUT_I_AXIS = 2;
constexpr double DROPOUT_ZERO_TOLERANCE = 1e-6;

inline bool IsDropoutZero(double dropout) { return std::abs(dropout) <= DROPOUT_ZERO_TOLERANCE; }

struct DenseInputs {
    const aclTensor* input;
    const aclTensorList* params;
    const aclTensorList* hx;
    int64_t layers;
    bool hasBias;
    bool train;
    bool bidirectional;
    bool batchFirst;
    double dropout;
};

struct DenseOutputs {
    const aclTensor* y;
    const aclTensor* hy;
    const aclTensor* cy;
    std::array<const aclTensorList*, PUBLIC_ORDER_COUNT> saved; // Public order: i,j,f,o,h,c,tanhc.
};

inline bool FitsBytes(std::initializer_list<int64_t> shape, int64_t width)
{
    int64_t bytes = width;
    for (const auto dim : shape) {
        if (dim < 0 || (dim != 0 && bytes > std::numeric_limits<int64_t>::max() / dim)) {
            return false;
        }
        bytes *= dim;
    }
    return true;
}

inline const aclTensor* Zeros(const op::Shape& shape, op::DataType dtype, aclOpExecutor* executor)
{
    auto* descriptor = executor->AllocTensor(shape, dtype, op::Format::FORMAT_ND);
    CHECK_RET(descriptor != nullptr, nullptr);
    // AllocTensor is uninitialized; only ZerosLike produces initialized data.
    return l0op::ZerosLike(descriptor, executor);
}

inline const aclTensor* Concat(const aclTensor* a, const aclTensor* b, int64_t axis, aclOpExecutor* executor)
{
    CHECK_RET(a != nullptr && b != nullptr, nullptr);
    const aclTensor* values[] = {a, b};
    auto* list = executor->AllocTensorList(values, 2);
    CHECK_RET(list != nullptr, nullptr);
    return l0op::ConcatD(list, axis, executor);
}

inline const aclTensor* Wide(const aclTensor* value, aclOpExecutor* executor)
{
    CHECK_RET(value != nullptr, nullptr);
    return value->GetDataType() == op::DataType::DT_FLOAT ? value : l0op::Cast(value, op::DataType::DT_FLOAT, executor);
}

inline const aclTensor* PadAxis(const aclTensor* value, size_t axis, int64_t extent, aclOpExecutor* executor)
{
    CHECK_RET(value != nullptr, nullptr);
    auto shape = value->GetViewShape();
    CHECK_RET(axis < shape.GetDimNum() && shape.GetDim(axis) <= extent, nullptr);
    if (shape.GetDim(axis) == extent) {
        return value;
    }
    shape.SetDim(axis, extent - shape.GetDim(axis));
    return Concat(value, Zeros(shape, value->GetDataType(), executor), axis, executor);
}

inline const aclTensor* Slice(const aclTensor* value, std::initializer_list<int64_t> offsets,
                              std::initializer_list<int64_t> sizes, aclOpExecutor* executor)
{
    CHECK_RET(value != nullptr, nullptr);
    auto* offsetArray = executor->AllocIntArray(offsets.begin(), offsets.size());
    auto* sizeArray = executor->AllocIntArray(sizes.begin(), sizes.size());
    CHECK_RET(offsetArray != nullptr && sizeArray != nullptr, nullptr);
    return l0op::Slice(value, offsetArray, sizeArray, executor);
}

inline const aclTensor* Transpose(const aclTensor* value, std::initializer_list<int64_t> perm, aclOpExecutor* executor)
{
    CHECK_RET(value != nullptr, nullptr);
    auto* array = executor->AllocIntArray(perm.begin(), perm.size());
    CHECK_RET(array != nullptr, nullptr);
    return l0op::Transpose(value, array, executor);
}

// [4H,K] -> [Kp,4Hp]. Reshape exposes the gate axis BEFORE padding so that
// [i,f,g,o] stays [i,f,j,o], with H live columns in each Hp-wide gate block.
inline const aclTensor* GateWeight(const aclTensor* weight, int64_t k, int64_t kp, int64_t h, int64_t hp,
                                   aclOpExecutor* executor)
{
    CHECK_RET(weight != nullptr, nullptr);
    if (k == 0) {
        return Zeros({kp, 4 * hp}, weight->GetDataType(), executor);
    }
    const aclTensor* result = l0op::Contiguous(weight, executor);
    result = Transpose(result, {1, 0}, executor);
    CHECK_RET(result != nullptr, nullptr);
    if (h != hp) {
        result = l0op::Reshape(result, op::Shape{k, 4, h}, executor);
        result = PadAxis(result, WEIGHT_H_AXIS, hp, executor);
        CHECK_RET(result != nullptr, nullptr);
        result = l0op::Reshape(result, op::Shape{k, 4 * hp}, executor);
    }
    return PadAxis(result, 0, kp, executor);
}

inline const aclTensor* Bias(const DenseInputs& in, int64_t paramIndex, int64_t h, int64_t hp, aclOpExecutor* executor)
{
    if (!in.hasBias) {
        return Zeros({4 * hp}, in.input->GetDataType(), executor);
    }
    // Preserve each addend until the kernel can sum them in its FP32 workspace.
    const aclTensor* result = l0op::Contiguous((*in.params)[paramIndex], executor);
    CHECK_RET(result != nullptr, nullptr);
    if (h != hp) {
        result = l0op::Reshape(result, op::Shape{4, h}, executor);
        result = PadAxis(result, 1, hp, executor);
        CHECK_RET(result != nullptr, nullptr);
        result = l0op::Reshape(result, op::Shape{4 * hp}, executor);
    }
    return result;
}

inline const aclTensor* InitialState(const DenseInputs& in, size_t index, int64_t layer, int64_t batch, int64_t h,
                                     int64_t hp, aclOpExecutor* executor)
{
    if (in.hx == nullptr || in.hx->Size() == 0) {
        return Zeros({batch, hp}, in.input->GetDataType(), executor);
    }
    auto* contiguous = l0op::Contiguous((*in.hx)[index], executor);
    const aclTensor* result = Slice(contiguous, {layer, 0, 0}, {1, batch, h}, executor);
    CHECK_RET(result != nullptr, nullptr);
    result = l0op::Reshape(result, op::Shape{batch, h}, executor);
    return PadAxis(result, 1, hp, executor);
}

inline aclnnStatus CopyPublic(const aclTensor* value, const aclTensor* output, aclOpExecutor* executor)
{
    CHECK_RET(value != nullptr && output != nullptr, ACLNN_ERR_INNER_NULLPTR);
    if (value->GetDataType() != output->GetDataType()) {
        value = l0op::Cast(value, output->GetDataType(), executor);
        CHECK_RET(value != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    CHECK_RET(l0op::ViewCopy(value, output, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

// 单层 LSTM 的几何信息与校验结果，供下方拆分的各步骤函数复用
struct SingleLayerGeometry {
    int64_t t{0};
    int64_t batch{0};
    int64_t inputSize{0};
    int64_t h{0};
    int64_t hp{0};
    int64_t ip0{0};
    op::DataType dtype{op::DataType::DT_FLOAT};
    bool emptyOutput{false};
};

// 逐层运行所需的算子入参
struct DenseLayerOperands {
    const aclTensor* weight{nullptr};
    const aclTensor* bias{nullptr};
    const aclTensor* biasHh{nullptr};
    const aclTensor* h0{nullptr};
    const aclTensor* c0{nullptr};
};

// 跨层传递的运行状态
struct DenseRunState {
    const aclTensor* layerInput{nullptr};
    const aclTensor* lastY{nullptr};
    const aclTensor* hy{nullptr};
    const aclTensor* cy{nullptr};
};

inline aclnnStatus CheckSingleLayerGeometry(const DenseInputs& in, SingleLayerGeometry& geo)
{
    OP_CHECK(!in.bidirectional && IsDropoutZero(in.dropout),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ascend950 LSTM currently requires unidirectional and dropout=0; "
                                              "no DynamicRNN fallback is used."),
             return ACLNN_ERR_PARAM_INVALID);
    const auto& shape = in.input->GetViewShape();
    geo.t = shape.GetDim(in.batchFirst ? 1 : 0);
    geo.batch = shape.GetDim(in.batchFirst ? 0 : 1);
    geo.inputSize = shape.GetDim(2);
    geo.h = (*in.params)[0]->GetViewShape().GetDim(0) / 4;
    geo.dtype = in.input->GetDataType();
    constexpr int64_t MAX_DIM = std::numeric_limits<uint32_t>::max();
    OP_CHECK(geo.t > 0 && geo.batch >= 0 && geo.inputSize >= 0 && geo.h >= 0 && in.layers > 0 && geo.t <= MAX_DIM &&
                 geo.batch <= MAX_DIM && geo.inputSize <= MAX_DIM - 7 && geo.h <= MAX_DIM / 4 - 7,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ascend950 LSTM requires positive T and nonnegative B/I/H "
                                              "with storage extents representable by the kernel tiling."),
             return ACLNN_ERR_PARAM_INVALID);
    // B=0 or H=0 has empty public results. I=0 still has a nonempty recurrence,
    // so this branch deliberately does not use IsEmpty().
    geo.emptyOutput = geo.batch == 0 || geo.h == 0;
    geo.hp = ((geo.h + 7) / 8) * 8;
    geo.ip0 = geo.inputSize == 0 ? 8 : ((geo.inputSize + 7) / 8) * 8;
    if (geo.emptyOutput) {
        return ACLNN_SUCCESS;
    }
    OP_CHECK(geo.ip0 <= MAX_DIM - geo.hp && geo.t <= MAX_DIM / geo.batch,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ascend950 LSTM physical I+H or T*B overflows tiling extents."),
             return ACLNN_ERR_PARAM_INVALID);
    const int64_t largestIp = geo.ip0 > geo.hp ? geo.ip0 : geo.hp;
    const int64_t width = geo.dtype == op::DataType::DT_FLOAT ? 4 : 2;
    OP_CHECK(FitsBytes({geo.t, geo.batch, largestIp}, 4) && FitsBytes({in.layers, 8, geo.t, geo.batch, geo.hp}, 4) &&
                 FitsBytes({in.layers, largestIp + geo.hp, 4 * geo.hp}, width) &&
                 FitsBytes({in.layers, geo.batch, geo.hp}, width),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ascend950 LSTM tensor/storage byte product exceeds int64."),
             return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

// 首层输入：I=0 用零张量，否则 Contiguous -> (batchFirst) Transpose -> 按 8 对齐补零
inline const aclTensor* PrepareDenseLayerInput(const DenseInputs& in, const SingleLayerGeometry& geo,
                                               aclOpExecutor* executor)
{
    if (geo.inputSize == 0) {
        return Zeros({geo.t, geo.batch, geo.ip0}, geo.dtype, executor);
    }
    const aclTensor* layerInput = l0op::Contiguous(in.input, executor);
    if (in.batchFirst) {
        layerInput = Transpose(layerInput, {1, 0, 2}, executor);
    }
    return PadAxis(layerInput, INPUT_I_AXIS, geo.ip0, executor);
}

// 构造第 layer 层的 weight/bias/h0/c0
inline aclnnStatus BuildLayerOperands(const DenseInputs& in, const SingleLayerGeometry& geo, int64_t layer,
                                      DenseLayerOperands& operands, aclOpExecutor* executor)
{
    const int64_t parameterCount = in.hasBias ? 4 : 2;
    const int64_t logicalI = layer == 0 ? geo.inputSize : geo.h;
    const int64_t ip = layer == 0 ? geo.ip0 : geo.hp;
    const int64_t offset = layer * parameterCount;
    auto* wi = GateWeight((*in.params)[offset], logicalI, ip, geo.h, geo.hp, executor);
    auto* wh = GateWeight((*in.params)[offset + 1], geo.h, geo.hp, geo.h, geo.hp, executor);
    auto* weight = Concat(wi, wh, 0, executor);
    auto* bias = Bias(in, offset + 2, geo.h, geo.hp, executor);
    const auto* biasHh = in.hasBias ? Bias(in, offset + 3, geo.h, geo.hp, executor) : nullptr;
    CHECK_RET(!in.hasBias || biasHh != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto* h0 = InitialState(in, 0, layer, geo.batch, geo.h, geo.hp, executor);
    auto* c0 = InitialState(in, 1, layer, geo.batch, geo.h, geo.hp, executor);
    CHECK_RET(weight != nullptr && bias != nullptr && h0 != nullptr && c0 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    operands = {weight, bias, biasHh, h0, c0};
    return ACLNN_SUCCESS;
}

// 申请 8 个输出 plane 并下发 SingleLayerLstm 节点
inline aclnnStatus RunSingleLayerNode(const DenseInputs& in, const DenseLayerOperands& operands,
                                      const SingleLayerGeometry& geo, int64_t layer, const aclTensor* layerInput,
                                      std::array<aclTensor*, PLANE_COUNT>& planes, aclOpExecutor* executor)
{
    const char* refusal = nullptr;
    OP_CHECK(l0op::SingleLayerLstmSupports(layerInput, operands.h0, "UNIDIRECTIONAL", &refusal),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ascend950 LSTM physical layer refused: %s",
                     refusal != nullptr ? refusal : "unknown reason"),
             return ACLNN_ERR_PARAM_INVALID);
    for (size_t i = 0; i < planes.size(); ++i) {
        planes[i] = executor->AllocTensor(op::Shape{geo.t, geo.batch, geo.hp}, geo.dtype, op::Format::FORMAT_ND);
        CHECK_RET(planes[i] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    const int64_t logicalI = layer == 0 ? geo.inputSize : geo.h;
    // Native operator order: y,h,c,i,j,f,o,tanhc. All outputs follow the input dtype.
    const auto result = l0op::SingleLayerLstm(
        layerInput, operands.weight, operands.bias, operands.h0, operands.c0, nullptr, "UNIDIRECTIONAL", "ifjo",
        planes[PLANE_Y], planes[PLANE_H], planes[PLANE_C], planes[PLANE_I], planes[PLANE_J], planes[PLANE_F],
        planes[PLANE_O], planes[PLANE_TANHC], executor, logicalI, geo.h, operands.biasHh);
    CHECK_RET(std::get<PLANE_Y>(result) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

// train 模式：按 public order 裁剪并回写逐层中间结果
inline aclnnStatus CopySavedPlanes(const DenseOutputs& out, const std::array<aclTensor*, PLANE_COUNT>& planes,
                                   int64_t layer, const SingleLayerGeometry& geo, aclOpExecutor* executor)
{
    for (size_t i = 0; i < PUBLIC_ORDER.size(); ++i) {
        CHECK_RET(out.saved[i] != nullptr, ACLNN_ERR_INNER_NULLPTR);
        const aclTensor* cropped = Slice(planes[PUBLIC_ORDER[i]], {0, 0, 0}, {geo.t, geo.batch, geo.h}, executor);
        const auto status = CopyPublic(cropped, (*out.saved[i])[layer], executor);
        CHECK_RET(status == ACLNN_SUCCESS, status);
    }
    return ACLNN_SUCCESS;
}

// 取本层末时刻 h/c 续接 hy/cy，并把 hidden 输出作为下一层输入
inline aclnnStatus AccumulateDenseStates(const DenseInputs& in, const DenseOutputs& out,
                                         const std::array<aclTensor*, PLANE_COUNT>& planes,
                                         const SingleLayerGeometry& geo, int64_t layer, DenseRunState& state,
                                         aclOpExecutor* executor)
{
    state.layerInput = planes[PLANE_H];
    state.lastY = planes[PLANE_Y];
    const aclTensor* layerH = Slice(planes[PLANE_Y], {geo.t - 1, 0, 0}, {1, geo.batch, geo.h}, executor);
    const aclTensor* layerC = Slice(planes[PLANE_C], {geo.t - 1, 0, 0}, {1, geo.batch, geo.h}, executor);
    CHECK_RET(layerH != nullptr && layerC != nullptr, ACLNN_ERR_INNER_NULLPTR);
    state.hy = state.hy == nullptr ? layerH : Concat(state.hy, layerH, 0, executor);
    state.cy = state.cy == nullptr ? layerC : Concat(state.cy, layerC, 0, executor);
    CHECK_RET(state.hy != nullptr && state.cy != nullptr, ACLNN_ERR_INNER_NULLPTR);
    if (!in.train) {
        return ACLNN_SUCCESS;
    }
    return CopySavedPlanes(out, planes, layer, geo, executor);
}

// 裁剪最后一层 y，并按 batchFirst 还原后回写 y/hy/cy
inline aclnnStatus WriteDenseOutputs(const DenseInputs& in, const DenseOutputs& out, const DenseRunState& state,
                                     const SingleLayerGeometry& geo, aclOpExecutor* executor)
{
    const aclTensor* lastY = Slice(state.lastY, {0, 0, 0}, {geo.t, geo.batch, geo.h}, executor);
    if (in.batchFirst) {
        lastY = Transpose(lastY, {1, 0, 2}, executor);
    }
    auto status = CopyPublic(lastY, out.y, executor);
    CHECK_RET(status == ACLNN_SUCCESS, status);
    status = CopyPublic(state.hy, out.hy, executor);
    CHECK_RET(status == ACLNN_SUCCESS, status);
    return CopyPublic(state.cy, out.cy, executor);
}

inline aclnnStatus BuildSingleLayerLstm(const DenseInputs& in, const DenseOutputs& out, aclOpExecutor* executor)
{
    CHECK_RET(executor != nullptr && in.input != nullptr && in.params != nullptr, ACLNN_ERR_INNER_NULLPTR);
    SingleLayerGeometry geo;
    auto status = CheckSingleLayerGeometry(in, geo);
    CHECK_RET(status == ACLNN_SUCCESS, status);
    if (geo.emptyOutput) {
        return ACLNN_SUCCESS;
    }
    DenseRunState state;
    state.layerInput = PrepareDenseLayerInput(in, geo, executor);
    CHECK_RET(state.layerInput != nullptr, ACLNN_ERR_INNER_NULLPTR);
    for (int64_t layer = 0; layer < in.layers; ++layer) {
        DenseLayerOperands operands;
        status = BuildLayerOperands(in, geo, layer, operands, executor);
        CHECK_RET(status == ACLNN_SUCCESS, status);
        std::array<aclTensor*, PLANE_COUNT> planes{};
        status = RunSingleLayerNode(in, operands, geo, layer, state.layerInput, planes, executor);
        CHECK_RET(status == ACLNN_SUCCESS, status);
        status = AccumulateDenseStates(in, out, planes, geo, layer, state, executor);
        CHECK_RET(status == ACLNN_SUCCESS, status);
    }
    return WriteDenseOutputs(in, out, state, geo, executor);
}
} // namespace lstm_single_layer_adapter
#endif // OPS_NN_LSTM_SINGLE_LAYER_ADAPTER_H
