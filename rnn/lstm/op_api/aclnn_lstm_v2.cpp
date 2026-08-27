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
 * \file aclnn_lstm_v2.cpp
 * \brief
 */

#include "aclnn_lstm_v2.h"
#include "lstm.h"
#include "level0/add.h"
#include "level0/concat.h"
#include "level0/zero_op.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/slice.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"

using namespace op;

/* THE ANONYMOUS NAMESPACE SITS OUTSIDE `extern "C"`, AND THAT IS NOT COSMETIC. Inside an extern "C"
 * block the enclosed declarations take C language linkage, and a C-linkage name is emitted unmangled
 * -- so the anonymous namespace stops conferring internal linkage and every helper becomes a global
 * symbol. Two operators in this directory with a helper of the same name then fail to link with
 * "multiple definition", which is what happened. Only the two-segment aclnn entry points need C
 * linkage. */

namespace {

constexpr size_t SEQ_RANK = 3;
constexpr size_t STATE_RANK = 3;
constexpr size_t WEIGHT_RANK = 2;
constexpr size_t BIAS_RANK = 1;
constexpr size_t HX_COUNT = 2;
constexpr int64_t GATES = 4;

constexpr size_t DIM_T = 0;
constexpr size_t DIM_B = 1;
constexpr size_t DIM_FEATURE = 2;

// params entries per layer, unidirectional
constexpr int64_t PARAMS_PER_LAYER_NO_BIAS = 2;
constexpr int64_t PARAMS_PER_LAYER_WITH_BIAS = 4;

constexpr int64_t OFF_WEIGHT_IH = 0;
constexpr int64_t OFF_WEIGHT_HH = 1;
constexpr int64_t OFF_BIAS_IH = 2;
constexpr int64_t OFF_BIAS_HH = 3;

const char* const DIRECTION_FORWARD = "UNIDIRECTIONAL";
const char* const GATE_ORDER = "ifjo";

/* fp32 only. The kernel's gate arithmetic is fp32 throughout and the L1 -> L0B fractal parameters
 * differ between 2-byte and 4-byte operands, so a half path would be a separate kernel rather than a
 * dtype switch. Promoting a half input here instead would hide that from the caller. */
const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT};

/* ---------------------------------------------------------------------------------------------
 * Parameter checking
 * ------------------------------------------------------------------------------------------- */

aclnnStatus CheckNotNull(const aclTensor* input, const aclTensorList* params, const aclTensorList* hx,
                         const aclTensor* output, const aclTensor* hy, const aclTensor* cy,
                         const aclTensorList* archives[7])
{
    OP_CHECK_NULL(input, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(params, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(hx, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(output, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(hy, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(cy, return ACLNN_ERR_PARAM_NULLPTR);
    for (size_t k = 0; k < 7U; ++k) {
        if (archives[k] == nullptr) {
            OP_LOGE(ACLNN_ERR_PARAM_NULLPTR,
                    "all seven archive outputs are required: iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut. "
                    "aclnnLstmBackwardV2 consumes every one of them, and an output nobody writes returns "
                    "whatever was in the caller's memory.");
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckUnsupported(const aclTensor* batchSizesOptional, double dropout, bool bidirectional, int64_t numLayers)
{
    if (batchSizesOptional != nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "aclnnLstmV2 does not support packed (variable-length) sequences: pass batchSizesOptional as "
                "nullptr with a fixed-length 3D input. The persistent recurrence does not contract the batch "
                "per timestep, so ignoring batchSizes would compute over padding.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (bidirectional) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "aclnnLstmV2 does not support bidirectional: the kernel implements one time direction, and "
                "the archive that connects it to aclnnLstmBackwardV2 is indexed by time position, so a "
                "reverse pass is a second kernel path rather than a reversed loop.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (dropout != 0.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "aclnnLstmV2 does not apply inter-layer dropout; dropout must be 0, got %f. Ignoring it "
                "would train a different model than the caller asked for.",
                dropout);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (numLayers < 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "numLayers must be at least 1, got %ld", numLayers);
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckDtype(const aclTensor* input, const aclTensorList* params, const aclTensorList* hx)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(input, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    for (uint64_t k = 0; k < params->Size(); ++k) {
        OP_CHECK_DTYPE_NOT_SAME(input, (*params)[k], return ACLNN_ERR_PARAM_INVALID);
    }
    for (uint64_t k = 0; k < hx->Size(); ++k) {
        OP_CHECK_DTYPE_NOT_SAME(input, (*hx)[k], return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

/* The params list length is what tells the caller they mismatched hasBias against the weights they
 * actually passed, and that mistake shifts every later layer's weights by two entries -- which stays
 * a valid LSTM computation on the wrong tensors. */
aclnnStatus CheckShapes(const aclTensor* input, const aclTensorList* params, const aclTensorList* hx, bool hasBias,
                        int64_t numLayers, bool batchFirst, const aclTensor* hy, const aclTensor* cy)
{
    OP_CHECK_WRONG_DIMENSION(input, SEQ_RANK, return ACLNN_ERR_PARAM_INVALID);
    if (hx->Size() != HX_COUNT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "hx must hold exactly two tensors, h_0 and c_0; got %lu", hx->Size());
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t perLayer = hasBias ? PARAMS_PER_LAYER_WITH_BIAS : PARAMS_PER_LAYER_NO_BIAS;
    if (static_cast<int64_t>(params->Size()) != perLayer * numLayers) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "params must hold %ld tensors for numLayers=%ld with hasBias=%d; got %lu. A mismatch here "
                "shifts every later layer's weights and still computes a valid LSTM on the wrong tensors.",
                perLayer * numLayers, numLayers, static_cast<int>(hasBias), params->Size());
        return ACLNN_ERR_PARAM_INVALID;
    }

    const int64_t batch = batchFirst ? input->GetViewShape().GetDim(DIM_T) : input->GetViewShape().GetDim(DIM_B);
    for (uint64_t k = 0; k < HX_COUNT; ++k) {
        OP_CHECK_WRONG_DIMENSION((*hx)[k], STATE_RANK, return ACLNN_ERR_PARAM_INVALID);
        if ((*hx)[k]->GetViewShape().GetDim(0) != numLayers || (*hx)[k]->GetViewShape().GetDim(1) != batch) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "hx[%lu] must be [numLayers, batch, hidden_size] = [%ld, %ld, H]", k,
                    numLayers, batch);
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    const int64_t hidden = (*hx)[0]->GetViewShape().GetDim(DIM_FEATURE);

    for (int64_t layer = 0; layer < numLayers; ++layer) {
        const aclTensor* wIh = (*params)[static_cast<uint64_t>(perLayer * layer + OFF_WEIGHT_IH)];
        const aclTensor* wHh = (*params)[static_cast<uint64_t>(perLayer * layer + OFF_WEIGHT_HH)];
        OP_CHECK_WRONG_DIMENSION(wIh, WEIGHT_RANK, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_WRONG_DIMENSION(wHh, WEIGHT_RANK, return ACLNN_ERR_PARAM_INVALID);
        const int64_t expectRows = GATES * hidden;
        if (wIh->GetViewShape().GetDim(0) != expectRows || wHh->GetViewShape().GetDim(0) != expectRows ||
            wHh->GetViewShape().GetDim(1) != hidden) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "layer %ld: weight_ih must be [%ld, cur_input_size] and weight_hh [%ld, %ld]", layer, expectRows,
                    expectRows, hidden);
            return ACLNN_ERR_PARAM_INVALID;
        }
        const int64_t expectInput = (layer == 0) ?
                                        input->GetViewShape().GetDim(batchFirst ? DIM_FEATURE : DIM_FEATURE) :
                                        hidden;
        if (wIh->GetViewShape().GetDim(1) != expectInput) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "layer %ld: weight_ih's second dimension must be %ld, got %ld", layer,
                    expectInput, wIh->GetViewShape().GetDim(1));
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (hasBias) {
            const aclTensor* bIh = (*params)[static_cast<uint64_t>(perLayer * layer + OFF_BIAS_IH)];
            const aclTensor* bHh = (*params)[static_cast<uint64_t>(perLayer * layer + OFF_BIAS_HH)];
            OP_CHECK_WRONG_DIMENSION(bIh, BIAS_RANK, return ACLNN_ERR_PARAM_INVALID);
            OP_CHECK_WRONG_DIMENSION(bHh, BIAS_RANK, return ACLNN_ERR_PARAM_INVALID);
            if (bIh->GetViewShape().GetDim(0) != expectRows || bHh->GetViewShape().GetDim(0) != expectRows) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "layer %ld: both biases must be [%ld]", layer, expectRows);
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
    }

    OP_CHECK_SHAPE_NOT_EQUAL(hy, (*hx)[0], return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_SHAPE_NOT_EQUAL(cy, (*hx)[1], return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

/* ---------------------------------------------------------------------------------------------
 * Per-layer plumbing
 * ------------------------------------------------------------------------------------------- */

/* The kernel wants ONE fused weight [cur_I + H, 4H] whose hidden half is already transposed, because
 * that is the operand its cube reads directly out of GM with a pointer offset. PyTorch hands over
 * weight_ih [4H, cur_I] and weight_hh [4H, H], so the fusion is a concat on the 4H-minor axis
 * followed by one transpose:
 *     concat(dim=1)  ->  [4H, cur_I + H]
 *     transpose      ->  [cur_I + H, 4H]
 * Doing it here, once per layer per forward, is 4H*(cur_I+H) elements -- a fraction of the work of
 * one of the T steps it feeds. */
const aclTensor* BuildFusedWeight(const aclTensor* weightIh, const aclTensor* weightHh, aclOpExecutor* executor)
{
    op::FVector<const aclTensor*> parts;
    parts.emplace_back(weightIh);
    parts.emplace_back(weightHh);
    auto list = executor->AllocTensorList(parts.data(), parts.size());
    OP_CHECK_NULL(list, return nullptr);
    auto concatenated = l0op::ConcatD(list, 1, executor);
    OP_CHECK_NULL(concatenated, return nullptr);

    const int64_t permData[] = {1, 0};
    auto perm = executor->AllocIntArray(permData, WEIGHT_RANK);
    OP_CHECK_NULL(perm, return nullptr);
    return l0op::Transpose(concatenated, perm, executor);
}

/* The kernel folds the bias into the input projection through the bias table, and it reads ONE row of
 * 4H. PyTorch keeps bias_ih and bias_hh separate; their sum is the only thing the recurrence can
 * observe, so it is formed here rather than passed as two tensors. Without bias a zero row is still
 * supplied: the projection's Mmad seeds L0C from the bias table, so there is no no-bias code path in
 * the kernel to select. */
const aclTensor* BuildFusedBias(const aclTensor* biasIh, const aclTensor* biasHh, const aclTensor* fusedWeight,
                                aclOpExecutor* executor)
{
    if (biasIh != nullptr && biasHh != nullptr) {
        return l0op::Add(biasIh, biasHh, executor);
    }
    op::Shape biasShape = {fusedWeight->GetViewShape().GetDim(1)};
    auto placeholder = executor->AllocTensor(biasShape, fusedWeight->GetDataType(), op::Format::FORMAT_ND);
    OP_CHECK_NULL(placeholder, return nullptr);
    return l0op::ZerosLike(placeholder, executor);
}

/* hx entries are [numLayers, batch, hidden]; the kernel takes [batch, hidden]. Slice then reshape --
 * the slice keeps a leading 1, and passing that straight through would make the tiling's rank check
 * reject it. */
const aclTensor* SliceInitState(const aclTensor* state, int64_t layer, int64_t batch, int64_t hidden,
                                aclOpExecutor* executor)
{
    const int64_t offsetData[] = {layer, 0, 0};
    auto offsets = executor->AllocIntArray(offsetData, STATE_RANK);
    OP_CHECK_NULL(offsets, return nullptr);
    const int64_t sizeData[] = {1, batch, hidden};
    auto sizes = executor->AllocIntArray(sizeData, STATE_RANK);
    OP_CHECK_NULL(sizes, return nullptr);
    auto sliced = l0op::Slice(state, offsets, sizes, executor);
    OP_CHECK_NULL(sliced, return nullptr);

    op::Shape flat = {batch, hidden};
    return l0op::Reshape(sliced, flat, executor);
}

/* The final state of a layer is the last time position of its per-step hidden (or cell) plane. Kept
 * as [1, batch, hidden] so the per-layer results concatenate straight into [numLayers, batch,
 * hidden] without a second reshape. */
const aclTensor* LastStep(const aclTensor* perStep, int64_t timeStep, int64_t batch, int64_t hidden,
                          aclOpExecutor* executor)
{
    const int64_t offsetData[] = {timeStep - 1, 0, 0};
    auto offsets = executor->AllocIntArray(offsetData, SEQ_RANK);
    OP_CHECK_NULL(offsets, return nullptr);
    const int64_t sizeData[] = {1, batch, hidden};
    auto sizes = executor->AllocIntArray(sizeData, SEQ_RANK);
    OP_CHECK_NULL(sizes, return nullptr);
    return l0op::Slice(perStep, offsets, sizes, executor);
}

const aclTensorList* ContiguousList(const aclTensorList* list, aclOpExecutor* executor)
{
    op::FVector<const aclTensor*> out;
    for (uint64_t k = 0; k < list->Size(); ++k) {
        auto contiguous = l0op::Contiguous((*list)[k], executor);
        OP_CHECK_NULL(contiguous, return nullptr);
        out.emplace_back(contiguous);
    }
    return executor->AllocTensorList(out.data(), out.size());
}

const aclTensor* ConcatLayers(const op::FVector<const aclTensor*>& perLayer, aclOpExecutor* executor)
{
    auto list = executor->AllocTensorList(perLayer.data(), perLayer.size());
    OP_CHECK_NULL(list, return nullptr);
    return l0op::ConcatD(list, 0, executor);
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnLstmV2GetWorkspaceSize(const aclTensor* input, const aclTensorList* params, const aclTensorList* hx,
                                        const aclTensor* batchSizesOptional, bool hasBias, int64_t numLayers,
                                        double dropout, bool train, bool bidirectional, bool batchFirst,
                                        aclTensor* output, aclTensor* hy, aclTensor* cy, aclTensorList* iOut,
                                        aclTensorList* jOut, aclTensorList* fOut, aclTensorList* oOut,
                                        aclTensorList* hOut, aclTensorList* cOut, aclTensorList* tanhCOut,
                                        uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(
        aclnnLstmV2,
        DFX_IN(input, params, hx, batchSizesOptional, hasBias, numLayers, dropout, train, bidirectional, batchFirst),
        DFX_OUT(output, hy, cy, iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut));

    const aclTensorList* archives[7] = {iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut};
    auto ret = CheckNotNull(input, params, hx, output, hy, cy, archives);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckUnsupported(batchSizesOptional, dropout, bidirectional, numLayers);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckDtype(input, params, hx);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckShapes(input, params, hx, hasBias, numLayers, batchFirst, hy, cy);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    if (input->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto inputContiguous = l0op::Contiguous(input, uniqueExecutor.get());
    CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto paramsContiguous = ContiguousList(params, uniqueExecutor.get());
    CHECK_RET(paramsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto hxContiguous = ContiguousList(hx, uniqueExecutor.get());
    CHECK_RET(hxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    /* The kernel indexes x as [T, B, I]. batchFirst is a layout of the CALLER's tensors, so it is
     * resolved once here and once on the way out, rather than becoming a stride the kernel has to
     * carry through the recurrence. */
    const int64_t timePerm[] = {1, 0, 2};
    auto seqFirst = inputContiguous;
    if (batchFirst) {
        auto perm = uniqueExecutor.get()->AllocIntArray(timePerm, SEQ_RANK);
        CHECK_RET(perm != nullptr, ACLNN_ERR_INNER_NULLPTR);
        seqFirst = l0op::Transpose(inputContiguous, perm, uniqueExecutor.get());
        CHECK_RET(seqFirst != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    const int64_t timeStep = seqFirst->GetViewShape().GetDim(DIM_T);
    const int64_t batch = seqFirst->GetViewShape().GetDim(DIM_B);
    const int64_t hidden = (*hxContiguous)[0]->GetViewShape().GetDim(DIM_FEATURE);
    const int64_t perLayer = hasBias ? PARAMS_PER_LAYER_WITH_BIAS : PARAMS_PER_LAYER_NO_BIAS;
    const op::Shape seqShape = {timeStep, batch, hidden};

    op::FVector<const aclTensor*> hyLayers;
    op::FVector<const aclTensor*> cyLayers;
    const aclTensor* layerInput = seqFirst;

    for (int64_t layer = 0; layer < numLayers; ++layer) {
        const aclTensor* weightIh = (*paramsContiguous)[static_cast<uint64_t>(perLayer * layer + OFF_WEIGHT_IH)];
        const aclTensor* weightHh = (*paramsContiguous)[static_cast<uint64_t>(perLayer * layer + OFF_WEIGHT_HH)];
        auto fusedWeight = BuildFusedWeight(weightIh, weightHh, uniqueExecutor.get());
        CHECK_RET(fusedWeight != nullptr, ACLNN_ERR_INNER_NULLPTR);

        const aclTensor* biasIh = nullptr;
        const aclTensor* biasHh = nullptr;
        if (hasBias) {
            biasIh = (*paramsContiguous)[static_cast<uint64_t>(perLayer * layer + OFF_BIAS_IH)];
            biasHh = (*paramsContiguous)[static_cast<uint64_t>(perLayer * layer + OFF_BIAS_HH)];
        }
        auto fusedBias = BuildFusedBias(biasIh, biasHh, fusedWeight, uniqueExecutor.get());
        CHECK_RET(fusedBias != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto initH = SliceInitState((*hxContiguous)[0], layer, batch, hidden, uniqueExecutor.get());
        CHECK_RET(initH != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto initC = SliceInitState((*hxContiguous)[1], layer, batch, hidden, uniqueExecutor.get());
        CHECK_RET(initC != nullptr, ACLNN_ERR_INNER_NULLPTR);

        /* The archive planes are written STRAIGHT INTO the caller's tensor-list entries rather than
         * into scratch that is copied afterwards. They are the tensors aclnnLstmBackwardV2 reads, and
         * an extra [T, B, H] copy per layer per gate is the largest avoidable cost in this layer. */
        aclTensor* iLayer = (*iOut)[static_cast<uint64_t>(layer)];
        aclTensor* jLayer = (*jOut)[static_cast<uint64_t>(layer)];
        aclTensor* fLayer = (*fOut)[static_cast<uint64_t>(layer)];
        aclTensor* oLayer = (*oOut)[static_cast<uint64_t>(layer)];
        aclTensor* hLayer = (*hOut)[static_cast<uint64_t>(layer)];
        aclTensor* cLayer = (*cOut)[static_cast<uint64_t>(layer)];
        aclTensor* tanhcLayer = (*tanhCOut)[static_cast<uint64_t>(layer)];

        /* y is the same quantity as output_h. The node declares both, so a distinct destination is
         * allocated for y and the last layer's copy of it becomes `output`. */
        auto yLayer = uniqueExecutor.get()->AllocTensor(seqShape, seqFirst->GetDataType(), op::Format::FORMAT_ND);
        CHECK_RET(yLayer != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto layerResult = l0op::Lstm(layerInput, fusedWeight, fusedBias, initH, initC, nullptr, DIRECTION_FORWARD,
                                      GATE_ORDER, yLayer, hLayer, cLayer, iLayer, jLayer, fLayer, oLayer, tanhcLayer,
                                      uniqueExecutor.get());
        CHECK_RET(std::get<0>(layerResult) != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto hLast = LastStep(hLayer, timeStep, batch, hidden, uniqueExecutor.get());
        CHECK_RET(hLast != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto cLast = LastStep(cLayer, timeStep, batch, hidden, uniqueExecutor.get());
        CHECK_RET(cLast != nullptr, ACLNN_ERR_INNER_NULLPTR);
        hyLayers.emplace_back(hLast);
        cyLayers.emplace_back(cLast);

        layerInput = std::get<0>(layerResult);
    }

    /* dropout is refused, so nothing is applied between layers and the last layer's y IS the output.
     * batchFirst is undone here, mirroring the transpose on the way in. */
    auto outY = layerInput;
    if (batchFirst) {
        auto perm = uniqueExecutor.get()->AllocIntArray(timePerm, SEQ_RANK);
        CHECK_RET(perm != nullptr, ACLNN_ERR_INNER_NULLPTR);
        outY = l0op::Transpose(layerInput, perm, uniqueExecutor.get());
        CHECK_RET(outY != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    auto copiedOut = l0op::ViewCopy(outY, output, uniqueExecutor.get());
    CHECK_RET(copiedOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto hyAll = ConcatLayers(hyLayers, uniqueExecutor.get());
    CHECK_RET(hyAll != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto copiedHy = l0op::ViewCopy(hyAll, hy, uniqueExecutor.get());
    CHECK_RET(copiedHy != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto cyAll = ConcatLayers(cyLayers, uniqueExecutor.get());
    CHECK_RET(cyAll != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto copiedCy = l0op::ViewCopy(cyAll, cy, uniqueExecutor.get());
    CHECK_RET(copiedCy != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnLstmV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnLstmV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
