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
 * \file aclnn_lstm_backward_v2.cpp
 * \brief
 */

#include "aclnn_lstm_backward_v2.h"
#include "lstm_grad.h"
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
constexpr size_t HX_COUNT = 2;
constexpr size_t OUTPUT_MASK_LEN = 4;
constexpr int64_t GATES = 4;

constexpr size_t DIM_T = 0;
constexpr size_t DIM_B = 1;
constexpr size_t DIM_FEATURE = 2;

constexpr int64_t PARAMS_PER_LAYER_NO_BIAS = 2;
constexpr int64_t PARAMS_PER_LAYER_WITH_BIAS = 4;
constexpr int64_t OFF_WEIGHT_IH = 0;
constexpr int64_t OFF_WEIGHT_HH = 1;
constexpr int64_t OFF_BIAS_IH = 2;
constexpr int64_t OFF_BIAS_HH = 3;

const char* const DIRECTION_FORWARD = "UNIDIRECTIONAL";
const char* const GATE_ORDER = "ifjo";

const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT};

/* The seven archive lists, in the order the kernel consumes them. Grouped so the null and length
 * checks are one loop rather than seven copies that can drift apart. */
struct Archives {
    const aclTensorList* i;
    const aclTensorList* j;
    const aclTensorList* f;
    const aclTensorList* o;
    const aclTensorList* h;
    const aclTensorList* c;
    const aclTensorList* tanhc;
};

const aclTensorList* const* AsArray(const Archives& a) { return reinterpret_cast<const aclTensorList* const*>(&a); }
constexpr size_t ARCHIVE_COUNT = sizeof(Archives) / sizeof(const aclTensorList*);
const char* const ARCHIVE_NAMES[ARCHIVE_COUNT] = {"i", "j", "f", "o", "h", "c", "tanhc"};

aclnnStatus CheckNotNull(const aclTensor* input, const aclTensorList* hx, const aclTensorList* params,
                         const aclTensor* dy, const aclTensor* dh, const aclTensor* dc, const Archives& archives,
                         const aclTensor* dxOut, const aclTensor* dhPrevOut, const aclTensor* dcPrevOut,
                         const aclTensorList* dparamsOut)
{
    OP_CHECK_NULL(input, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(hx, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(params, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dy, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dh, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dc, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dxOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dhPrevOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dcPrevOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(dparamsOut, return ACLNN_ERR_PARAM_NULLPTR);
    const aclTensorList* const* list = AsArray(archives);
    for (size_t k = 0; k < ARCHIVE_COUNT; ++k) {
        if (list[k] == nullptr) {
            OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "archive input '%s' is required", ARCHIVE_NAMES[k]);
            return ACLNN_ERR_PARAM_NULLPTR;
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckUnsupported(const aclTensor* batchSizesOptional, double dropout, bool bidirectional, int64_t numLayers,
                             const aclBoolArray* outputMask)
{
    if (batchSizesOptional != nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "aclnnLstmBackwardV2 does not support packed (variable-length) sequences: pass "
                "batchSizesOptional as nullptr. Its forward, aclnnLstmV2, refuses them for the same reason.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (bidirectional) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "aclnnLstmBackwardV2 does not support bidirectional: the kernel implements one time "
                "direction, matching aclnnLstmV2.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (dropout != 0.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "aclnnLstmBackwardV2 does not differentiate inter-layer dropout; dropout must be 0, got %f. "
                "Its forward does not apply dropout either, so a non-zero value here would ask for the "
                "gradient of a forward pass that was never computed.",
                dropout);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (numLayers < 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "numLayers must be at least 1, got %ld", numLayers);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (outputMask != nullptr && outputMask->Size() != OUTPUT_MASK_LEN) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "outputMask must hold %zu entries when supplied, got %lu", OUTPUT_MASK_LEN,
                outputMask->Size());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckDtype(const aclTensor* input, const aclTensorList* params, const aclTensorList* hx,
                       const aclTensor* dy)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(input, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SAME(input, dy, return ACLNN_ERR_PARAM_INVALID);
    for (uint64_t k = 0; k < params->Size(); ++k) {
        OP_CHECK_DTYPE_NOT_SAME(input, (*params)[k], return ACLNN_ERR_PARAM_INVALID);
    }
    for (uint64_t k = 0; k < hx->Size(); ++k) {
        OP_CHECK_DTYPE_NOT_SAME(input, (*hx)[k], return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckShapes(const aclTensor* input, const aclTensorList* hx, const aclTensorList* params,
                        const Archives& archives, const aclTensorList* dparamsOut, bool hasBias, int64_t numLayers)
{
    OP_CHECK_WRONG_DIMENSION(input, SEQ_RANK, return ACLNN_ERR_PARAM_INVALID);
    if (hx->Size() != HX_COUNT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "hx must hold exactly two tensors, h_0 and c_0; got %lu", hx->Size());
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t perLayer = hasBias ? PARAMS_PER_LAYER_WITH_BIAS : PARAMS_PER_LAYER_NO_BIAS;
    if (static_cast<int64_t>(params->Size()) != perLayer * numLayers ||
        static_cast<int64_t>(dparamsOut->Size()) != perLayer * numLayers) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "params and dparamsOut must both hold %ld tensors for numLayers=%ld with hasBias=%d; got "
                "%lu and %lu",
                perLayer * numLayers, numLayers, static_cast<int>(hasBias), params->Size(), dparamsOut->Size());
        return ACLNN_ERR_PARAM_INVALID;
    }
    /* Every dparams entry must mirror its params entry, because that is what the split of the fused
     * dw is written into -- a shape mismatch there would be a wrong-sized copy, not an error. */
    for (uint64_t k = 0; k < params->Size(); ++k) {
        OP_CHECK_SHAPE_NOT_EQUAL((*dparamsOut)[k], (*params)[k], return ACLNN_ERR_PARAM_INVALID);
    }
    const aclTensorList* const* list = AsArray(archives);
    for (size_t k = 0; k < ARCHIVE_COUNT; ++k) {
        if (static_cast<int64_t>(list[k]->Size()) != numLayers) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "archive input '%s' must hold %ld tensors, one per layer; got %lu",
                    ARCHIVE_NAMES[k], numLayers, list[k]->Size());
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

/* ---------------------------------------------------------------------------------------------
 * Per-layer plumbing. The weight fusion mirrors aclnnLstmV2's exactly -- the backward must see the
 * SAME [cur_I + H, 4H] matrix the forward saw, or dx and dw are computed against a different
 * operand than the one that produced the archive.
 * ------------------------------------------------------------------------------------------- */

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

const aclTensor* SliceLayerState(const aclTensor* state, int64_t layer, int64_t batch, int64_t hidden, bool flatten,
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
    if (!flatten) {
        return sliced;
    }
    op::Shape flat = {batch, hidden};
    return l0op::Reshape(sliced, flat, executor);
}

/* A ZEROED device tensor of `shape`. The kernel ACCUMULATES dw and db with a GM atomic add, so their
 * buffers must already hold zeros; the zeroing node and the LstmGrad node target the SAME aclTensor,
 * which is what makes the executor keep them in order. */
aclTensor* AllocZeroed(const op::Shape& shape, DataType dtype, aclOpExecutor* executor)
{
    auto placeholder = executor->AllocTensor(shape, dtype, op::Format::FORMAT_ND);
    OP_CHECK_NULL(placeholder, return nullptr);
    auto zeroed = l0op::ZerosLike(placeholder, executor);
    OP_CHECK_NULL(zeroed, return nullptr);
    /* ZerosLike hands back a const view of the same storage; the launcher needs a mutable handle. */
    return const_cast<aclTensor*>(zeroed);
}

/* The fused dw [cur_I + H, 4H] carries both weight gradients, in the layout the kernel produces. The
 * caller wants them back in PyTorch's shapes, so each half is sliced off and transposed -- the exact
 * inverse of the fusion on the way in.
 *
 * dbias_ih AND dbias_hh ARE BOTH db, AND THAT IS NOT AN APPROXIMATION. The forward folds the two
 * biases into one row (b = b_ih + b_hh) before the recurrence ever sees them, so the derivative with
 * respect to each is the same tensor. */
aclnnStatus ScatterWeightGrad(const aclTensor* dw, const aclTensor* db, const aclTensorList* dparamsOut, int64_t layer,
                              int64_t perLayer, int64_t curInput, int64_t hidden, bool hasBias, aclOpExecutor* executor)
{
    const int64_t gates4H = GATES * hidden;
    const int64_t permData[] = {1, 0};
    auto perm = executor->AllocIntArray(permData, WEIGHT_RANK);
    CHECK_RET(perm != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const int64_t halves[2][2] = {{0, curInput}, {curInput, hidden}};
    const int64_t slots[2] = {OFF_WEIGHT_IH, OFF_WEIGHT_HH};
    for (size_t half = 0; half < 2U; ++half) {
        const int64_t offsetData[] = {halves[half][0], 0};
        auto offsets = executor->AllocIntArray(offsetData, WEIGHT_RANK);
        CHECK_RET(offsets != nullptr, ACLNN_ERR_INNER_NULLPTR);
        const int64_t sizeData[] = {halves[half][1], gates4H};
        auto sizes = executor->AllocIntArray(sizeData, WEIGHT_RANK);
        CHECK_RET(sizes != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto sliced = l0op::Slice(dw, offsets, sizes, executor);
        CHECK_RET(sliced != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto transposed = l0op::Transpose(sliced, perm, executor);
        CHECK_RET(transposed != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto copied = l0op::ViewCopy(transposed, (*dparamsOut)[static_cast<uint64_t>(perLayer * layer + slots[half])],
                                     executor);
        CHECK_RET(copied != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (hasBias) {
        auto copiedIh = l0op::ViewCopy(db, (*dparamsOut)[static_cast<uint64_t>(perLayer * layer + OFF_BIAS_IH)],
                                       executor);
        CHECK_RET(copiedIh != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto copiedHh = l0op::ViewCopy(db, (*dparamsOut)[static_cast<uint64_t>(perLayer * layer + OFF_BIAS_HH)],
                                       executor);
        CHECK_RET(copiedHh != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    return ACLNN_SUCCESS;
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

aclnnStatus aclnnLstmBackwardV2GetWorkspaceSize(
    const aclTensor* input, const aclTensorList* hx, const aclTensorList* params, const aclTensor* dy,
    const aclTensor* dh, const aclTensor* dc, const aclTensorList* i, const aclTensorList* j, const aclTensorList* f,
    const aclTensorList* o, const aclTensorList* h, const aclTensorList* c, const aclTensorList* tanhc,
    const aclTensor* batchSizesOptional, bool hasBias, int64_t numLayers, double dropout, bool train,
    bool bidirectional, bool batchFirst, const aclBoolArray* outputMask, aclTensor* dxOut, aclTensor* dhPrevOut,
    aclTensor* dcPrevOut, aclTensorList* dparamsOut, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnLstmBackwardV2,
                   DFX_IN(input, hx, params, dy, dh, dc, i, j, f, o, h, c, tanhc, batchSizesOptional, hasBias,
                          numLayers, dropout, train, bidirectional, batchFirst),
                   DFX_OUT(dxOut, dhPrevOut, dcPrevOut, dparamsOut));

    const Archives archives = {i, j, f, o, h, c, tanhc};
    auto ret = CheckNotNull(input, hx, params, dy, dh, dc, archives, dxOut, dhPrevOut, dcPrevOut, dparamsOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckUnsupported(batchSizesOptional, dropout, bidirectional, numLayers, outputMask);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckDtype(input, params, hx, dy);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckShapes(input, hx, params, archives, dparamsOut, hasBias, numLayers);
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
    auto dyContiguous = l0op::Contiguous(dy, uniqueExecutor.get());
    CHECK_RET(dyContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto paramsContiguous = ContiguousList(params, uniqueExecutor.get());
    CHECK_RET(paramsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto hxContiguous = ContiguousList(hx, uniqueExecutor.get());
    CHECK_RET(hxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto dhContiguous = l0op::Contiguous(dh, uniqueExecutor.get());
    CHECK_RET(dhContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto dcContiguous = l0op::Contiguous(dc, uniqueExecutor.get());
    CHECK_RET(dcContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    /* batchFirst is a layout of the CALLER's tensors and is resolved here, once for `input` and once
     * for `dy`, rather than becoming a stride the kernel carries through the sweep. */
    const int64_t timePerm[] = {1, 0, 2};
    auto xSeqFirst = inputContiguous;
    auto dySeqFirst = dyContiguous;
    if (batchFirst) {
        auto permX = uniqueExecutor.get()->AllocIntArray(timePerm, SEQ_RANK);
        CHECK_RET(permX != nullptr, ACLNN_ERR_INNER_NULLPTR);
        xSeqFirst = l0op::Transpose(inputContiguous, permX, uniqueExecutor.get());
        CHECK_RET(xSeqFirst != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto permDy = uniqueExecutor.get()->AllocIntArray(timePerm, SEQ_RANK);
        CHECK_RET(permDy != nullptr, ACLNN_ERR_INNER_NULLPTR);
        dySeqFirst = l0op::Transpose(dyContiguous, permDy, uniqueExecutor.get());
        CHECK_RET(dySeqFirst != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    const int64_t timeStep = xSeqFirst->GetViewShape().GetDim(DIM_T);
    const int64_t batch = xSeqFirst->GetViewShape().GetDim(DIM_B);
    const int64_t inputSize = xSeqFirst->GetViewShape().GetDim(DIM_FEATURE);
    const int64_t hidden = (*hxContiguous)[0]->GetViewShape().GetDim(DIM_FEATURE);
    const int64_t perLayer = hasBias ? PARAMS_PER_LAYER_WITH_BIAS : PARAMS_PER_LAYER_NO_BIAS;
    const int64_t gates4H = GATES * hidden;
    const DataType dtype = xSeqFirst->GetDataType();

    op::FVector<const aclTensor*> dhPrevLayers;
    op::FVector<const aclTensor*> dcPrevLayers;
    /* The sweep runs from the TOP layer down: layer l's dx is layer l-1's dy. */
    const aclTensor* upstreamDy = dySeqFirst;
    const aclTensor* layer0Dx = nullptr;

    for (int64_t layer = numLayers - 1; layer >= 0; --layer) {
        const int64_t curInput = (layer == 0) ? inputSize : hidden;
        /* The x THIS layer saw in the forward: the network input for layer 0, otherwise the layer
         * below's per-step hidden output -- which is the archive `h` list, not a recomputation. */
        const aclTensor* layerX = (layer == 0) ? xSeqFirst :
                                                 static_cast<const aclTensor*>((*h)[static_cast<uint64_t>(layer - 1)]);
        auto layerXContiguous = l0op::Contiguous(layerX, uniqueExecutor.get());
        CHECK_RET(layerXContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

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

        auto initH = SliceLayerState((*hxContiguous)[0], layer, batch, hidden, true, uniqueExecutor.get());
        CHECK_RET(initH != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto initC = SliceLayerState((*hxContiguous)[1], layer, batch, hidden, true, uniqueExecutor.get());
        CHECK_RET(initC != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto dhLayer = SliceLayerState(dhContiguous, layer, batch, hidden, true, uniqueExecutor.get());
        CHECK_RET(dhLayer != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto dcLayer = SliceLayerState(dcContiguous, layer, batch, hidden, true, uniqueExecutor.get());
        CHECK_RET(dcLayer != nullptr, ACLNN_ERR_INNER_NULLPTR);

        const op::Shape dwShape = {curInput + hidden, gates4H};
        const op::Shape dbShape = {gates4H};
        const op::Shape dxShape = {timeStep, batch, curInput};
        const op::Shape stateShape = {batch, hidden};

        /* dw and db START ZEROED because the kernel accumulates into them. */
        auto dwLayer = AllocZeroed(dwShape, dtype, uniqueExecutor.get());
        CHECK_RET(dwLayer != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto dbLayer = AllocZeroed(dbShape, dtype, uniqueExecutor.get());
        CHECK_RET(dbLayer != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto dxLayer = uniqueExecutor.get()->AllocTensor(dxShape, dtype, op::Format::FORMAT_ND);
        CHECK_RET(dxLayer != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto dhPrevLayer = uniqueExecutor.get()->AllocTensor(stateShape, dtype, op::Format::FORMAT_ND);
        CHECK_RET(dhPrevLayer != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto dcPrevLayer = uniqueExecutor.get()->AllocTensor(stateShape, dtype, op::Format::FORMAT_ND);
        CHECK_RET(dcPrevLayer != nullptr, ACLNN_ERR_INNER_NULLPTR);

        const uint64_t idx = static_cast<uint64_t>(layer);
        auto layerResult = l0op::LstmGrad(layerXContiguous, fusedWeight, fusedBias, initH, initC, (*h)[idx], (*c)[idx],
                                          (*i)[idx], (*j)[idx], (*f)[idx], (*o)[idx], (*tanhc)[idx], upstreamDy,
                                          dhLayer, dcLayer, nullptr, DIRECTION_FORWARD, GATE_ORDER, dwLayer, dbLayer,
                                          dxLayer, dhPrevLayer, dcPrevLayer, uniqueExecutor.get());
        CHECK_RET(std::get<0>(layerResult) != nullptr, ACLNN_ERR_INNER_NULLPTR);

        ret = ScatterWeightGrad(dwLayer, dbLayer, dparamsOut, layer, perLayer, curInput, hidden, hasBias,
                                uniqueExecutor.get());
        CHECK_RET(ret == ACLNN_SUCCESS, ret);

        /* dh_prev and dc_prev are collected in layer order, so the list is reversed before the concat
         * that builds the [numLayers, batch, hidden] outputs. */
        op::Shape statePlane = {1, batch, hidden};
        auto dhPrevReshaped = l0op::Reshape(dhPrevLayer, statePlane, uniqueExecutor.get());
        CHECK_RET(dhPrevReshaped != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto dcPrevReshaped = l0op::Reshape(dcPrevLayer, statePlane, uniqueExecutor.get());
        CHECK_RET(dcPrevReshaped != nullptr, ACLNN_ERR_INNER_NULLPTR);
        dhPrevLayers.emplace_back(dhPrevReshaped);
        dcPrevLayers.emplace_back(dcPrevReshaped);

        upstreamDy = dxLayer;
        if (layer == 0) {
            layer0Dx = dxLayer;
        }
    }

    /* The loop descended, so the collected per-layer state gradients are in reverse layer order and
     * must be flipped before the concat -- dhPrevOut is indexed BY LAYER. */
    op::FVector<const aclTensor*> dhPrevOrdered;
    op::FVector<const aclTensor*> dcPrevOrdered;
    for (size_t k = dhPrevLayers.size(); k > 0U; --k) {
        dhPrevOrdered.emplace_back(dhPrevLayers[k - 1U]);
        dcPrevOrdered.emplace_back(dcPrevLayers[k - 1U]);
    }
    auto dhPrevAll = ConcatLayers(dhPrevOrdered, uniqueExecutor.get());
    CHECK_RET(dhPrevAll != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto copiedDhPrev = l0op::ViewCopy(dhPrevAll, dhPrevOut, uniqueExecutor.get());
    CHECK_RET(copiedDhPrev != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto dcPrevAll = ConcatLayers(dcPrevOrdered, uniqueExecutor.get());
    CHECK_RET(dcPrevAll != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto copiedDcPrev = l0op::ViewCopy(dcPrevAll, dcPrevOut, uniqueExecutor.get());
    CHECK_RET(copiedDcPrev != nullptr, ACLNN_ERR_INNER_NULLPTR);

    CHECK_RET(layer0Dx != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto outDx = layer0Dx;
    if (batchFirst) {
        auto perm = uniqueExecutor.get()->AllocIntArray(timePerm, SEQ_RANK);
        CHECK_RET(perm != nullptr, ACLNN_ERR_INNER_NULLPTR);
        outDx = l0op::Transpose(layer0Dx, perm, uniqueExecutor.get());
        CHECK_RET(outDx != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    auto copiedDx = l0op::ViewCopy(outDx, dxOut, uniqueExecutor.get());
    CHECK_RET(copiedDx != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnLstmBackwardV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnLstmBackwardV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
