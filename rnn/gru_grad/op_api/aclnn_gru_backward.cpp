/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_gru_backward.cpp
 * \brief GRU 反向 Level2 API 实现，支持多参数 TensorList 接口
 */

#include "aclnn_gru_backward.h"
#include "gru_grad.h"
#include "aclnn_kernels/contiguous.h"
#include "level0/unsqueeze.h"
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace {
constexpr int64_t DIM_ZERO = 0;
constexpr int64_t DIM_ONE = 1;
constexpr int64_t DIM_TWO = 2;
constexpr int64_t DIM_THREE = 3;
constexpr int64_t GATE_COUNT = 3;  // GRU: reset, update, new

// 参数列表中每层的参数个数
constexpr int64_t PARAMS_PER_LAYER_NO_BIAS_NO_BIDI = 2;   // w_ih, w_hh
constexpr int64_t PARAMS_PER_LAYER_BIAS_OR_BIDI = 4;      // w_ih, w_hh, b_ih, b_hh
constexpr int64_t PARAMS_PER_LAYER_BIAS_AND_BIDI = 8;     // w_ih, w_hh, b_ih, b_hh, w_ih_rev, w_hh_rev, b_ih_rev, b_hh_rev

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};

// ===== 参数校验 =====

static bool CheckNotNull(const aclTensor *input, const aclTensorList *hx,
    const aclTensorList *params, const aclTensor *dy, const aclTensor *dh,
    const aclTensorList *r, const aclTensorList *z,
    const aclTensorList *n, const aclTensorList *h_n,
    const aclTensorList *h, aclTensor *dxOut, aclTensor *dhPrevOut,
    aclTensorList *dparamsOut)
{
    OP_CHECK_NULL(input, return false);
    OP_CHECK_NULL(hx, return false);
    OP_CHECK_NULL(params, return false);
    OP_CHECK_NULL(dy, return false);
    OP_CHECK_NULL(dh, return false);
    OP_CHECK_NULL(r, return false);
    OP_CHECK_NULL(z, return false);
    OP_CHECK_NULL(n, return false);
    OP_CHECK_NULL(h_n, return false);
    OP_CHECK_NULL(h, return false);
    OP_CHECK_NULL(dxOut, return false);
    OP_CHECK_NULL(dhPrevOut, return false);
    OP_CHECK_NULL(dparamsOut, return false);
    return true;
}

static bool CheckDtypeConsistent(const aclTensor *ref, const char *name, ge::DataType baseDtype)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(ref, DTYPE_SUPPORT_LIST, return false);
    if (ref->GetDataType() != baseDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "%s dtype inconsistent, expected %s, actual %s.",
            name, op::ToString(baseDtype).GetString(),
            op::ToString(ref->GetDataType()).GetString());
        return false;
    }
    if (ref->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s format only support ND", name);
        return false;
    }
    return true;
}

static bool CheckTensorListDtype(const aclTensorList *list, const char *name, ge::DataType baseDtype)
{
    OP_CHECK_NULL(list, return false);
    for (uint64_t i = 0; i < list->Size(); ++i) {
        auto *tensor = (*list)[i];
        OP_CHECK_NULL(tensor, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(tensor, DTYPE_SUPPORT_LIST, return false);
        if (tensor->GetDataType() != baseDtype) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s[%llu] dtype inconsistent, expected %s, actual %s.",
                name, (unsigned long long)i,
                op::ToString(baseDtype).GetString(),
                op::ToString(tensor->GetDataType()).GetString());
            return false;
        }
        if (tensor->GetStorageFormat() != Format::FORMAT_ND) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s[%llu] format only support ND", name, (unsigned long long)i);
            return false;
        }
    }
    return true;
}

static bool CheckDtypeValid(const aclTensor *input, const aclTensorList *hx,
    const aclTensorList *params, const aclTensor *dy, const aclTensor *dh,
    const aclTensorList *r, const aclTensorList *z,
    const aclTensorList *n, const aclTensorList *h_n,
    const aclTensorList *h, const aclTensor *batchSizesOptional,
    aclTensor *dxOut, aclTensor *dhPrevOut, aclTensorList *dparamsOut)
{
    ge::DataType baseDtype = input->GetDataType();

    if (!CheckDtypeConsistent(input, "input", baseDtype)) return false;
    if (!CheckDtypeConsistent(dy, "dy", baseDtype)) return false;
    if (!CheckDtypeConsistent(dh, "dh", baseDtype)) return false;
    if (!CheckDtypeConsistent(dxOut, "dxOut", baseDtype)) return false;
    if (!CheckDtypeConsistent(dhPrevOut, "dhPrevOut", baseDtype)) return false;

    if (!CheckTensorListDtype(hx, "hx", baseDtype)) return false;
    if (!CheckTensorListDtype(params, "params", baseDtype)) return false;
    if (!CheckTensorListDtype(r, "r", baseDtype)) return false;
    if (!CheckTensorListDtype(z, "z", baseDtype)) return false;
    if (!CheckTensorListDtype(n, "n", baseDtype)) return false;
    if (!CheckTensorListDtype(h_n, "h_n", baseDtype)) return false;
    if (!CheckTensorListDtype(h, "h", baseDtype)) return false;
    if (!CheckTensorListDtype(dparamsOut, "dparamsOut", baseDtype)) return false;

    if (batchSizesOptional != nullptr) {
        if (batchSizesOptional->GetStorageFormat() != Format::FORMAT_ND) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "batchSizes format only support ND");
            return false;
        }
    }
    return true;
}

static bool ValidateShape(const aclTensor *tensor, const std::vector<int64_t>& expected, const char *name)
{
    auto shape = tensor->GetViewShape();
    if (shape.GetDimNum() != static_cast<int64_t>(expected.size())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "%s has wrong dimension count, expected %zu, actual %u.",
            name, expected.size(), shape.GetDimNum());
        return false;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != shape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s dim %zu mismatch, expected %ld, actual %ld.",
                name, i, expected[i], shape.GetDim(i));
            return false;
        }
    }
    return true;
}

static bool CheckShapeValid(const aclTensor *input, const aclTensorList *hx,
    const aclTensorList *params, const aclTensor *dy, const aclTensor *dh,
    const aclTensorList *r, const aclTensorList *z,
    const aclTensorList *n, const aclTensorList *h_n,
    const aclTensorList *h, const aclTensor *batchSizesOptional,
    bool hasBias, int64_t numLayers, bool bidirectional, bool batchFirst,
    aclTensor *dxOut, aclTensor *dhPrevOut, aclTensorList *dparamsOut)
{
    // 从 input 推断 T, B, I
    auto xShape = input->GetViewShape();
    OP_CHECK_WRONG_DIMENSION(input, DIM_THREE, return false);
    int64_t T = xShape[batchFirst ? DIM_ONE : DIM_ZERO];
    int64_t B = xShape[batchFirst ? DIM_ZERO : DIM_ONE];
    int64_t I = xShape[DIM_TWO];
    CHECK_RET(T > 0 && B > 0 && I > 0, false);

    // 从 hx 推断 H
    auto hx0Shape = (*hx)[0]->GetViewShape();
    int64_t H = hx0Shape[hx0Shape.GetDimNum() - 1];
    CHECK_RET(H > 0, false);

    int64_t D = bidirectional ? 2 : 1;

    // 校验 input format
    if (batchFirst) {
        std::vector<int64_t> expected = {B, T, I};
        if (!ValidateShape(input, expected, "input")) return false;
    } else {
        std::vector<int64_t> expected = {T, B, I};
        if (!ValidateShape(input, expected, "input")) return false;
    }

    // 校验 hx
    uint64_t expectedHxLen = static_cast<uint64_t>(D * numLayers);
    if (hx->Size() != expectedHxLen) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "hx list size mismatch, expected %llu, actual %llu.",
            (unsigned long long)expectedHxLen, (unsigned long long)hx->Size());
        return false;
    }
    for (uint64_t i = 0; i < hx->Size(); ++i) {
        std::vector<int64_t> hxExpected = {B, H};
        if (!ValidateShape((*hx)[i], hxExpected, "hx[i]")) return false;
    }

    // 校验 dy
    std::vector<int64_t> dyExpected;
    if (batchFirst) {
        dyExpected = {B, T, H * D};
    } else {
        dyExpected = {T, B, H * D};
    }
    if (!ValidateShape(dy, dyExpected, "dy")) return false;

    // 校验 dh
    std::vector<int64_t> dhExpected = {numLayers * D, B, H};
    if (!ValidateShape(dh, dhExpected, "dh")) return false;

    // 校验 gate TensorLists (r, z, n, h_n, h)
    uint64_t expectedGateLen = static_cast<uint64_t>(D * numLayers);
    const char *gateNames[] = {"r", "z", "n", "h_n", "h"};
    const aclTensorList *gateLists[] = {r, z, n, h_n, h};
    for (int g = 0; g < 5; ++g) {
        if (gateLists[g]->Size() != expectedGateLen) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s list size mismatch, expected %llu, actual %llu.",
                gateNames[g], (unsigned long long)expectedGateLen,
                (unsigned long long)gateLists[g]->Size());
            return false;
        }
        std::vector<int64_t> gateExpected = {T, B, H};
        for (uint64_t i = 0; i < gateLists[g]->Size(); ++i) {
            if (!ValidateShape((*gateLists[g])[i], gateExpected, gateNames[g])) return false;
        }
    }

    // 校验 params TensorList
    int64_t paramsPerLayer = hasBias ? (bidirectional ? PARAMS_PER_LAYER_BIAS_AND_BIDI : PARAMS_PER_LAYER_BIAS_OR_BIDI)
                                     : (bidirectional ? PARAMS_PER_LAYER_BIAS_OR_BIDI : PARAMS_PER_LAYER_NO_BIAS_NO_BIDI);
    uint64_t expectedParamsLen = static_cast<uint64_t>(paramsPerLayer * numLayers);
    if (params->Size() != expectedParamsLen) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "params list size mismatch, expected %llu, actual %llu.",
            (unsigned long long)expectedParamsLen, (unsigned long long)params->Size());
        return false;
    }

    // 校验输出
    std::vector<int64_t> xShapeVec(xShape.GetDimNum());
    for (size_t i = 0; i < xShape.GetDimNum(); ++i) {
        xShapeVec[i] = xShape.GetDim(i);
    }
    if (!ValidateShape(dxOut, xShapeVec, "dxOut")) return false;

    std::vector<int64_t> dhPrevOutExpected = {D * numLayers, B, H};
    if (!ValidateShape(dhPrevOut, dhPrevOutExpected, "dhPrevOut")) return false;

    // dparamsOut 长度应与 params 一致
    if (dparamsOut->Size() != expectedParamsLen) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "dparamsOut list size mismatch, expected %llu, actual %llu.",
            (unsigned long long)expectedParamsLen, (unsigned long long)dparamsOut->Size());
        return false;
    }

    return true;
}

static aclnnStatus CheckParams(const aclTensor *input, const aclTensorList *hx,
    const aclTensorList *params, const aclTensor *dy, const aclTensor *dh,
    const aclTensorList *r, const aclTensorList *z,
    const aclTensorList *n, const aclTensorList *h_n,
    const aclTensorList *h, const aclTensor *batchSizesOptional,
    bool hasBias, int64_t numLayers, bool bidirectional, bool batchFirst,
    aclTensor *dxOut, aclTensor *dhPrevOut, aclTensorList *dparamsOut)
{
    CHECK_RET(CheckNotNull(input, hx, params, dy, dh, r, z, n, h_n, h,
                           dxOut, dhPrevOut, dparamsOut),
              ACLNN_ERR_PARAM_NULLPTR);

    CHECK_RET(CheckDtypeValid(input, hx, params, dy, dh, r, z, n, h_n, h,
                              batchSizesOptional, dxOut, dhPrevOut, dparamsOut),
              ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckShapeValid(input, hx, params, dy, dh, r, z, n, h_n, h,
                              batchSizesOptional, hasBias, numLayers, bidirectional, batchFirst,
                              dxOut, dhPrevOut, dparamsOut),
              ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

// ===== Contiguous 辅助 =====

static const aclTensorList *MakeContiguousList(const aclTensorList *list, aclOpExecutor *executor)
{
    std::vector<const aclTensor *> contiguousTensors;
    for (uint64_t i = 0; i < list->Size(); ++i) {
        auto *c = l0op::Contiguous((*list)[i], executor);
        CHECK_RET(c != nullptr, nullptr);
        contiguousTensors.push_back(c);
    }
    return executor->AllocTensorList(contiguousTensors.data(), contiguousTensors.size());
}

// ===== 单层单向 GRU Backward 核心逻辑 =====
// 将 TensorList 参数拆包，组装 dy+dh，调用 L0 GruGrad，映射输出

static aclnnStatus GruBackwardSingleLayerUniDir(
    const aclTensor *input,      // [T, B, I]
    const aclTensorList *hx,     // [hx_0: [B, H]]
    const aclTensorList *params, // [w_ih, w_hh] or [w_ih, w_hh, b_ih, b_hh]
    const aclTensor *dy,         // [T, B, H]
    const aclTensor *dh,         // [1, B, H]
    const aclTensorList *r,      // [r_0: [T, B, H]]
    const aclTensorList *z,      // [z_0: [T, B, H]]
    const aclTensorList *n,      // [n_0: [T, B, H]]
    const aclTensorList *h_n,    // [h_n_0: [T, B, H]]
    const aclTensorList *h,      // [h_0: [T, B, H]]
    const aclTensor *batchSizesOptional,
    bool hasBias,
    aclTensor *dxOut,            // [T, B, I]
    aclTensor *dhPrevOut,        // [1, B, H]
    aclTensorList *dparamsOut,   // [dw_ih, dw_hh, (db_ih, db_hh)]
    aclOpExecutor *executor)
{
    // 1. 从 hx TensorList 提取 initH，reshape [B, H] → [1, B, H]
    // 使用 UnsqueezeNd 将 [B, H] 变为 [1, B, H]
    auto initH = l0op::UnsqueezeNd((*hx)[0], DIM_ZERO, executor);
    CHECK_RET(initH != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 2. 从 params TensorList 提取权重
    // params[0] = w_ih: [I, 3H]  (实现约定, 非spec的 [3H, I])
    // params[1] = w_hh: [H, 3H]
    auto wInput = (*params)[0];
    auto wHidden = (*params)[1];
    CHECK_RET(wInput != nullptr && wHidden != nullptr, ACLNN_ERR_PARAM_NULLPTR);

    // 3. 从 gate TensorList 提取单层张量
    auto resetGate = (*r)[0];
    auto updateGate = (*z)[0];
    auto newGate = (*n)[0];
    auto hiddenNew = (*h_n)[0];
    auto outputH = (*h)[0];
    CHECK_RET(resetGate != nullptr && updateGate != nullptr && newGate != nullptr &&
              hiddenNew != nullptr && outputH != nullptr, ACLNN_ERR_PARAM_NULLPTR);

    // 4. Slice dh 从 [numLayers*D, B, H] 取出 [1, B, H]
    //    单层单向时 dh 已经是 [1, B, H]，直接使用
    auto dhSlice = dh;

    // 5. 调用 L0 GruGrad (dy 和 dh 分离传入, kernel 内部合并)
    const char *direction = "UNIDIRECTIONAL";
    auto out = l0op::GruGrad(input, wInput, wHidden, initH, outputH,
                              resetGate, updateGate, newGate, hiddenNew,
                              dy, dhSlice, batchSizesOptional, direction, executor);
    CHECK_RET(out[l0op::OUT_DX_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(out[l0op::OUT_DH_PREV_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(out[l0op::OUT_DW_INPUT_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(out[l0op::OUT_DW_HIDDEN_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(out[l0op::OUT_DB_INPUT_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(out[l0op::OUT_DB_HIDDEN_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 6. ViewCopy 输出到用户 tensor
    auto dxCopy = l0op::ViewCopy(out[l0op::OUT_DX_INDEX], dxOut, executor);
    CHECK_RET(dxCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // dhPrev: L0 输出 [1, B, H] → dhPrevOut [1, B, H] (单层时 [D*numLayers, B, H] = [1, B, H])
    auto dhPrevCopy = l0op::ViewCopy(out[l0op::OUT_DH_PREV_INDEX], dhPrevOut, executor);
    CHECK_RET(dhPrevCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // dparamsOut: dw_ih, dw_hh, [db_ih, db_hh]
    auto dwInputCopy = l0op::ViewCopy(out[l0op::OUT_DW_INPUT_INDEX], (*dparamsOut)[0], executor);
    CHECK_RET(dwInputCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto dwHiddenCopy = l0op::ViewCopy(out[l0op::OUT_DW_HIDDEN_INDEX], (*dparamsOut)[1], executor);
    CHECK_RET(dwHiddenCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (hasBias) {
        auto dbInputCopy = l0op::ViewCopy(out[l0op::OUT_DB_INPUT_INDEX], (*dparamsOut)[2], executor);
        CHECK_RET(dbInputCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto dbHiddenCopy = l0op::ViewCopy(out[l0op::OUT_DB_HIDDEN_INDEX], (*dparamsOut)[3], executor);
        CHECK_RET(dbHiddenCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    return ACLNN_SUCCESS;
}

}  // anonymous namespace

// ==================== L2 API 实现 ====================

aclnnStatus aclnnGruBackwardGetWorkspaceSize(
    const aclTensor *input,
    const aclTensorList *hx,
    const aclTensorList *params,
    const aclTensor *dy,
    const aclTensor *dh,
    const aclTensorList *r,
    const aclTensorList *z,
    const aclTensorList *n,
    const aclTensorList *h_n,
    const aclTensorList *h,
    const aclTensor *batchSizesOptional,
    bool hasBias,
    int64_t numLayers,
    bool bidirectional,
    bool batchFirst,
    aclTensor *dxOut,
    aclTensor *dhPrevOut,
    aclTensorList *dparamsOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnGruBackward,
        DFX_IN(input, hx, params, dy, dh, r, z, n, h_n, h, batchSizesOptional),
        DFX_OUT(dxOut, dhPrevOut, dparamsOut));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 参数校验
    auto ret = CheckParams(input, hx, params, dy, dh, r, z, n, h_n, h,
                           batchSizesOptional, hasBias, numLayers, bidirectional, batchFirst,
                           dxOut, dhPrevOut, dparamsOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 限制: 当前仅支持单层单向
    if (numLayers != 1 || bidirectional) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "aclnnGruBackward currently only supports single-layer unidirectional. "
            "numLayers=%ld, bidirectional=%d", numLayers, bidirectional);
        return ACLNN_ERR_PARAM_INVALID;
    }

    // batchFirst 暂不支持 (kernel 期望 [T, B, I])
    if (batchFirst) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "aclnnGruBackward currently does not support batchFirst=true.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Contiguous 所有输入
    auto inputContiguous = l0op::Contiguous(input, uniqueExecutor.get());
    CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto hxContiguous = MakeContiguousList(hx, uniqueExecutor.get());
    CHECK_RET(hxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto paramsContiguous = MakeContiguousList(params, uniqueExecutor.get());
    CHECK_RET(paramsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto dyContiguous = l0op::Contiguous(dy, uniqueExecutor.get());
    CHECK_RET(dyContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto dhContiguous = l0op::Contiguous(dh, uniqueExecutor.get());
    CHECK_RET(dhContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto rContiguous = MakeContiguousList(r, uniqueExecutor.get());
    CHECK_RET(rContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto zContiguous = MakeContiguousList(z, uniqueExecutor.get());
    CHECK_RET(zContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto nContiguous = MakeContiguousList(n, uniqueExecutor.get());
    CHECK_RET(nContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto h_nContiguous = MakeContiguousList(h_n, uniqueExecutor.get());
    CHECK_RET(h_nContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto hContiguous = MakeContiguousList(h, uniqueExecutor.get());
    CHECK_RET(hContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor *batchSizesContiguous = nullptr;
    if (batchSizesOptional != nullptr) {
        batchSizesContiguous = l0op::Contiguous(batchSizesOptional, uniqueExecutor.get());
        CHECK_RET(batchSizesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 调用单层单向 GRU Backward
    ret = GruBackwardSingleLayerUniDir(
        inputContiguous, hxContiguous, paramsContiguous,
        dyContiguous, dhContiguous,
        rContiguous, zContiguous, nContiguous, h_nContiguous, hContiguous,
        batchSizesContiguous, hasBias,
        dxOut, dhPrevOut, dparamsOut,
        uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGruBackward(void *workspace, uint64_t workspaceSize,
                              aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGruBackward);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
