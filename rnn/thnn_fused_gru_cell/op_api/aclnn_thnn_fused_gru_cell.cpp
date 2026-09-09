/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_thnn_fused_gru_cell.cpp
 * \brief
 */

#include "aclnn_thnn_fused_gru_cell.h"

#include <initializer_list>

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_errno.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/contiguous.h"

#include "thnn_fused_gru_cell.h"

using namespace op;
using namespace l0op;

#ifdef __cplusplus
extern "C" {
#endif

// dtype 白名单：派发锚点为 inputGates
static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {DataType::DT_BF16, DataType::DT_FLOAT16,
                                                                   DataType::DT_FLOAT};

// 必选输入/输出与 executor 非空校验；可选 bias 空指针 = 缺省，合法，不检查
static bool CheckNotNull(const aclTensor* inputGates, const aclTensor* hiddenGates, const aclTensor* hx,
                         const aclTensor* hyOut, const aclTensor* storageOut, aclOpExecutor* const* executor)
{
    if (inputGates == nullptr || hiddenGates == nullptr || hx == nullptr || hyOut == nullptr || storageOut == nullptr ||
        executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR,
                "Required tensor (inputGates/hiddenGates/hx/hyOut/storageOut) or executor is nullptr.");
        return false;
    }
    return true;
}

// 全部在位张量（含输出）与派发锚点 inputGates 同 dtype
static bool CheckDtypeValid(const aclTensor* inputGates, const aclTensor* hiddenGates, const aclTensor* hx,
                            const aclTensor* inputBiasOptional, const aclTensor* hiddenBiasOptional, const aclTensor* hyOut,
                            const aclTensor* storageOut)
{
    const auto anchor = inputGates->GetDataType();
    if (anchor != DataType::DT_BF16 && anchor != DataType::DT_FLOAT16 && anchor != DataType::DT_FLOAT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dtype of inputGates [%d] is not in {BFLOAT16, FLOAT16, FLOAT}.",
                static_cast<int32_t>(anchor));
        return false;
    }
    const aclTensor* tensors[] = {hiddenGates, hx, inputBiasOptional, hiddenBiasOptional, hyOut, storageOut};
    for (const aclTensor* t : tensors) {
        if (t == nullptr) { // 可选 bias 缺省
            continue;
        }
        if (t->GetDataType() != anchor) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dtype of tensor [%d] must be equal to the anchor inputGates dtype [%d].",
                    static_cast<int32_t>(t->GetDataType()), static_cast<int32_t>(anchor));
            return false;
        }
    }
    return true;
}

// 全部在位张量（含输出）storage format 为 ND
static bool CheckFormat(const aclTensor* inputGates, const aclTensor* hiddenGates, const aclTensor* hx,
                        const aclTensor* inputBiasOptional, const aclTensor* hiddenBiasOptional, const aclTensor* hyOut,
                        const aclTensor* storageOut)
{
    const aclTensor* tensors[] = {inputGates, hiddenGates, hx, inputBiasOptional, hiddenBiasOptional, hyOut, storageOut};
    for (const aclTensor* t : tensors) {
        if (t == nullptr) { // 可选 bias 缺省
            continue;
        }
        if (t->GetStorageFormat() != Format::FORMAT_ND) {
            OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "Storage format of tensor [%d] must be FORMAT_ND.",
                    static_cast<int32_t>(t->GetStorageFormat()));
            return false;
        }
    }
    return true;
}

// shape 契约：以 hx 为锚点，inputGates == (B, 3H)、hx == hyOut == (B, H)、storageOut == (B, 5H)，
// 在位 bias 为 rank 1 且 numel == 3H；空 Tensor（B == 0 或 H == 0）为合法 shape，由调用方短路处理
static bool CheckShape(const aclTensor* inputGates, const aclTensor* hiddenGates, const aclTensor* hx,
                       const aclTensor* inputBiasOptional, const aclTensor* hiddenBiasOptional, const aclTensor* hyOut,
                       const aclTensor* storageOut)
{
    const aclTensor* rank2Tensors[] = {inputGates, hiddenGates, hx, hyOut, storageOut};
    for (const aclTensor* t : rank2Tensors) {
        if (t->GetViewShape().GetDimNum() != 2U) {
            OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "Rank of tensor must be 2.");
            return false;
        }
    }
    if (hiddenGates->GetViewShape().GetDim(0) != inputGates->GetViewShape().GetDim(0) ||
        hiddenGates->GetViewShape().GetDim(1) != inputGates->GetViewShape().GetDim(1)) {
        OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "Shape of hiddenGates must be equal to inputGates.");
        return false;
    }
    const int64_t batch = hx->GetViewShape().GetDim(0);
    const int64_t hidden = hx->GetViewShape().GetDim(1);
    if (inputGates->GetViewShape().GetDim(0) != batch || inputGates->GetViewShape().GetDim(1) != 3 * hidden) {
        OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "Shape of inputGates must be (B, 3H) = (%ld, %ld) anchored on hx.",
                static_cast<long>(batch), static_cast<long>(3 * hidden));
        return false;
    }
    // 输出 shape 由共享 helper 推导（与 L0 AllocTensor 单一事实源）
    op::Shape hyShape;
    op::Shape storageShape;
    if (!ThnnFusedGruCellOutShape(hx, hyShape, storageShape)) {
        OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "Derive hyOut/storageOut shape from hx failed.");
        return false;
    }
    if (hyOut->GetViewShape() != hyShape) {
        OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "Shape of hyOut must be (B, H) = (%ld, %ld), same as hx.",
                static_cast<long>(batch), static_cast<long>(hidden));
        return false;
    }
    if (storageOut->GetViewShape() != storageShape) {
        OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "Shape of storageOut must be (B, 5H) = (%ld, %ld).",
                static_cast<long>(batch), static_cast<long>(5 * hidden));
        return false;
    }
    const aclTensor* biases[] = {inputBiasOptional, hiddenBiasOptional};
    for (const aclTensor* bias : biases) {
        if (bias == nullptr) { // 可选 bias 缺省
            continue;
        }
        if (bias->GetViewShape().GetDimNum() != 1U || bias->GetViewShape().GetShapeSize() != 3 * hidden) {
            OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "Present bias must be rank-1 with numel == 3H = %ld.",
                    static_cast<long>(3 * hidden));
            return false;
        }
    }
    return true;
}

// 参数检查总入口：空指针 → dtype → format → shape
static aclnnStatus CheckParams(const aclTensor* inputGates, const aclTensor* hiddenGates, const aclTensor* hx,
                               const aclTensor* inputBiasOptional, const aclTensor* hiddenBiasOptional, aclTensor* hyOut,
                               aclTensor* storageOut, aclOpExecutor** executor)
{
    CHECK_RET(CheckNotNull(inputGates, hiddenGates, hx, hyOut, storageOut, executor), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(inputGates, hiddenGates, hx, inputBiasOptional, hiddenBiasOptional, hyOut, storageOut),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(inputGates, hiddenGates, hx, inputBiasOptional, hiddenBiasOptional, hyOut, storageOut),
              ACLNN_ERR_INNER_TILING_ERROR);
    CHECK_RET(CheckShape(inputGates, hiddenGates, hx, inputBiasOptional, hiddenBiasOptional, hyOut, storageOut),
              ACLNN_ERR_INNER_TILING_ERROR);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnThnnFusedGruCellGetWorkspaceSize(const aclTensor* inputGates, const aclTensor* hiddenGates,
                                                  const aclTensor* hx, const aclTensor* inputBiasOptional,
                                                  const aclTensor* hiddenBiasOptional, aclTensor* hyOut, aclTensor* storageOut,
                                                  uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnThnnFusedGruCell, DFX_IN(inputGates, hiddenGates, hx, inputBiasOptional, hiddenBiasOptional),
                   DFX_OUT(hyOut, storageOut));

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto ret = CheckParams(inputGates, hiddenGates, hx, inputBiasOptional, hiddenBiasOptional, hyOut, storageOut, executor);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 空Tensor处理：B == 0 或 H == 0 时直接返回空输出，不下发kernel
    if (inputGates->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 转连续：可选 bias 为空指针时保持 nullptr（缺省 ≡ 全零）
    auto inputGatesContiguous = Contiguous(inputGates, uniqueExecutor.get());
    CHECK_RET(inputGatesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto hiddenGatesContiguous = Contiguous(hiddenGates, uniqueExecutor.get());
    CHECK_RET(hiddenGatesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto hxContiguous = Contiguous(hx, uniqueExecutor.get());
    CHECK_RET(hxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* inputBiasOptionalContiguous = nullptr;
    if (inputBiasOptional != nullptr) {
        inputBiasOptionalContiguous = Contiguous(inputBiasOptional, uniqueExecutor.get());
        CHECK_RET(inputBiasOptionalContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    const aclTensor* hiddenBiasOptionalContiguous = nullptr;
    if (hiddenBiasOptional != nullptr) {
        hiddenBiasOptionalContiguous = Contiguous(hiddenBiasOptional, uniqueExecutor.get());
        CHECK_RET(hiddenBiasOptionalContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 调用l0算子ThnnFusedGruCell进行计算，L0 内部分配连续输出
    auto outputs = ThnnFusedGruCell(inputGatesContiguous, hiddenGatesContiguous, hxContiguous, inputBiasOptionalContiguous,
                                    hiddenBiasOptionalContiguous, uniqueExecutor.get());
    CHECK_RET(outputs[0] != nullptr && outputs[1] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 结果按用户布局拷回，hyOut / storageOut 支持非连续
    CHECK_RET(ViewCopy(outputs[0], hyOut, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(ViewCopy(outputs[1], storageOut, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnThnnFusedGruCell(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnThnnFusedGruCell);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
