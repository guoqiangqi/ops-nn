/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_norm_grad_tiling_empty.cpp
 * \brief BatchNormGrad 空进空模板 tiling: dy/x 任一维为 0 时接管(注册优先级 1000, 最高,
 *        早于 2000/2100 的 split-core 模板, 避免其基类校验对 0 维硬失败中止整个 tiling 流程)。
 *        dy 为空时输入数据无意义, 仅 (aDim,) 的 scale_backprop/offset_backprop 输出非空
 *        (aDim > 0 时), 由 kernel 空模板 duplicate 0(反向固定值, 空批次规约和);
 *        dx/reserve_space_4/5 为空不写; aDim == 0 时无非空输出, kernel 不搬数据,
 *        仅保证 blockDim 合法。
 */

#include "batch_norm_grad_tiling.h"

#include <algorithm>

#include "op_host/tiling_templates_registry.h"
#include "register/op_impl_registry.h"

using namespace AscendC;

namespace optiling {
namespace {
constexpr int64_t SINGLE_CORE_MIN_BYTES = 32 * 1024;
constexpr int64_t FP32_BYTES = 4;
} // namespace

ge::graphStatus BatchNormGradEmptyTiling::GetShapeAttrsInfo()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    // dy/x/dx 维数与格式一致性校验同基类 CheckBigShapesValid, 但维度为 0 放行
    // (基类 CheckBigShapesValid 尾部含 dim<=0 拒绝且负责设置 dyFormat, 不能直接复用)
    auto dyDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dyDesc);
    dyFormat = dyDesc->GetFormat().GetStorageFormat();
    auto xDesc = context_->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    auto xFormat = xDesc->GetFormat().GetStorageFormat();
    auto dxDesc = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dxDesc);
    auto dxFormat = dxDesc->GetFormat().GetStorageFormat();

    auto dyShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dyShape);
    auto dyStorageShape = EnsureNotScalar(dyShape->GetStorageShape());
    auto xShape = context_->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    auto xStorageShape = EnsureNotScalar(xShape->GetStorageShape());
    auto dxShape = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dxShape);
    auto dxStorageShape = EnsureNotScalar(dxShape->GetStorageShape());

    int64_t dyDimNum = dyStorageShape.GetDimNum();
    if (dyDimNum != static_cast<int64_t>(xStorageShape.GetDimNum()) ||
        dyDimNum != static_cast<int64_t>(dxStorageShape.GetDimNum())) {
        OP_LOGE(context_->GetNodeName(), "The shape dims of y_backprop, x and x_backprop must be the same.");
        return ge::GRAPH_FAILED;
    }
    if (dyFormat != xFormat || dyFormat != dxFormat) {
        OP_LOGE(context_->GetNodeName(), "The formats of y_backprop, x and x_backprop must be the same.");
        return ge::GRAPH_FAILED;
    }
    if ((dyFormat == ge::FORMAT_NCHW || dyFormat == ge::FORMAT_NHWC) && dyDimNum != 4) {
        OP_LOGE(context_->GetNodeName(), "The shape dim of y_backprop must be 4 when the format is NCHW or NHWC.");
        return ge::GRAPH_FAILED;
    }
    if ((dyFormat == ge::FORMAT_NCDHW || dyFormat == ge::FORMAT_NDHWC) && dyDimNum != 5) {
        OP_LOGE(context_->GetNodeName(), "The shape dim of y_backprop must be 5 when the format is NCDHW or NDHWC.");
        return ge::GRAPH_FAILED;
    }

    // 逐维 dy/x/dx 一致: 维度为 0 放行(空进), 负数非法
    for (int64_t i = 0; i < dyDimNum; i++) {
        if (dyStorageShape.GetDim(i) != xStorageShape.GetDim(i) || dxStorageShape.GetDim(i) != dyStorageShape.GetDim(i) ||
            dyStorageShape.GetDim(i) < 0) {
            OP_LOGE(context_->GetNodeName(),
                    "The dims of y_backprop, x and x_backprop should be same and not negative.");
            return ge::GRAPH_FAILED;
        }
    }

    // 合轴 R1-A-R0(允许维度为 0)
    if (dyFormat == ge::FORMAT_NCHW) {
        r1Dim = dyStorageShape.GetDim(0);
        aDim = dyStorageShape.GetDim(1);
        r0Dim = dyStorageShape.GetDim(2) * dyStorageShape.GetDim(3);
    } else if (dyFormat == ge::FORMAT_NCDHW) {
        r1Dim = dyStorageShape.GetDim(0);
        aDim = dyStorageShape.GetDim(1);
        r0Dim = dyStorageShape.GetDim(2) * dyStorageShape.GetDim(3) * dyStorageShape.GetDim(4);
    } else if (dyFormat == ge::FORMAT_NHWC) {
        r1Dim = dyStorageShape.GetDim(0) * dyStorageShape.GetDim(1) * dyStorageShape.GetDim(2);
        aDim = dyStorageShape.GetDim(3);
        r0Dim = 1;
    } else if (dyFormat == ge::FORMAT_NDHWC) {
        r1Dim = dyStorageShape.GetDim(0) * dyStorageShape.GetDim(1) * dyStorageShape.GetDim(2) *
                dyStorageShape.GetDim(3);
        aDim = dyStorageShape.GetDim(4);
        r0Dim = 1;
    } else {
        OP_LOGE(context_->GetNodeName(), "Not supported format of y_backprop.");
        return ge::GRAPH_FAILED;
    }

    // 非空 shape 让位给其他模板
    if (r1Dim * aDim * r0Dim != 0) {
        return ge::GRAPH_PARAM_INVALID;
    }

    // dtype 与 (aDim,) 小 shape 校验复用基类
    OP_CHECK_IF(CheckInputDtypeValid() != ge::GRAPH_SUCCESS, OP_LOGE(context_, "Input dtypes are invalid."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckSmallShapesValid() != ge::GRAPH_SUCCESS, OP_LOGE(context_, "Input small shapes are invalid."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool BatchNormGradEmptyTiling::IsCapable()
{
    return r1Dim * aDim * r0Dim == 0;
}

ge::graphStatus BatchNormGradEmptyTiling::DoOpTiling()
{
    // 非空输出仅 (aDim,) 的一维 fp32 梯度, 按 fp32 估算多核切分
    int64_t blockNum = 1;
    if (aDim > 0) {
        blockNum = (aDim * FP32_BYTES + SINGLE_CORE_MIN_BYTES - 1) / SINGLE_CORE_MIN_BYTES;
        blockNum = std::min(blockNum, static_cast<int64_t>(coreNum));
        if (blockNum < 1) {
            blockNum = 1;
        }
    }
    int64_t rowsPerCore = (aDim + blockNum - 1) / blockNum;
    int64_t rowsPerTailCore = aDim - (blockNum - 1) * rowsPerCore;
    int64_t perLoopMax = static_cast<int64_t>(ubSize) / FP32_BYTES;
    int64_t chunk = std::min(perLoopMax, rowsPerCore);
    int64_t elemsPerBlock = static_cast<int64_t>(blockSize) / FP32_BYTES;
    int64_t rowsPerLoop = chunk / elemsPerBlock * elemsPerBlock;
    if (rowsPerLoop < 1) {
        rowsPerLoop = rowsPerCore;
    }
    // aDim == 0 时保底 1, 保证 kernel 侧按 rowsPerLoop 切循环时除法安全
    if (rowsPerLoop < 1) {
        rowsPerLoop = 1;
    }

    tilingData.baseTilingData.set_r1Dim(r1Dim);
    tilingData.baseTilingData.set_aDim(aDim);
    tilingData.baseTilingData.set_r0Dim(r0Dim);
    tilingData.set_usedCoreNum(blockNum);
    tilingData.set_rowsPerCore(rowsPerCore);
    tilingData.set_rowsPerTailCore(rowsPerTailCore);
    tilingData.set_tailCoreStartIndex(blockNum - 1);
    tilingData.set_rowsPerLoop(rowsPerLoop);
    blockNum_ = blockNum;
    return ge::GRAPH_SUCCESS;
}

uint64_t BatchNormGradEmptyTiling::GetTilingKey() const
{
    return BNG_EMPTY_TILING_KEY;
}

ge::graphStatus BatchNormGradEmptyTiling::GetWorkspaceSize()
{
    // 空模板 kernel 不使用 workspace
    workspaceSize_ = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchNormGradEmptyTiling::PostTiling()
{
    // aDim == 0 时空进空出, 核内无数据搬运, 仍需保证 blockDim >= 1
    int64_t blockNum = blockNum_ > 0 ? blockNum_ : 1;
    context_->SetBlockDim(blockNum);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workspaceSize_;
    auto rawTilingData = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawTilingData);
    OP_CHECK_IF(tilingData.GetDataSize() > rawTilingData->GetCapacity(),
                OP_LOGE(context_->GetNodeName(), "tiling data size %zu is larger than capacity %zu",
                        tilingData.GetDataSize(), rawTilingData->GetCapacity()),
                return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(BatchNormGrad, BatchNormGradEmptyTiling, 1000);
} // namespace optiling
