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
 * \file batch_norm_tiling_empty_arch35.cpp
 * \brief BatchNorm 空进空模板 tiling: x 任一维为 0 时接管(注册优先级 5000, 最高)。
 *        x 为空时输入数据无意义, 仅 (a_,) 的 batch_mean/batch_variance/reserve_space_1/
 *        reserve_space_2 输出非空(a_ > 0 时), 由 kernel 空模板 duplicate NaN(正向固定值);
 *        y 为空不写; reserve_space_3 为 TF 兼容占位输出({1}), 与其它 kernel 保持一致不写;
 *        a_ == 0 时无非空输出, kernel 不搬数据, 仅保证 blockDim 合法。
 */

#include "batch_norm_tiling.h"

#include <algorithm>

#include "op_host/tiling_templates_registry.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace optiling {
namespace {
constexpr int64_t SINGLE_CORE_MIN_BYTES = 32 * 1024;
constexpr int64_t FP32_BYTES = 4;
} // namespace

ge::graphStatus BatchNormEmptyTiling::GetShapeAttrsInfo()
{
    OP_CHECK_IF(GetAttrsAndCheckValid() != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "Get attrs failed"),
                return ge::GRAPH_FAILED);

    auto xShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    auto xStorageShape = Ops::NN::OpTiling::EnsureNotScalar(xShape->GetStorageShape());
    auto yShape = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShape);
    auto yStorageShape = Ops::NN::OpTiling::EnsureNotScalar(yShape->GetStorageShape());

    auto xDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    xFormat_ = xDesc->GetFormat().GetStorageFormat();
    if (xFormat_ != FORMAT_NCHW && xFormat_ != FORMAT_NHWC && xFormat_ != FORMAT_NCDHW && xFormat_ != FORMAT_NDHWC &&
        xFormat_ != FORMAT_ND) {
        OP_LOGE(context_->GetNodeName(), "Not supported format of x.");
        return ge::GRAPH_FAILED;
    }

    // 维数/格式约束与 x/y 逐维一致性同基类 GetXYShapesAndCheckValid, 但维度为 0 放行(负数仍非法)
    int64_t xShapeSize = xStorageShape.GetDimNum();
    bool validShapeSize = (xShapeSize == static_cast<int64_t>(yStorageShape.GetDimNum())) &&
                          ((xFormat_ == FORMAT_NHWC && xShapeSize == 4) ||
                           ((xFormat_ == FORMAT_NCDHW || xFormat_ == FORMAT_NDHWC) && xShapeSize == 5) ||
                           (xFormat_ == FORMAT_ND && xShapeSize >= 2) ||
                           (xFormat_ == FORMAT_NCHW && xShapeSize >= 2));
    if (!validShapeSize) {
        OP_LOGE(context_->GetNodeName(), "Not supported shape info.");
        return ge::GRAPH_FAILED;
    }
    for (int64_t i = 0; i < xShapeSize; i++) {
        if (xStorageShape.GetDim(i) != yStorageShape.GetDim(i) || xStorageShape.GetDim(i) < 0) {
            OP_LOGE(context_->GetNodeName(),
                    "x and y should have the same shape and each dimension should not be negative.");
            return ge::GRAPH_FAILED;
        }
    }

    // 合轴 R1-A-R0(允许维度为 0; NCHW/ND 的除法在 r1_/a_ 为 0 时短路)
    if (xFormat_ == FORMAT_NCHW || xFormat_ == FORMAT_ND) {
        r1_ = xStorageShape.GetDim(0);
        a_ = xStorageShape.GetDim(1);
        r0_ = (r1_ == 0 || a_ == 0) ? 0 : xStorageShape.GetShapeSize() / r1_ / a_;
    } else if (xFormat_ == FORMAT_NCDHW) {
        r1_ = xStorageShape.GetDim(0);
        a_ = xStorageShape.GetDim(1);
        r0_ = xStorageShape.GetDim(2) * xStorageShape.GetDim(3) * xStorageShape.GetDim(4);
    } else if (xFormat_ == FORMAT_NHWC) {
        r1_ = xStorageShape.GetDim(0) * xStorageShape.GetDim(1) * xStorageShape.GetDim(2);
        a_ = xStorageShape.GetDim(3);
        r0_ = 1;
    } else { // FORMAT_NDHWC
        r1_ = xStorageShape.GetDim(0) * xStorageShape.GetDim(1) * xStorageShape.GetDim(2) * xStorageShape.GetDim(3);
        a_ = xStorageShape.GetDim(4);
        r0_ = 1;
    }

    // 非空 shape 让位给其他模板
    if (r1_ * a_ * r0_ != 0) {
        return ge::GRAPH_PARAM_INVALID;
    }

    // (a_,) 输入输出与 dtype 校验复用基类
    OP_CHECK_IF(CheckSmallShapesValid(a_) != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "Check small shapes failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetDtypesAndCheckValid() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "Check dtypes failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool BatchNormEmptyTiling::IsCapable()
{
    return r1_ * a_ * r0_ == 0;
}

ge::graphStatus BatchNormEmptyTiling::DoOpTiling()
{
    // 非空输出仅 (a_,) 的一维 fp32 统计量, 按 fp32 估算多核切分
    int64_t blockNum = 1;
    if (a_ > 0) {
        blockNum = (a_ * FP32_BYTES + SINGLE_CORE_MIN_BYTES - 1) / SINGLE_CORE_MIN_BYTES;
        blockNum = std::min(blockNum, static_cast<int64_t>(aicoreParams_.blockDim));
        if (blockNum < 1) {
            blockNum = 1;
        }
    }
    int64_t rowsPerCore = (a_ + blockNum - 1) / blockNum;
    int64_t rowsPerTailCore = a_ - (blockNum - 1) * rowsPerCore;
    int64_t perLoopMax = static_cast<int64_t>(aicoreParams_.ubSize) / FP32_BYTES;
    int64_t chunk = std::min(perLoopMax, rowsPerCore);
    int64_t elemsPerBlock = static_cast<int64_t>(blockSize_) / FP32_BYTES;
    int64_t rowsPerLoop = chunk / elemsPerBlock * elemsPerBlock;
    if (rowsPerLoop < 1) {
        rowsPerLoop = rowsPerCore;
    }
    // a_ == 0 时保底 1, 保证 kernel 侧按 rowsPerLoop 切循环时除法安全
    if (rowsPerLoop < 1) {
        rowsPerLoop = 1;
    }

    td_.set_usedCoreNum(blockNum);
    td_.set_rowsPerCore(rowsPerCore);
    td_.set_rowsPerTailCore(rowsPerTailCore);
    td_.set_tailCoreStartIndex(blockNum - 1);
    td_.set_rowsPerLoop(rowsPerLoop);
    blockNum_ = blockNum;
    return ge::GRAPH_SUCCESS;
}

uint64_t BatchNormEmptyTiling::GetTilingKey() const
{
    return TILINGKEY_EMPTY_REGBASE;
}

ge::graphStatus BatchNormEmptyTiling::PostTiling()
{
    // a_ == 0 时空进空出, 核内无数据搬运, 仍需保证 blockDim >= 1
    int64_t blockNum = blockNum_ > 0 ? blockNum_ : 1;
    context_->SetBlockDim(blockNum);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workspaceSize_;
    auto rawTilingData = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawTilingData);
    OP_CHECK_IF(td_.GetDataSize() > rawTilingData->GetCapacity(),
                OP_LOGE(context_->GetNodeName(), "tiling data size %zu is larger than capacity %zu",
                        td_.GetDataSize(), rawTilingData->GetCapacity()),
                return ge::GRAPH_FAILED);
    td_.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(td_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(BatchNorm, BatchNormEmptyTiling, 5000);
} // namespace optiling
