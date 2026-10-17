/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file softmax_grad_ext_tiling_ara_recompute_arch35.cpp
 * \brief ara 重计算模板：参照 softmax_grad arch35 的 SoftmaxGradARARecomputeTiling 移植（A1~A10 适配）
 */

#include "softmax_grad_ext_tiling.h"

using namespace ge;

namespace optiling {

constexpr int64_t DEFAULT_BIN_ADD_R_FACTOR = 128;

bool SoftmaxGradExtARARecomputeTiling::IsCapable()
{
    // a0_为1的场景走AR模板
    OP_TILING_CHECK(a0_ == DIM_NUM_ONE,
                    OP_LOGI(context_->GetNodeName(),
                            "ARA recompute template is not capable. merged shape is (%ld, %ld, %ld).", a1_, r_, a0_),
                    return false);
    return true;
}

int64_t SoftmaxGradExtARARecomputeTiling::GetCacheID(const int64_t idx)
{
    return __builtin_popcountll(idx ^ (idx + CONST_ONE)) - CONST_ONE;
}

ge::graphStatus SoftmaxGradExtARARecomputeTiling::ComputeBinaryAddParams(int64_t rLen)
{
    binAddRFactor_ = DEFAULT_BIN_ADD_R_FACTOR;
    binAddRLoop_ = rLen / binAddRFactor_;
    binAddRTotalLoop_ = Ops::Base::CeilDiv(rLen, binAddRFactor_);
    binAddRTail_ = rLen - (binAddRTotalLoop_ - 1) * binAddRFactor_;
    // 计算最接近binAddRTotalLoop_的2^k
    binAddBasicBlockLoop_ = binAddRTotalLoop_ > 1 ?
                                (1L << (ULONG_BIT_LEN - 1 - __builtin_clzl(binAddRTotalLoop_ - 1))) :
                                0;
    mainFoldCount_ = binAddRLoop_ - binAddBasicBlockLoop_;
    if (binAddBasicBlockLoop_ == 0) {
        binAddCacheBufferCount_ = 1;
        binAddResultCacheID_ = 0;
    } else {
        binAddCacheBufferCount_ = ULONG_BIT_LEN - __builtin_clzl(binAddBasicBlockLoop_);
        binAddResultCacheID_ = GetCacheID(binAddBasicBlockLoop_ - 1);
    }

    OP_LOGI(context_->GetNodeName(),
            "Binary add rFactor: %ld, rLoop: %ld, binAddRTotalLoop_: %ld, rTail: %ld, basicBlockLoop: %ld, "
            "mainFoldCount:%ld,cacheBufferCount: "
            "%ld, resultCacheId:%ld ",
            binAddRFactor_, binAddRLoop_, binAddRTotalLoop_, binAddRTail_, binAddBasicBlockLoop_, mainFoldCount_,
            binAddCacheBufferCount_, binAddResultCacheID_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SoftmaxGradExtARARecomputeTiling::DoOpTiling()
{
    OP_TILING_CHECK(
        ComputeBinaryAddParams(r_) != ge::GRAPH_SUCCESS,
        OP_LOGI(context_->GetNodeName(), "ARA recompute template is not capable, compute binary add tiling not ok."),
        return ge::GRAPH_PARAM_INVALID);

    a0TileBase_ = xDtype_ == ge::DT_FLOAT ? blockSize_ / FLOAT32_BYTES : blockSize_ / FLOAT16_BYTES;

    int64_t numBlocks = static_cast<int64_t>(aicoreParams_.numBlocks);

    int64_t factorMax = aicoreParams_.ubSize / a0TileBase_ /
                        (binAddRFactor_ * DOUBLE_BUFFER * (FLOAT32_BYTES + xDtypeSize_ * CONST_THREE) +
                         FLOAT32_BYTES * binAddCacheBufferCount_ + FLOAT32_BYTES);

    OP_TILING_CHECK(factorMax <= 0,
                    OP_LOGI(context_->GetNodeName(),
                            "ARA recompute template is not capable. merged shape is (%ld, %ld, %ld), ub size: %ldB, "
                            "tileBase: %ld, ub factor: %ld.",
                            a1_, r_, a0_, aicoreParams_.ubSize, a0TileBase_, factorMax),
                    return ge::GRAPH_PARAM_INVALID);

    // 尽量占多核
    int64_t a0FactorMax = Ops::Base::CeilDiv(a0_, a0TileBase_);
    int64_t totalTilesMax = a1_ * a0FactorMax;
    int64_t a0InnerMax = Ops::Base::CeilDiv(totalTilesMax, numBlocks);
    int64_t a0Inner = a0InnerMax < factorMax ? a0InnerMax : factorMax;
    a0Inner = a0Inner < a0FactorMax ? a0Inner : a0FactorMax;

    tileA0Len_ = a0Inner * a0TileBase_;
    a0Outer_ = Ops::Base::CeilDiv(a0_, tileA0Len_);
    tileA0Tail_ = a0_ - tileA0Len_ * (a0Outer_ - 1);

    // 不切R轴
    totalTiles_ = a1_ * a0Outer_;
    tilesPerCore_ = Ops::Base::CeilDiv(totalTiles_, numBlocks);
    usedCoreNums_ = Ops::Base::CeilDiv(totalTiles_, tilesPerCore_);

    // legacy路径：不切R轴，workspace为0（行为与改造前一致）
    rOuter_ = CONST_ONE;
    rInner_ = r_;
    rTail_ = r_;
    workspaceSize_ = MINIMAL_WORKSPACE;

    // R轴切核：tile数填不满核且r>1时，R轴也切到多核，两阶段核复用（kernel侧经GM workspace归并部分和）。
    // totalTiles_已是最细a0/a1 flatten（underfill时a0InnerMax=1），二分累加参数按rInner切片化后
    // kernel的CalcReduceSum与阶段2分块循环无需改结构（全部切片内相对偏移）。
    if (totalTiles_ < numBlocks && r_ > CONST_ONE) {
        int64_t rOuter = Ops::Base::CeilDiv(numBlocks, totalTiles_);
        rOuter = rOuter < r_ ? rOuter : r_;
        int64_t rInner = Ops::Base::CeilDiv(r_, rOuter);
        // rebalance必做：保证rTail = r_ - rInner * (rOuter - 1) ∈ [1, rInner]
        rOuter = Ops::Base::CeilDiv(r_, rInner);
        int64_t rTail = r_ - rInner * (rOuter - 1);

        ComputeBinaryAddParams(rInner);

        // factor0按列单位（a0TileBase_）计量：既有分母 + partialQueue（rOuter行float）
        int64_t splitFactor0 = binAddRFactor_ * DOUBLE_BUFFER * (FLOAT32_BYTES + xDtypeSize_ * CONST_THREE) +
                               FLOAT32_BYTES * binAddCacheBufferCount_ + FLOAT32_BYTES + FLOAT32_BYTES * rOuter;
        int64_t splitFactorMax = aicoreParams_.ubSize / a0TileBase_ / splitFactor0;
        // UB安全的精确条件：tileA0Len_ * splitFactor0 ≤ ubSize ⟺ a0Inner ≤ splitFactorMax（floor除法
        // 性质）。a0Inner来自legacy factorMax，split场景下可能>1；未来numBlocks更大的SoC上rOuter项
        // 可能压低splitFactorMax跨过floor边界，须按a0Inner精确校验，失败落入下方legacy回退分支
        if (splitFactorMax >= a0Inner) {
            rOuter_ = rOuter;
            rInner_ = rInner;
            rTail_ = rTail;
            int64_t totalTasks = totalTiles_ * rOuter;
            usedCoreNums_ = totalTasks < numBlocks ? totalTasks : numBlocks;
            tilesPerCore_ = Ops::Base::CeilDiv(totalTasks, usedCoreNums_);
            // workspace布局：[tileIdx][rIdx][tileA0Len_个float]，行连续且tileA0Len_*4为32B倍数
            workspaceSize_ = static_cast<uint64_t>(totalTiles_) * static_cast<uint64_t>(rOuter) *
                             static_cast<uint64_t>(tileA0Len_) * static_cast<uint64_t>(FLOAT32_BYTES);
        } else {
            // 保险回退：recompute总能capable，此处保底恢复legacy二分参数与单核串行R
            OP_TILING_CHECK(ComputeBinaryAddParams(r_) != ge::GRAPH_SUCCESS,
                            OP_LOGI(context_->GetNodeName(),
                                    "ARA recompute template is not capable, fallback binary add tiling not ok."),
                            return ge::GRAPH_PARAM_INVALID);
            rOuter_ = CONST_ONE;
            rInner_ = r_;
            rTail_ = r_;
            workspaceSize_ = MINIMAL_WORKSPACE;
        }
    }

    tilingData_.set_totalTiles(totalTiles_);
    tilingData_.set_tilesPerCore(tilesPerCore_);
    tilingData_.set_usedCoreNums(usedCoreNums_);
    tilingData_.set_totalRLen(r_);
    tilingData_.set_totalA0Len(a0_);
    tilingData_.set_tileA0Outer(a0Outer_);
    tilingData_.set_tileA0Len(tileA0Len_);
    tilingData_.set_tileA0Tail(tileA0Tail_);

    // binary add（split成功时为rInner切片版本）
    tilingData_.set_binAddRFactor(binAddRFactor_);
    tilingData_.set_binAddRLoop(binAddRLoop_);
    tilingData_.set_binAddRTotalLoop(binAddRTotalLoop_);
    tilingData_.set_binAddRTail(binAddRTail_);
    tilingData_.set_binAddBasicBlockLoop(binAddBasicBlockLoop_);
    tilingData_.set_binAddMainFoldCount(mainFoldCount_);
    tilingData_.set_binAddCacheBufferCount(binAddCacheBufferCount_);
    tilingData_.set_binAddResultCacheID(binAddResultCacheID_);
    tilingData_.set_x2IsScalar(isX2Scalar_ ? 1L : 0L);
    tilingData_.set_rOuter(rOuter_);
    tilingData_.set_rInner(rInner_);
    tilingData_.set_rTail(rTail_);

    OP_LOGI(context_->GetNodeName(),
            "Do tiling success, tileA0Len: %ld, a0Outer_: %ld, tileA0Tail_: %ld, totalTiles_: %ld, tilesPerCore_: "
            "%ld, usedCoreNums_:%ld, rOuter: %ld, rInner: %ld, rTail: %ld, workspaceSize: %lu",
            tileA0Len_, a0Outer_, tileA0Tail_, totalTiles_, tilesPerCore_, usedCoreNums_, rOuter_, rInner_, rTail_,
            workspaceSize_);

    return ge::GRAPH_SUCCESS;
}

uint64_t SoftmaxGradExtARARecomputeTiling::GetTilingKey() const { return TILINGKEY_ARA_RECOMPUTE; }

ge::graphStatus SoftmaxGradExtARARecomputeTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNums_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workspaceSize_;
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(SoftmaxGradExt, SoftmaxGradExtARARecomputeTiling, TEMPLATE_ARA_RECOMPUTE_PRIORITY);
} // namespace optiling
