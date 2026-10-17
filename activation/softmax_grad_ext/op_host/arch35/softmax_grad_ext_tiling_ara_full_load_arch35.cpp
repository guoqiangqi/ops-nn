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
 * \file softmax_grad_ext_tiling_ara_full_load_arch35.cpp
 * \brief ara 全载模板：参照 softmax_grad arch35 的 SoftmaxGradARATiling 移植（A1~A10 适配）
 */

#include "softmax_grad_ext_tiling.h"

using namespace ge;

namespace optiling {
bool SoftmaxGradExtTilingARA::IsCapable()
{
    // a0_为1的场景走AR模板
    OP_TILING_CHECK(a0_ == DIM_NUM_ONE,
                    OP_LOGI(context_->GetNodeName(),
                            "ARA full load template is not capable. merged shape is (%ld, %ld, %ld).", a1_, r_, a0_),
                    return false);
    return true;
}

ge::graphStatus SoftmaxGradExtTilingARA::DoOpTiling()
{
    int64_t a0TileBase = xDtype_ == ge::DT_FLOAT ? vlFp32_ : vlFp16_;

    int64_t a0FactorMax = Ops::Base::CeilDiv(a0_, a0TileBase);
    int64_t totalTilesMax = a1_ * a0FactorMax;
    int64_t numBlocks = static_cast<int64_t>(aicoreParams_.numBlocks);

    int64_t a0Inner;
    int64_t tileA0Len;
    int64_t a0Outer;
    int64_t tileA0Tail;
    int64_t a1Inner;
    int64_t a1Outer;
    int64_t a1Tail;
    int64_t totalTiles;
    int64_t tilesPerCore;
    bool isSplitR = false;

    // R轴切核判定（优先于legacy capability检查：split用rInner计量UB，可救活大r的full-load场景）。
    // tile数填不满核且r>1时，R轴也切到多核，两阶段核复用（kernel侧经GM workspace归并部分和）。
    if (totalTilesMax < numBlocks && r_ > CONST_ONE) {
        int64_t rOuter = Ops::Base::CeilDiv(numBlocks, totalTilesMax);
        rOuter = rOuter < r_ ? rOuter : r_;
        int64_t rInner = Ops::Base::CeilDiv(r_, rOuter);
        // rebalance必做：保证rTail = r_ - rInner * (rOuter - 1) ∈ [1, rInner]
        rOuter = Ops::Base::CeilDiv(r_, rInner);
        int64_t rTail = r_ - rInner * (rOuter - 1);

        // factor0按列单位（a0TileBase）计量：3个in-queue+y-queue（DOUBLE_BUFFER）+xSum+partialQueue（rOuter行）
        int64_t splitFactor0 = rInner * DOUBLE_BUFFER * (FLOAT32_BYTES + xDtypeSize_ * CONST_THREE) + FLOAT32_BYTES +
                               FLOAT32_BYTES * rOuter;
        int64_t splitFactorMax = aicoreParams_.ubSize / a0TileBase / splitFactor0;
        if (splitFactorMax >= CONST_ONE) {
            // 最细flatten：a0Inner=1、a1Inner=1，tile数取最大，R轴切核填满核
            a0Inner = CONST_ONE;
            tileA0Len = a0TileBase;
            a0Outer = a0FactorMax;
            tileA0Tail = a0_ - tileA0Len * (a0Outer - 1);
            a1Inner = CONST_ONE;
            a1Outer = a1_;
            a1Tail = CONST_ONE;
            totalTiles = totalTilesMax;

            isSplitR = true;
            rOuter_ = rOuter;
            rInner_ = rInner;
            rTail_ = rTail;
            int64_t totalTasks = totalTiles * rOuter;
            usedCoreNums_ = totalTasks < numBlocks ? totalTasks : numBlocks;
            tilesPerCore = Ops::Base::CeilDiv(totalTasks, usedCoreNums_);
            // workspace布局：[tileIdx][rIdx][tileA0Len个float]，行连续且tileA0Len*4为32B倍数
            workspaceSize_ = static_cast<uint64_t>(totalTiles) * static_cast<uint64_t>(rOuter) *
                             static_cast<uint64_t>(tileA0Len) * static_cast<uint64_t>(FLOAT32_BYTES);
        }
        // splitFactorMax < 1：不走split，落回legacy流程（大概率legacy也不capable → 落recompute模板）
    }

    if (!isSplitR) {
        int64_t factor0 = r_ * DOUBLE_BUFFER * (FLOAT32_BYTES + xDtypeSize_ * CONST_THREE);

        int64_t factorMax = aicoreParams_.ubSize / a0TileBase / (factor0 + FLOAT32_BYTES);

        OP_TILING_CHECK(
            factorMax <= 0,
            OP_LOGI(context_->GetNodeName(),
                    "ARA full load template is not capable. merged shape is (%ld, %ld, %ld), ub size: %ldB, "
                    "tileBase: %ld, ub factor: %ld.",
                    a1_, r_, a0_, aicoreParams_.ubSize, a0TileBase, factorMax),
            return ge::GRAPH_PARAM_INVALID);

        // 非dav：greedy逻辑（不切r轴，先切a0，再切a1）
        a0Inner = factorMax < a0FactorMax ? factorMax : a0FactorMax;
        tileA0Len = a0Inner * a0TileBase;
        a0Outer = Ops::Base::CeilDiv(a0_, tileA0Len);
        tileA0Tail = a0_ - tileA0Len * (a0Outer - 1);

        int64_t a1FactorMax = (aicoreParams_.ubSize - tileA0Len * FLOAT32_BYTES) / (tileA0Len * factor0);
        a1Inner = a1_ < a1FactorMax ? a1_ : a1FactorMax;
        a1Outer = Ops::Base::CeilDiv(a1_, a1Inner);
        a1Tail = a1_ - a1Inner * (a1Outer - 1);
        totalTiles = a1Outer * a0Outer;

        // flatten条件从isDav920x_扩展为isDav920x_ || greedy填不满核：非dav填不满核时也flatten（缩a0
        // tile换多核），填得满核的非dav场景保持greedy原样（与现状完全一致）
        if (isDav920x_ || totalTiles < numBlocks) {
            // target-soc: flatten paradigm — actively shrink a0 tile to fill more cores (refer to the
            // softmax_v2 ar_small_r tiling flatten paradigm). Treat a1*a0FactorMax as the finest-grained
            // tile count and derive per-core tile via CeilDiv(totalTilesMax, numBlocks).
            int64_t a0InnerMax = Ops::Base::CeilDiv(totalTilesMax, numBlocks);
            a0Inner = a0InnerMax < factorMax ? a0InnerMax : factorMax;
            a0Inner = a0Inner < a0FactorMax ? a0Inner : a0FactorMax;
            tileA0Len = a0Inner * a0TileBase;
            a0Outer = Ops::Base::CeilDiv(a0_, tileA0Len);
            tileA0Tail = a0_ - tileA0Len * (a0Outer - 1);

            // a1: keep a1Inner=1 to preserve full a1 parallelism (aligned with softmax_v2 side).
            a1Inner = 1;
            a1Outer = a1_;
            a1Tail = a1Inner;
            totalTiles = a1Outer * a0Outer;
        }

        // 然后分核
        tilesPerCore = Ops::Base::CeilDiv(totalTiles, numBlocks);
        usedCoreNums_ = Ops::Base::CeilDiv(totalTiles, tilesPerCore);

        // legacy路径：不切R轴，workspace为0（行为与改造前一致）
        rOuter_ = CONST_ONE;
        rInner_ = r_;
        rTail_ = r_;
        workspaceSize_ = MINIMAL_WORKSPACE;
    }

    tilingData_.set_totalTiles(totalTiles);
    tilingData_.set_tilesPerCore(tilesPerCore);
    tilingData_.set_totalRLen(r_);
    tilingData_.set_totalA0Len(a0_);
    tilingData_.set_tileA0Outer(a0Outer);
    tilingData_.set_tileA0Len(tileA0Len);
    tilingData_.set_tileA0Tail(tileA0Tail);
    tilingData_.set_a1Outer(a1Outer);
    tilingData_.set_a1Inner(a1Inner);
    tilingData_.set_a1Tail(a1Tail);
    tilingData_.set_x2IsScalar(isX2Scalar_ ? 1L : 0L);
    tilingData_.set_usedCoreNums(usedCoreNums_);
    tilingData_.set_rOuter(rOuter_);
    tilingData_.set_rInner(rInner_);
    tilingData_.set_rTail(rTail_);

    OP_LOGI(context_->GetNodeName(),
            "Do tiling success, tileA0Len: %ld, a0Outer: %ld, tileA0Tail: %ld, a1Outer: %ld, a1Inner: %ld, a1Tail: "
            "%ld, totalTiles: %ld, tilesPerCore: %ld, usedCoreNums_:%ld, rOuter: %ld, rInner: %ld, rTail: %ld, "
            "workspaceSize: %lu",
            tileA0Len, a0Outer, tileA0Tail, a1Outer, a1Inner, a1Tail, totalTiles, tilesPerCore, usedCoreNums_, rOuter_,
            rInner_, rTail_, workspaceSize_);

    return ge::GRAPH_SUCCESS;
}

uint64_t SoftmaxGradExtTilingARA::GetTilingKey() const { return TILINGKEY_ARA; }

ge::graphStatus SoftmaxGradExtTilingARA::PostTiling()
{
    context_->SetBlockDim(usedCoreNums_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workspaceSize_;
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(SoftmaxGradExt, SoftmaxGradExtTilingARA, TEMPLATE_ARA_FULL_LOAD_PRIORITY);
} // namespace optiling
