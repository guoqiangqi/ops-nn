/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// gru_block_cell_package/op_host/gru_block_cell_infershape.cpp
// =============================================================================
//
// ROLE: Shape inference for the GruBlockCell operator.
//   按 DESIGN.md §3.1 实现（GEIR 数值用例的输出 shape 契约来源）：
//     - r/u/c/h：shape = [x.dim(0), hPrev.dim(1)]（对齐 TF SetShapeFn，4 输出同形）；
//     - 布局校验前移（优于 TF 的 kernel 运行时校验）：shape 已知时校验七条——
//       x rank=2、hPrev rank=2 且 dim0(x)==dim0(hPrev)、wRu==[I+H,2H]、
//       wC==[I+H,H]、bRu/bC 为 rank1 (2H,)/(H,) 或 [1,2H]/[1,H] size-1 广播
//       视图（元素总数 2H/H，spec boundary「bRu 沿 batch 维广播 size-1 维」）；
//       违规返回 GRAPH_FAILED + 报错日志；
//     - 无 broadcast / DynamicShape 分支（输出不依赖输入值）；B/I/H 为 0 → 拒绝。
//   增补图模式参数校验（输出 shape 描述符校验语义，对齐 ACLNN 输出描述符校验）：
//     - 声明输出 shape 冲突拒绝：声明完全具体且 ≠ 推导 [B,H] → GRAPH_FAILED；
//       未声明（rank 0）/动态声明（含未知维）交由推导覆写。
//
// CONTENTS:
//   - InferShape4GruBlockCell() — shape inference function
//   - IMPL_OP_INFERSHAPE(GruBlockCell).InferShape(...) — registration macro
// =============================================================================

#include "register/op_impl_registry.h"             // IMPL_OP_INFERSHAPE macro
#include "op_common/log/log.h"                     // OP_LOGE, OP_CHECK_NULL_WITH_CONTEXT
#include "exe_graph/runtime/infer_shape_context.h" // InferShapeContext, gert::Shape

using namespace ge;

namespace ops {

namespace gru_infershape {

// 输入数量（DESIGN §2.1：x/hPrev/wRu/wC/bRu/bC，均 REQUIRED）
constexpr size_t INPUT_NUM = 6;
// 输出数量（r/u/c/h）
constexpr size_t OUTPUT_NUM = 4;

// 维度已知（≥0：-1/-2 为未知/任意占位，动态场景跳过值校验）
inline bool DimKnown(int64_t d) { return d >= 0; }

// 偏置元素总数（bRu/bC 各维均已知时有效；任一维未知返回 -1，交 Tiling 兜底）
inline int64_t TotalElems(const gert::Shape* s)
{
    int64_t total = 1;
    for (size_t d = 0; d < s->GetDimNum(); ++d) {
        const int64_t dim = s->GetDim(d);
        if (!DimKnown(dim)) {
            return -1;
        }
        total *= dim;
    }
    return total;
}

// 声明输出 shape 是否与推导 [B,H] 冲突（图模式参数校验）：
// 声明完全具体（rank≥1 且全维已知）且与 [B,H] 不一致 → 冲突；
// 未声明（rank 0）或含未知维（-1/-2，动态声明）不判，交由推导覆写。
inline bool DeclaredShapeConflict(const gert::Shape* declared, int64_t batchSize, int64_t hiddenSize)
{
    const size_t rank = declared->GetDimNum();
    if (rank == 0) {
        return false; // 未声明
    }
    for (size_t d = 0; d < rank; ++d) {
        if (!DimKnown(declared->GetDim(d))) {
            return false; // 含未知维，无法判定
        }
    }
    return rank != 2 || declared->GetDim(0) != batchSize || declared->GetDim(1) != hiddenSize;
}

} // namespace gru_infershape

// ---------------------------------------------------------------------------
// InferShape4GruBlockCell(context) — shape inference function
//
// DESIGN §3.1：r/u/c/h 恒为 [B, H] = [x.dim(0), hPrev.dim(1)]，4 输出同形；
// shape 已知时执行七条布局校验（与 TilingFunc §9.3 的 [V5] 段同源），违规拒绝。
//
// Parameters:
//   context — InferShapeContext providing access to input shapes and
//             allowing setting of output shapes
//
// Returns: ge::graphStatus — ge::GRAPH_SUCCESS on success
// ---------------------------------------------------------------------------
static ge::graphStatus InferShape4GruBlockCell(gert::InferShapeContext* context)
{
    using gru_infershape::INPUT_NUM;
    using gru_infershape::OUTPUT_NUM;

    const gert::Shape* shapes[INPUT_NUM] = {nullptr};
    for (size_t i = 0; i < INPUT_NUM; ++i) {
        shapes[i] = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, shapes[i]);
    }

    // ---- rank 校验（本算子 rank 恒 2/1，OpDef DynamicRankSupportFlag(false)）----
    for (size_t i = 0; i < 4; ++i) { // x/hPrev/wRu/wC rank=2
        if (shapes[i]->GetDimNum() != 2) {
            OP_LOGE(context->GetNodeName(), "rank mismatch: input[%zu] must be rank 2", i);
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t i = 4; i < INPUT_NUM; ++i) { // bRu/bC：rank1，或 rank2 且 dim0==1（size-1 广播视图）
        const size_t rank = shapes[i]->GetDimNum();
        if (rank != 1 && rank != 2) {
            OP_LOGE(context->GetNodeName(),
                    "rank mismatch: input[%zu] must be rank 1 (or rank 2 with dim0==1), cur rank %zu", i, rank);
            return ge::GRAPH_FAILED;
        }
        if (rank == 2) {
            const int64_t dim0 = shapes[i]->GetDim(0);
            if (gru_infershape::DimKnown(dim0) && dim0 != 1) {
                OP_LOGE(context->GetNodeName(),
                        "shape mismatch: input[%zu] rank-2 view must have dim0==1, cur dim0=%ld", i, dim0);
                return ge::GRAPH_FAILED;
            }
        }
    }

    const int64_t batchSize = shapes[0]->GetDim(0);  // x.dim(0)
    const int64_t inputSize = shapes[0]->GetDim(1);  // x.dim(1)
    const int64_t hiddenSize = shapes[1]->GetDim(1); // hPrev.dim(1)

    // ---- 空 tensor 拒绝（B/I/H ≥ 1，DESIGN §2.4/§3.1 边界）----
    if (gru_infershape::DimKnown(batchSize) && batchSize < 1) {
        OP_LOGE(context->GetNodeName(), "invalid dims: B must be >= 1, cur B=%ld", batchSize);
        return ge::GRAPH_FAILED;
    }
    if (gru_infershape::DimKnown(inputSize) && inputSize < 1) {
        OP_LOGE(context->GetNodeName(), "invalid dims: I must be >= 1, cur I=%ld", inputSize);
        return ge::GRAPH_FAILED;
    }
    if (gru_infershape::DimKnown(hiddenSize) && hiddenSize < 1) {
        OP_LOGE(context->GetNodeName(), "invalid dims: H must be >= 1, cur H=%ld", hiddenSize);
        return ge::GRAPH_FAILED;
    }

    // ---- 七条布局校验（§3.1；仅当涉 dims 已知时执行——动态 shape 交 Tiling 兜底）----
    const int64_t dim0H = shapes[1]->GetDim(0);
    if (gru_infershape::DimKnown(batchSize) && gru_infershape::DimKnown(dim0H) && dim0H != batchSize) {
        OP_LOGE(context->GetNodeName(), "shape mismatch: dim0(x)=%ld != dim0(hPrev)=%ld", batchSize, dim0H);
        return ge::GRAPH_FAILED;
    }
    if (gru_infershape::DimKnown(inputSize) && gru_infershape::DimKnown(hiddenSize)) {
        const int64_t kDim = inputSize + hiddenSize;
        // wRu == [I+H, 2H]
        if (shapes[2]->GetDim(0) != kDim || shapes[2]->GetDim(1) != 2 * hiddenSize) {
            OP_LOGE(context->GetNodeName(), "shape mismatch: wRu must be [%ld,%ld], cur [%ld,%ld]", kDim,
                    2 * hiddenSize, shapes[2]->GetDim(0), shapes[2]->GetDim(1));
            return ge::GRAPH_FAILED;
        }
        // wC == [I+H, H]
        if (shapes[3]->GetDim(0) != kDim || shapes[3]->GetDim(1) != hiddenSize) {
            OP_LOGE(context->GetNodeName(), "shape mismatch: wC must be [%ld,%ld], cur [%ld,%ld]", kDim, hiddenSize,
                    shapes[3]->GetDim(0), shapes[3]->GetDim(1));
            return ge::GRAPH_FAILED;
        }
    }
    if (gru_infershape::DimKnown(hiddenSize)) {
        // bRu 元素总数 == 2H、bC 元素总数 == H（rank1 (2H,)/(H,) 与 [1,2H]/[1,H]
        // size-1 广播视图按总量等价判定；任一维未知时跳过，交 Tiling 兜底）
        const int64_t biasElems[INPUT_NUM - 4] = {2 * hiddenSize, hiddenSize};
        for (size_t i = 4; i < INPUT_NUM; ++i) {
            const int64_t total = gru_infershape::TotalElems(shapes[i]);
            if (total >= 0 && total != biasElems[i - 4]) {
                OP_LOGE(context->GetNodeName(),
                        "shape mismatch: input[%zu] must hold %ld elements (bRu 2H / bC H), cur %ld", i,
                        biasElems[i - 4], total);
                return ge::GRAPH_FAILED;
            }
        }
    }

    // ---- 输出：4 × [B, H] 同形（dtype 由 InferDataType 承载，§3.2）----
    for (size_t k = 0; k < OUTPUT_NUM; ++k) {
        gert::Shape* outShape = context->GetOutputShape(k);
        OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
        // 声明输出 shape 冲突拒绝（图模式参数校验）：spec outputs
        // shape_rule 恒 [B,H]；声明完全具体且与推导不一致 → 拒绝（L2 exc_shape
        // 语义，对齐 ACLNN 输出描述符校验）；未声明/动态声明交由推导覆写。
        if (gru_infershape::DimKnown(batchSize) && gru_infershape::DimKnown(hiddenSize) &&
            gru_infershape::DeclaredShapeConflict(outShape, batchSize, hiddenSize)) {
            OP_LOGE(context->GetNodeName(),
                    "shape mismatch: output[%zu] declared shape conflicts with inferred [%ld,%ld]", k, batchSize,
                    hiddenSize);
            return ge::GRAPH_FAILED;
        }
        outShape->SetDimNum(2);
        outShape->SetDim(0, batchSize);
        outShape->SetDim(1, hiddenSize);
    }
    return ge::GRAPH_SUCCESS;
}

// IMPL_OP_INFERSHAPE(GruBlockCell).InferShape(func):
//   Registers InferShape4GruBlockCell as the shape inference function
//   for the GruBlockCell operator type（InferShape/InferDataType 经
//   IMPL_OP_INFERSHAPE 分离注册，见 proto.md §1 注）。
IMPL_OP_INFERSHAPE(GruBlockCell).InferShape(InferShape4GruBlockCell);

} // namespace ops
