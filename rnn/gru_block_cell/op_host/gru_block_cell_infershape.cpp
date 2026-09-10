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
//   动态 rank 适配（OpDef DynamicRankSupportFlag(true)，GE -2 语义）：
//     - 声明 [-2]（未知 rank）的输入以 rank1 [-2] 进入推导——跳过其静态 rank/布局
//       校验、相关 B/I/H 记 -1（未知占位），输出按未知维 [-1,H]/[-1,-1] 下发；
//     - 数学契约不变：执行期实际供数 shape 仍须满足 6 输入 shape 契约，由 arch35
//       TilingFunc [V3]-[V5] 以实际 StorageShape 兜底校验（推导期无法核实的约束
//       全部后移至执行期，不放松）；具体非法 rank/dims 的静态拒绝口径不退化。
//   声明输出 shape 冲突判定已移除（动态同图多次 RunGraph 的上一轮定形输出与真实
//   用户声明在推导层不可区分，且静态在线图路零命中——见 gru_infershape 命名空间
//   头注释与下方输出段注释）。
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

// 未知 rank 声明值（GE -2 语义：整个 shape 恰为 [-2]，即 rank 1 且 dim0 == -2）
constexpr int64_t UNKNOWN_RANK_DIM = -2;

// 维度已知（≥0：-1/-2 为未知/任意占位，动态场景跳过值校验）
inline bool DimKnown(int64_t d) { return d >= 0; }

// 输入是否为未知 rank 声明 [-2]（动态 rank，OpDef DynamicRankSupportFlag(true)）：
// 构图期以 [-2] 进入推导时，该输入的 rank/布局未知，跳过其静态校验。
// 数学契约不变——执行期实际供数 shape 仍须满足 6 输入 shape 契约
// （x/hPrev/wRu/wC rank=2 等），由 arch35 TilingFunc [V3]-[V5] 以实际
// StorageShape 兜底校验（推导期无法核实的约束全部后移，不放松）。
inline bool IsUnknownRank(const gert::Shape* s) { return s->GetDimNum() == 1 && s->GetDim(0) == UNKNOWN_RANK_DIM; }

// 按索引取维：未知 rank 声明或索引越界返回 -1（未知维占位，交 DimKnown 守卫跳过）。
// 防护 GetDim 越界读（如 [-2] 声明 rank 1 时 GetDim(1)）。
inline int64_t DimAt(const gert::Shape* s, size_t idx)
{
    if (IsUnknownRank(s) || s->GetDimNum() <= idx) {
        return -1;
    }
    return s->GetDim(idx);
}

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

// 声明输出 shape 冲突判定已移除（动态 rank/shape 适配，2026-09-10）：
//   - GE 动态图同图多次 RunGraph 时，执行期以实际供数 shape 重跑 InferShape，而输出
//     desc 已被上一轮定形为具体 shape（本推导里表现为「已声明输出」）——与当轮推导
//     [B,H] 不一致即误拒（实测 graph 1001 第 2 组 shape 即被拒），且与真实用户声明
//     冲突在 InferShape 层不可区分；
//   - 静态在线图路（TTK GEIR L2 负向 82 条）中 GE 不向 InferShape 透传声明输出
//     shape（登记 G1 框架缺口，exc_shape_031-034 未拒即此因），本判定在该通路零命中
//     （两轮 L2 全量 result 中 "declared shape conflicts" 0 条），移除不影响负向口径；
//   - 输出描述符校验语义仍由 ACLNN 边界承载（本算子 GEIR-only，无 aclnn 通路）。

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

    // ---- rank 校验（x/hPrev/wRu/wC rank=2，bRu/bC rank1 或 rank2 dim0==1）----
    // 动态 rank 联动（OpDef DynamicRankSupportFlag(true)）：声明 [-2] 的输入以
    // 未知 rank 进入推导（GE -2 语义），跳过其 rank/值校验；数学契约不变——
    // 执行期实际供数 shape 仍须满足 shape 契约（arch35 TilingFunc [V3]-[V5] 兜底）。
    // 具体非法 rank（如 x rank 1/9）仍在此拒绝，静态负向口径不退化。
    for (size_t i = 0; i < 4; ++i) { // x/hPrev/wRu/wC rank=2
        if (gru_infershape::IsUnknownRank(shapes[i])) {
            continue; // [-2] 未知 rank 声明：推导期跳过，执行期定形
        }
        if (shapes[i]->GetDimNum() != 2) {
            OP_LOGE(context->GetNodeName(), "rank mismatch: input[%zu] must be rank 2", i);
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t i = 4; i < INPUT_NUM; ++i) { // bRu/bC：rank1，或 rank2 且 dim0==1（size-1 广播视图）
        if (gru_infershape::IsUnknownRank(shapes[i])) {
            continue; // [-2] 未知 rank 声明：推导期跳过，执行期定形
        }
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

    // B/I/H 提取（未知 rank 声明 / 越界索引 → -1 未知占位，后续校验按未知跳过）
    const int64_t batchSize = gru_infershape::DimAt(shapes[0], 0);  // x.dim(0)
    const int64_t inputSize = gru_infershape::DimAt(shapes[0], 1);  // x.dim(1)
    const int64_t hiddenSize = gru_infershape::DimAt(shapes[1], 1); // hPrev.dim(1)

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

    // ---- 七条布局校验（§3.1；仅当涉 dims 已知时执行——动态 shape/[-2] 交 Tiling 兜底）----
    const int64_t dim0H = gru_infershape::DimAt(shapes[1], 0);
    if (gru_infershape::DimKnown(batchSize) && gru_infershape::DimKnown(dim0H) && dim0H != batchSize) {
        OP_LOGE(context->GetNodeName(), "shape mismatch: dim0(x)=%ld != dim0(hPrev)=%ld", batchSize, dim0H);
        return ge::GRAPH_FAILED;
    }
    if (gru_infershape::DimKnown(inputSize) && gru_infershape::DimKnown(hiddenSize)) {
        const int64_t kDim = inputSize + hiddenSize;
        // wRu == [I+H, 2H]（wRu/wC 为 [-2] 未知 rank 声明时跳过——GetDim(1) 对 rank1
        // 声明越界，且布局无法核实，执行期由 Tiling [V5] 以实际 shape 兜底）
        if (!gru_infershape::IsUnknownRank(shapes[2]) &&
            (gru_infershape::DimAt(shapes[2], 0) != kDim || gru_infershape::DimAt(shapes[2], 1) != 2 * hiddenSize)) {
            OP_LOGE(context->GetNodeName(), "shape mismatch: wRu must be [%ld,%ld], cur [%ld,%ld]", kDim,
                    2 * hiddenSize, gru_infershape::DimAt(shapes[2], 0), gru_infershape::DimAt(shapes[2], 1));
            return ge::GRAPH_FAILED;
        }
        // wC == [I+H, H]（同上，[-2] 声明跳过）
        if (!gru_infershape::IsUnknownRank(shapes[3]) &&
            (gru_infershape::DimAt(shapes[3], 0) != kDim || gru_infershape::DimAt(shapes[3], 1) != hiddenSize)) {
            OP_LOGE(context->GetNodeName(), "shape mismatch: wC must be [%ld,%ld], cur [%ld,%ld]", kDim, hiddenSize,
                    gru_infershape::DimAt(shapes[3], 0), gru_infershape::DimAt(shapes[3], 1));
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
    // B/H 未知（动态声明 [-1]/[-2] 或执行期定形前）→ 输出按未知维 [-1,H]/[-1,-1] 下发；
    // 声明输出冲突判定已移除（见 gru_infershape 命名空间头注释），推导直接覆写。
    for (size_t k = 0; k < OUTPUT_NUM; ++k) {
        gert::Shape* outShape = context->GetOutputShape(k);
        OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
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
